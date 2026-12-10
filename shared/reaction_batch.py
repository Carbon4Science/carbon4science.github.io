"""Shared inference pieces for Forward/Retro BatchInference modules.

Input: reaction lists plus existing model modules/checkpoints.
Output: ordered {input, predictions} records. Flow: configure original model ->
collate distinct reactions -> one batched model call -> decode per reaction.
Measurement and sample selection belong to shared.run_batch_benchmark.
"""

import importlib
import itertools
import math
import os
import tempfile


_configured = set()


def prepare(domain, model):
    """Reuse the benchmark's checkpoint/vocabulary/augmentation configuration."""
    benchmark = importlib.import_module("benchmarks.run_benchmark")
    key = (domain, model)
    if key not in _configured:
        benchmark.get_model_run_func(domain, model)
        _configured.add(key)
    return importlib.import_module(benchmark.TASKS[domain]["models"][model])


def batches(smiles, batch_size, top_k):
    """Yield actual reaction batches; never silently shrink a requested batch."""
    if batch_size < 1 or top_k < 1:
        raise ValueError("batch_size and top_k must be positive")
    items = [smiles] if isinstance(smiles, str) else list(smiles)
    if any(not isinstance(item, str) for item in items):
        raise TypeError("Expected SMILES strings")
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def map_batches(smiles, batch_size, top_k, predict):
    results = []
    for chunk in batches(smiles, batch_size, top_k):
        output = predict(chunk)
        if len(output) != len(chunk):
            raise RuntimeError("Batched predictor returned the wrong number of reactions")
        for original, row in zip(chunk, output):
            if row.get("input") != original:
                raise RuntimeError("Batched predictor changed reaction order")
        results.extend(output)
    return results


def canonicalize(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True)


def translate(translator, lines, legacy=False):
    """Use sentence batches, including every augmentation of each reaction."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as handle:
        handle.write("\n".join(lines) + "\n")
        path = handle.name
    try:
        if legacy:
            return translator.translate(src_path=path, batch_size=len(lines))
        return translator.translate(src=path, batch_size=len(lines), batch_type="sents")
    finally:
        os.unlink(path)


def molecular_transformer_batch(inference, inputs, top_k):
    translator = inference._load_translator(top_k)
    scores, predictions = translate(
        translator, [inference._smi_tokenize(s) for s in inputs], legacy=True,
    )
    return [
        {"input": smi, "predictions": [
            {"smiles": inference._detokenize(tokens), "score": float(score)}
            for tokens, score in zip(preds[:top_k], likelihoods[:top_k])
        ]}
        for smi, preds, likelihoods in zip(inputs, predictions, scores)
    ]


def rsmiles_batch(inference, inputs, top_k, domain):
    from rdkit import Chem

    if domain == "Forward":
        translator = inference._load_translator()
        augmentation = inference._DEFAULT_CONFIG["augmentation_factor"]
        variants = [inference._augment_smiles(s, augmentation) for s in inputs]
        tokenize = inference._smi_tokenize
    else:
        translator = inference._translator
        augmentation = inference._augmentation_factor
        variants = [inference._enumerate_roots(inference._canonicalize(s), augmentation)
                    for s in inputs]
        tokenize = inference._smi_tokenize
    lines = [tokenize(v) for group in variants for v in group]
    scores, predictions = translate(translator, lines)
    output = []
    offset = 0
    for smi, group in zip(inputs, variants):
        end = offset + len(group)
        if domain == "Forward":
            seen = {}
            for preds, likelihoods in zip(predictions[offset:end], scores[offset:end]):
                for tokens, score in zip(preds, likelihoods):
                    mol = Chem.MolFromSmiles(inference._detokenize(tokens))
                    if mol is not None:
                        canon = Chem.MolToSmiles(mol)
                        prob = math.exp(float(score))
                        seen[canon] = max(prob, seen.get(canon, 0.0))
            ranked = sorted(seen.items(), key=lambda item: item[1], reverse=True)
        else:
            n_best = min(top_k, inference._n_best)
            grouped = [[inference._canonicalize_prediction(inference._smi_detokenize(p))
                        for p in preds] for preds in predictions[offset:end]]
            ranked = inference._compute_rank(grouped, augmentation, n_best, score_alpha=1.0)
        output.append({"input": smi, "predictions": [
            {"smiles": pred, "score": float(score)} for pred, score in ranked[:top_k]
            if pred
        ]})
        offset = end
    return output


def chemformer_batch(inference, inputs, top_k, domain):
    if domain == "Forward":
        state = inference._chemformer_instance
        chemformer, data_module = state["chemformer"], state["SynthesisDataModule"]
        max_length = state["util"].DEFAULT_MAX_SEQ_LEN
    else:
        state = inference._model_instance
        chemformer, data_module = state.chemformer, inference.SynthesisDataModule
        max_length = inference.util.DEFAULT_MAX_SEQ_LEN
    chemformer.model.num_beams = top_k
    chemformer.model.n_unique_beams = top_k
    clean = [canonicalize(s) for s in inputs]
    data = data_module(reactants=clean, products=clean, tokenizer=chemformer.tokenizer,
                       batch_size=len(inputs), max_seq_len=max_length, dataset_path="")
    data.setup()
    # Match the single-reaction wrapper without per-call worker startup.
    data._num_workers = 0
    predictions, likelihoods, returned_inputs = chemformer.predict(
        dataloader=data.full_dataloader(),
    )
    if list(returned_inputs) != clean:
        raise RuntimeError("Chemformer changed input order")
    return [{"input": smi, "predictions": [
        {"smiles": p, "score": float(score)}
        for p, score in zip(preds, scores)
    ]} for smi, preds, scores in zip(inputs, predictions, likelihoods)]


def megan_batch(inference, inputs, top_k, domain):
    import torch
    from rdkit import Chem

    model = inference._load_model()
    from src.feat.utils import add_map_numbers, fix_explicit_hs
    from src.model.beam_search import beam_search
    from src.model.megan_utils import RdkitCache

    mols = []
    for smi in inputs:
        mol = Chem.MolFromSmiles(smi)
        mols.append(fix_explicit_hs(add_map_numbers(mol)) if mol is not None else None)
    beam = max(inference._DEFAULT_CONFIG["beam_size"], top_k)
    with torch.no_grad():
        paths = beam_search(
            [model], mols,
            rdkit_cache=RdkitCache(props=inference._action_vocab["props"]),
            max_steps=inference._DEFAULT_CONFIG["max_gen_steps"],
            beam_size=beam,
            batch_size=len(inputs) * inference._DEFAULT_CONFIG["beam_batch_size"],
            base_action_masks=inference._base_action_masks,
            max_atoms=inference._DEFAULT_CONFIG["n_max_atoms"],
            action_vocab=inference._action_vocab,
        )
    results = []
    for smi, candidates in zip(inputs, paths):
        seen, predictions = set(), []
        if domain == "Forward":
            candidates = candidates[:top_k]
        for path in candidates:
            candidate = path.get("final_smi_unmapped", "")
            if not candidate:
                continue
            if domain == "Forward":
                candidate = sorted(candidate.split("."), key=len, reverse=True)[0]
            mol = Chem.MolFromSmiles(candidate)
            if mol is None:
                continue
            canon = Chem.MolToSmiles(mol, canonical=True)
            if canon not in seen:
                predictions.append({"smiles": canon, "score": float(path.get("prob", 0.0))})
                seen.add(canon)
        results.append({"input": smi, "predictions": predictions})
    return results


def neuralsym_batch(inference, inputs, top_k, domain):
    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from scipy import sparse

    proposer = inference._get_proposer()
    config = inference.infer_config
    features = []
    for smi in inputs:
        fp = inference.mol_smi_to_count_fp(smi, config["radius"], config["orig_fp_size"])
        logged = sparse.csr_matrix(np.log(fp.toarray() + 1))
        features.append(logged[:, proposer.indices].toarray())
    features = torch.as_tensor(np.concatenate(features)).float().to(proposer.device)
    with torch.no_grad():
        probabilities = torch.softmax(proposer.model(features), dim=1)
        indices = probabilities.topk(top_k, dim=1).indices.cpu().tolist()
        probabilities = probabilities.cpu()
    output = []
    for row, (smi, selected) in enumerate(zip(inputs, indices)):
        predictions = []
        for index in selected:
            template = proposer.templates[index]
            products = []
            if domain == "Retro":
                try:
                    products = inference.rdchiralRun(
                        inference.rdchiralReaction(template), inference.rdchiralReactants(smi),
                    )
                except Exception:
                    pass
                candidate = ".".join(products) if products else ""
            else:
                reactants = [Chem.MolFromSmiles(s) for s in smi.split(".")]
                reactants = [mol for mol in reactants if mol is not None]
                try:
                    rxn = AllChem.ReactionFromSmarts(template)
                    count = rxn.GetNumReactantTemplates()
                    for combo in itertools.islice(itertools.permutations(range(len(reactants)), count), 120):
                        try:
                            product_sets = rxn.RunReactants([reactants[i] for i in combo])
                            if not product_sets:
                                continue
                            for group in product_sets:
                                for product in group:
                                    try:
                                        text = Chem.MolToSmiles(product)
                                        if text and text not in products:
                                            products.append(text)
                                    except Exception:
                                        pass
                            break
                        except Exception:
                            pass
                except Exception:
                    pass
                candidate = products[0] if products else ""
            if candidate:
                predictions.append({"smiles": candidate, "score": float(probabilities[row, index])})
        output.append({"input": smi, "predictions": predictions})
    return output


def llasmol_batch(inference, inputs, top_k, domain):
    import torch
    from rdkit import Chem

    model, tokenizer = inference._load_model()
    if domain == "Forward":
        prompts = [inference.FORWARD_PROMPT_TEMPLATE.format(reactants=s) for s in inputs]
        count = min(top_k, inference._DEFAULT_CONFIG["num_return_sequences"])
        beams = inference._DEFAULT_CONFIG["num_beams"]
    else:
        prompts = [inference.RETRO_PROMPT_TEMPLATE.format(product=s) for s in inputs]
        count = top_k
        beams = count + inference._DEFAULT_CONFIG["beam_size_offset"]
    prompts = [inference.CHAT_TEMPLATE.format(prompt=p) for p in prompts]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    input_ids = tokens.input_ids.to(model.device)
    mask = tokens.attention_mask.to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids, attention_mask=mask,
            max_new_tokens=inference._DEFAULT_CONFIG["max_new_tokens"],
            num_beams=beams, num_return_sequences=count, do_sample=False,
            output_scores=True, return_dict_in_generate=True,
        )
    scores = getattr(outputs, "sequences_scores", None)
    scores = scores.cpu().tolist() if scores is not None else [
        1.0 / (i % count + 1) for i in range(len(outputs.sequences))
    ]
    results = []
    for row, smi in enumerate(inputs):
        predictions, seen = [], set()
        for i in range(row * count, (row + 1) * count):
            generated = tokenizer.decode(outputs.sequences[i][input_ids.shape[1]:], skip_special_tokens=True)
            candidate = inference._extract_smiles(generated).replace(";", ".")
            mol = Chem.MolFromSmiles(candidate) if candidate else None
            if mol is None:
                continue
            canon = Chem.MolToSmiles(mol)
            if canon not in seen:
                score = float(scores[i])
                predictions.append({"smiles": canon, "score": math.exp(score) if score < 0 else score})
                seen.add(canon)
        results.append({"input": smi, "predictions": predictions})
    return results
