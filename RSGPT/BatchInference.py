"""Actual multi-reaction RSGPT beam search, extracted from the subset experiment.

Input: product list and reaction batch_size. Output: ordered precursor predictions.
Flow: load existing predictor -> pad all active reaction beams -> shared model
forward -> preserve per-reaction beam pruning and decoding. The original full
LlamaForCausalLM forward and checkpoint cache setting are retained.
"""

import torch
import torch.nn.functional as F

from shared.reaction_batch import map_batches, prepare


BATCH_IMPLEMENTATION = "joint reaction/beam forward; original full logits and default cache setting"
STOCHASTIC = False


def batched_beam_search(predictor, products, beam_size=50, max_length=100):
    """Apply the existing per-reaction beam policy with one shared model pass."""
    beam_width = beam_size + 10
    sequences = []
    for product in products:
        canonical = predictor.canonicalize_smiles(product)
        if canonical is None:
            sequences.append([])
            continue
        prompt = f"<s><Isyn><O>{canonical}<F1>"
        ids = predictor.tokenizer.encode(prompt).ids
        sequences.append([(torch.tensor(ids, device=predictor.device), 0.0)])
    completed = [[] for _ in products]

    with torch.no_grad():
        for _ in range(max_length):
            active = []
            for product_index, candidates in enumerate(sequences):
                for tokens, score in candidates:
                    if tokens[-1].item() == predictor.eos_token_id:
                        completed[product_index].append((tokens, score))
                    else:
                        active.append((product_index, tokens, score))
            if not active:
                break

            max_len = max(tokens.numel() for _, tokens, _ in active)
            if all(tokens.numel() == max_len for _, tokens, _ in active):
                # In particular, batch 1 uses the exact original forward call.
                ids = torch.stack([tokens for _, tokens, _ in active])
                outputs = predictor.model(input_ids=ids)
            else:
                ids = torch.zeros((len(active), max_len), dtype=torch.long, device=predictor.device)
                mask = torch.zeros_like(ids)
                positions = torch.zeros_like(ids)
                for row, (_, tokens, _) in enumerate(active):
                    length = tokens.numel()
                    ids[row, -length:] = tokens
                    mask[row, -length:] = 1
                    positions[row, -length:] = torch.arange(length, device=predictor.device)
                outputs = predictor.model(input_ids=ids, attention_mask=mask, position_ids=positions)
            logits = F.log_softmax(outputs.logits[:, -1, :], dim=-1)

            new_sequences = [[] for _ in products]
            for row, (product_index, tokens, score) in enumerate(active):
                log_probs, next_ids = torch.topk(logits[row], beam_width, dim=-1)
                for rank in range(beam_width):
                    candidate = torch.cat((tokens, next_ids[rank].view(1)))
                    candidate_score = score - log_probs[rank].item()
                    new_sequences[product_index].append((candidate, candidate_score))
            sequences = [sorted(candidates, key=lambda item: item[1])[:beam_width]
                         for candidates in new_sequences]

    outputs = []
    for product_index, candidates in enumerate(sequences):
        ranked = sorted(completed[product_index] + candidates,
                        key=lambda item: item[1])[:beam_size]
        raw = [predictor.tokenizer.decode(tokens.tolist(), skip_special_tokens=False)
               for tokens, _ in ranked]
        valid = []
        seen = set()
        for text in raw:
            reactants = predictor._extract_reactants(text)
            canonical = predictor.canonicalize_smiles(reactants) if reactants else None
            if canonical and canonical not in seen:
                seen.add(canonical)
                valid.append(canonical)
        outputs.append(valid)
    return outputs



def run(smiles, top_k=50, batch_size=32, seed=42):
    inference = prepare("Retro", "RSGPT")
    predictor = inference._predictor

    def predict(inputs):
        decoded = batched_beam_search(predictor, inputs, beam_size=top_k)
        return [{"input": smi, "predictions": [
            {"smiles": candidate, "score": 1.0} for candidate in candidates
        ]} for smi, candidates in zip(inputs, decoded)]

    return map_batches(smiles, batch_size, top_k, predict)
