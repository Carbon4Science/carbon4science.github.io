"""True multi-graph LocalRetro inference, extracted from the subset experiment.

Input: product list and reaction batch_size. Output: ordered precursor predictions.
Flow: existing model/graph features -> dgl.batch -> one GNN forward -> original
per-product local-template decoding and self-prediction filtering.
"""

import dgl
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import PandasTools
from torch import nn

from LocalRetro import Inference as inference
from shared.reaction_batch import map_batches, prepare

# The original inference module adds the bundled LocalRetro repository to sys.path.
from LocalTemplate.template_decoder import decode_localtemplate, read_prediction
from Retrosynthesis import remap
from scripts.get_edit import combined_edit


BATCH_IMPLEMENTATION = "dgl.batch and one LocalRetro GNN forward"
STOCHASTIC = False


def decode_product(model, smiles, graph, atom_logits, bond_logits, top_k=50):
    """Reuse the benchmark's template decoding and prediction filtering."""
    top_num = top_k + 5
    pred_types, pred_sites, pred_scores = combined_edit(
        graph, nn.Softmax(dim=1)(atom_logits),
        nn.Softmax(dim=1)(bond_logits), top_num,
    )
    predicted_reactants = [smiles]
    predicted_sites = [None]
    predicted_templates = [None]
    predicted_scores = [None]
    for kind, site, score in zip(pred_types, pred_sites, pred_scores):
        prediction = (kind, site[0], site[1], score)
        mol, pred_site, template, template_info, value = read_prediction(
            smiles, prediction, model.atom_templates, model.bond_templates,
            model.template_infos, True,
        )
        local_template = ">>".join(
            "(%s)" % smarts for smarts in template.split("_")[0].split(">>")
        )
        try:
            decoded = decode_localtemplate(mol, pred_site, local_template, template_info)
            if decoded is None or decoded in predicted_reactants:
                continue
        except Exception as error:
            print(error)
            continue
        predicted_sites.append(pred_site)
        predicted_reactants.append(decoded)
        predicted_templates.append(local_template)
        predicted_scores.append(value)

    frame = pd.DataFrame({
        "SMILES": predicted_reactants,
        "Predicted site": predicted_sites,
        "Local reaction template": predicted_templates,
        "Score": predicted_scores,
    })
    PandasTools.AddMoleculeColumnToFrame(frame, "SMILES", "Molecule")
    remap(frame["Molecule"][0])

    canonical_input = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    predictions = []
    for _, row in frame.iterrows():
        score = float(row["Score"])
        if score != score:
            continue
        candidate = row["SMILES"]
        mol = Chem.MolFromSmiles(candidate)
        if mol and Chem.MolToSmiles(mol) == canonical_input:
            continue
        predictions.append({"smiles": candidate, "score": score})
        if len(predictions) >= top_k:
            break
    return predictions


def run_batch(model, products, top_k=50):
    graphs = [model.graph_function(smiles) for smiles in products]
    batched = dgl.batch(graphs)
    batched.set_n_initializer(dgl.init.zero_initializer)
    batched.set_e_initializer(dgl.init.zero_initializer)
    batched = batched.to(model.device)
    node_features = batched.ndata.pop("h").to(model.device)
    edge_features = batched.edata.pop("e").to(model.device)
    with torch.no_grad():
        atom_logits, bond_logits, _ = model.model(
            batched, node_features, edge_features,
        )

    predictions = []
    node_start = edge_start = 0
    for smiles, graph in zip(products, graphs):
        graph = graph.remove_self_loop()
        node_end = node_start + graph.num_nodes()
        edge_end = edge_start + graph.num_edges()
        predictions.append(decode_product(
            model, smiles, graph,
            atom_logits[node_start:node_end], bond_logits[edge_start:edge_end], top_k,
        ))
        node_start, edge_start = node_end, edge_end
    return predictions



def run(smiles, top_k=50, batch_size=32, seed=42):
    prepare("Retro", "LocalRetro")
    model = inference._get_model()

    def predict(inputs):
        decoded = run_batch(model, inputs, top_k)
        return [{"input": smi, "predictions": predictions}
                for smi, predictions in zip(inputs, decoded)]

    return map_batches(smiles, batch_size, top_k, predict)
