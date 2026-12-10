"""Batched Forward LlaSMol inference using existing weights and decoding rules.

Input: SMILES list, top_k and reaction batch_size. Output: ordered prediction
records. Flow: reuse benchmark configuration -> collate reactions -> shared
batched model forward -> per-reaction decoding. No energy measurement here.
"""

from shared.reaction_batch import llasmol_batch, map_batches, prepare


BATCH_IMPLEMENTATION = "left-padded multi-reaction Transformers generation"
STOCHASTIC = False


def run(smiles, top_k=5, batch_size=32, seed=42):
    inference = prepare("Forward", "LlaSMol")
    return map_batches(
        smiles, batch_size, top_k,
        lambda inputs: llasmol_batch(inference, inputs, top_k, "Forward"),
    )
