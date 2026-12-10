"""NequIP-MP-L inference module for MLIP benchmarking."""

import os
from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if checkpoint_path is None and _calculator is not None:
        return _calculator

    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from nequip.ase import NequIPCalculator

    if checkpoint_path:
        if checkpoint_path.endswith(".pt2"):
            calc = NequIPCalculator.from_compiled_model(
                compile_path=checkpoint_path,
                device=device,
                chemical_species_to_atom_type_map=True,
            )
        else:
            calc = NequIPCalculator._from_saved_model(
                model_path=checkpoint_path,
                device=device,
                chemical_species_to_atom_type_map=True,
            )
            print("Using a saved model checkpoint for inference.")
    else:
        # Try compiled model first, fall back to saved model
        compiled_path = os.path.join(os.path.dirname(__file__), "NequIP-MP-L.nequip.pt2")
        #compiled_path = None  # Disable compiled model for now
        if compiled_path is not None and os.path.exists(compiled_path):
            calc = NequIPCalculator.from_compiled_model(
                compile_path=compiled_path,
                device=device,
                chemical_species_to_atom_type_map=True,
            )
        else:
            calc = NequIPCalculator._from_saved_model(
                model_path="nequip.net:mir-group/NequIP-MP-L:0.1",
                device=device,
                chemical_species_to_atom_type_map=True,
            )
            print("Using a saved model checkpoint for inference.")

    if checkpoint_path is None:
        _calculator = calc
    return calc
