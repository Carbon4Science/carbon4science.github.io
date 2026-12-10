"""MACE-MP-0 inference module for MLIP benchmarking."""

from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if checkpoint_path is None and _calculator is not None:
        return _calculator

    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if checkpoint_path:
        from mace.calculators import MACECalculator
        calc = MACECalculator(
            model_paths=checkpoint_path, device=device, default_dtype="float64"
        )
    else:
        from mace.calculators import mace_mp
        calc = mace_mp(model="medium", device=device, default_dtype="float64")

    if checkpoint_path is None:
        _calculator = calc
    return calc
