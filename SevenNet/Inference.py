"""SevenNet-l3i5 inference module for MLIP benchmarking."""

from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if checkpoint_path is None and _calculator is not None:
        return _calculator

    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from sevenn.calculator import SevenNetCalculator

    model = checkpoint_path if checkpoint_path else "7net-l3i5"
    calc = SevenNetCalculator(model=model, device=device)

    if checkpoint_path is None:
        _calculator = calc
    return calc
