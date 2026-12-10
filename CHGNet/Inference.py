"""CHGNet inference module for MLIP benchmarking."""

from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if checkpoint_path is None and _calculator is not None:
        return _calculator

    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from chgnet.model.dynamics import CHGNetCalculator

    if checkpoint_path:
        from chgnet.model import CHGNet
        model = CHGNet.from_file(checkpoint_path)
        calc = CHGNetCalculator(model=model, use_device=device)
    else:
        calc = CHGNetCalculator(use_device=device)

    if checkpoint_path is None:
        _calculator = calc
    return calc
