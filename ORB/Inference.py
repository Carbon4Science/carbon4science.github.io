"""ORB v2 MPtrj inference module for MLIP benchmarking."""

import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"  # No C compiler available for torch.compile

from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if checkpoint_path is None and _calculator is not None:
        return _calculator

    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator

    if checkpoint_path:
        orbff = pretrained.orb_mptraj_only_v2(
            weights_path=checkpoint_path, device=device
        )
    else:
        orbff = pretrained.orb_mptraj_only_v2(device=device)

    calc = ORBCalculator(orbff, device=device)

    if checkpoint_path is None:
        _calculator = calc
    return calc
