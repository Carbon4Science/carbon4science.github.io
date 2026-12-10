"""eSEN-30M-MP inference module for MLIP benchmarking."""

from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if _calculator is not None:
        return _calculator

    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from huggingface_hub import hf_hub_download
    from fairchem.core import OCPCalculator

    ckpt = checkpoint_path or hf_hub_download(
        repo_id="facebook/OMAT24", filename="esen_30m_mptrj.pt"
    )
    _calculator = OCPCalculator(
        checkpoint_path=ckpt,
        cpu=(device == "cpu"),
    )
    return _calculator
