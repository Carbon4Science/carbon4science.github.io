"""Nequix MP inference module for MLIP benchmarking."""

import os
from typing import List, Dict

_calculator = None


def _get_calculator(device=None, checkpoint_path=None):
    global _calculator
    if _calculator is not None:
        return _calculator

    # JAX uses CUDA_VISIBLE_DEVICES for device selection
    if device is not None and device.startswith("cuda:"):
        gpu_id = device.split(":")[1]
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    elif device is None:
        # Default: use first GPU if available
        pass

    from nequix.calculator import NequixCalculator

    # Keep the benchmark configuration explicit: JAX backend, JIT execution,
    # and OpenEquivariance kernels. (Nequix currently uses JAX JIT regardless
    # of the Torch-only use_compile switch, but passing it preserves the
    # requested benchmark setting across releases.)
    _calculator = NequixCalculator(
        "nequix-mp-1",
        backend="jax",
        use_compile=True,
        use_kernel=True,
    )
    return _calculator
