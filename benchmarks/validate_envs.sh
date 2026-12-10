#!/bin/bash
# Validate imports, CodeCarbon, and actual GPU execution.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_ROOT=${CONDA_ENVS_PATH:-"$PROJECT_ROOT/../apps/miniconda3/envs"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

declare -A MODEL_ENVS=(
  [eSEN]=esen [ORB]=orb [DPA4]=dpa4 [NequIP]=nequip
  [MACE]=mace [SevenNet]=sevennet [Nequix]=nequix [CHGNet]=chgnet
)
MODELS=(eSEN ORB DPA4 NequIP MACE SevenNet Nequix CHGNet)

validate_torch() {
  local model="$1" python="$2"
  "$python" - "$model" <<'PY'
import importlib, importlib.util, sys
model = sys.argv[1]
imports = {
    "eSEN": ("torch", "torch_geometric", "torch_scatter", "torch_sparse", "fairchem"),
    "ORB": ("torch", "orb_models"),
    "DPA4": ("torch", "deepmd", "e3nn"),
    "NequIP": ("torch", "nequip"),
    "MACE": ("torch", "mace"),
    "SevenNet": ("torch", "sevenn"),
    "CHGNet": ("torch", "chgnet"),
}[model]
for name in imports:
    importlib.import_module(name)
from codecarbon import OfflineEmissionsTracker
import torch
if not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() is false")
x = torch.arange(1024, device="cuda", dtype=torch.float32)
assert float(x.sum().cpu()) == 523776.0
print(model, "OK", torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY
}

validate_nequix() {
  local python="$1"
  "$python" - <<'PY'
import importlib, importlib.util
# Do not import the openequivariance top-level package here: version 0.6.8's
# __init__ imports Torch even for its JAX extra. Nequix's JAX kernel path uses
# the separately compiled openequivariance_extjax extension directly.
for name in ("jax", "equinox", "openequivariance_extjax", "nequix"):
    importlib.import_module(name)
from codecarbon import OfflineEmissionsTracker
import jax
devices = jax.devices("gpu")
if not devices:
    raise RuntimeError("JAX found no GPU")
x = jax.numpy.arange(1024, dtype=jax.numpy.float32)
assert float(jax.numpy.sum(x)) == 523776.0

# Exercise the requested production path, including checkpoint loading, JAX
# compilation and the OpenEquivariance kernel on an actual periodic structure.
import numpy as np
from ase.build import bulk
from nequix.calculator import NequixCalculator

calculator = NequixCalculator(
    "nequix-mp-1", backend="jax", use_compile=True, use_kernel=True
)
atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = calculator
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
if not np.isfinite(energy) or not np.isfinite(forces).all():
    raise RuntimeError("Nequix produced non-finite values")
print("Nequix OK", jax.__version__, devices[0], "energy_eV=", energy)
PY
}

requested=("${MODELS[@]}")
if [[ $# -gt 0 && "$1" != all ]]; then requested=("$1"); fi
for model in "${requested[@]}"; do
  env=${MODEL_ENVS[$model]:-}
  [[ -n "$env" ]] || { echo "Unknown model: $model" >&2; exit 2; }
  python="$ENV_ROOT/$env/bin/python"
  [[ -x "$python" ]] || { echo "Missing environment: $env" >&2; exit 2; }
  if [[ "$model" == Nequix ]]; then
    validate_nequix "$python"
  else
    validate_torch "$model" "$python"
  fi
done
