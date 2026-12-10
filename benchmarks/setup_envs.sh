#!/bin/bash
# Build the eight MLIP Dynamat environments from benchmark_envs/*.yml.
# Each model environment contains its own compatible CodeCarbon installation;
# tracking is performed directly by that model process.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SPEC_DIR=${MLIP_ENV_SPECS:-"$PROJECT_ROOT/benchmark_envs"}
CONDA_SH=${CONDA_SH:-"$PROJECT_ROOT/../apps/miniconda3/etc/profile.d/conda.sh"}
export CONDA_ENVS_PATH=${CONDA_ENVS_PATH:-"$PROJECT_ROOT/../apps/miniconda3/envs"}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-"$PROJECT_ROOT/../apps/miniconda3/pkgs"}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$PROJECT_ROOT/../apps/cache"}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-"$PROJECT_ROOT/../apps/pip-cache"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
CUDA_MODULE=${CUDA_MODULE:-cuda/12.8.1}

mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$XDG_CACHE_HOME" \
  "$PIP_CACHE_DIR"
source "$CONDA_SH"

declare -A MODEL_ENVS=(
  [eSEN]=esen [ORB]=orb [DPA4]=dpa4 [NequIP]=nequip
  [MACE]=mace [SevenNet]=sevennet [Nequix]=nequix [CHGNet]=chgnet
)
declare -A PYTHON_VERSIONS=(
  [eSEN]=3.11 [ORB]=3.11 [DPA4]=3.11 [NequIP]=3.11
  [MACE]=3.10 [SevenNet]=3.10 [Nequix]=3.10 [CHGNet]=3.11
)
declare -A TORCH_VERSIONS=(
  [eSEN]=2.8.0 [ORB]=2.8.0 [DPA4]=2.11.0 [NequIP]=2.8.0
  [MACE]=2.8.0 [SevenNet]=2.8.0 [CHGNet]=2.8.0
)
MODELS=(eSEN ORB DPA4 NequIP MACE SevenNet Nequix CHGNet)

canonical_model() {
  case "${1,,}" in
    esen) echo eSEN ;; orb) echo ORB ;; dpa4) echo DPA4 ;;
    nequip) echo NequIP ;; mace) echo MACE ;; sevennet) echo SevenNet ;;
    nequix) echo Nequix ;; chgnet) echo CHGNet ;;
    *) return 1 ;;
  esac
}

load_cuda_module() {
  command -v module >/dev/null 2>&1 || {
    echo "ERROR: environment modules are unavailable; $CUDA_MODULE is required." >&2
    return 1
  }
  module load "$CUDA_MODULE"
  export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
  echo "CUDA toolkit: $CUDA_MODULE ($CUDA_HOME)"
  nvcc --version | tail -1
}

create_from_yaml() {
  local model="$1" env="${MODEL_ENVS[$1]}" spec="$SPEC_DIR/${MODEL_ENVS[$1]}.yml"
  local prefix="$CONDA_ENVS_PATH/$env" marker="$CONDA_ENVS_PATH/$env/.carbon4science-ready"
  local spec_hash
  [[ -r "$spec" ]] || { echo "Missing environment spec: $spec" >&2; return 2; }
  spec_hash=$(sha256sum "$spec" | awk '{print $1}')

  if [[ -f "$marker" && "$(<"$marker")" == "$spec_hash" ]] && "$prefix/bin/python" -c 'from codecarbon import OfflineEmissionsTracker'; then
    echo "Skipping $model: validated environment '$env' already exists."
    return
  fi
  if [[ ! -x "$prefix/bin/python" ]]; then
    echo "Creating base environment '$env' (Python ${PYTHON_VERSIONS[$model]})"
    conda create -y --prefix "$prefix" --override-channels -c conda-forge \
      "python=${PYTHON_VERSIONS[$model]}" pip
  fi

  # Install CUDA Torch from its dedicated index in a separate transaction.
  # Using it as an extra index for the whole YAML makes pip query that index
  # for every unrelated dependency, which is both slow and less deterministic.
  if [[ -n "${TORCH_VERSIONS[$model]:-}" ]]; then
    local torch_version="${TORCH_VERSIONS[$model]}"
    if ! "$prefix/bin/python" - "$torch_version" <<'PY'
import sys
try:
    import torch
except ImportError:
    raise SystemExit(1)
expected = sys.argv[1] + "+cu128"
raise SystemExit(0 if torch.__version__ == expected else 1)
PY
    then
      echo "Installing Torch ${torch_version}+cu128 from the CUDA 12.8 index"
      "$prefix/bin/python" -m pip install --index-url \
        https://download.pytorch.org/whl/cu128 \
        "torch==${torch_version}+cu128"
    fi
  fi

  echo "Updating environment '$env' from $spec"
  conda env update --prefix "$prefix" --file "$spec" --prune

  if [[ "$model" == eSEN ]]; then
    # eSEN's checkpoint requires fairchem v1, but its metadata pins Torch 2.4,
    # which predates Blackwell. The YAML installs all non-Torch dependencies;
    # retain the v1 API while running it on the CUDA 12.8 Torch build.
    "$prefix/bin/python" -m pip install --no-deps fairchem-core==1.10.0
  fi

  if [[ "$model" == DPA4 ]]; then
    load_cuda_module
    if ! "$prefix/bin/python" - <<'PY'
from importlib.metadata import version
raise SystemExit(0 if version("deepmd-kit") == "3.2.0b0" else 1)
PY
    then
      DP_ENABLE_PYTORCH=1 "$prefix/bin/python" -m pip install \
        --force-reinstall --no-deps \
        'deepmd-kit[torch] @ git+https://github.com/deepmodeling/deepmd-kit.git@v3.2.0b0'
    fi
  fi

  if [[ "$model" == Nequix ]]; then
    load_cuda_module
    # Required by the JAX use_kernel=True path. Nequix upstream deliberately
    # installs this extension after nequix[oeq], without build isolation.
    "$prefix/bin/python" -m pip install --no-build-isolation \
      openequivariance_extjax
  fi

  "$prefix/bin/python" - <<'PY'
import importlib.util
from codecarbon import OfflineEmissionsTracker
PY
  "$SCRIPT_DIR/validate_envs.sh" "$model"
  printf '%s\n' "$spec_hash" > "$marker"
}

requested=("${MODELS[@]}")
if [[ $# -gt 0 && "$1" != all ]]; then
  model=$(canonical_model "$1") || {
    echo "Unknown model: $1" >&2
    echo "Available: ${MODELS[*]}" >&2
    exit 2
  }
  requested=("$model")
fi

for model in "${requested[@]}"; do
  create_from_yaml "$model"
done

echo "MLIP environments are ready under $CONDA_ENVS_PATH."
echo "Run $SCRIPT_DIR/validate_envs.sh all to perform GPU import tests."
