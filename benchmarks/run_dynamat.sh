#!/bin/bash
# Launch the new dynamat benchmark in the model-specific conda environment.
# The legacy LGPS/RDF/MSD runners are intentionally not changed.

set -euo pipefail
module load cuda/12.8.1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export HF_HOME=${HF_HOME:-"$PROJECT_ROOT/../apps/cache/huggingface"}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$PROJECT_ROOT/../apps/cache"}
export TORCH_HOME=${TORCH_HOME:-"$PROJECT_ROOT/../apps/cache/torch"}
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 <eSEN|ORB|DPA4|NequIP|MACE|SevenNet|Nequix|CHGNet|all> [benchmark options]"
  exit 0
fi
MODEL="${1:?Usage: run_dynamat.sh MODEL [extra arguments]}"
shift

MODELS=(eSEN ORB DPA4 NequIP MACE SevenNet Nequix CHGNet)
if [[ "$MODEL" == all ]]; then
  for model in "${MODELS[@]}"; do
    echo "============================================================"
    echo "Running MLIP Dynamat model: $model"
    echo "============================================================"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
      bash "$SCRIPT_DIR/run_dynamat.sh" "$model" "$@"
  done
  exit 0
fi

declare -A MODEL_ENVS=(
  [eSEN]=esen [ORB]=orb [DPA4]=dpa4 [NequIP]=nequip
  [MACE]=mace [SevenNet]=sevennet [Nequix]=nequix [CHGNet]=chgnet
)
ENV="${MODEL_ENVS[$MODEL]:-}"
if [[ -z "$ENV" ]]; then
  echo "Unknown model: $MODEL" >&2
  exit 2
fi

CONDA_SH=${CONDA_SH:-"$PROJECT_ROOT/../apps/miniconda3/etc/profile.d/conda.sh"}
source "$CONDA_SH"
conda deactivate 2>/dev/null || true
conda activate "$PROJECT_ROOT/../apps/miniconda3/envs/$ENV"
if [[ "$MODEL" == Nequix ]]; then
  NVIDIA_WHEEL_ROOT="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia"
  for library_dir in "$NVIDIA_WHEEL_ROOT"/*/lib; do
    [[ -d "$library_dir" ]] || continue
    export LD_LIBRARY_PATH="$library_dir:${LD_LIBRARY_PATH:-}"
  done
fi
# CodeCarbon is installed in each model environment.  Clear the legacy shared
# helper settings so the local tracker imports CodeCarbon in that environment.
unset CODECARBON_TRACKER_PATH CODECARBON_HELPER_PYTHON CODECARBON_HELPER_SCRIPT \
  CODECARBON_COUNTRY_ISO_CODE
if [[ "$MODEL" == DPA4 ]]; then
  export DP_ENABLE_PYTORCH=1
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  if [[ ! " $* " =~ [[:space:]]--dpa4-checkpoint[[:space:]] ]]; then
    set -- --dpa4-checkpoint \
      "${DPA4_MODEL:-$PROJECT_ROOT/DPA4/dpa-4.0-pro-mptrj-21.88-32.10.pt}" "$@"
  fi
fi
export MPLCONFIGDIR="${TMPDIR:-/tmp}/carbon4science-matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "$PROJECT_ROOT"
exec python -m benchmarks.dynamat.benchmark --model "$MODEL" --track-carbon "$@"
