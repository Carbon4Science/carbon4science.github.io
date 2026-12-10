#!/bin/bash
#SBATCH --job-name=example-full
#SBATCH -o %x.o%j
#SBATCH -e %x.e%j
#SBATCH --partition=full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G                  # Max: 32G
#SBATCH --time=72:00:00            # Max: 72 hours
#SBATCH --gres=gpu:6000:1          # Specify GPU type - for 1g partition, only 6000

# Submit one current MLIP Dynamat benchmark job:
#   sbatch benchmarks/slurm_benchmarks.sh SevenNet
#   sbatch benchmarks/slurm_benchmarks.sh all
# Extra Dynamat options may follow the model name.
set -euo pipefail

module load cuda/12.8.1
cd "${SLURM_SUBMIT_DIR:?Submit this script from the Carbon4Science project root}"
PROJECT_ROOT="$PWD"
[[ -d "$PROJECT_ROOT/benchmarks" ]] || {
  echo "Submit this script from the Carbon4Science project root." >&2
  exit 2
}

MODEL="${1:?Usage: sbatch benchmarks/slurm_benchmarks.sh MODEL [benchmark options]}"
shift
# Compatibility with older wrappers that repeated MODEL or used "pretrained".
[[ "${1:-}" == "$MODEL" ]] && shift
[[ "${1:-}" == "pretrained" ]] && shift

declare -A MODEL_ENVS=(
  [eSEN]=esen [ORB]=orb [DPA4]=dpa4 [NequIP]=nequip
  [MACE]=mace [SevenNet]=sevennet [Nequix]=nequix [CHGNet]=chgnet
)
MODELS=(eSEN ORB DPA4 NequIP MACE SevenNet Nequix CHGNet)
CONDA_SH="${CONDA_SH:-$PROJECT_ROOT/../apps/miniconda3/etc/profile.d/conda.sh}"
DPA4_CHECKPOINT="${DPA4_MODEL:-DPA4/dpa-4.0-pro-mptrj-21.88-32.10.pt}"

export HF_HOME="${HF_HOME:-$PROJECT_ROOT/../apps/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/../apps/cache}"
export TORCH_HOME="${TORCH_HOME:-$PROJECT_ROOT/../apps/cache/torch}"
export CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$PROJECT_ROOT/../apps/miniconda3/envs}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$PROJECT_ROOT/../apps/miniconda3/pkgs}"
[[ -r "$CONDA_SH" ]] || { echo "Conda initialization script not found: $CONDA_SH" >&2; exit 2; }

run_one() {
  local model="$1"
  shift
  local env="${MODEL_ENVS[$model]}"
  source "$CONDA_SH"
  conda deactivate 2>/dev/null || true
  conda activate "$env"
  python -c 'import codecarbon; print("CodeCarbon:", codecarbon.__version__)'

  if [[ "$model" == Nequix ]]; then
    local library_dir
    for library_dir in "$CONDA_PREFIX"/lib/python3.10/site-packages/nvidia/*/lib; do
      [[ -d "$library_dir" ]] && export LD_LIBRARY_PATH="$library_dir:${LD_LIBRARY_PATH:-}"
    done
  elif [[ "$model" == DPA4 ]]; then
    export DP_ENABLE_PYTORCH=1
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    [[ -f "$DPA4_CHECKPOINT" ]] || { echo "DPA4 checkpoint not found: $DPA4_CHECKPOINT" >&2; return 2; }
  fi

  export MPLCONFIGDIR="${TMPDIR:-/tmp}/carbon4science-matplotlib"
  mkdir -p "$MPLCONFIGDIR"
  local -a command=(python -m benchmarks.dynamat.benchmark --model "$model" --track-carbon)
  [[ "$model" == DPA4 ]] && command+=(--dpa4-checkpoint "$DPA4_CHECKPOINT")
  command+=("$@")
  echo "Running $model in $env"
  printf 'Command:'; printf ' %q' "${command[@]}"; printf '\n'
  PYTHONUNBUFFERED=1 "${command[@]}"
}

if [[ "$MODEL" == all ]]; then
  for model in "${MODELS[@]}"; do run_one "$model" "$@"; done
else
  [[ -n "${MODEL_ENVS[$MODEL]:-}" ]] || { echo "Unknown model: $MODEL" >&2; exit 2; }
  run_one "$MODEL" "$@"
fi
