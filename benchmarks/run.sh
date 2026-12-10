#!/bin/bash
# Run the canonical Forward models for three seeds with per-environment CodeCarbon.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(cd "$TASK_DIR" && pwd)"
CONDA_ROOT=${CONDA_ROOT:-"$PROJECT_ROOT/../apps/miniconda3"}
CUDA_MODULE=${CUDA_MODULE:-cuda/12.8.1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

MODELS=(MolecularTransformer Graph2SMILES Chemformer RSMILES_20x LlaSMol LocalTransform MEGAN neuralsym)
declare -A MODEL_ENVS=(
  [MolecularTransformer]=mol_transformer
  [Graph2SMILES]=mol_transformer [Chemformer]=chemformer
  [RSMILES_20x]=rsmiles [LlaSMol]=gpt [LocalTransform]=rdenv
  [MEGAN]=megan2 [neuralsym]=neuralsym
)

MODEL=""
ALL_MODELS=false
SEEDS=(42 43 44)
OUTPUT_DIR="$TASK_DIR/results/benchmark_runs"
ARGS=()

usage() {
  echo "Usage: $0 --model <name|all> [--seeds 42,43,44] [benchmark options]"
  echo "Models: ${MODELS[*]}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      if [[ "$2" == all ]]; then ALL_MODELS=true; else MODEL="$2"; fi
      shift 2 ;;
    --seeds)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      read -r -a SEEDS <<< "${2//,/ }"
      shift 2 ;;
    --seed)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      SEEDS=("$2")
      shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --output)
      echo "ERROR: --output is managed per seed; use --output-dir instead." >&2
      exit 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

setup_common() {
  module load "$CUDA_MODULE"
  command -v nvidia-smi >/dev/null || {
    echo "ERROR: nvidia-smi unavailable; Forward benchmarks require GPU." >&2
    exit 1
  }
  unset CODECARBON_TRACKER_PATH CODECARBON_HELPER_PYTHON CODECARBON_HELPER_SCRIPT \
    CODECARBON_COUNTRY_ISO_CODE
  export HF_HOME=${HF_HOME:-"$PROJECT_ROOT/../apps/cache/huggingface"}
  export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$PROJECT_ROOT/../apps/cache"}
}

run_model() {
  local model="$1" env="${MODEL_ENVS[$1]:-}" seed result_dir result predictions
  local result_files=()
  [[ -n "$env" ]] || { echo "ERROR: unknown Forward model: $model" >&2; return 2; }
  local env_path="$CONDA_ROOT/envs/$env"
  [[ -x "$env_path/bin/python" ]] || {
    echo "ERROR: missing environment: $env_path" >&2; return 1;
  }
  export LD_LIBRARY_PATH="$env_path/lib:${LD_LIBRARY_PATH:-}"
  export DGLBACKEND=${DGLBACKEND:-pytorch}
  "$env_path/bin/python" -c \
    'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("CUDA:", torch.cuda.get_device_name(0))' \
    || return 1

  result_dir="$OUTPUT_DIR/$model"
  mkdir -p "$result_dir"
  for seed in "${SEEDS[@]}"; do
    result="$result_dir/seed-$seed.json"
    predictions="$result_dir/seed-${seed}_predictions.json"
    echo "[$model] seed=$seed -> $result"
    "$env_path/bin/python" "$SCRIPT_DIR/run_benchmark.py" \
      --model "$model" --seed "$seed" --track_carbon --output "$result" \
      --save_predictions "$predictions" \
      "${ARGS[@]}" || return 1
    result_files+=("$result")
  done
  "$env_path/bin/python" \
    "$PROJECT_ROOT/shared/aggregate_benchmark_results.py" \
    --output "$result_dir/summary.json" \
    "${result_files[@]}" || return 1
}

setup_common
if $ALL_MODELS; then
  failures=()
  for model in "${MODELS[@]}"; do
    run_model "$model" || failures+=("$model")
  done
  if ((${#failures[@]})); then
    echo "FAILED models: ${failures[*]}" >&2
    exit 1
  fi
else
  [[ -n "$MODEL" ]] || { usage >&2; exit 2; }
  run_model "$MODEL"
fi
