#!/bin/bash
# Prepare/cache the current eight MLIP models and verify real GPU inference.
# CodeCarbon runs in the active model environment.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONDA_ROOT=${CONDA_ROOT:-"$PROJECT_ROOT/../apps/miniconda3"}
CUDA_MODULE=${CUDA_MODULE:-cuda/12.8.1}
SMOKE_STRUCTURE=${SMOKE_STRUCTURE:-CsSnI3_500K_Ivor_VASP}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_HOME=${HF_HOME:-"$PROJECT_ROOT/../apps/cache/huggingface"}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$PROJECT_ROOT/../apps/cache"}
export TORCH_HOME=${TORCH_HOME:-"$PROJECT_ROOT/../apps/cache/torch"}

MODELS=(eSEN ORB DPA4 NequIP MACE SevenNet Nequix CHGNet)
declare -A MODEL_ENVS=(
  [eSEN]=esen [ORB]=orb [DPA4]=dpa4 [NequIP]=nequip
  [MACE]=mace [SevenNet]=sevennet [Nequix]=nequix [CHGNet]=chgnet
)

usage() {
  echo "Usage: $0 [all|status|MODEL]"
  echo "Models: ${MODELS[*]}"
}

check_host_gpu() {
  module load "$CUDA_MODULE"
  command -v nvidia-smi >/dev/null || {
    echo "ERROR: nvidia-smi is unavailable; GPU setup will not fall back to CPU." >&2
    exit 1
  }
  nvidia-smi --query-gpu=index,name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
}

status() {
  local model env_path
  printf '%-10s %-10s %s\n' MODEL ENV STATUS
  for model in "${MODELS[@]}"; do
    env_path="$CONDA_ROOT/envs/${MODEL_ENVS[$model]}"
    if [[ -x "$env_path/bin/python" ]]; then
      printf '%-10s %-10s %s\n' "$model" "${MODEL_ENVS[$model]}" OK
    else
      printf '%-10s %-10s %s\n' "$model" "${MODEL_ENVS[$model]}" MISSING
    fi
  done
  local dpa4="$PROJECT_ROOT/DPA4/dpa-4.0-pro-mptrj-21.88-32.10.pt"
  local nequip="$PROJECT_ROOT/NequIP/NequIP-MP-L.nequip.pt2"
  [[ -f "$dpa4" ]] && echo "DPA4 checkpoint: OK ($dpa4)" || echo "DPA4 checkpoint: MISSING"
  [[ -f "$nequip" ]] && echo "NequIP compiled checkpoint: OK ($nequip)" || echo "NequIP compiled checkpoint: MISSING"
  echo "Auto-downloaded model caches are verified by MODEL/all GPU smoke tests."
}

prepare_one() {
  local model="$1" env_path="$CONDA_ROOT/envs/${MODEL_ENVS[$1]}"
  [[ -x "$env_path/bin/python" ]] || {
    echo "ERROR: missing environment for $model: $env_path" >&2
    return 1
  }

  if [[ "$model" == DPA4 ]]; then
    local checkpoint="$PROJECT_ROOT/DPA4/dpa-4.0-pro-mptrj-21.88-32.10.pt"
    [[ -f "$checkpoint" ]] || {
      echo "ERROR: missing DPA4 checkpoint: $checkpoint" >&2
      return 1
    }
  elif [[ "$model" == NequIP ]]; then
    "$SCRIPT_DIR/setup_nequip_models.sh" NequIP
  fi

  echo "[$model] loading checkpoint and running one GPU energy/force inference"
  CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    "$SCRIPT_DIR/run_dynamat.sh" "$model" \
    --smoke-test --device cuda --structures "$SMOKE_STRUCTURE"
}

target=${1:-all}
case "$target" in
  status|--status|--list)
    status
    ;;
  all)
    check_host_gpu
    for model in "${MODELS[@]}"; do
      prepare_one "$model"
    done
    ;;
  -h|--help)
    usage
    ;;
  *)
    canonical=""
    for model in "${MODELS[@]}"; do
      if [[ "${model,,}" == "${target,,}" ]]; then canonical="$model"; break; fi
    done
    [[ -n "$canonical" ]] || { usage >&2; exit 2; }
    check_host_gpu
    prepare_one "$canonical"
    ;;
esac
