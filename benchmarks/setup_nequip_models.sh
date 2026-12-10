#!/bin/bash
# Compile NequIP-family AOTInductor checkpoints with the cluster CUDA toolkit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONDA_SH=${CONDA_SH:-"$PROJECT_ROOT/../apps/miniconda3/etc/profile.d/conda.sh"}
CUDA_MODULE=${CUDA_MODULE:-cuda/12.8.1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

source "$CONDA_SH"
conda activate nequip
module load "$CUDA_MODULE"
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}

target=${1:-NequIP}
if [[ "$target" != NequIP && "$target" != all ]]; then
  echo "Usage: $0 [NequIP|all]" >&2
  exit 2
fi

output="$PROJECT_ROOT/NequIP/NequIP-MP-L.nequip.pt2"
if [[ -f "$output" && "${FORCE_RECOMPILE:-0}" != 1 ]]; then
  echo "Keeping existing NequIP checkpoint: $output"
  exit 0
fi
if [[ -f "$output" ]]; then
  cp -a "$output" "$output.pre-recompile"
fi
nequip-compile nequip.net:mir-group/NequIP-MP-L:0.1 "$output" \
  --mode aotinductor --device cuda --target ase
