#!/bin/bash
#SBATCH -J benchmark            # job name (overridden by --job-name)
#SBATCH -o %x.o%j  # output file (%x=job name, %j=jobID)
#SBATCH -e %x.e%j
#SBATCH -p full                 # full RTX PRO 6000 GPU
#SBATCH -N 1                    # total number of nodes
#SBATCH -n 1                    # one benchmark process
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G               # RSGPT load peaks above 13 GiB
#SBATCH --time=72:00:00         # max walltime
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:6000:1       # 1 full GPU

# Usage:
#   sbatch --job-name=Retro-all benchmarks/slurm_benchmark.sh all
#   sbatch --job-name=RSGPT benchmarks/slurm_benchmark.sh RSGPT
#   sbatch --job-name=RetroBridge benchmarks/slurm_benchmark.sh RetroBridge
#   sbatch --job-name=RSMILES_20x benchmarks/slurm_benchmark.sh RSMILES_20x
# Optional: run one or more seeds; separate jobs can accumulate into one summary.
#   sbatch --job-name=RetroBridge-s43 benchmarks/slurm_benchmark.sh \
#     RetroBridge --seeds 43

MODEL=${1:?Usage: sbatch benchmarks/slurm_benchmark.sh MODEL_NAME [--seeds SEED...] [extra args...]}
shift
SEEDS=(42 43 44)
if [[ "${1:-}" == "--seeds" ]]; then
    shift
    SEEDS=()
    while [[ $# -gt 0 && "$1" =~ ^-?[0-9]+$ ]]; do
        SEEDS+=("$1")
        shift
    done
    if [[ "${#SEEDS[@]}" -eq 0 ]]; then
        echo "ERROR: --seeds requires at least one integer seed." >&2
        exit 2
    fi
fi
EXTRA_ARGS=("$@")

echo "=============================================="
echo "SUBMIT_DATE           = $(date)"
echo "SLURM_JOBID           = $SLURM_JOBID"
echo "SLURM_JOB_NAME        = $SLURM_JOB_NAME"
echo "SLURM_JOB_PARTITION   = $SLURM_JOB_PARTITION"
echo "SLURM_JOB_NODELIST    = $SLURM_JOB_NODELIST"
echo "MODEL                 = $MODEL"
echo "SEEDS                 = ${SEEDS[*]}"
echo "EXTRA_ARGS            = ${EXTRA_ARGS[*]}"
echo "working directory     = $SLURM_SUBMIT_DIR"
echo "=============================================="

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_ROOT"

# Model-to-conda-env mapping
declare -A MODEL_ENVS=(
    ["MEGAN"]="megan2"
    ["LocalRetro"]="rdenv"
    ["RetroBridge"]="retrobridge"
    ["Chemformer"]="chemformer"
    ["RSGPT"]="gpt"
    ["LlaSMol"]="gpt"
    ["RSMILES_20x"]="rsmiles"
    ["neuralsym"]="neuralsym"
)

ALL_MODELS=(MEGAN LocalRetro RetroBridge Chemformer RSGPT LlaSMol RSMILES_20x neuralsym)
if [[ "$MODEL" == "all" ]]; then
    MODELS_TO_RUN=("${ALL_MODELS[@]}")
elif [[ -n "${MODEL_ENVS[$MODEL]:-}" ]]; then
    MODELS_TO_RUN=("$MODEL")
else
    echo "ERROR: Unknown model '$MODEL'. Known models: ${ALL_MODELS[*]} all" >&2
    exit 1
fi

# Activate conda
CONDA_SH=${CONDA_SH:-"$PROJECT_ROOT/../apps/miniconda3/etc/profile.d/conda.sh"}
export CONDA_ENVS_PATH=${CONDA_ENVS_PATH:-"$PROJECT_ROOT/../apps/miniconda3/envs"}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-"$PROJECT_ROOT/../apps/miniconda3/pkgs"}
if [[ ! -r "$CONDA_SH" ]]; then
    echo "ERROR: Conda initialization script not found: $CONDA_SH" >&2
    exit 1
fi
source "$CONDA_SH"
module load cuda/12.8.1
BASE_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
BASE_PYTHONPATH=${PYTHONPATH:-}

unset CODECARBON_TRACKER_PATH CODECARBON_HELPER_PYTHON CODECARBON_HELPER_SCRIPT \
    CODECARBON_COUNTRY_ISO_CODE

run_model() {
    local current_model="$1" env_name="${MODEL_ENVS[$1]}"
    local output_dir seed output predictions existing_result
    local result_files=()
    output_dir="results/benchmark_runs/$current_model"
    conda activate "$env_name"
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$BASE_LD_LIBRARY_PATH"
    export PYTHONPATH="$BASE_PYTHONPATH"
    export DGLBACKEND=${DGLBACKEND:-pytorch}
    if [[ "$current_model" == "Chemformer" ]]; then
        export PYTHONPATH="$PROJECT_ROOT/Chemformer${PYTHONPATH:+:$PYTHONPATH}"
    fi
    mkdir -p "$output_dir"
    echo "Starting $current_model at $(date) (env: $env_name)"
    python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("CUDA:", torch.cuda.get_device_name(0))'
    python -c 'import codecarbon; print("CodeCarbon:", codecarbon.__version__)'
    for seed in "${SEEDS[@]}"; do
        [[ "$seed" =~ ^-?[0-9]+$ ]] || { echo "ERROR: Invalid seed: $seed" >&2; return 2; }
        output="$output_dir/seed-${seed}.json"
        predictions="$output_dir/seed-${seed}_predictions.json"
        PYTHONUNBUFFERED=1 python benchmarks/run_benchmark.py --model "$current_model" --seed "$seed" --track_carbon --output "$output" --save_predictions "$predictions" "${EXTRA_ARGS[@]}" || return 1
    done

    # Preserve prior seed runs from separate jobs when refreshing the summary.
    for existing_result in "$output_dir"/seed-*.json; do
        [[ -f "$existing_result" && "$existing_result" != *_predictions.json ]] || continue
        result_files+=("$existing_result")
    done
    python "$PROJECT_ROOT/shared/aggregate_benchmark_results.py" --output "$output_dir/summary.json" "${result_files[@]}"
}

failures=()
for current_model in "${MODELS_TO_RUN[@]}"; do
    run_model "$current_model" || failures+=("$current_model")
done
if ((${#failures[@]})); then
    echo "FAILED models: ${failures[*]}" >&2
    exit 1
fi

echo "Closing Time is $(date)"
