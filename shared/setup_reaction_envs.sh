#!/bin/bash
# Set up Forward/Retro model environments with CodeCarbon in each model environment.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SPEC_DIR=${BENCHMARK_ENV_SPECS:-"$PROJECT_ROOT/benchmark_envs"}
CONDA_ROOT=${CONDA_ROOT:-"$PROJECT_ROOT/../apps/miniconda3"}
CONDA_SH=${CONDA_SH:-"$CONDA_ROOT/etc/profile.d/conda.sh"}
ENV_ROOT=${CONDA_ENV_ROOT:-"$CONDA_ROOT/envs"}
PKG_ROOT=${CONDA_PKG_ROOT:-"$CONDA_ROOT/pkgs"}

export CONDA_ENVS_PATH="$ENV_ROOT"
export CONDA_PKGS_DIRS="$PKG_ROOT"
source "$CONDA_SH"
mkdir -p "$ENV_ROOT" "$PKG_ROOT"

declare -A PYTHON_VERSIONS=(
    [neuralsym]=3.9 [mol_transformer]=3.9 [megan2]=3.10 [rdenv]=3.10
    [rsmiles]=3.9 [gpt]=3.9 [chemformer]=3.9
    [retrobridge]=3.9
)

install_blackwell_torch() {
    local name="$1" prefix="$ENV_ROOT/$1" index version
    case "$name" in
        neuralsym|mol_transformer|rsmiles|gpt|chemformer|retrobridge)
            index=cu128; version=2.8.0 ;;
        rdenv) index=cu128; version=2.11.0 ;;
        megan2) index=cu130; version=2.11.0 ;;
        *) return ;;
    esac

    if "$prefix/bin/python" - "$version" "$index" <<'PY'
import sys
try:
    import torch
except ImportError:
    raise SystemExit(1)
expected = f"{sys.argv[1]}+{sys.argv[2]}"
raise SystemExit(0 if torch.__version__ == expected else 1)
PY
    then
        return
    fi

    echo "Installing Torch ${version}+${index} for $name"
    if [[ "$name" == rdenv ]]; then
        "$prefix/bin/python" -m pip install --index-url \
            "https://download.pytorch.org/whl/$index" \
            "torch==${version}+${index}" "torchvision==0.26.0+${index}"
    elif [[ "$name" == chemformer ]]; then
        "$prefix/bin/python" -m pip install --index-url \
            "https://download.pytorch.org/whl/$index" \
            "torch==${version}+${index}" "torchvision==0.23.0+${index}"
    else
        "$prefix/bin/python" -m pip install --index-url \
            "https://download.pytorch.org/whl/$index" \
            "torch==${version}+${index}"
    fi
}

validate_env() {
    local name="$1" prefix="$ENV_ROOT/$1"
    LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}" DGLBACKEND=pytorch \
      "$prefix/bin/python" - "$name" <<'PY'
import importlib
import importlib.util
import sys

name = sys.argv[1]
imports = {
    "neuralsym": ("torch", "rdkit", "rdchiral"),
    "mol_transformer": ("torch", "onmt", "rdkit"),
    "megan2": ("torch", "rdkit", "gin"),
    "rdenv": ("torch", "dgl", "dgllife", "rdkit"),
    "rsmiles": ("torch", "onmt", "rdkit"),
    "gpt": ("torch", "transformers", "peft", "rdkit"),
    "chemformer": ("torch", "pytorch_lightning", "rdkit", "pysmilesutils"),
    "retrobridge": ("torch", "torch_geometric", "pytorch_lightning", "rdkit"),
}[name]
for package in imports:
    importlib.import_module(package)
from codecarbon import OfflineEmissionsTracker
if name in {"neuralsym", "mol_transformer", "megan2", "rdenv", "rsmiles", "gpt", "chemformer", "retrobridge"}:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(f"CUDA unavailable in {name}")
    value = torch.ones(1, device="cuda").sum().item()
    if value != 1.0:
        raise SystemExit(f"CUDA computation failed in {name}: {value}")
    print(name, "OK", torch.__version__, torch.cuda.get_device_name(0))
else:
    print(name, "OK (legacy CPU runtime)")
PY
}

env_exists() {
    [[ -x "$ENV_ROOT/$1/bin/python" ]]
}

create_from_yaml() {
    local name="$1"
    local yaml="$2"
    local spec="$yaml"
    if [[ "$spec" != /* ]]; then
        spec="$PROJECT_ROOT/$spec"
    fi
    local prefix="$ENV_ROOT/$name"
    local marker="$prefix/.carbon4science-ready"
    local current_python spec_hash
    [[ -r "$spec" ]] || { echo "Environment spec not found: $spec" >&2; return 2; }
    spec_hash=$(sha256sum "$spec" | awk '{print $1}')
    if [[ -f "$marker" && "$(<"$marker")" == "$spec_hash" ]] && "$prefix/bin/python" -c 'from codecarbon import OfflineEmissionsTracker'; then
        echo "Skipping $name: validated environment already exists."
        return
    fi
    if ! env_exists "$name"; then
        echo "Creating base environment $name (Python ${PYTHON_VERSIONS[$name]})"
        conda create --yes --prefix "$prefix" --override-channels -c conda-forge \
            "python=${PYTHON_VERSIONS[$name]}" pip
    fi
    current_python=$($prefix/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    if [[ "$current_python" != "${PYTHON_VERSIONS[$name]}" ]]; then
        echo "Updating $name Python $current_python -> ${PYTHON_VERSIONS[$name]}"
        conda install --yes --prefix "$prefix" --override-channels -c conda-forge \
            "python=${PYTHON_VERSIONS[$name]}" pip
    fi
    install_blackwell_torch "$name"
    echo "Updating $name from $spec"
    conda env update --prefix "$prefix" --file "$spec" --prune
    validate_env "$name"
    printf '%s\n' "$spec_hash" > "$marker"
}

setup_neuralsym() {
    create_from_yaml neuralsym "$SPEC_DIR/neuralsym.yml"
}

setup_mol_transformer() {
    create_from_yaml mol_transformer "$SPEC_DIR/mol_transformer.yml"
}

setup_megan2() {
    create_from_yaml megan2 "$SPEC_DIR/megan2.yml"
}

setup_rdenv() {
    create_from_yaml rdenv "$SPEC_DIR/rdenv.yml"
}

setup_rsmiles() {
    create_from_yaml rsmiles "$SPEC_DIR/rsmiles.yml"
}

setup_gpt() {
    create_from_yaml gpt "$SPEC_DIR/gpt.yml"
}

setup_chemformer() {
    create_from_yaml chemformer "$SPEC_DIR/chemformer.yml"
}

setup_retrobridge() {
    create_from_yaml retrobridge "$SPEC_DIR/retrobridge.yml"
}

setup_forward() {
    setup_neuralsym
    setup_mol_transformer
    setup_megan2
    setup_rdenv
    setup_rsmiles
    setup_gpt
    setup_chemformer
}

setup_retro() {
    setup_megan2
    setup_neuralsym
    setup_rdenv
    setup_retrobridge
    setup_chemformer
    setup_gpt
    setup_rsmiles
}

case "${1:-Forward}" in
    all) setup_forward ;;
    Forward|forward)
        setup_forward
        ;;
    Retro|retro)
        setup_retro
        ;;
    neuralsym) setup_neuralsym ;;
    mol_transformer|MolecularTransformer|Graph2SMILES) setup_mol_transformer ;;
    megan2|MEGAN) setup_megan2 ;;
    rdenv|LocalTransform|LocalRetro) setup_rdenv ;;
    rsmiles|RSMILES_1x|RSMILES_20x) setup_rsmiles ;;
    gpt|LlaSMol|RSGPT) setup_gpt ;;
    chemformer|Chemformer) setup_chemformer ;;
    retrobridge|RetroBridge) setup_retrobridge ;;
    *)
        echo "Unknown task/model/environment: $1" >&2
        exit 2
        ;;
esac

echo "Requested reaction-model environments are ready under $ENV_ROOT."
