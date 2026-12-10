#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Clone each upstream source at the revision used for the benchmark.

if [[ ! -d Chemformer/repo/.git ]]; then git clone https://github.com/MolecularAI/Chemformer.git Chemformer/repo; fi
git -C Chemformer/repo checkout --detach 53a2819076bd16f36131839c7fb88157cfc2ce92
if ! git -C Chemformer/repo apply --reverse --check ../upstream.patch 2>/dev/null; then
  git -C Chemformer/repo apply ../upstream.patch
fi

if [[ ! -d Graph2SMILES/repo/.git ]]; then git clone https://github.com/coleygroup/Graph2SMILES.git Graph2SMILES/repo; fi
git -C Graph2SMILES/repo checkout --detach 1b87f9ffdb739346b94853dfe8e5d63ac0198a38

if [[ ! -d LocalTransform/repo/.git ]]; then git clone https://github.com/kaist-amsg/LocalTransform.git LocalTransform/repo; fi
git -C LocalTransform/repo checkout --detach ff18f7ab970cecec7a9db7976086bc77c069eb4a

if [[ ! -d MEGAN/repo/.git ]]; then git clone https://github.com/molecule-one/megan.git MEGAN/repo; fi
git -C MEGAN/repo checkout --detach bd6179e42052521e46728adb2bb80dea6905bf40

if [[ ! -d MolecularTransformer/repo/.git ]]; then git clone https://github.com/pschwllr/MolecularTransformer.git MolecularTransformer/repo; fi
git -C MolecularTransformer/repo checkout --detach aeb339daf0a029b391f8307fb3f467f461605dd2
if ! git -C MolecularTransformer/repo apply --reverse --check ../upstream.patch 2>/dev/null; then
  git -C MolecularTransformer/repo apply ../upstream.patch
fi
mkdir -p MEGAN/repo/models/uspto_mit
cp -R MEGAN/checkpoint_config/. MEGAN/repo/models/uspto_mit/
gzip -dc neuralsym/data/480k_forward_training_templates.gz > neuralsym/data/480k_forward_training_templates
