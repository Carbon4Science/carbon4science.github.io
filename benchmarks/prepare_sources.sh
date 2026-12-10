#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Clone each upstream source at the revision used for the benchmark.

if [[ ! -d Chemformer/repo/.git ]]; then git clone https://github.com/MolecularAI/Chemformer.git Chemformer/repo; fi
git -C Chemformer/repo checkout --detach 53a2819076bd16f36131839c7fb88157cfc2ce92
if ! git -C Chemformer/repo apply --reverse --check ../upstream.patch 2>/dev/null; then
  git -C Chemformer/repo apply ../upstream.patch
fi

if [[ ! -d LocalRetro/repo/.git ]]; then git clone https://github.com/kaist-amsg/LocalRetro.git LocalRetro/repo; fi
git -C LocalRetro/repo checkout --detach eba83e72efabeb854fec86c865e8743c295a8a1e
if ! git -C LocalRetro/repo apply --reverse --check ../upstream.patch 2>/dev/null; then
  git -C LocalRetro/repo apply ../upstream.patch
fi

if [[ ! -d MEGAN/repo/.git ]]; then git clone https://github.com/molecule-one/megan.git MEGAN/repo; fi
git -C MEGAN/repo checkout --detach bd6179e42052521e46728adb2bb80dea6905bf40

if [[ ! -d RetroBridge/repo/.git ]]; then git clone https://github.com/igashov/RetroBridge.git RetroBridge/repo; fi
git -C RetroBridge/repo checkout --detach 5442b4f45edc2e956f1d1c1763bb94cefd4a3a13

if [[ ! -d neuralsym/repo/.git ]]; then git clone https://github.com/linminhtoo/neuralsym.git neuralsym/repo; fi
git -C neuralsym/repo checkout --detach d17810acc497b15252664f7700733d969815e5ec
if ! git -C neuralsym/repo apply --reverse --check ../upstream.patch 2>/dev/null; then
  git -C neuralsym/repo apply ../upstream.patch
fi
