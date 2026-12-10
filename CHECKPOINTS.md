# Checkpoints for manuscript inference

Paths are relative to the branch root. Run `bash benchmarks/prepare_sources.sh` before adding weights inside the upstream source folders.

| Model | Expected file or model identifier | Acquisition |
|---|---|---|
| neuralsym | `neuralsym/repo/checkpoint/Highway_77777777_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar` | [Download the manuscript checkpoint](https://github.com/Carbon4Science/carbon4science.github.io/releases/download/checkpoints-261111/Highway_77777777_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar). SHA-256: `ae32653c568a3d2e6bace00968fcf46dc5250f0f2d49df06d46c2b35952bd816` |
| MEGAN | `MEGAN/repo/models/uspto_50k/model_best.pt` | Extract the uspto_50k model directory from the [official MEGAN archive](https://github.com/molecule-one/megan/releases/download/v1.0/megan_data.zip) under `MEGAN/repo/models/`. |
| LocalRetro | `LocalRetro/repo/models/LocalRetro_USPTO_50K.pth` | Included with the pinned upstream source. |
| RSMILES_20x | `RSMILES/r-smiles_data_and_models/USPTO_50K_PtoR.pt` | [Official model archive](https://drive.google.com/drive/folders/1c15h6TNU6MSNXzqB6dQVMWOs2Aae8hs6) |
| Chemformer | `Chemformer/model/uspto_50_last_v2.ckpt` | [Chemformer models](https://az.box.com/s/7eci3nd9vy0xplqniitpk02rbg9q2zcq). Apply the vocabulary-size checkpoint conversion in the upstream README. |
| LlaSMol | `osunlp/LlaSMol-Mistral-7B (adapter) + mistralai/Mistral-7B-v0.1 (base)` | Cache both the [base model](https://huggingface.co/mistralai/Mistral-7B-v0.1) and the [adapter](https://huggingface.co/osunlp/LlaSMol-Mistral-7B) under HF_HOME before the run. |
| RetroBridge | `RetroBridge/models/retrobridge.ckpt` | [Official checkpoint](https://zenodo.org/records/10688201/files/retrobridge.ckpt) |
| RSGPT | `RSGPT/weights/finetune_50k_aug20.pth` | [Official model release](https://zenodo.org/records/15304009) |
