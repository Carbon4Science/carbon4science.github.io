# Checkpoints for manuscript inference

Paths are relative to the branch root. Run `bash benchmarks/prepare_sources.sh` before adding weights inside the upstream source folders.

| Model | Expected file or model identifier | Acquisition |
|---|---|---|
| neuralsym | `neuralsym/checkpoint/forward_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar` | [Download the manuscript checkpoint](https://github.com/Carbon4Science/carbon4science.github.io/releases/download/checkpoints-261111/forward_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar). SHA-256: `16bd9d149ea092d5549001114001e614ade5efb682c2b03ed5e88b233bdb9908` |
| MolecularTransformer | `MolecularTransformer/checkpoint/MIT_mixed_augm_model_average_20.pt` | [Official models](https://ibm.box.com/v/MolecularTransformerModels) |
| MEGAN | `MEGAN/repo/models/uspto_mit/model_best.pt` | [Download the manuscript checkpoint](https://github.com/Carbon4Science/carbon4science.github.io/releases/download/checkpoints-261111/model_best.pt). SHA-256: `e95eab34f712b687e35fbb4a44b5f3dc50b976feea3264bca4380f26f8af73df` |
| Graph2SMILES | `Graph2SMILES/repo/checkpoints/pretrained/USPTO_480k_dgcn.pt` | [Official USPTO-480K checkpoint](https://drive.google.com/uc?id=1eFtTd5OTvVa9MMpUI4B3Y3izDjMV_k8z) |
| Chemformer | `Chemformer/model/uspto_mixed_last_v2.ckpt` | [Chemformer models](https://az.box.com/s/7eci3nd9vy0xplqniitpk02rbg9q2zcq). Apply the vocabulary-size checkpoint conversion in the upstream README. |
| RSMILES_20x | `RSMILES/checkpoint/model.pt` | [Official model archive](https://drive.google.com/drive/folders/1c15h6TNU6MSNXzqB6dQVMWOs2Aae8hs6) |
| LocalTransform | `LocalTransform/repo/models/LocalTransform_USPTO_480k.pth` | Included with the pinned upstream source. |
| LlaSMol | `osunlp/LlaSMol-Mistral-7B (adapter) + mistralai/Mistral-7B-v0.1 (base)` | Cache both the [base model](https://huggingface.co/mistralai/Mistral-7B-v0.1) and the [adapter](https://huggingface.co/osunlp/LlaSMol-Mistral-7B) under HF_HOME before the run. |
