# Retro (Retrosynthesis)

Retrosynthesis prediction: Given a target product molecule, predict the reactants needed to synthesize it.

## Metrics


| Metric   | Description                          |
| -------- | ------------------------------------ |
| `top_1`  | Exact match at rank 1                |
| `top_5`  | Correct answer in top 5 predictions  |
| `top_10` | Correct answer in top 10 predictions |
| `top_50` | Correct answer in top 50 predictions |


## Test Dataset

- **USPTO-50K**: 5,007 test reactions from US Patent data
- Location: `data/test_demapped.csv`

## Models


| Model       | Year | Venue         | Architecture              | Params | Environment   |
| ----------- | ---- | ------------- | ------------------------- | ------ | ------------- |
| neuralsym   | 2017 | Chem. Eur. J. | MLP (template)            | 32.5M  | `neuralsym`   |
| MEGAN       | 2021 | JCIM          | Graph Edit Network        | 9.8M   | `megan2`      |
| LocalRetro  | 2021 | JACS Au       | MPNN + attention          | 8.6M   | `rdenv`       |
| RSMILES     | 2022 | Chem. Sci.    | Transformer (seq2seq)     | 44.6M  | `rsmiles`     |
| Chemformer  | 2022 | ML:ST         | BART Transformer          | 44.7M  | `chemformer`  |
| LlaSMol     | 2024 | COLM          | LLM (Mistral-7B + LoRA)   | ~7.2B  | `gpt`         |
| RetroBridge | 2024 | ICLR          | Markov Bridge (diffusion) | 4.6M   | `retrobridge` |
| RSGPT       | 2025 | Nat. Commun.  | LLaMA-1B (GPT)            | ~1.6B  | `gpt`         |


## Manuscript results (261111)

5,007 USPTO-50K reactions. Mean across seeds 42, 43 and 44. Hardware: RTX PRO 6000 Blackwell Server Edition (96 GB), Xeon 6740P. Energy includes GPU, CPU and RAM. CSV time is in seconds and recorded carbon is in g CO₂e. For manuscript carbon scenarios convert Wh at 0.45855 g CO₂e/Wh.

[performance_retro.csv](results/261111/performance_retro.csv)

| Model | top 1 (%) | top 5 (%) | top 10 (%) | top 50 (%) | Energy (Wh) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Chemformer | 88.14 | 90.35 | 90.51 | 90.83 | 1,490.55 | 39,494.63 |
| LlaSMol | 48.21 | 74.14 | 80.51 | 87.98 | 4,195.58 | 37,384.64 |
| LocalRetro | 52.51 | 84.02 | 90.09 | 94.61 | 16.12 | 544.14 |
| MEGAN | 62.87 | 83.36 | 87.04 | 90.09 | 23.82 | 681.30 |
| neuralsym | 43.04 | 67.92 | 73.42 | 75.07 | 21.15 | 728.71 |
| RetroBridge | 22.41 | 39.84 | 45.08 | 52.57 | 7,648.33 | 173,169.11 |
| RSGPT | 75.91 | 94.53 | 96.62 | 97.80 | 5,071.16 | 59,159.35 |
| RSMILES_20x | 55.50 | 84.80 | 89.61 | 93.14 | 91.25 | 2,295.20 |

## Adding a New Model

1. Create `<YourModel>/Inference.py` with the uniform `run()` interface
2. Create `<YourModel>/environment.yml` with your conda env spec
3. Open a PR to the `Retro` branch

