# Forward (Forward Reaction Prediction)

Forward reaction prediction: Given reactant molecules, predict the product(s) of the reaction.

## Metrics

| Metric | Description |
|--------|-------------|
| `top_1` | Exact match at rank 1 |
| `top_2` | Correct answer in top 2 predictions |
| `top_3` | Correct answer in top 3 predictions |
| `top_5` | Correct answer in top 5 predictions |

## Test Dataset

- **USPTO-MIT** (USPTO-480K): 40,000 test reactions
- Location: `data/test.csv`

## Models

| Model | Year | Venue | Architecture | Params | Environment |
|-------|------|-------|-------------|--------|-------------|
| neuralsym | 2017 | Chem. Eur. J. | MLP (template) | 98.1M | `neuralsym` |
| MolecularTransformer | 2019 | ACS Cent. Sci. | Transformer (seq2seq) | 11.7M | `mol_transformer` |
| MEGAN | 2021 | JCIM | Graph Edit Network | 9.9M | `megan` |
| Graph2SMILES | 2022 | JCIM | DGCN + Transformer | 18.0M | `mol_transformer` |
| Chemformer | 2022 | ML:ST | BART Transformer | 44.7M | `chemformer` |
| RSMILES_20x | 2022 | Chem. Sci. | Transformer (seq2seq) | 44.6M | `rsmiles` |
| LlaSMol | 2024 | COLM | LLM (Mistral-7B + LoRA) | ~7.2B | `llasmol` |

## Manuscript results (261111)

40,000 USPTO-MIT reactions. Mean across seeds 42, 43 and 44. Hardware: RTX PRO 6000 Blackwell Server Edition (96 GB), Xeon 6740P. Energy includes GPU, CPU and RAM. CSV time is in seconds and recorded carbon is in g CO₂e. For manuscript carbon scenarios convert Wh at 0.45855 g CO₂e/Wh.

[performance_forward.csv](results/261111/performance_forward.csv)

| Model | top 1 (%) | top 3 (%) | top 5 (%) | Energy (Wh) | Time (s) |
|---|---:|---:|---:|---:|---:|
| Chemformer | 89.10 | 91.61 | 91.88 | 1,016.00 | 27,248.66 |
| Graph2SMILES | 88.46 | 89.77 | 89.85 | 249.72 | 7,838.84 |
| LlaSMol | 75.10 | 85.58 | 87.86 | 4,062.00 | 49,135.84 |
| LocalTransform | 87.33 | 92.06 | 92.95 | 203.29 | 6,976.20 |
| MEGAN | 78.79 | 85.67 | 86.45 | 37.19 | 1,030.76 |
| MolecularTransformer | 86.86 | 91.66 | 92.42 | 229.79 | 7,023.88 |
| neuralsym | 49.87 | 50.89 | 50.90 | 32.03 | 1,083.46 |
| RSMILES_20x | 89.37 | 94.75 | 95.77 | 883.66 | 18,506.67 |

## Adding a New Model

1. Create `<YourModel>/Inference.py` with the uniform `run()` interface
2. Create `<YourModel>/environment.yml` with your conda env spec
3. Open a PR to the `Forward` branch
