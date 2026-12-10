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

## Manuscript results (261111)

40,000 USPTO-MIT reactions. Mean across seeds 42, 43 and 44. Hardware: RTX PRO 6000 Blackwell Server Edition (96 GB), Xeon 6740P. Energy includes GPU, CPU and RAM. CSV time is in seconds and recorded carbon is in g CO₂e. For manuscript carbon scenarios convert Wh at 0.45855 g CO₂e/Wh.

[performance_forward.csv](results/performance_forward.csv)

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

## Reproduction

The [seed-level results](results/seeds/) contain the accuracy and energy records underlying the manuscript CSV. The full run uses seeds 42, 43 and 44 at one reaction per inference. LlaSMol uses the supplied Kekulé test inputs by default. The manuscript reports sample standard deviations across seeds.

1. From the branch root, run `bash benchmarks/prepare_sources.sh` to fetch the pinned upstream inference code and apply the benchmark changes. See [checkpoint requirements](CHECKPOINTS.md) for model files to supply.
2. Use `bash benchmarks/setup_envs.sh` for the model environments. The cluster launchers assume CUDA modules and a Miniconda installation. Installations on a different machine may require local environment adjustments.
3. Run a model with `bash benchmarks/run.sh --model LlaSMol` or run the eight models with `--model all`. Outputs are written under `results/benchmark_runs/`.

**Locally trained checkpoints.** After step 1, download the weights for the models you want to run and place them at these paths.

| Download | Destination from branch root |
|---|---|
| [NeuralSym](https://github.com/Carbon4Science/carbon4science.github.io/releases/download/checkpoints-261111/forward_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar) | `neuralsym/checkpoint/forward_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar` |
| [MEGAN](https://github.com/Carbon4Science/carbon4science.github.io/releases/download/checkpoints-261111/model_best.pt) | `MEGAN/repo/models/uspto_mit/model_best.pt` |

The [batch sensitivity results](results/batch_sensitivity/) report per-run values, model averages and paired energy ratios for the 128-reaction subset. In the selected model environment run, for example:

```bash
python -m shared.run_batch_benchmark --domain Forward --model LlaSMol --samples 128 --subset-seed 2026 --seed 42 --repeats 3 --batch-sizes 1 2 4 8
```

The [GPU power comparison](results/gpu_energy_comparison.json) used 250 Forward reactions. Reproduce with `python -m benchmarks.compare_gpu_energy` in the RSMILES environment.
