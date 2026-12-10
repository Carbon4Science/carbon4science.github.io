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

## Manuscript results (261111)

5,007 USPTO-50K reactions. Mean across seeds 42, 43 and 44. Hardware: RTX PRO 6000 Blackwell Server Edition (96 GB), Xeon 6740P. Energy includes GPU, CPU and RAM. CSV time is in seconds and recorded carbon is in g CO₂e. For manuscript carbon scenarios convert Wh at 0.45855 g CO₂e/Wh.

[performance_retro.csv](results/performance_retro.csv)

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

## Reproduction

The [seed-level results](results/seeds/) contain the accuracy and energy records underlying the manuscript CSV. The full run uses seeds 42, 43 and 44 at one reaction per inference. LlaSMol uses the supplied Kekulé test inputs by default. The manuscript reports sample standard deviations across seeds.

1. From the branch root, run `bash benchmarks/prepare_sources.sh` to fetch the pinned upstream inference code and apply the benchmark changes. See [checkpoint requirements](CHECKPOINTS.md) for model files to supply.
2. Use `bash benchmarks/setup_envs.sh` for the model environments. The cluster launchers assume CUDA modules and a Miniconda installation. Installations on a different machine may require local environment adjustments.
3. Run a model with `bash benchmarks/run.sh --model LlaSMol` or run the eight models with `--model all`. Outputs are written under `results/benchmark_runs/`.

**Locally trained checkpoints.** After step 1, download the weights for the models you want to run and place them at these paths.

| Download | Destination from branch root |
|---|---|
| [NeuralSym](https://github.com/Carbon4Science/carbon4science.github.io/releases/download/checkpoints-261111/Highway_77777777_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar) | `neuralsym/repo/checkpoint/Highway_77777777_depth0_dim300_lr1e3_stop2_fac30_pat1.pth.tar` |

The [batch sensitivity results](results/batch_sensitivity/) report per-run values, model averages and paired energy ratios for the 128-reaction subset. In the selected model environment run, for example:

```bash
python -m shared.run_batch_benchmark --domain Retro --model LlaSMol --samples 128 --subset-seed 2026 --seed 42 --repeats 3 --batch-sizes 1 2
```
