# MLIP (Machine Learning Interatomic Potentials)

## Manuscript results (261111)

1,000 MD steps at 1 fs per system, averaged over 17 DynaMat systems. Mean across seeds 42, 43 and 44. Hardware: RTX PRO 6000 Blackwell Server Edition (96 GB), Xeon 6740P. Energy includes GPU, CPU and RAM. CSV time is in seconds and recorded carbon is in g CO₂e. For manuscript carbon scenarios convert Wh at 0.45855 g CO₂e/Wh.

[performance_mlip.csv](results/performance_mlip.csv) · [performance_mlip_per_job.csv](results/performance_mlip_per_job.csv)

| Model | md score | Energy (Wh) | Time (s) |
|---|---:|---:|---:|
| CHGNet | 0.641 | 2.18 | 65.06 |
| DPA4 | 0.765 | 14.25 | 129.40 |
| eSEN | 0.746 | 18.72 | 183.75 |
| MACE | 0.664 | 5.03 | 95.08 |
| NequIP | 0.711 | 1.83 | 19.06 |
| Nequix | 0.653 | 0.49 | 13.19 |
| ORB | 0.697 | 0.52 | 10.36 |
| SevenNet | 0.723 | 2.72 | 41.99 |

The MD score uses published accuracy data. The per-job CSV extrapolates each measured structure to one million steps and 50 atoms before averaging.

## Checkpoints

No custom checkpoint paths were supplied; the benchmark used these default
model choices.

| Label | Checkpoint or model identifier | Inference form |
| --- | --- | --- |
| eSEN | `facebook/OMAT24: esen_30m_mptrj.pt` | eSEN-30M-MPtrj |
| ORB | `orb_mptraj_only_v2` | ORB MPtrj Only v2, direct force |
| DPA4 | `dpa-4.0-pro-mptrj-21.88-32.10.pt` | DPA-4.0-Pro-MPtrj / SeZM |
| NequIP | `NequIP-MP-L.nequip.pt2` | NequIP-MP-L, compiled model |
| MACE | `mace_mp(model="medium")` | MACE-MP-0 medium |
| SevenNet | `7net-l3i5` | SevenNet-l3i5 |
| Nequix | `nequix-mp-1` | Nequix MP, JAX JIT + OpenEquivariance |
| CHGNet | `CHGNet 0.3.0` | MPtrj-pretrained CHGNet |

## Data and reproduction

The eight model directories contain the calculator adapters used for the manuscript. The initial inputs are 17 CIF files in `benchmarks/dynamat/initial_structures/`. The runner measures the 1,000-step production segment with CodeCarbon in the model environment.

- `results/` contains the manuscript seed-level CSVs. Use sample standard deviation across the three seed means for manuscript uncertainty.
- `results/dynamat/` contains the original per-structure and per-model JSONs and the metric CSV exports. Their stored standard deviations use the population convention. Paths in the JSONs refer to the original experiment directory. New trajectory files are generated during a run.
- `benchmark_envs/` contains the model environment specifications. The cluster scripts assume CUDA modules and a Miniconda installation. The measured workflow requires CodeCarbon in each model environment.
- The DPA4 checkpoint must be supplied separately. Place it under `DPA4/` using the filename in the checkpoint table. For NequIP, prepare the compiled checkpoint using `benchmarks/setup_nequip_models.sh NequIP`.

From the branch root in a prepared model environment, run a model and write its outputs to a new directory:

```bash
python -m benchmarks.dynamat.benchmark --model CHGNet --track-carbon --output-dir runs/CHGNet
```
