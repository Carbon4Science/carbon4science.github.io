# MLIP (Machine Learning Interatomic Potentials)

## Manuscript results (261111)

1,000 MD steps at 1 fs per system, averaged over 17 DynaMat systems. Mean across seeds 42, 43 and 44. Hardware: RTX PRO 6000 Blackwell Server Edition (96 GB), Xeon 6740P. Energy includes GPU, CPU and RAM. CSV time is in seconds and recorded carbon is in g CO₂e. For manuscript carbon scenarios convert Wh at 0.45855 g CO₂e/Wh.

[performance_mlip.csv](results/261111/performance_mlip.csv) · [performance_mlip_per_job.csv](results/261111/performance_mlip_per_job.csv)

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

## Earlier benchmarks and usage


**Task Leader:** Junyoung Choi

Machine learning interatomic potentials: Predict atomic energies, forces, and stresses for molecular dynamics simulations.

## Metrics

| Metric | Description |
|--------|-------------|
| `energy_mae` | Mean absolute error on energy predictions (meV/atom) |
| `force_mae` | Mean absolute error on force predictions (meV/A) |
| `force_cosine` | Cosine similarity of predicted vs true force vectors |
| `stress_mae` | Mean absolute error on stress predictions (GPa) |

## Test Dataset

- Location: `data/` (to be added)

## Models

| Model | Paper | Environment | License |
|-------|-------|-------------|---------|
| *TBD* | - | - | - |

## Current Results

*No results yet.*

## Usage

```python
from MLIP.evaluate import load_test_data, evaluate, METRICS

# Load test data
test_cases = load_test_data(limit=100)

# Run model inference
from MLIP.SomeModel.Inference import run
predictions = [run(tc['input']) for tc in test_cases]

# Evaluate
results = evaluate(predictions, test_cases)
print(f"Energy MAE: {results['energy_mae']:.4f} meV/atom")
print(f"Force MAE: {results['force_mae']:.4f} meV/A")
```

## Adding a New Model

See `/add-model MLIP <ModelName>` skill or `../.claude/skills/add-model.md`.
