"""Run a common subset/batch-sensitivity protocol for one Forward/Retro model.

Inputs: existing test data/checkpoints and a model's BatchInference.run function.
Outputs: separate JSON with sample indices, settings, accuracy, energy, timing,
parity and failures. Flow: select fixed subset -> load/warm model -> optionally
check original inference -> measure each true reaction batch size -> save results.
Run from the project root: python -m shared.run_batch_benchmark --help
"""

import argparse
import importlib
import importlib.metadata
import inspect
import json
import os
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def measure(name, function, track_carbon=True):
    """Measure preprocessing/inference/decoding after model warmup, not loading."""
    import torch

    tracker = None
    if track_carbon:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(
            project_name=name, country_iso_code="KOR", tracking_mode="process",
            measure_power_secs=1, save_to_file=False, log_level="error",
        )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    emissions = None
    if tracker:
        tracker.start()
    try:
        output = function()
        torch.cuda.synchronize()
    finally:
        if tracker:
            emissions = tracker.stop()
    metrics = {
        "duration_seconds": time.monotonic() - started,
        "energy_wh": tracker._total_energy.kWh * 1000 if tracker else None,
        "gpu_energy_wh": tracker._total_gpu_energy.kWh * 1000 if tracker else None,
        "cpu_energy_wh": tracker._total_cpu_energy.kWh * 1000 if tracker else None,
        "ram_energy_wh": tracker._total_ram_energy.kWh * 1000 if tracker else None,
        "emissions_g_co2": emissions * 1000 if emissions is not None else None,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }
    return output, metrics


def model_names(domain):
    return ['RSGPT', 'LocalRetro', 'LlaSMol']


def select_subset(domain, model, count, subset_seed, data_path=None):
    evaluator = importlib.import_module("evaluate")
    if data_path is None:
        if model == "LlaSMol":
            data_path = ROOT / "data/test_kekule.csv"
        else:
            data_path = ROOT / evaluator.DEFAULT_TEST_DATA
    data_path = Path(data_path).resolve()
    rows = evaluator.load_test_data(str(data_path))
    if not 1 <= count <= len(rows):
        raise ValueError(f"samples must be between 1 and {len(rows)}")
    indices = sorted(random.Random(subset_seed).sample(range(len(rows)), count))
    return evaluator, [rows[i] for i in indices], indices, data_path


def candidate_lists(evaluator, predictions):
    return [[evaluator.canonicalize_smiles(p["smiles"]) for p in row["predictions"]]
            for row in predictions]


def compare(evaluator, predictions, reference):
    actual, expected = candidate_lists(evaluator, predictions), candidate_lists(evaluator, reference)
    if len(actual) != len(expected):
        raise RuntimeError("Prediction/reference lengths differ")
    return {
        "n_reactions": len(actual),
        "top1_matches": sum(bool(a) and bool(b) and a[0] == b[0] for a, b in zip(actual, expected)),
        "candidate_lists_match": sum(a == b for a, b in zip(actual, expected)),
        "nonempty_predictions": sum(bool(a) for a in actual),
        "nonempty_reference": sum(bool(b) for b in expected),
    }


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def resume_result(result, previous, source):
    """Reuse an identical experiment's saved runs and batch-1 predictions."""
    fields = ("domain", "model", "sample_count", "sample_indices", "subset_seed", "seed",
              "top_k", "repeats", "batch_implementation", "sampling_steps", "gpu",
              "torch_version", "codecarbon_version", "measurement")
    for field in fields:
        if previous.get(field) != result.get(field):
            raise ValueError(f"Cannot resume: {field} differs from {source}")
    baselines = [run for run in previous["runs"]
                 if run["batch_size"] == 1 and run["status"] == "completed"]
    if len(baselines) != result["repeats"]:
        raise ValueError("Resume requires a complete batch-1 baseline")
    for run in previous["runs"]:
        saved = dict(run)
        saved.setdefault("slurm_job_id", previous.get("slurm_job_id"))
        saved.setdefault("source_result_json", str(source))
        result["runs"].append(saved)
    result["resumed_from"] = str(source)
    if "original_inference_comparison" in previous:
        result["original_inference_comparison"] = previous["original_inference_comparison"]
    return baselines[0]["predictions"]


def run_experiment(args):
    import torch

    if args.model not in model_names(args.domain):
        raise ValueError(f"Unknown {args.domain} model: {args.model}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; submit a GPU job")
    output_path = args.output or (ROOT / "validation/batch_sensitivity/results" /
                                  args.domain / f"{args.model}.json")
    output_path = output_path.resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_path}; choose a new --output or --overwrite")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark = importlib.import_module("benchmarks.run_benchmark")
    evaluator, rows, indices, data_path = select_subset(
        args.domain, args.model, args.samples, args.subset_seed, args.data,
    )
    inputs = [row["product"] for row in rows]
    original_name = benchmark.TASKS[args.domain]["models"][args.model]
    module = importlib.import_module(original_name.rsplit(".", 1)[0] + ".BatchInference")
    top_k = args.top_k if args.top_k is not None else (5 if args.domain == "Forward" else 50)
    kwargs = {"top_k": top_k, "seed": args.seed}
    if args.model == "RetroBridge":
        kwargs["n_steps"] = args.sampling_steps
    benchmark.set_global_seed(args.seed)
    # A first actual call loads lazy models/JIT outside every measured window.
    module.run(inputs[:1], batch_size=1, **kwargs)
    torch.cuda.synchronize()
    result = {
        "domain": args.domain, "model": args.model,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(rows), "sample_indices": indices,
        "data_path": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        "subset_seed": args.subset_seed, "seed": args.seed,
        "top_k": top_k, "repeats": args.repeats,
        "batch_implementation": module.BATCH_IMPLEMENTATION,
        "stochastic": module.STOCHASTIC,
        "sampling_steps": args.sampling_steps if args.model == "RetroBridge" else None,
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
        "gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "codecarbon_version": importlib.metadata.version("codecarbon") if not args.no_carbon else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "measurement": {"carbon_enabled": not args.no_carbon, "country": "KOR",
                        "tracking_mode": "process", "measure_power_secs": 1,
                        "scope": "per-input preprocessing + batched inference + decoding",
                        "excluded": "data loading, model loading, first-call warmup, accuracy scoring",
                        "idle_baseline_subtracted": False},
        "runs": [],
    }
    baseline = None
    resume_from = getattr(args, "resume_from", None)
    if resume_from:
        resume_from = resume_from.resolve()
        baseline = resume_result(result, json.loads(resume_from.read_text()), resume_from)
    count = min(args.verify_samples, len(inputs))
    if count:
        # Warmup already configured/loaded the model; do not reload its weights.
        original_run = importlib.import_module(original_name).run
        parameters = inspect.signature(original_run).parameters
        original_kwargs = {k: v for k, v in kwargs.items() if k in parameters}
        benchmark.set_global_seed(args.seed)
        reference = [original_run(smi, **original_kwargs)[0] for smi in inputs[:count]]
        benchmark.set_global_seed(args.seed)
        actual = module.run(inputs[:count], batch_size=1, **kwargs)
        result["original_inference_comparison"] = compare(evaluator, actual, reference)
    save(output_path, result)
    failed = False
    requested_batches = sorted(set(args.batch_sizes if resume_from else [1] + args.batch_sizes))
    for batch_size in requested_batches:
        for repeat in range(args.repeats):
            previous_runs = [run for run in result["runs"]
                             if run["batch_size"] == batch_size and run["repeat"] == repeat + 1]
            if previous_runs:
                if any(run["status"] != "completed" for run in previous_runs):
                    raise ValueError(f"Batch {batch_size} repeat {repeat+1} already failed; use a separate experiment to retry")
                continue
            benchmark.set_global_seed(args.seed)
            run = {"batch_size": batch_size, "max_reactions_per_call": min(batch_size, len(rows)),
                   "repeat": repeat + 1, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                   "source_result_json": str(output_path)}
            try:
                predictions, metrics = measure(
                    f"{args.domain}_{args.model}_batch{batch_size}_repeat{repeat+1}",
                    lambda: module.run(inputs, batch_size=batch_size, **kwargs),
                    track_carbon=not args.no_carbon,
                )
                run.update(metrics)
                run["status"] = "completed"
                run["accuracy"] = evaluator.evaluate(predictions, rows)
                run["energy_wh_per_reaction"] = metrics["energy_wh"] / len(rows) if metrics["energy_wh"] is not None else None
                run["duration_seconds_per_reaction"] = metrics["duration_seconds"] / len(rows)
                if baseline is None:
                    baseline = predictions
                run["comparison_with_batch1"] = compare(evaluator, predictions, baseline)
                run["predictions"] = predictions
            except Exception as error:
                oom = "out of memory" in str(error).lower()
                run.update(status="out_of_memory" if oom else "failed", error=str(error),
                           traceback=traceback.format_exc())
                torch.cuda.empty_cache()
                failed = True
            result["runs"].append(run)
            save(output_path, result)
            print(f"{args.domain}/{args.model} batch={batch_size} repeat={repeat+1}: "
                  f"{run['status']}", flush=True)
            if failed:
                break
        if failed:
            break
    print(f"Saved: {output_path}", flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["Retro"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16, 32, 64])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset-seed", type=int, default=2026)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--sampling-steps", type=int, default=500)
    parser.add_argument("--verify-samples", type=int, default=2)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume-from", type=Path,
                        help="Copy existing runs/batch-1 baseline into a new output and measure only missing requested settings")
    parser.add_argument("--no-carbon", action="store_true", help="For short implementation checks only")
    args = parser.parse_args()
    if args.list_models:
        print("\n".join(model_names(args.domain)))
        return 0
    if not args.model:
        parser.error("--model is required unless --list-models is used")
    if args.samples < 1 or args.repeats < 1 or min(args.batch_sizes) < 1 or args.verify_samples < 0:
        parser.error("samples/repeats/batch sizes must be positive; verify-samples must be nonnegative")
    if args.top_k is not None and args.top_k < 1:
        parser.error("top-k must be positive")
    return run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
