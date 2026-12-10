#!/usr/bin/env python3
"""Aggregate seed-specific Forward/Retro benchmark JSON files."""

import argparse
import json
import math
import statistics
from pathlib import Path


def _numeric_summary(runs, section):
    keys = set()
    for run in runs:
        keys.update(
            key
            for key, value in run.get(section, {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    mean = {}
    std = {}
    for key in sorted(keys):
        values = [
            float(run[section][key])
            for run in runs
            if isinstance(run.get(section, {}).get(key), (int, float))
            and not isinstance(run[section][key], bool)
            and math.isfinite(float(run[section][key]))
        ]
        if len(values) != len(runs):
            continue
        mean[key] = statistics.fmean(values)
        std[key] = statistics.pstdev(values)
    return mean, std


def aggregate(paths):
    runs = []
    for path in paths:
        path = Path(path)
        with path.open() as handle:
            result = json.load(handle)
        if "seed" not in result:
            raise ValueError(f"Result has no seed: {path}")
        runs.append((path, result))

    if not runs:
        raise ValueError("At least one seed result is required")

    task_models = {(result.get("task"), result.get("model")) for _, result in runs}
    if len(task_models) != 1:
        raise ValueError(f"Mixed task/model results: {sorted(task_models)}")

    seeds = [int(result["seed"]) for _, result in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds: {seeds}")

    ordered = sorted(runs, key=lambda item: int(item[1]["seed"]))
    ordered_results = [result for _, result in ordered]
    accuracy_mean, accuracy_std = _numeric_summary(ordered_results, "accuracy")
    carbon_mean, carbon_std = _numeric_summary(ordered_results, "carbon")
    task, model = next(iter(task_models))

    return {
        "task": task,
        "model": model,
        "num_runs": len(ordered),
        "seeds": [int(result["seed"]) for _, result in ordered],
        "std_definition": "population standard deviation (ddof=0)",
        "accuracy_mean": accuracy_mean,
        "accuracy_std": accuracy_std,
        "carbon_mean": carbon_mean,
        "carbon_std": carbon_std,
        "runs": [
            {
                "seed": int(result["seed"]),
                "result_file": str(path),
                "accuracy": result.get("accuracy", {}),
                "carbon": result.get("carbon", {}),
            }
            for path, result in ordered
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("results", nargs="+")
    args = parser.parse_args()

    summary = aggregate(args.results)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    print(f"Summary saved to: {output}")


if __name__ == "__main__":
    main()
