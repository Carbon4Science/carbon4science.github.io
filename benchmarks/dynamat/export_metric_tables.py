#!/usr/bin/env python3
"""Export wide Dynamat metric tables from one benchmark campaign.

For every metric recorded in ``carbon_mean_over_seeds``, this writes one CSV
with structures as rows and models as columns.  Each cell is formatted as
separate ``<model>_mean`` and ``<model>_std`` columns. It also writes one
summary CSV with metrics as rows and the same pair of columns per model.

``--results-dir`` must be a single campaign directory containing
``<model>/summary.json`` directories, for example
``results/dynamat/results_CPU_load_mode``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_NAME = "metric_tables"


def _sorted(values: set[str] | list[str]) -> list[str]:
    return sorted(values, key=str.casefold)


def _number(value: Any) -> float | str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return ""
    return value


def _filename(metric: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", metric).strip("_.") + ".csv"


def _load_summaries(results_dir: Path) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*/summary.json")):
        with path.open() as handle:
            summary = json.load(handle)
        model = summary.get("model", path.parent.name)
        if model in summaries:
            raise ValueError(f"Duplicate model summary for {model!r}")
        summaries[model] = summary
    if not summaries:
        candidates = ", ".join(p.name for p in results_dir.iterdir() if p.is_dir())
        raise FileNotFoundError(
            f"No <model>/summary.json found in {results_dir}. "
            f"Select one campaign directory (available subdirectories: {candidates})."
        )
    return summaries


def _metrics(summaries: dict[str, dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for summary in summaries.values():
        for item in summary.get("structures", []):
            values = item.get("carbon_mean_over_seeds", {})
            names.update(key for key in values if not key.endswith("_std"))
    return _sorted(names)


def _structure_values(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        item["structure"]: item.get("carbon_mean_over_seeds", {})
        for item in summary.get("structures", [])
    }


def _aggregate(summary: dict[str, Any], metric: str) -> tuple[Any, Any]:
    """Use the recorded structure aggregate, or recompute it if unavailable."""
    mean = summary.get("carbon_mean_over_structures", {}).get(metric)
    std = summary.get("carbon_std_over_structures", {}).get(metric)
    if mean is not None and std is not None:
        return mean, std

    values = [
        item.get("carbon_mean_over_seeds", {}).get(metric)
        for item in summary.get("structures", [])
    ]
    values = [float(value) for value in values if isinstance(value, (int, float))]
    if not values:
        return None, None
    mean = sum(values) / len(values)
    std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    return mean, std


def export_tables(results_dir: Path, output_dir: Path) -> list[Path]:
    summaries = _load_summaries(results_dir)
    models = _sorted(list(summaries))
    metrics = _metrics(summaries)
    structures = _sorted({
        item["structure"]
        for summary in summaries.values()
        for item in summary.get("structures", [])
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    by_model = {model: _structure_values(summary) for model, summary in summaries.items()}
    model_columns = [column for model in models for column in (f"{model}_mean", f"{model}_std")]
    for metric in metrics:
        path = output_dir / _filename(metric)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["structure", *model_columns])
            for structure in structures:
                row = [structure]
                for model in models:
                    values = by_model[model].get(structure, {})
                    row.extend((_number(values.get(metric)), _number(values.get(f"{metric}_std"))))
                writer.writerow(row)
        written.append(path)

    aggregate_path = output_dir / "model_average_over_structures.csv"
    with aggregate_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", *model_columns])
        for metric in metrics:
            row = [metric]
            for model in models:
                mean, std = _aggregate(summaries[model], metric)
                row.extend((_number(mean), _number(std)))
            writer.writerow(row)
    written.append(aggregate_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", required=True,
        help="One campaign directory containing <model>/summary.json",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Default: <results-dir>/metric_tables",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else results_dir / DEFAULT_OUTPUT_NAME
    written = export_tables(results_dir, output_dir)
    print(f"Models/structures tables and aggregate written to: {output_dir}")
    for path in written:
        print(path.name)


if __name__ == "__main__":
    main()
