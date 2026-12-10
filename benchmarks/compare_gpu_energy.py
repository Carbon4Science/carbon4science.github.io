"""Cross-check CodeCarbon GPU energy against integrated nvidia-smi power.

Input: 250 fixed Forward test reactions and the RSMILES_20x checkpoint.
Output: gpu_energy_comparison.json with both GPU energy values and power samples.
Flow: load model -> start nvidia-smi polling and CodeCarbon -> run inference
-> integrate power over the same tracked window -> save comparison.
"""

import json
import random
import subprocess
import threading
import time
from pathlib import Path

import torch
from codecarbon import OfflineEmissionsTracker

from RSMILES import Inference as rsmiles


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("gpu_energy_comparison.json")
SOURCE = ROOT / "data/test.csv"
POLL_SECONDS = 1.0


def read_power():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    values = result.stdout.strip().splitlines()
    if len(values) != 1:
        raise RuntimeError(f"Expected one visible GPU, found {len(values)}")
    return float(values[0].strip())


def poll_power(stop, samples, errors):
    while not stop.is_set():
        before = time.monotonic()
        try:
            watts = read_power()
            after = time.monotonic()
            samples.append(((before + after) / 2, watts))
        except Exception as error:
            errors.append(str(error))
            return
        stop.wait(max(0.0, POLL_SECONDS - (after - before)))


def integrate_wh(samples, start, end):
    if not samples:
        raise RuntimeError("No nvidia-smi power samples were collected")
    points = [(start, samples[0][1])]
    points.extend((t, power) for t, power in samples if start < t < end)
    points.append((end, samples[-1][1]))
    joules = sum((t1 - t0) * (p0 + p1) / 2
                  for (t0, p0), (t1, p1) in zip(points, points[1:]))
    return joules / 3600


def main():
    from evaluate import load_test_data
    rows = load_test_data(str(SOURCE))
    indices = sorted(random.Random(2026).sample(range(len(rows)), 250))
    reactants = [rows[index]["product"] for index in indices]
    rsmiles.load_model(augmentation_factor=20)
    rsmiles._load_translator()
    tracker = OfflineEmissionsTracker(
        project_name="forward_rsmiles_gpu_power_crosscheck",
        country_iso_code="KOR",
        tracking_mode="process",
        measure_power_secs=1,
        save_to_file=False,
        log_level="error",
    )
    samples, errors = [], []
    stop = threading.Event()
    monitor = threading.Thread(target=poll_power, args=(stop, samples, errors), daemon=True)
    monitor.start()
    torch.cuda.synchronize()
    start = time.monotonic()
    tracker.start()
    try:
        for index, reactant in enumerate(reactants, 1):
            rsmiles.run(reactant, top_k=5)
            if index % 25 == 0:
                print(f"RSMILES_20x {index}/{len(reactants)}", flush=True)
        torch.cuda.synchronize()
    finally:
        tracker.stop()
        end = time.monotonic()
        stop.set()
        monitor.join()

    if errors:
        raise RuntimeError("nvidia-smi monitoring failed: " + "; ".join(errors))
    smi_wh = integrate_wh(samples, start, end)
    codecarbon_wh = tracker._total_gpu_energy.kWh * 1000
    result = {
        "model": "Forward RSMILES_20x",
        "reactions": len(reactants),
        "duration_seconds": end - start,
        "power_sample_count": len(samples),
        "codecarbon_gpu_wh": codecarbon_wh,
        "nvidia_smi_integrated_wh": smi_wh,
        "relative_difference_percent": 100 * (codecarbon_wh - smi_wh) / smi_wh,
        "power_samples": [{"seconds": t - start, "watts": power}
                          for t, power in samples if start <= t <= end],
    }
    OUTPUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "power_samples"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
