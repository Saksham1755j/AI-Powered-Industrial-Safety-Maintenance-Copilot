"""Measure actual checkpoint latency on test images; never estimate speed."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from ultralytics import YOLO

from training.ppe.common import load_yaml, write_json
from training.ppe.dataset_audit import _root_for_dataset, _split_images
from training.ppe.train import selected_device


def benchmark(weights: str, data: str, output: str, device: str = "auto", warmup: int = 3, repeats: int = 20) -> dict:
    config = load_yaml(data)
    root = _root_for_dataset(Path(data), config)
    images = _split_images(root, config["test"])
    if not images:
        raise ValueError("Test split has no images")
    model = YOLO(weights)
    actual_device = selected_device(device)
    sources = [str(image) for image in images]
    for index in range(warmup):
        model.predict(sources[index % len(sources)], device=actual_device, verbose=False)
    elapsed_ms: list[float] = []
    for index in range(repeats):
        started = time.perf_counter()
        model.predict(sources[index % len(sources)], device=actual_device, verbose=False)
        elapsed_ms.append((time.perf_counter() - started) * 1000)
    report = {
        "weights": str(Path(weights).resolve()), "data": str(Path(data).resolve()),
        "device": str(actual_device), "warmup_runs": warmup, "measured_runs": repeats,
        "latency_ms": {"mean": statistics.mean(elapsed_ms), "median": statistics.median(elapsed_ms), "p95": sorted(elapsed_ms)[max(0, int(len(elapsed_ms) * .95) - 1)]},
        "throughput_images_per_second": 1000 / statistics.mean(elapsed_ms),
    }
    write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="runs/ppe/benchmark/benchmark.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    print(benchmark(args.weights, args.data, args.output, args.device, args.warmup, args.repeats))


if __name__ == "__main__":
    main()
