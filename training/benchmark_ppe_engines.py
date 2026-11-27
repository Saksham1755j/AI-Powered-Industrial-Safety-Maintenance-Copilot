"""Benchmark legacy YOLO PPE and Qualcomm ONNX PPE on the same images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
from ultralytics import YOLO

# Allow the documented direct-script invocation to import project modules.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import YOLO_PPE_MODEL
from modules.computer_vision.qualcomm_ppe_detector import QualcommPPEDetector


def benchmark(image_paths: list[Path], confidence: float = .45, repeats: int = 3) -> dict:
    if not image_paths:
        raise ValueError("At least one image is required")
    frames = [cv2.imread(str(path)) for path in image_paths]
    if any(frame is None for frame in frames):
        raise ValueError("One or more benchmark images cannot be read")
    legacy = YOLO(YOLO_PPE_MODEL)
    qualcomm = QualcommPPEDetector(confidence_threshold=confidence)
    # Warm-up is excluded from reported latency.
    legacy.predict(frames[0], conf=confidence, verbose=False)
    qualcomm.detect(frames[0])
    report = {"images": [str(path) for path in image_paths], "confidence_threshold": confidence, "repeats": repeats}
    for name, predictor in {
        "legacy_yolov8_ppe": lambda frame: legacy.predict(frame, conf=confidence, verbose=False),
        "qualcomm_onnx_ppe": qualcomm.detect,
    }.items():
        measurements = []
        for _ in range(repeats):
            for frame in frames:
                started = perf_counter()
                predictor(frame)
                measurements.append((perf_counter() - started) * 1000)
        report[name] = {"mean_latency_ms": sum(measurements) / len(measurements), "samples": len(measurements)}
    report["qualcomm_onnx_ppe"]["providers"] = qualcomm.session.get_providers()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", default="runs/qualcomm_ppe/benchmark.json")
    parser.add_argument("--confidence", type=float, default=.45)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(benchmark(args.images, args.confidence, args.repeats), indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
