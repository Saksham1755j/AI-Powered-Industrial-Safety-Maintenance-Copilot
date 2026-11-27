"""Validate Qualcomm PPE-Detection against manually reviewed image annotations.

The input manifest is JSON: {"images": [{"path": "...", "scenario": "...",
"annotations": [{"class_name": "helmet", "bbox": [x1,y1,x2,y2]}]}]}.
Images without annotations are still timed and reported, but never produce
invented precision/recall/mAP values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import cv2

# Make this validation utility executable from the repository root as documented
# (``python training/validate_qualcomm_ppe.py ...``), not only via ``-m``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.computer_vision.qualcomm_ppe_detector import QualcommPPEDetector

REQUIRED_SCENARIOS = {
    "worker_with_helmet_and_vest", "worker_without_helmet", "worker_without_vest",
    "multiple_workers", "multiple_ppe_objects", "partial_occlusion", "low_light",
    "no_workers", "unworn_helmet_or_vest",
}


def _iou(a: list[float], b: list[float]) -> float:
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def validate(manifest_path: str | Path, confidence: float = .45, iou: float = .7) -> dict[str, Any]:
    manifest_file = Path(manifest_path).resolve()
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    images = payload.get("images")
    if not isinstance(images, list):
        raise ValueError("Validation manifest must contain an images list")
    detector = QualcommPPEDetector(confidence_threshold=confidence, iou_threshold=iou)
    true_positive = false_positive = false_negative = 0
    elapsed_ms: list[float] = []
    examples: list[dict[str, Any]] = []
    seen_scenarios: set[str] = set()
    annotated_images = 0
    for item in images:
        image_path = (manifest_file.parent / item["path"]).resolve()
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Unreadable validation image: {image_path}")
        started = perf_counter()
        predictions = detector.detect(frame)
        elapsed_ms.append((perf_counter() - started) * 1000)
        scenario = str(item.get("scenario", "unclassified"))
        seen_scenarios.add(scenario)
        annotations = item.get("annotations")
        if annotations is not None:
            annotated_images += 1
            unmatched = list(annotations)
            for prediction in predictions:
                candidates = [
                    (index, _iou(prediction["bbox"], truth["bbox"]))
                    for index, truth in enumerate(unmatched)
                    if truth.get("class_name") == prediction["class_name"]
                ]
                best_index, best_iou = max(candidates, key=lambda pair: pair[1], default=(-1, 0.0))
                if best_iou >= .5:
                    true_positive += 1
                    unmatched.pop(best_index)
                else:
                    false_positive += 1
            false_negative += len(unmatched)
        examples.append({"path": str(image_path), "scenario": scenario, "detections": predictions})
    metrics: dict[str, float] | None = None
    if annotated_images:
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        metrics = {
            "precision_at_iou50": precision,
            "recall_at_iou50": recall,
            "f1_at_iou50": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "true_positives": true_positive, "false_positives": false_positive, "false_negatives": false_negative,
        }
    return {
        "model": "Qualcomm PPE-Detection", "runtime": "ONNX Runtime", "providers": detector.session.get_providers(),
        "input": {"layout": "NCHW", "shape": [1, 3, 320, 192], "range": [0.0, 1.0], "color": "RGB"},
        "classes": detector.names, "confidence_threshold": confidence, "iou_threshold": iou,
        "images": len(images), "annotated_images": annotated_images, "metrics": metrics,
        "map": None, "map_note": "mAP requires scored ground truth over multiple thresholds; this manifest evaluator reports P/R/F1 at IoU .50 only.",
        "latency_ms": {"mean": sum(elapsed_ms) / len(elapsed_ms) if elapsed_ms else None, "samples": elapsed_ms},
        "missing_required_scenarios": sorted(REQUIRED_SCENARIOS - seen_scenarios), "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="runs/qualcomm_ppe/validation.json")
    parser.add_argument("--confidence", type=float, default=.45)
    parser.add_argument("--iou", type=float, default=.70)
    args = parser.parse_args()
    report = validate(args.manifest, args.confidence, args.iou)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()

