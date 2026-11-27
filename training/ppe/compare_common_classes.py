"""Compare legacy and candidate checkpoints only over their shared PPE vocabulary.

The old checkpoint and Construction-PPE checkpoint have different numeric class IDs.
This evaluator maps labels by canonical name before matching predictions to ground
truth; passing the target YAML directly to Ultralytics ``val`` for the old model
would produce invalid metrics.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from training.ppe.common import canonical_label, load_yaml, names_from_yaml, write_json
from training.ppe.dataset_audit import _label_for_image, _root_for_dataset, _split_images
from training.ppe.train import selected_device


def _iou(first: list[float], second: list[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - overlap
    return overlap / union if union else 0.0


def _ground_truth(image: Path, root: Path, names: list[str], shared: set[str], image_width: int, image_height: int) -> list[tuple[str, list[float]]]:
    label_path = _label_for_image(root, image)
    if not label_path.is_file():
        return []
    boxes: list[tuple[str, list[float]]] = []
    for row in label_path.read_text(encoding="utf-8").splitlines():
        fields = row.split()
        if len(fields) != 5:
            continue
        class_id, cx, cy, width, height = int(fields[0]), *(float(value) for value in fields[1:])
        label = canonical_label(names[class_id])
        if label not in shared:
            continue
        x1, y1 = (cx - width / 2) * image_width, (cy - height / 2) * image_height
        x2, y2 = (cx + width / 2) * image_width, (cy + height / 2) * image_height
        boxes.append((label, [x1, y1, x2, y2]))
    return boxes


def _evaluate(model_path: str, images: list[Path], root: Path, target_names: list[str], shared: set[str], device: str) -> dict[str, float | int]:
    model = YOLO(model_path)
    model_names = {int(index): canonical_label(name) for index, name in model.names.items()}
    scores = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for image in images:
        prediction = model.predict(str(image), conf=0.001, iou=0.45, device=selected_device(device), verbose=False)[0]
        height, width = prediction.orig_shape
        truth = _ground_truth(image, root, target_names, shared, width, height)
        pending = list(truth)
        boxes = prediction.boxes
        predictions = [] if boxes is None else sorted([
            (canonical_label(model_names[int(box.cls[0])]), float(box.conf[0]), [float(value) for value in box.xyxy[0]])
            for box in boxes
            if canonical_label(model_names[int(box.cls[0])]) in shared
        ], key=lambda item: item[1], reverse=True)
        for label, _score, box in predictions:
            candidates = [(index, _iou(box, truth_box)) for index, (truth_label, truth_box) in enumerate(pending) if truth_label == label]
            best = max(candidates, key=lambda item: item[1], default=(-1, 0.0))
            if best[1] >= 0.50:
                scores[label]["tp"] += 1
                pending.pop(best[0])
            else:
                scores[label]["fp"] += 1
        for label, _ in pending:
            scores[label]["fn"] += 1
    tp, fp, fn = (sum(values[key] for values in scores.values()) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn, "precision_at_iou50": precision, "recall_at_iou50": recall, "f1_at_iou50": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def compare(baseline: str, candidate: str, data: str, output: str, device: str = "auto") -> dict[str, Any]:
    config = load_yaml(data)
    root = _root_for_dataset(Path(data), config)
    images = _split_images(root, config["test"])
    target_names = names_from_yaml(config)
    base_names = {canonical_label(name) for name in YOLO(baseline).names.values()}
    candidate_names = {canonical_label(name) for name in YOLO(candidate).names.values()}
    target_set = {canonical_label(name) for name in target_names}
    shared = base_names & candidate_names & target_set
    if not shared:
        raise ValueError("No common canonical PPE classes between baseline, candidate, and test data")
    report = {"shared_canonical_classes": sorted(shared), "baseline": _evaluate(baseline, images, root, target_names, shared, device), "candidate": _evaluate(candidate, images, root, target_names, shared, device)}
    write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="runs/ppe/compare/common_class_comparison.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(compare(args.baseline, args.candidate, args.data, args.output, args.device))


if __name__ == "__main__":
    main()

