"""Evaluate a real PPE checkpoint and preserve Ultralytics plots and raw metrics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from training.ppe.common import load_yaml, names_from_yaml, sha256_file, write_json
from training.ppe.dataset_audit import audit_dataset
from training.ppe.train import selected_device


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def evaluate(weights: str | Path, data: str | Path, project: str, name: str, device: str = "auto") -> dict[str, Any]:
    audit = audit_dataset(data)
    if not audit["passed"]:
        raise ValueError("Refusing evaluation: dataset audit failed: " + "; ".join(audit["errors"]))
    model_path = Path(weights).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    metrics = YOLO(str(model_path)).val(
        data=str(data), split="test", imgsz=640, device=selected_device(device),
        project=project, name=name, exist_ok=False, plots=True,
    )
    class_names = names_from_yaml(load_yaml(data))
    all_ap = getattr(metrics.box, "all_ap", [])
    class_metrics: dict[str, dict[str, float]] = {}
    for index, class_name in enumerate(class_names):
        if index < len(all_ap):
            # Ultralytics all_ap columns are AP@0.50 then AP@0.50:0.95.
            row = all_ap[index]
            class_metrics[class_name] = {"map50": float(row[0]), "map50_95": float(row.mean())}
    precision, recall = _number(metrics.box.mp), _number(metrics.box.mr)
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(model_path),
        "checkpoint_sha256": sha256_file(model_path),
        "data": str(Path(data).resolve()),
        "device": str(selected_device(device)),
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": (2 * precision * recall / (precision + recall)) if precision and recall and precision + recall else 0.0,
            "map50": _number(metrics.box.map50),
            "map50_95": _number(metrics.box.map),
        },
        "per_class": class_metrics,
        "ultralytics_save_dir": str(metrics.save_dir),
        "plots": {
            "confusion_matrix": str(Path(metrics.save_dir) / "confusion_matrix.png"),
            "precision_recall_curve": str(Path(metrics.save_dir) / "PR_curve.png"),
        },
        "dataset_audit": audit,
    }
    write_json(Path(metrics.save_dir) / "evaluation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--project", default="runs/ppe/eval")
    parser.add_argument("--name", default="candidate_test")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    result = evaluate(args.weights, args.data, args.project, args.name, args.device)
    print(f"Evaluation written to {result['ultralytics_save_dir']}")


if __name__ == "__main__":
    main()

