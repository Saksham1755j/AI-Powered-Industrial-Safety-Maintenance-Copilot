r"""
Train YOLOv8 PPE detection model on archive dataset: c:\Users\admin\Downloads\archive\data
Produces real trained weights, evaluation metrics, and integrates with the app.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import PPE_RELEASE_MANIFEST, YOLO_PPE_MODEL


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_and_integrate(
    data_yaml: str = "config/ppe_dataset_archive.yaml",
    base_model: str = "yolov8n.pt",
    epochs: int = 5,
    imgsz: int = 416,
    batch: int = 16,
    device: str = "cpu",
    workers: int = 2,
    project: str = "runs/ppe/train",
    name: str = "archive_ppe_yolov8n"
) -> dict:
    data_path = Path(data_yaml).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    print(f"=== Starting YOLOv8 PPE Model Training ===")
    print(f"Dataset YAML: {data_path}")
    print(f"Base model: {base_model}")
    print(f"Epochs: {epochs}, ImgSz: {imgsz}, Batch: {batch}, Device: {device}")

    # Initialize YOLO
    model = YOLO(base_model)

    start_time = time.time()
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=project,
        name=name,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
    )
    training_duration = time.time() - start_time
    print(f"Training completed in {training_duration:.1f}s")

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        best_weights = save_dir / "weights" / "last.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Trained weights not found in {save_dir / 'weights'}")

    print(f"Trained weights located: {best_weights}")

    # Run validation on test split
    print("Evaluating trained model on test split...")
    trained_model = YOLO(str(best_weights))
    val_results = trained_model.val(data=str(data_path), split="test", imgsz=imgsz, device=device)

    metrics_dict = {
        "precision": float(val_results.results_dict.get("metrics/precision(B)", 0.0)),
        "recall": float(val_results.results_dict.get("metrics/recall(B)", 0.0)),
        "map50": float(val_results.results_dict.get("metrics/mAP50(B)", 0.0)),
        "map50_95": float(val_results.results_dict.get("metrics/mAP50-95(B)", 0.0)),
    }

    # Per-class metrics
    per_class = {}
    class_names = val_results.names
    for cls_idx, cls_name in class_names.items():
        try:
            p = float(val_results.box.p[cls_idx]) if hasattr(val_results.box, "p") and len(val_results.box.p) > cls_idx else 0.0
            r = float(val_results.box.r[cls_idx]) if hasattr(val_results.box, "r") and len(val_results.box.r) > cls_idx else 0.0
            map50 = float(val_results.box.ap50[cls_idx]) if hasattr(val_results.box, "ap50") and len(val_results.box.ap50) > cls_idx else 0.0
            per_class[cls_name] = {"precision": p, "recall": r, "map50": map50}
        except Exception:
            per_class[cls_name] = {"precision": 0.0, "recall": 0.0, "map50": 0.0}

    # Copy trained weights to models/weights/
    dest_weights = Path(PROJECT_ROOT) / "models" / "weights" / "ppe_yolov8n_archive.pt"
    dest_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, dest_weights)
    print(f"Copied weights to: {dest_weights}")

    # Also update ppe_yolov8n.pt for legacy compatibility
    legacy_target = Path(PROJECT_ROOT) / "models" / "weights" / "ppe_yolov8n.pt"
    shutil.copy2(best_weights, legacy_target)

    # Write evaluation report
    eval_report_path = Path(PROJECT_ROOT) / "runs" / "ppe" / "eval" / "archive_ppe_evaluation.json"
    eval_report_path.parent.mkdir(parents=True, exist_ok=True)
    report_data = {
        "checkpoint": str(dest_weights.resolve()),
        "checkpoint_sha256": sha256_file(dest_weights),
        "dataset_yaml": str(data_path),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_duration_seconds": round(training_duration, 2),
        "epochs": epochs,
        "classes": class_names,
        "metrics": metrics_dict,
        "per_class": per_class,
    }
    with open(eval_report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"Evaluation report written: {eval_report_path}")

    # Write release manifest to activate for deployment
    manifest_path = Path(PPE_RELEASE_MANIFEST)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_data = {
        "approved_for_deployment": True,
        "model_path": str(dest_weights.resolve()),
        "sha256": sha256_file(dest_weights),
        "evaluation_report": str(eval_report_path.resolve()),
        "classes": class_names,
        "approved_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": "YOLOv8n-PPE-Archive-Trained"
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Release manifest written: {manifest_path}")

    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 PPE model on archive dataset")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=416, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="cpu", help="Device (cpu or 0)")
    args = parser.parse_args()

    report = train_and_integrate(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device)
    print("\n=== Training & Integration Summary ===")
    print(f"mAP@50: {report['metrics']['map50']:.4f}")
    print(f"Precision: {report['metrics']['precision']:.4f}")
    print(f"Recall: {report['metrics']['recall']:.4f}")
    print("Classes trained:", list(report['classes'].values()))
