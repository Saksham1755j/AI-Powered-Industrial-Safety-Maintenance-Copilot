"""Fine-tune a YOLO detector on a leakage-safe PPE dataset using transfer learning."""

from __future__ import annotations

import argparse
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO

from training.ppe.common import sha256_file, write_json
from training.ppe.dataset_audit import audit_dataset


def selected_device(requested: str) -> str | int:
    if requested != "auto":
        return requested
    return 0 if torch.cuda.is_available() else "cpu"


def train(args: argparse.Namespace) -> Path:
    """Audit first, then train. Returns the Ultralytics run directory on success."""
    audit = audit_dataset(args.data)
    if not audit["passed"]:
        raise ValueError("Refusing to train: dataset audit failed: " + "; ".join(audit["errors"]))
    base = Path(args.base_model).resolve()
    if not base.is_file():
        raise FileNotFoundError(f"Base model not found: {base}")
    device = selected_device(args.device)
    run_root = Path(args.project) / args.name
    write_json(run_root / "training_config.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": str(base),
        "base_model_sha256": sha256_file(base),
        "data": str(Path(args.data).resolve()),
        "device": str(device),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.platform(),
        "hyperparameters": vars(args),
        "dataset_audit": audit,
    })
    model = YOLO(str(base))
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=False,
        pretrained=True,
        optimizer="auto",
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
        erasing=args.erasing,
        close_mosaic=args.close_mosaic,
    )
    return Path(results.save_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Audited, re-split YOLO data YAML")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Pretrained YOLO checkpoint")
    parser.add_argument("--project", default="runs/ppe/train")
    parser.add_argument("--name", default="construction_ppe_yolov8n")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, or comma-separated GPU ids")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1, help="-1 lets Ultralytics choose GPU batch size")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261105)
    # Lighting, blur/scale proxy, partial occlusion (mosaic/mixup/erasing), and viewpoint variation.
    parser.add_argument("--hsv-h", type=float, default=0.015)
    parser.add_argument("--hsv-s", type=float, default=0.70)
    parser.add_argument("--hsv-v", type=float, default=0.40)
    parser.add_argument("--degrees", type=float, default=8.0)
    parser.add_argument("--translate", type=float, default=0.10)
    parser.add_argument("--scale", type=float, default=0.50)
    parser.add_argument("--shear", type=float, default=2.0)
    parser.add_argument("--perspective", type=float, default=0.0005)
    parser.add_argument("--fliplr", type=float, default=0.50)
    parser.add_argument("--mosaic", type=float, default=0.80)
    parser.add_argument("--mixup", type=float, default=0.10)
    parser.add_argument("--erasing", type=float, default=0.20)
    parser.add_argument("--close-mosaic", type=int, default=10)
    args = parser.parse_args()
    print(f"Training completed: {train(args)}")


if __name__ == "__main__":
    main()

