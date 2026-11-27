r"""
Train Indoor Place Classifier
==============================
MobileNetV2 transfer-learning on the indoor place detection dataset.

Dataset layout (nested subdirectories per class – uses rglob):
    c:\Users\admin\Desktop\indoor place detection\
        corridor\   *.png   (recursively)
        home\       *.png
        office\     *.png
        restaurant\ *.png
        station\    *.png

Usage:
    python training/train_place_classifier.py

Output:
    models/weights/place_classifier.pt
    runs/place/eval/place_classifier_eval.json
"""

import os
import sys
import json
import time
import random
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(r"c:\Users\admin\Desktop\indoor place detection")
WEIGHTS_OUT = PROJECT_ROOT / "models" / "weights" / "place_classifier.pt"
EVAL_OUT = PROJECT_ROOT / "runs" / "place" / "eval" / "place_classifier_eval.json"

PLACE_CLASSES = ["corridor", "home", "office", "restaurant", "station"]

EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-3
SEED = 42
VAL_SPLIT = 0.15   # fraction of images held out for validation

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Custom Dataset  (handles arbitrarily nested subdirs)
# ---------------------------------------------------------------------------
class PlaceDataset(Dataset):
    """Loads PNG images from class-labelled folders using recursive glob."""

    def __init__(self, samples: List[Tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"[warn] Cannot read {img_path}: {e}; using blank image.")
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        return self.transform(img), label


def collect_samples(dataset_dir: Path, classes: List[str]) -> List[Tuple[Path, int]]:
    """Recursively collects (path, class_index) for every *.png under each class folder."""
    samples: List[Tuple[Path, int]] = []
    for idx, cls in enumerate(classes):
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            print(f"[warn] Class directory not found: {cls_dir}")
            continue
        imgs = list(cls_dir.rglob("*.png")) + list(cls_dir.rglob("*.jpg")) + list(cls_dir.rglob("*.jpeg"))
        print(f"  {cls:>12}: {len(imgs)} images")
        for img_path in imgs:
            samples.append((img_path, idx))
    return samples


def train_val_split(
    samples: List[Tuple[Path, int]],
    val_fraction: float,
    seed: int,
) -> Tuple[List, List]:
    """Stratified train/val split."""
    from collections import defaultdict
    by_class: Dict[int, List] = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)

    rng = random.Random(seed)
    train_s, val_s = [], []
    for cls_samples in by_class.values():
        rng.shuffle(cls_samples)
        n_val = max(1, int(len(cls_samples) * val_fraction))
        val_s.extend(cls_samples[:n_val])
        train_s.extend(cls_samples[n_val:])
    return train_s, val_s


def build_model(num_classes: int, device: torch.device) -> nn.Module:
    """MobileNetV2 with custom classification head (matches PlaceClassifier)."""
    try:
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    except Exception:
        model = models.mobilenet_v2(weights=None)

    # Freeze all early feature layers
    for param in model.features[:-4].parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(128, num_classes),
    )
    return model.to(device)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[place-train] Device: {device}")
    print(f"[place-train] Dataset: {DATASET_DIR}")
    print(f"[place-train] Classes: {PLACE_CLASSES}")

    # 1. Collect samples
    print("\n[place-train] Scanning dataset ...")
    all_samples = collect_samples(DATASET_DIR, PLACE_CLASSES)
    if not all_samples:
        print("[error] No images found. Check dataset path.")
        sys.exit(1)
    print(f"[place-train] Total images: {len(all_samples)}")

    train_samples, val_samples = train_val_split(all_samples, VAL_SPLIT, SEED)
    print(f"[place-train] Train: {len(train_samples)}  Val: {len(val_samples)}")

    # 2. Transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = PlaceDataset(train_samples, train_transform)
    val_ds = PlaceDataset(val_samples, val_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 3. Model, loss, optimiser
    model = build_model(len(PLACE_CLASSES), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    # 4. Training loop
    best_val_acc = 0.0
    history = []
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        # --- train ---
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += imgs.size(0)

        # --- validation ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        class_correct = [0] * len(PLACE_CLASSES)
        class_total = [0] * len(PLACE_CLASSES)
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)
                for i, (p, l) in enumerate(zip(preds.cpu(), labels.cpu())):
                    class_total[l.item()] += 1
                    if p.item() == l.item():
                        class_correct[l.item()] += 1

        scheduler.step()

        t_acc = train_correct / train_total if train_total else 0
        v_acc = val_correct / val_total if val_total else 0
        t_loss = train_loss / train_total if train_total else 0
        v_loss = val_loss / val_total if val_total else 0

        history.append({
            "epoch": epoch,
            "train_loss": round(t_loss, 4),
            "train_acc": round(t_acc, 4),
            "val_loss": round(v_loss, 4),
            "val_acc": round(v_acc, 4),
        })
        print(
            f"Epoch {epoch:02d}/{EPOCHS}  "
            f"train_loss={t_loss:.4f}  train_acc={t_acc:.3f}  "
            f"val_loss={v_loss:.4f}  val_acc={v_acc:.3f}"
        )

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(WEIGHTS_OUT))
            print(f"  -> New best val_acc={best_val_acc:.3f} -- weights saved.")

    elapsed = time.time() - t0

    # 5. Per-class accuracy on validation set (last epoch pass already computed above)
    per_class_acc = {}
    for i, cls in enumerate(PLACE_CLASSES):
        acc = class_correct[i] / class_total[i] if class_total[i] else 0.0
        per_class_acc[cls] = round(acc, 4)

    # 6. Save evaluation JSON
    eval_data = {
        "model": "MobileNetV2 (transfer-learned)",
        "architecture": "mobilenet_v2",
        "classes": PLACE_CLASSES,
        "num_classes": len(PLACE_CLASSES),
        "dataset_root": str(DATASET_DIR),
        "total_images": len(all_samples),
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "device": str(device),
        "best_val_accuracy": round(best_val_acc, 4),
        "per_class_val_accuracy": per_class_acc,
        "training_history": history,
        "weights_path": str(WEIGHTS_OUT),
        "training_time_seconds": round(elapsed, 1),
    }

    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(str(EVAL_OUT), "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    print("\n" + "=" * 60)
    print(f"[place-train] Training complete in {elapsed:.0f}s")
    print(f"[place-train] Best val accuracy : {best_val_acc:.1%}")
    print(f"[place-train] Per-class accuracy: {per_class_acc}")
    print(f"[place-train] Weights  -> {WEIGHTS_OUT}")
    print(f"[place-train] Eval JSON-> {EVAL_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
