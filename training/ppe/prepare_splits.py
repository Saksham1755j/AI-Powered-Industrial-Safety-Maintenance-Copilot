"""Create group-exclusive YOLO train/validation/test splits to prevent leakage."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import yaml

from training.ppe.common import IMAGE_SUFFIXES, load_yaml, names_from_yaml
from training.ppe.dataset_audit import _label_for_image, _root_for_dataset, _split_images


def read_group_manifest(path: str | Path, root: Path) -> dict[Path, str]:
    """Read ``image,group_id`` CSV and reject ambiguous/missing memberships."""
    memberships: dict[Path, str] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            raw_image, group_id = (row.get("image") or "").strip(), (row.get("group_id") or "").strip()
            if not raw_image or not group_id:
                raise ValueError("Group manifest requires non-empty image and group_id columns")
            image = (root / raw_image).resolve()
            if image in memberships and memberships[image] != group_id:
                raise ValueError(f"Image belongs to multiple groups: {raw_image}")
            memberships[image] = group_id
    return memberships


def assign_groups(groups: Iterable[str], seed: int, train: float, val: float) -> dict[str, str]:
    """Deterministically assign entire groups, never individual frames, to a split."""
    if not 0 < train < 1 or not 0 < val < 1 or train + val >= 1:
        raise ValueError("train and val ratios must be positive and leave room for test")
    ordered = sorted(set(groups))
    if len(ordered) < 3:
        raise ValueError("At least three independent scene/video groups are required")
    random.Random(seed).shuffle(ordered)
    train_end = max(1, round(len(ordered) * train))
    val_end = max(train_end + 1, round(len(ordered) * (train + val)))
    val_end = min(val_end, len(ordered) - 1)
    return {
        group: "train" if index < train_end else "val" if index < val_end else "test"
        for index, group in enumerate(ordered)
    }


def prepare_splits(source_yaml: str | Path, group_manifest: str | Path, output_root: str | Path,
                   train_ratio: float = 0.70, val_ratio: float = 0.15, seed: int = 20261105) -> Path:
    """Copy a source dataset into leakage-safe split folders and return its YAML."""
    source_yaml = Path(source_yaml).resolve()
    source = load_yaml(source_yaml)
    root = _root_for_dataset(source_yaml, source)
    class_names = names_from_yaml(source)
    all_images: list[Path] = []
    for split in ("train", "val", "test"):
        if split in source:
            all_images.extend(_split_images(root, source[split]))
    all_images = sorted(set(all_images))
    memberships = read_group_manifest(group_manifest, root)
    missing = [image.relative_to(root).as_posix() for image in all_images if image not in memberships]
    if missing:
        raise ValueError(f"{len(missing)} images have no group_id; refusing split to prevent leakage")

    group_split = assign_groups((memberships[image] for image in all_images), seed, train_ratio, val_ratio)
    destination = Path(output_root).resolve()
    if destination.exists():
        raise FileExistsError(
            f"Refusing to merge into existing split output: {destination}. "
            "Choose a new versioned output directory."
        )
    counts = defaultdict(int)
    for image in all_images:
        split = group_split[memberships[image]]
        relative_name = image.relative_to(root).with_suffix("")
        # Flatten source split prefixes but preserve scene subdirectories/file names.
        if relative_name.parts and relative_name.parts[0] == "images":
            relative_name = Path(*relative_name.parts[2:]) if len(relative_name.parts) > 2 else Path(relative_name.name)
        image_target = destination / "images" / split / relative_name.with_suffix(image.suffix)
        label_target = destination / "labels" / split / relative_name.with_suffix(".txt")
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_target)
        source_label = _label_for_image(root, image)
        if source_label.is_file():
            shutil.copy2(source_label, label_target)
        else:
            # Preserve valid YOLO negative examples as an explicit empty label.
            label_target.touch()
        counts[split] += 1

    if not all(counts[name] for name in ("train", "val", "test")):
        raise ValueError(f"Group split left an empty split: {dict(counts)}")
    dataset_yaml = destination / "dataset.yaml"
    dataset_yaml.write_text(yaml.safe_dump({
        "path": str(destination),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(class_names)},
    }, sort_keys=False), encoding="utf-8")
    (destination / "split_manifest.csv").write_text(
        "image,group_id,split\n" + "\n".join(
            f"{image.relative_to(root).as_posix()},{memberships[image]},{group_split[memberships[image]]}"
            for image in all_images
        ) + "\n", encoding="utf-8"
    )
    return dataset_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", required=True)
    parser.add_argument("--group-manifest", required=True, help="CSV with image,group_id")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    print(prepare_splits(args.source_data, args.group_manifest, args.output_root, args.train_ratio, args.val_ratio, args.seed))


if __name__ == "__main__":
    main()
