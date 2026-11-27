"""Validate a YOLO PPE dataset before any training run is allowed."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from training.ppe.common import IMAGE_SUFFIXES, load_yaml, names_from_yaml, sha256_file, write_json


def _root_for_dataset(data_yaml: Path, config: dict[str, Any]) -> Path:
    root = Path(config.get("path", "."))
    return root if root.is_absolute() else (data_yaml.parent / root).resolve()


def _split_images(root: Path, value: str | list[str]) -> list[Path]:
    paths = [value] if isinstance(value, str) else value
    if not isinstance(paths, list):
        raise ValueError("A dataset split must be a path or list of paths")
    images: list[Path] = []
    for item in paths:
        candidate = (root / item).resolve()
        if candidate.is_dir():
            images.extend(path for path in candidate.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        elif candidate.suffix.lower() in IMAGE_SUFFIXES:
            images.append(candidate)
        else:
            raise FileNotFoundError(f"Image split path does not exist: {candidate}")
    return sorted(set(images))


def _label_for_image(root: Path, image: Path) -> Path:
    try:
        relative = image.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Image is outside dataset root: {image}") from exc
    parts = list(relative.parts)
    try:
        parts[parts.index("images")] = "labels"
    except ValueError as exc:
        raise ValueError(f"Expected an images/ directory below dataset root: {image}") from exc
    return root.joinpath(*parts).with_suffix(".txt")


def audit_dataset(data_yaml: str | Path, require_test: bool = True) -> dict[str, Any]:
    """Return a deterministic audit report, raising for unsafe source data."""
    yaml_path = Path(data_yaml).resolve()
    config = load_yaml(yaml_path)
    class_names = names_from_yaml(config)
    root = _root_for_dataset(yaml_path, config)
    errors: list[str] = []
    class_counts: Counter[str] = Counter()
    unlabelled_images = 0
    image_hashes: dict[str, list[str]] = {}
    split_counts: dict[str, int] = {}

    for split in ("train", "val", "test"):
        if split not in config:
            continue
        images = _split_images(root, config[split])
        split_counts[split] = len(images)
        for image in images:
            image_hashes.setdefault(sha256_file(image), []).append(f"{split}:{image.relative_to(root).as_posix()}")
            label_path = _label_for_image(root, image)
            if not label_path.is_file():
                # YOLO permits a missing/empty label file for a true negative
                # image. It is useful for background and no-worker hard negatives.
                unlabelled_images += 1
                continue
            for line_number, row in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not row.strip():
                    continue
                fields = row.split()
                if len(fields) != 5:
                    errors.append(f"{label_path}:{line_number}: expected 5 YOLO fields")
                    continue
                try:
                    class_id = int(fields[0])
                    values = [float(field) for field in fields[1:]]
                except ValueError:
                    errors.append(f"{label_path}:{line_number}: labels must be numeric")
                    continue
                if class_id < 0 or class_id >= len(class_names):
                    errors.append(f"{label_path}:{line_number}: class ID {class_id} is out of range")
                if any(value < 0.0 or value > 1.0 for value in values):
                    errors.append(f"{label_path}:{line_number}: normalized coordinates must be in [0, 1]")
                if values[2] <= 0.0 or values[3] <= 0.0:
                    errors.append(f"{label_path}:{line_number}: bounding-box width/height must be positive")
                if 0 <= class_id < len(class_names):
                    class_counts[class_names[class_id]] += 1

    duplicate_hashes = {key: paths for key, paths in image_hashes.items() if len(paths) > 1}
    cross_split_duplicates = {
        key: paths for key, paths in duplicate_hashes.items()
        if len({path.split(":", 1)[0] for path in paths}) > 1
    }
    if cross_split_duplicates:
        errors.append("Exact duplicate images occur in more than one split")
    warnings: list[str] = []
    if not split_counts.get("test") and require_test:
        errors.append("Independent test split is required; source dataset has no usable test images")
    elif not split_counts.get("test"):
        warnings.append("No test split yet; this source data must be re-split before training or evaluation")

    return {
        "dataset_yaml": str(yaml_path),
        "dataset_root": str(root),
        "classes": class_names,
        "split_image_counts": split_counts,
        "class_box_counts": dict(sorted(class_counts.items())),
        "unlabelled_negative_images": unlabelled_images,
        "duplicate_image_hashes": duplicate_hashes,
        "errors": errors,
        "warnings": warnings,
        "passed": not errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO dataset YAML")
    parser.add_argument("--output", default="runs/ppe/audit/dataset_audit.json")
    parser.add_argument("--allow-missing-test", action="store_true", help="Audit an unsplit source dataset; training remains blocked")
    args = parser.parse_args()
    report = audit_dataset(args.data, require_test=not args.allow_missing_test)
    write_json(args.output, report)
    print(f"Dataset audit written to {args.output}")
    if not report["passed"]:
        raise SystemExit("Dataset audit failed; correct errors before training.")


if __name__ == "__main__":
    main()

