"""Shared, dependency-light helpers for PPE model lifecycle scripts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# These aliases make the legacy checkpoint and the Construction-PPE data
# comparable without changing either model's class indices.
CANONICAL_ALIASES = {
    "hardhat": "helmet",
    "gloves": "glove",
    "no_gloves": "no_glove",
    "no_goggle": "no_goggles",
    "boots": "shoes",
    "no_boots": "no_shoes",
}


def canonical_label(label: str) -> str:
    """Return the application-level name for model/dataset class *label*."""
    normalised = str(label).strip().lower().replace(" ", "_").replace("-", "_")
    return CANONICAL_ALIASES.get(normalised, normalised)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as source:
        value = yaml.safe_load(source)
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return value


def names_from_yaml(data: dict[str, Any]) -> list[str]:
    names = data.get("names")
    if isinstance(names, list):
        return [str(name) for name in names]
    if isinstance(names, dict):
        try:
            return [str(names[index]) for index in range(len(names))]
        except KeyError as exc:
            raise ValueError("Dataset class IDs must be contiguous and start at 0") from exc
    raise ValueError("Dataset YAML must contain a names list or contiguous names mapping")


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination

