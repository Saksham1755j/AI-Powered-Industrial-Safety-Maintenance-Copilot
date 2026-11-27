"""Explicit, integrity-checked activation of approved PPE model releases."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from config.settings import PPE_RELEASE_MANIFEST, YOLO_PPE_MODEL


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 digest of a model artifact without loading it."""
    digest = hashlib.sha256()
    with open(path, "rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_active_ppe_model(default_path: str = YOLO_PPE_MODEL) -> str:
    """Resolve only an explicitly approved candidate; otherwise use legacy PPE weights.

    A malformed, missing, or checksum-mismatched release manifest is treated as a
    deployment safety failure. It never falls back to an arbitrary candidate.
    """
    if not os.path.isfile(PPE_RELEASE_MANIFEST):
        return default_path

    try:
        with open(PPE_RELEASE_MANIFEST, "r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid PPE release manifest: {PPE_RELEASE_MANIFEST}") from exc

    if manifest.get("approved_for_deployment") is not True:
        raise RuntimeError("PPE release manifest is not explicitly approved for deployment")

    candidate_path = manifest.get("model_path")
    expected_sha256 = manifest.get("sha256")
    if not isinstance(candidate_path, str) or not isinstance(expected_sha256, str):
        raise RuntimeError("PPE release manifest is missing model_path or sha256")

    resolved_candidate = Path(candidate_path)
    if not resolved_candidate.is_absolute():
        resolved_candidate = Path(PPE_RELEASE_MANIFEST).parent / resolved_candidate
    resolved_candidate = resolved_candidate.resolve()
    if not resolved_candidate.is_file():
        raise RuntimeError(f"Approved PPE model does not exist: {resolved_candidate}")
    if file_sha256(resolved_candidate) != expected_sha256:
        raise RuntimeError("Approved PPE model checksum does not match its release manifest")

    return str(resolved_candidate)
