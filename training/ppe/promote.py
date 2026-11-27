"""Explicitly approve a metric-qualified PPE checkpoint for application inference."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from config.settings import PPE_RELEASE_MANIFEST
from training.ppe.common import load_yaml, sha256_file


def promote(weights: str | Path, evaluation: str | Path, criteria: str | Path, approve: bool = False) -> Path:
    """Write the live release manifest only after metrics pass and a human opts in."""
    if not approve:
        raise PermissionError("Refusing deployment: re-run with --approve after human review")
    checkpoint = Path(weights).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Candidate checkpoint not found: {checkpoint}")
    report = json.loads(Path(evaluation).read_text(encoding="utf-8"))
    if Path(report.get("checkpoint", "")).resolve() != checkpoint:
        raise ValueError("Evaluation report was not produced for the candidate checkpoint")
    policy = load_yaml(criteria)
    failures: list[str] = []
    for metric, threshold in policy.get("minimum", {}).items():
        actual = report.get("metrics", {}).get(metric)
        if actual is None or float(actual) < float(threshold):
            failures.append(f"{metric}: {actual!r} < {threshold}")
    for class_name, threshold in policy.get("minimum_class_map50", {}).items():
        actual = report.get("per_class", {}).get(class_name, {}).get("map50")
        if actual is None or float(actual) < float(threshold):
            failures.append(f"{class_name}.map50: {actual!r} < {threshold}")
    if failures:
        raise ValueError("Candidate failed promotion policy: " + "; ".join(failures))
    manifest = Path(PPE_RELEASE_MANIFEST)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "approved_for_deployment": True,
        "model_path": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "evaluation_report": str(Path(evaluation).resolve()),
        "criteria": str(Path(criteria).resolve()),
        "approved_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--criteria", default="config/ppe_acceptance.yaml")
    parser.add_argument("--approve", action="store_true", help="Required explicit human deployment approval")
    args = parser.parse_args()
    print(f"Approved release manifest: {promote(args.weights, args.evaluation, args.criteria, args.approve)}")


if __name__ == "__main__":
    main()
