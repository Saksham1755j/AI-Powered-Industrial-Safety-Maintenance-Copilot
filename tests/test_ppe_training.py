"""Regression tests for PPE model selection, association, and data isolation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from modules.computer_vision.ppe_compliance import PPEComplianceEngine
from training.ppe.prepare_splits import prepare_splits


def _detection(ppe_items, class_names):
    return {
        "image_bgr": np.zeros((300, 300, 3), dtype=np.uint8),
        "persons": [{"bbox": [50, 30, 220, 280], "confidence": 0.95, "class_name": "person"}],
        "ppe_items": ppe_items,
        "ppe_model_classes": class_names,
    }


class TestPPETraining(unittest.TestCase):

    def test_unverified_worker_uses_review_banner_not_compliance(self):
        labels = []
        rectangles = []
        with patch("modules.computer_vision.ppe_compliance.cv2.putText", side_effect=lambda image, text, *args, **kwargs: labels.append(text) or image):
            with patch("modules.computer_vision.ppe_compliance.cv2.rectangle", side_effect=lambda image, *args, **kwargs: rectangles.append(args) or image):
                result = PPEComplianceEngine().evaluate_compliance(
                    _detection([], ["helmet", "no_helmet"]), enforce_ppe=["helmet"], save_evidence=False,
                )
        self.assertIsNone(result["compliance_percentage"])
        self.assertTrue(any("REVIEW REQUIRED (1 WORKERS)" in label for label in labels))
        self.assertFalse(any("100% COMPLIANT" in label for label in labels))
        self.assertEqual(rectangles[0][2], (0, 180, 255))

    def test_construction_dataset_no_vest_creates_associated_incident(self):
        result = PPEComplianceEngine().evaluate_compliance(
            _detection([{
                "bbox": [90, 120, 180, 200], "confidence": 0.9,
                "class_name": "no_vest", "is_violation_label": True,
            }], ["vest", "no_vest"]),
            enforce_ppe=["vest"], save_evidence=False,
        )
        self.assertEqual(result["worker_evaluations"][0]["missing_gear"], ["vest"])
        self.assertEqual(len(result["incidents"]), 1)

    def test_model_registry_uses_legacy_without_manifest_and_refuses_unapproved(self):
        from modules.computer_vision import model_registry

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            legacy = tmp_path / "legacy.pt"
            legacy.write_bytes(b"legacy")
            manifest = tmp_path / "ppe_model_release.json"
            with patch.object(model_registry, "PPE_RELEASE_MANIFEST", str(manifest)):
                self.assertEqual(model_registry.resolve_active_ppe_model(str(legacy)), str(legacy))
                manifest.write_text(json.dumps({"approved_for_deployment": False}), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    model_registry.resolve_active_ppe_model(str(legacy))

    def test_model_registry_rejects_tampered_candidate(self):
        from modules.computer_vision import model_registry

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            candidate = tmp_path / "candidate.pt"
            candidate.write_bytes(b"candidate")
            manifest = tmp_path / "ppe_model_release.json"
            manifest.write_text(json.dumps({
                "approved_for_deployment": True, "model_path": str(candidate), "sha256": "0" * 64,
            }), encoding="utf-8")
            with patch.object(model_registry, "PPE_RELEASE_MANIFEST", str(manifest)):
                with self.assertRaises(RuntimeError):
                    model_registry.resolve_active_ppe_model(str(tmp_path / "legacy.pt"))

    def test_configurable_confidence_and_iou_reach_both_models(self):
        from modules.computer_vision.detector import ObjectDetector

        calls = []

        class FakeModel:
            def predict(self, **kwargs):
                calls.append(kwargs)
                return [type("Result", (), {"boxes": []})()]

        detector = ObjectDetector.__new__(ObjectDetector)
        detector.conf_threshold, detector.iou_threshold = 0.35, 0.45
        detector.base_model = FakeModel()

        class FakePPE:
            last_inference_ms = 1.0
            def detect(self, _image, confidence, iou):
                calls.append({"conf": confidence, "iou": iou})
                return []

        detector.ppe_detector = FakePPE()
        detector.ppe_classes = {}
        result = detector.detect_objects(np.zeros((8, 8, 3), dtype=np.uint8), conf=0.23, iou=0.61)
        self.assertEqual(result["total_persons"], 0)
        self.assertEqual(result["total_ppe"], 0)
        self.assertTrue(all(call["conf"] == 0.23 and call["iou"] == 0.61 for call in calls))

    def test_assessable_requirements_require_a_learned_negative_class(self):
        from modules.computer_vision.detector import ObjectDetector

        detector = ObjectDetector.__new__(ObjectDetector)
        detector.ppe_classes = {0: "helmet", 1: "no_helmet", 2: "Vest", 3: "no_gloves"}
        self.assertEqual(detector.assessable_ppe_items(), ["glove", "helmet", "vest"])

    def test_prepare_splits_keeps_each_scene_group_in_one_split(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            source_root = tmp_path / "source"
            for group in ("scene_a", "scene_b", "scene_c"):
                for index in range(2):
                    image = source_root / "images" / "all" / f"{group}_{index}.jpg"
                    label = source_root / "labels" / "all" / f"{group}_{index}.txt"
                    image.parent.mkdir(parents=True, exist_ok=True)
                    label.parent.mkdir(parents=True, exist_ok=True)
                    self.assertTrue(cv2.imwrite(str(image), np.zeros((12, 12, 3), dtype=np.uint8)))
                    label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            source_yaml = tmp_path / "source.yaml"
            source_yaml.write_text(yaml.safe_dump({"path": "source", "train": "images/all", "names": {0: "helmet"}}), encoding="utf-8")
            groups = tmp_path / "groups.csv"
            groups.write_text("image,group_id\n" + "\n".join(
                f"images/all/{group}_{index}.jpg,{group}" for group in ("scene_a", "scene_b", "scene_c") for index in range(2)
            ) + "\n", encoding="utf-8")
            output_yaml = prepare_splits(source_yaml, groups, tmp_path / "processed", train_ratio=.34, val_ratio=.33, seed=3)
            manifest_rows = (output_yaml.parent / "split_manifest.csv").read_text(encoding="utf-8").splitlines()[1:]
            assignments = {}
            for row in manifest_rows:
                _image, group, split = row.split(",")
                assignments.setdefault(group, set()).add(split)
            self.assertTrue(all(len(splits) == 1 for splits in assignments.values()))
            self.assertEqual({next(iter(splits)) for splits in assignments.values()}, {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
