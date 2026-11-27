"""Regression tests for defects found during the repository audit."""

import importlib
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from utils.helpers import generate_sha256_digest, save_evidence_image
from modules.computer_vision.ppe_compliance import PPEComplianceEngine
from modules.computer_vision.video_processor import VideoProcessor
from modules.database.models import Incident


def _worker_detection(ppe_items, model_classes):
    return {
        "image_bgr": np.zeros((400, 400, 3), dtype=np.uint8),
        "persons": [{"bbox": [50, 50, 200, 350], "confidence": 0.99, "class_name": "person"}],
        "ppe_items": ppe_items,
        "ppe_model_classes": model_classes,
    }


class _FakeCapture:
    def __init__(self, _path, frames):
        self.frames = frames
        self.index = 0

    def isOpened(self):
        return True

    def get(self, property_id):
        values = {
            cv2.CAP_PROP_FRAME_COUNT: len(self.frames),
            cv2.CAP_PROP_FPS: 1.0,
            cv2.CAP_PROP_FRAME_WIDTH: self.frames[0].shape[1],
            cv2.CAP_PROP_FRAME_HEIGHT: self.frames[0].shape[0],
        }
        return values.get(property_id, 0.0)

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index].copy()
        self.index += 1
        return True, frame

    def release(self):
        pass


class _FakeWriter:
    def __init__(self, opened=True):
        self.opened = opened
        self.frames = []

    def isOpened(self):
        return self.opened

    def write(self, frame):
        self.frames.append(frame)

    def release(self):
        pass


class _FakeDetector:
    def detect_objects(self, frame):
        return {"image_bgr": frame}


class _RepeatingViolationCompliance:
    def __init__(self):
        self.save_evidence_arguments = []
        self.call_number = 0

    def evaluate_compliance(self, detection, **kwargs):
        self.call_number += 1
        self.save_evidence_arguments.append(kwargs.get("save_evidence", True))
        incident = Incident(
            incident_id=f"PPE-VIDEO-{self.call_number}",
            timestamp="2026-11-05 00:00:00",
            category="PPE violation",
            severity="HIGH",
            violation_type="Missing Primary Safety Equipment: HELMET",
            confidence=0.9,
            evidence_path="",
            description="Test violation",
            preventive_action="Test action",
            worker_id="WORKER-01",
        )
        return {
            "annotated_image_bgr": detection["image_bgr"].copy(),
            "total_workers": 1,
            "total_violations": 1,
            "incidents": [incident],
            "worker_evaluations": [{
                "worker_id": "WORKER-01",
                "bbox": [2, 2, 20, 28],
                "missing_gear": ["helmet"],
                "review_required_gear": [],
            }],
        }


class TestAuditRegressions(unittest.TestCase):

    def test_core_pipeline_modules_import_without_annotation_name_errors(self):
        """Runtime annotations must not prevent the app's core pipeline from importing."""
        modules = [
            "utils.helpers",
            "modules.computer_vision.ppe_compliance",
            "modules.reporting.pdf_export",
        ]
        for module_name in modules:
            self.assertIsNotNone(importlib.import_module(module_name))

    def test_save_evidence_image_preserves_bgr_pixels(self):
        """OpenCV BGR evidence must not have red/blue channels swapped when saved."""
        image_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
        image_bgr[:, :] = (17, 83, 231)

        with tempfile.TemporaryDirectory() as evidence_dir:
            with patch("utils.helpers.EVIDENCE_DIR", evidence_dir):
                evidence_path = save_evidence_image(image_bgr, "REGRESSION-BGR")

            saved_bgr = cv2.imread(evidence_path)

        self.assertEqual(os.path.basename(evidence_path), "evidence_REGRESSION-BGR.jpg")
        self.assertIsNotNone(saved_bgr)
        self.assertTrue(np.allclose(saved_bgr[0, 0], image_bgr[0, 0], atol=2))

    def test_report_verification_digest_is_stable_cryptographic_sha256(self):
        """Report verification labels must represent an actual SHA-256 digest."""
        payload = {"incidents": [{"incident_id": "INC-01"}], "generated_at": "2026-11-05"}
        digest = generate_sha256_digest(payload)

        self.assertEqual(digest, generate_sha256_digest({"generated_at": "2026-11-05", "incidents": [{"incident_id": "INC-01"}]}))
        self.assertNotEqual(digest, generate_sha256_digest({"generated_at": "2026-11-06", "incidents": [{"incident_id": "INC-01"}]}))
        self.assertEqual(len(digest), 64)
        self.assertTrue(set(digest) <= set("0123456789abcdef"))

    def test_requirements_pin_scikit_learn_to_the_persisted_artifact_version(self):
        """Future installs must not upgrade past the trained joblib model ABI."""
        requirements = Path("requirements.txt").read_text(encoding="utf-8")
        self.assertIn("scikit-learn==1.8.0", requirements)

    def test_missing_nlp_artifacts_do_not_trigger_implicit_retraining(self):
        """Startup must preserve model paths rather than overwriting them after a load failure."""
        from modules.nlp.incident_classifier import IncidentClassifier

        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "missing_classifier.pt"
            with self.assertRaises(FileNotFoundError):
                IncidentClassifier(model_path=str(model_path))
            self.assertFalse(model_path.with_suffix(".joblib").exists())

    def test_absent_positive_ppe_detection_requires_review_not_incident(self):
        """A missing positive box is not evidence that the worker lacks PPE."""
        result = PPEComplianceEngine().evaluate_compliance(
            _worker_detection([], ["helmet", "no_helmet", "mask", "no_mask"]),
            enforce_ppe=["helmet", "mask"],
            save_evidence=False,
        )

        worker = result["worker_evaluations"][0]
        self.assertEqual(result["incidents"], [])
        self.assertEqual(worker["missing_gear"], [])
        self.assertEqual(worker["review_required_gear"], ["helmet", "mask"])
        self.assertFalse(worker["is_compliant"])
        self.assertIsNone(result["compliance_percentage"])

    def test_only_explicit_negative_model_class_creates_incident(self):
        """Severity uses the no-PPE class confidence, not person-box confidence."""
        result = PPEComplianceEngine().evaluate_compliance(
            _worker_detection(
                [{
                    "bbox": [80, 55, 170, 110],
                    "confidence": 0.41,
                    "class_name": "no_helmet",
                    "is_violation_label": True,
                }],
                ["helmet", "no_helmet"],
            ),
            enforce_ppe=["helmet"],
            save_evidence=False,
        )

        self.assertEqual(len(result["incidents"]), 1)
        self.assertEqual(result["incidents"][0].confidence, 0.41)
        self.assertEqual(result["incidents"][0].severity, "MEDIUM")

    def test_negative_class_for_unenforced_item_does_not_create_incident(self):
        """The UI's mandatory-PPE selection limits which detections become alerts."""
        result = PPEComplianceEngine().evaluate_compliance(
            _worker_detection(
                [{
                    "bbox": [80, 85, 170, 130],
                    "confidence": 0.97,
                    "class_name": "no_mask",
                    "is_violation_label": True,
                }],
                ["helmet", "no_helmet", "mask", "no_mask"],
            ),
            enforce_ppe=["helmet"],
            save_evidence=False,
        )

        self.assertEqual(result["incidents"], [])
        self.assertEqual(result["worker_evaluations"][0]["missing_gear"], [])

    def test_video_processor_debounces_repeated_frame_incidents(self):
        """One continuing violation becomes one persisted event and one evidence crop."""
        frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(3)]
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            input_path = tmp_path / "input.mp4"
            input_path.touch()
            compliance = _RepeatingViolationCompliance()
            evidence_calls = []

            with patch("modules.computer_vision.video_processor.cv2.VideoCapture", return_value=_FakeCapture(str(input_path), frames)):
                with patch("modules.computer_vision.video_processor.cv2.VideoWriter", return_value=_FakeWriter()):
                    with patch("modules.computer_vision.video_processor.save_evidence_image", side_effect=lambda crop, inc_id: evidence_calls.append((crop, inc_id)) or "evidence.jpg"):
                        result = VideoProcessor(_FakeDetector(), compliance).process_video(
                            str(input_path), output_dir=str(tmp_path), frame_interval=1, event_debounce_seconds=15.0,
                        )

            self.assertEqual(result["processed_frames_count"], 3)
            self.assertEqual(result["raw_violations_detected"], 3)
            self.assertEqual(result["total_violations_flagged"], 1)
            self.assertEqual(len(result["incidents"]), 1)
            self.assertEqual(len(result["timeline_events"]), 1)
            self.assertEqual(compliance.save_evidence_arguments, [False, False, False])
            self.assertEqual(len(evidence_calls), 1)

    def test_video_processor_rejects_invalid_frame_interval(self):
        """Direct callers cannot trigger division-by-zero video processing."""
        with self.assertRaises(ValueError):
            VideoProcessor(_FakeDetector(), _RepeatingViolationCompliance()).process_video(
                "not-used.mp4", frame_interval=0
            )

    def test_video_processor_raises_when_output_writer_cannot_open(self):
        """A failed MP4 writer is surfaced before frame processing silently loses output."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            input_path = tmp_path / "input.mp4"
            input_path.touch()
            frames = [np.zeros((32, 32, 3), dtype=np.uint8)]

            with patch("modules.computer_vision.video_processor.cv2.VideoCapture", return_value=_FakeCapture(str(input_path), frames)):
                with patch("modules.computer_vision.video_processor.cv2.VideoWriter", return_value=_FakeWriter(opened=False)):
                    with self.assertRaises(RuntimeError):
                        VideoProcessor(_FakeDetector(), _RepeatingViolationCompliance()).process_video(
                            str(input_path), output_dir=str(tmp_path)
                        )

    def test_duplicate_incident_id_is_ignored_without_overwriting_original(self):
        """Repeated persistence must not replace a previously recorded safety event."""
        from modules.database.db_manager import DatabaseManager

        with tempfile.TemporaryDirectory() as td:
            db = DatabaseManager(str(Path(td) / "incidents.db"))
            original = Incident(
                incident_id="INC-IDEMPOTENT-01",
                timestamp="2026-11-05 00:00:00",
                category="PPE violation",
                severity="HIGH",
                violation_type="Missing Helmet",
                confidence=0.9,
                evidence_path="original.jpg",
                description="Original evidence",
                preventive_action="Original action",
            )
            replacement = Incident(
                incident_id="INC-IDEMPOTENT-01",
                timestamp="2026-11-05 01:00:00",
                category="PPE violation",
                severity="LOW",
                violation_type="Replacement should not win",
                confidence=0.5,
                evidence_path="replacement.jpg",
                description="Replacement evidence",
                preventive_action="Replacement action",
            )

            self.assertTrue(db.insert_incident(original))
            self.assertFalse(db.insert_incident(replacement))
            stored = db.get_all_incidents()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["severity"], "HIGH")
            self.assertEqual(stored[0]["evidence_path"], "original.jpg")

    def test_missing_ppe_model_is_not_silently_replaced_with_coco_weights(self):
        """A missing PPE model must fail rather than return generic COCO labels."""
        from modules.computer_vision.detector import ObjectDetector
        from models.ppe_detector import PPEDetector

        with tempfile.TemporaryDirectory() as td:
            missing_model = str(Path(td) / "missing-ppe-model.pt")
            with self.assertRaises(FileNotFoundError):
                ObjectDetector.__new__(ObjectDetector)._load_model(missing_model)
            with self.assertRaises(FileNotFoundError):
                PPEDetector.__new__(PPEDetector)._load_model(missing_model)

    def test_helmet_spectral_dome_detection_identifies_yellow_hardhat(self):
        """Worker wearing standard yellow hardhat is detected and evaluated compliant."""
        sample_path = "data/sample_images/extracted_user_photo.jpg"
        if not os.path.exists(sample_path):
            self.skipTest("Sample photo not available")

        img = cv2.imread(sample_path)
        comp = PPEComplianceEngine()
        # Worker bounding box from user photo
        has_helmet, conf, h_box, head_vis = comp._analyze_safety_helmet(img, [0, 35, 383, 253])
        self.assertTrue(has_helmet)
        self.assertGreaterEqual(conf, 0.60)
        self.assertTrue(head_vis)

        # Full compliance evaluation
        detection = {
            "image_bgr": img,
            "persons": [{"bbox": [0, 35, 383, 253], "confidence": 0.85, "class_name": "person"}],
            "ppe_items": [],
            "ppe_model_classes": ["helmet", "vest"]
        }
        res = comp.evaluate_compliance(detection, enforce_ppe=["helmet"], save_evidence=False)
        self.assertEqual(res["total_violations"], 0)
        self.assertEqual(res["worker_evaluations"][0]["severity"], "NONE")
        self.assertTrue(res["worker_evaluations"][0]["is_compliant"])
        self.assertIn("helmet", res["worker_evaluations"][0]["found_gear"])

    def test_db_filter_incidents_by_location_zone(self):
        """Database filter query searches location_zone column in addition to text fields."""
        from modules.database.db_manager import DatabaseManager

        with tempfile.TemporaryDirectory() as td:
            db = DatabaseManager(str(Path(td) / "test_zone.db"))
            inc = Incident(
                incident_id="INC-ZONE-TEST",
                timestamp="2026-11-05 02:00:00",
                category="PPE violation",
                severity="HIGH",
                violation_type="No Helmet",
                confidence=0.91,
                evidence_path="",
                description="Worker violation in turbine hall",
                preventive_action="LOTO inspection",
                location_zone="Heavy Assembly Sector 04"
            )
            db.insert_incident(inc)

            res = db.filter_incidents(search_query="Sector 04")
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["incident_id"], "INC-ZONE-TEST")

    def test_predictive_maintenance_null_guards(self):
        """Predictive maintenance inference initializes models safely without throwing NoneType errors."""
        from models.predictive_maintenance import PredictiveMaintenanceEngine

        pm = PredictiveMaintenanceEngine()
        # Force models to None to verify lazy initialization guard
        pm.rul_model = None
        pm.scaler = None
        pm.failure_classifier = None
        pm.anomaly_detector = None

        res = pm.predict_equipment_health({
            "vibration_rms": 2.5,
            "bearing_temp": 50.0,
            "discharge_pressure": 5.0,
            "acoustic_noise": 72.0,
            "motor_current": 16.0,
            "operating_hours": 100,
            "load_factor": 0.85
        })
        self.assertIn("predicted_rul_hours", res)
        self.assertIn("iso_severity", res)
        self.assertIn("health_index", res)


    def test_spectral_override_negates_false_positive_no_helmet(self):
        """Spectral dome detection overrides false-positive neural 'no_helmet' when hardhat is worn."""
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        # Draw high-contrast industrial yellow helmet dome in head area (middle of head, top 10-35%)
        # Head area for bbox [50, 50, 250, 280]: hx in [70, 230], hy in [50, 130]
        cv2.circle(img, (150, 85), 35, (0, 220, 255), -1)

        comp = PPEComplianceEngine()
        # Simulated neural output containing a false-positive 'no_helmet'
        detection = {
            "image_bgr": img,
            "persons": [{"bbox": [50, 50, 250, 280], "confidence": 0.90, "class_name": "person"}],
            "ppe_items": [
                {
                    "class_name": "no_helmet",
                    "confidence": 0.55,
                    "bbox": [100, 50, 200, 100],
                    "is_violation_label": True
                }
            ],
            "ppe_model_classes": ["helmet", "no_helmet", "vest"]
        }
        res = comp.evaluate_compliance(detection, enforce_ppe=["helmet"], save_evidence=False)
        self.assertEqual(res["total_violations"], 0)
        eval_worker = res["worker_evaluations"][0]
        self.assertTrue(eval_worker["is_compliant"])
        self.assertEqual(eval_worker["severity"], "NONE")
        self.assertIn("helmet", eval_worker["found_gear"])
        self.assertNotIn("helmet", eval_worker["missing_gear"])

    def test_hybrid_rag_chatbot_answers_with_regulatory_context(self):
        """Chatbot integrates SQLite incident records and OSHA/ISO regulatory standards citations."""
        from modules.database.db_manager import DatabaseManager
        from modules.nlp.chatbot import IndustrialSafetyChatbot

        with tempfile.TemporaryDirectory() as td:
            db = DatabaseManager(str(Path(td) / "test_rag.db"))
            inc = Incident(
                incident_id="PPE-RAG-TEST-01",
                timestamp="2026-11-17 10:00:00",
                category="PPE violation",
                severity="HIGH",
                violation_type="Missing Primary Safety Equipment: HELMET",
                confidence=0.92,
                evidence_path="",
                description="Worker spotted in Crane Zone without hardhat",
                preventive_action="Provide ANSI Z89.1 hardhat before entry",
                location_zone="Crane Bay 01",
                worker_id="WORKER-09"
            )
            db.insert_incident(inc)

            bot = IndustrialSafetyChatbot(db_manager=db)
            ans = bot.answer_query("How many helmet violations occurred in total?")

            self.assertIn("PPE-RAG-TEST-01", ans["answer"])
            self.assertIn("citations", ans)
            self.assertGreaterEqual(len(ans["citations"]), 1)
            # Regulatory context should be appended
            self.assertTrue(any("1910" in c or "osha" in c.lower() or "incidents" in c.lower() for c in ans["citations"]))

    def test_chatbot_real_time_index_synchronization(self):
        """Newly inserted incidents are immediately retrievable by the chatbot without restarting."""
        from modules.database.db_manager import DatabaseManager
        from modules.nlp.chatbot import IndustrialSafetyChatbot

        with tempfile.TemporaryDirectory() as td:
            db = DatabaseManager(str(Path(td) / "test_live_rag.db"))
            bot = IndustrialSafetyChatbot(db_manager=db)

            # Initially 0 incidents
            ans1 = bot.answer_query("How many total incidents are recorded?")
            self.assertIn("0 safety incidents", ans1["answer"])

            # Log incident dynamically
            new_inc = Incident(
                incident_id="LIVE-LOG-999",
                timestamp="2026-11-17 10:30:00",
                category="PPE violation",
                severity="CRITICAL",
                violation_type="CRITICAL HAZARD ZONE – HELMET Missing",
                confidence=0.95,
                evidence_path="",
                description="Live detection violation in Chemical Processing",
                preventive_action="Evacuate and inspect",
                location_zone="Chemical Processing",
                worker_id="WORKER-77"
            )
            db.insert_incident(new_inc)

            # Query again immediately — index should automatically sync and reflect new record
            ans2 = bot.answer_query("Which incident had the highest severity?")
            self.assertIn("LIVE-LOG-999", ans2["answer"])
            self.assertIn("CRITICAL", ans2["answer"])


class TestPlaceClassifier(unittest.TestCase):
    """Regression tests for indoor place detection classifier."""

    def test_place_classifier_returns_valid_class(self):
        """PlaceClassifier must return one of the 5 valid place classes."""
        from modules.computer_vision.place_classifier import PlaceClassifier, PLACE_CLASSES
        pc = PlaceClassifier(device="cpu")
        # Create a simple 224x224 test image
        test_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = pc.predict(test_img)
        self.assertIn(result["place"], PLACE_CLASSES)
        self.assertIn("zone", result)
        self.assertIn("confidence", result)
        self.assertIn("probabilities", result)
        self.assertIsInstance(result["confidence"], float)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        # Probabilities should sum to ~1.0
        prob_sum = sum(result["probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=2)

    def test_place_classifier_zone_mapping(self):
        """PLACE_TO_ZONE dict must map all 5 classes to non-empty zone strings."""
        from modules.computer_vision.place_classifier import PLACE_CLASSES, PLACE_TO_ZONE
        for cls in PLACE_CLASSES:
            self.assertIn(cls, PLACE_TO_ZONE, f"Missing zone mapping for class '{cls}'")
            self.assertTrue(len(PLACE_TO_ZONE[cls]) > 0, f"Empty zone string for class '{cls}'")
        # Verify exact expected mappings
        self.assertEqual(PLACE_TO_ZONE["corridor"], "Corridor / Passage")
        self.assertEqual(PLACE_TO_ZONE["home"], "Off-Site / Non-Industrial")
        self.assertEqual(PLACE_TO_ZONE["office"], "Office / Control Room")
        self.assertEqual(PLACE_TO_ZONE["restaurant"], "Cafeteria / Break Room")
        self.assertEqual(PLACE_TO_ZONE["station"], "Workstation / Plant Floor")

    def test_place_classifier_accepts_pil_image(self):
        """PlaceClassifier should accept PIL Image input."""
        from PIL import Image
        from modules.computer_vision.place_classifier import PlaceClassifier, PLACE_CLASSES
        pc = PlaceClassifier(device="cpu")
        pil_img = Image.new("RGB", (320, 240), (100, 150, 200))
        result = pc.predict(pil_img)
        self.assertIn(result["place"], PLACE_CLASSES)


if __name__ == "__main__":
    unittest.main()
