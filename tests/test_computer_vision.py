"""
Unit Tests for Computer Vision Module
"""

import os
import unittest
import numpy as np
from PIL import Image
from modules.computer_vision.detector import ObjectDetector
from modules.computer_vision.ppe_compliance import PPEComplianceEngine
from modules.computer_vision.classifier import EquipmentClassifier
from modules.computer_vision.explainability import GradCAMExplainer

class TestComputerVisionModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = ObjectDetector(conf_threshold=0.25)
        cls.compliance = PPEComplianceEngine()
        cls.classifier = EquipmentClassifier()
        cls.explainer = GradCAMExplainer(cls.classifier)

    def test_detector_inference(self):
        """Verifies YOLO detection runs and returns expected keys."""
        img_path = "data/sample_images/unprotected_pedestrians.jpg"
        if not os.path.exists(img_path):
            test_img = np.zeros((320, 320, 3), dtype=np.uint8)
        else:
            test_img = Image.open(img_path)

        res = self.detector.detect_objects(test_img)
        self.assertIn("persons", res)
        self.assertIn("ppe_items", res)
        self.assertIn("total_persons", res)
        self.assertIsInstance(res["persons"], list)

    def test_compliance_evaluation(self):
        """Verifies spatial association and incident generation."""
        dummy_det = {
            "image_bgr": np.zeros((400, 400, 3), dtype=np.uint8),
            "persons": [
                {"bbox": [50, 50, 200, 350], "confidence": 0.92, "class_name": "person"}
            ],
            "ppe_items": [
                {"bbox": [80, 55, 170, 110], "confidence": 0.88, "class_name": "no_helmet", "is_violation_label": True}
            ],
            "total_persons": 1,
            "total_ppe": 1
        }
        res = self.compliance.evaluate_compliance(dummy_det, enforce_ppe=["helmet"], save_evidence=False)
        self.assertEqual(res["total_workers"], 1)
        self.assertEqual(res["total_violations"], 1)
        self.assertEqual(len(res["incidents"]), 1)
        self.assertEqual(res["incidents"][0].severity, "HIGH")

    def test_equipment_classifier_and_gradcam(self):
        """Verifies MobileNetV2 classification and Grad-CAM generation."""
        test_img = np.ones((224, 224, 3), dtype=np.uint8) * 128
        pred = self.classifier.predict(test_img)
        self.assertIn("predicted_class", pred)
        self.assertIn("probabilities", pred)
        self.assertGreater(len(pred["probabilities"]), 1)

        cam_res = self.explainer.generate_heatmap(test_img)
        self.assertIn("blended_image_rgb", cam_res)
        self.assertEqual(cam_res["blended_image_rgb"].shape, (224, 224, 3))

if __name__ == "__main__":
    unittest.main()
