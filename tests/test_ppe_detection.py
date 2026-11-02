"""
Unit tests for YOLO-based PPE Detection Engine.
"""

import os
import unittest
import numpy as np
from PIL import Image
from models.ppe_detector import PPEDetector

class TestPPEDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = PPEDetector(
            ppe_weights_path="models/weights/ppe_yolov8n.pt",
            person_weights_path="yolov8n.pt",
            conf_threshold=0.25
        )

    def test_model_initialization(self):
        """Verify detector loads neural weights and models are initialized."""
        self.assertIsNotNone(self.detector.ppe_model)
        self.assertIsNotNone(self.detector.person_model)
        self.assertIn("helmet", self.detector.ppe_model.names.values())

    def test_inference_on_sample_image(self):
        """Verify inference runs and returns standardized detection dictionary."""
        test_img_path = "data/sample_images/unprotected_pedestrians.jpg"
        if not os.path.exists(test_img_path):
            # Create a blank RGB test array if file is missing
            test_img = np.zeros((300, 300, 3), dtype=np.uint8)
        else:
            test_img = Image.open(test_img_path)

        res = self.detector.detect(test_img, required_ppe=["helmet", "mask"])

        # Assert output contract
        self.assertIn("annotated_image", res)
        self.assertIn("total_persons", res)
        self.assertIn("total_violations", res)
        self.assertIn("ppe_items_detected", res)
        self.assertIn("persons", res)
        self.assertIn("formatted_detections", res)
        self.assertIn("is_fully_compliant", res)

        self.assertIsInstance(res["total_persons"], int)
        self.assertIsInstance(res["total_violations"], int)
        self.assertIsInstance(res["is_fully_compliant"], bool)
        self.assertEqual(res["annotated_image"].shape[2], 3)

if __name__ == "__main__":
    unittest.main()
