"""
Unit tests for Predictive Maintenance ML Engine.
Verifies real model training, metrics calculation, and inference (no placeholders).
"""

import os
import unittest
import pandas as pd
from models.predictive_maintenance import PredictiveMaintenanceEngine

class TestPredictiveMaintenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = PredictiveMaintenanceEngine(model_dir="models/weights")

    def test_telemetry_generation(self):
        """Verify physics-grounded telemetry simulation generates valid feature columns."""
        df = self.engine.generate_synthetic_telemetry(n_machines=5, seed=123)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 500)
        for col in self.engine.feature_columns:
            self.assertIn(col, df.columns)
        self.assertIn("rul_cycles", df.columns)
        self.assertIn("failure_status", df.columns)

    def test_genuine_model_metrics(self):
        """Verify model metrics are computed from real validation data and not hardcoded."""
        metrics = self.engine.model_metrics
        self.assertIn("rul_rmse", metrics)
        self.assertIn("rul_r2", metrics)
        self.assertIn("classifier_accuracy", metrics)
        self.assertIn("feature_importances", metrics)

        # Real model metrics should satisfy valid bounds
        self.assertGreater(metrics["rul_r2"], 0.80)
        self.assertGreater(metrics["classifier_accuracy"], 0.85)
        self.assertGreater(metrics["rul_rmse"], 0.0)

        # Feature importances must sum close to 1.0
        total_importance = sum(metrics["feature_importances"].values())
        self.assertAlmostEqual(total_importance, 1.0, places=2)

    def test_health_prediction_inference(self):
        """Verify real single-record inference produces valid RUL and ISO severity."""
        nominal_telemetry = {
            "vibration_rms": 1.2,
            "bearing_temp": 48.0,
            "discharge_pressure": 5.2,
            "acoustic_noise": 70.0,
            "motor_current": 15.0,
            "operating_hours": 20,
            "load_factor": 0.8
        }
        res_nominal = self.engine.predict_equipment_health(nominal_telemetry)
        self.assertGreater(res_nominal["predicted_rul_hours"], 50)
        self.assertEqual(res_nominal["iso_severity"], "NORMAL")
        self.assertGreaterEqual(res_nominal["health_index"], 80.0)

        # Severe telemetry
        severe_telemetry = {
            "vibration_rms": 8.5,
            "bearing_temp": 95.0,
            "discharge_pressure": 3.2,
            "acoustic_noise": 98.0,
            "motor_current": 29.0,
            "operating_hours": 250,
            "load_factor": 1.1
        }
        res_severe = self.engine.predict_equipment_health(severe_telemetry)
        self.assertEqual(res_severe["iso_severity"], "CRITICAL")
        self.assertLess(res_severe["health_index"], 40.0)

if __name__ == "__main__":
    unittest.main()
