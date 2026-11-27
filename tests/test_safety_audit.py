"""
Unit tests for Safety Violation Tracker & PDF Report Generator.
"""

import os
import unittest
from safety_monitoring.violation_tracker import SafetyViolationTracker
from safety_monitoring.report_generator import SafetyReportGenerator

class TestSafetyAudit(unittest.TestCase):
    def setUp(self):
        self.test_log = "data/test_audit_logs.csv"
        self.tracker = SafetyViolationTracker(log_path=self.test_log)
        self.generator = SafetyReportGenerator(output_dir="reports")

    def tearDown(self):
        if os.path.exists(self.test_log):
            os.remove(self.test_log)

    def test_record_violation_and_debounce(self):
        """Verify safety violation is recorded and debounced against rapid duplicates."""
        detections = [
            {
                "category": "person",
                "bbox": [10, 10, 100, 200],
                "confidence": 0.92,
                "missing_ppe": ["hardhat", "vest"],
                "status": "VIOLATION"
            }
        ]
        # First event triggers new incident in overhead crane danger zone
        incidents1 = self.tracker.record_frame_event(detections, zone_name="Overhead Crane Zone A")
        self.assertEqual(len(incidents1), 1)
        self.assertEqual(incidents1[0]["severity"], "CRITICAL")
        self.assertTrue(os.path.exists(self.test_log))

        # Immediate repeat should be debounced
        incidents2 = self.tracker.record_frame_event(detections, zone_name="Overhead Crane Zone A")
        self.assertEqual(len(incidents2), 0)

    def test_pdf_report_generation(self):
        """Verify ReportLab builds a valid PDF file."""
        metrics = {
            "compliance_rate": 88.5,
            "total_persons_observed": 12,
            "total_violations": 2,
            "total_frames": 150,
            "severity_breakdown": {"LOW": 0, "MEDIUM": 1, "HIGH": 1, "CRITICAL": 0}
        }
        incidents = [
            {
                "incident_id": "INC-TEST-001",
                "timestamp": "2026-11-02 12:00:00",
                "location_zone": "Assembly Bay 01",
                "violation_type": "Missing: HARDHAT",
                "severity": "HIGH",
                "worker_id": "OP-01"
            }
        ]
        pdf_path = self.generator.generate_pdf_report(metrics, incidents)
        self.assertTrue(os.path.exists(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 1000)

        # In-memory bytes
        pdf_bytes = self.generator.get_pdf_bytes(metrics, incidents)
        self.assertGreater(len(pdf_bytes), 1000)

if __name__ == "__main__":
    unittest.main()
