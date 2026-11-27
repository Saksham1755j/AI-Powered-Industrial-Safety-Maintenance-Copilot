"""
Unit Tests for Reporting Module (PDF and CSV)
"""

import unittest
from modules.reporting.csv_export import export_incidents_to_csv_bytes
from modules.reporting.pdf_export import generate_safety_audit_pdf

class TestReportingModule(unittest.TestCase):
    def setUp(self):
        self.sample_incidents = [
            {
                "incident_id": "INC-TEST-101",
                "timestamp": "2026-11-04 10:30:00",
                "category": "PPE violation",
                "severity": "CRITICAL",
                "violation_type": "Missing Helmet & Vest",
                "confidence": 0.94,
                "location_zone": "Turbine Hall",
                "worker_id": "WORKER-03",
                "status": "OPEN",
                "description": "Worker entered high hazard area without required gear",
                "preventive_action": "Conduct emergency stand-down"
            }
        ]

    def test_csv_export(self):
        csv_bytes = export_incidents_to_csv_bytes(self.sample_incidents)
        self.assertIsInstance(csv_bytes, bytes)
        self.assertIn(b"INC-TEST-101", csv_bytes)
        self.assertIn(b"CRITICAL", csv_bytes)

    def test_pdf_export(self):
        pdf_bytes, path = generate_safety_audit_pdf(self.sample_incidents, save_to_disk=False)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 1000)
        # Check PDF magic header
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

if __name__ == "__main__":
    unittest.main()
