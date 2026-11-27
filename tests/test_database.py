"""
Unit Tests for Database Module
"""

import os
import unittest
from modules.database.models import Incident
from modules.database.db_manager import DatabaseManager

class TestDatabaseModule(unittest.TestCase):
    def setUp(self):
        self.test_db = "data/test_incidents.db"
        self.db = DatabaseManager(db_path=self.test_db)
        self.db.clear_all()

    def tearDown(self):
        try:
            if os.path.exists(self.test_db):
                os.remove(self.test_db)
        except PermissionError:
            pass

    def test_insert_and_get_all(self):
        incident = Incident(
            incident_id="INC-TEST-001",
            timestamp="2026-11-03 10:00:00",
            category="PPE violation",
            severity="HIGH",
            violation_type="Missing Helmet",
            confidence=0.89,
            evidence_path="data/evidence/test.jpg",
            description="Worker detected without helmet in loading bay",
            preventive_action="Issue ANSI Z89.1 hardhat before entry",
            status="OPEN",
            location_zone="Loading Bay 01",
            worker_id="WORKER-09"
        )
        success = self.db.insert_incident(incident)
        self.assertTrue(success)

        all_incidents = self.db.get_all_incidents()
        self.assertEqual(len(all_incidents), 1)
        self.assertEqual(all_incidents[0]["incident_id"], "INC-TEST-001")
        self.assertEqual(all_incidents[0]["severity"], "HIGH")

    def test_filter_and_stats(self):
        inc1 = Incident(
            incident_id="INC-1",
            timestamp="2026-11-01 09:00:00",
            category="PPE violation",
            severity="CRITICAL",
            violation_type="No Helmet & Vest",
            confidence=0.95,
            evidence_path="",
            description="Severe violation",
            preventive_action="Stop work"
        )
        inc2 = Incident(
            incident_id="INC-2",
            timestamp="2026-11-02 14:00:00",
            category="Equipment concern",
            severity="LOW",
            violation_type="Minor Vibration",
            confidence=0.75,
            evidence_path="",
            description="Pump sound slightly high",
            preventive_action="Monitor"
        )
        self.db.insert_incident(inc1)
        self.db.insert_incident(inc2)

        # Filter by severity
        crit_only = self.db.filter_incidents(severity="CRITICAL")
        self.assertEqual(len(crit_only), 1)
        self.assertEqual(crit_only[0]["incident_id"], "INC-1")

        # Filter by search_query matching location_zone
        inc_zone = Incident(
            incident_id="INC-ZONE-01",
            timestamp="2026-11-03 16:00:00",
            category="PPE violation",
            severity="MEDIUM",
            violation_type="No Mask",
            confidence=0.88,
            evidence_path="",
            description="Inspection record",
            preventive_action="Provide mask",
            location_zone="Paint Spray Booth 04",
            worker_id="WORKER-44"
        )
        self.db.insert_incident(inc_zone)
        zone_results = self.db.filter_incidents(search_query="Paint Spray")
        self.assertEqual(len(zone_results), 1)
        self.assertEqual(zone_results[0]["incident_id"], "INC-ZONE-01")

        # Stats
        stats = self.db.get_statistics()
        self.assertEqual(stats["total_incidents"], 3)
        self.assertEqual(stats["critical_incidents"], 1)

if __name__ == "__main__":
    unittest.main()
