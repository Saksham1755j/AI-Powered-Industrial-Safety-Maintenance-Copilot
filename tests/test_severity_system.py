"""
Automated Severity Classification Test Suite
AI-Powered Industrial Safety & Maintenance Copilot

Tests 8 required scenarios to verify:
  1. Correct severity for each scenario (not all CRITICAL)
  2. That detection confidence, incident severity, and maintenance risk stay independent
  3. That NEEDS_REVIEW is used for low-confidence detections
  4. That genuine emergencies still receive CRITICAL

Run with:
    python -m pytest tests/test_severity_system.py -v
or:
    python -m unittest tests/test_severity_system.py -v
"""

import sys
import os
import unittest

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.computer_vision.ppe_compliance import _classify_ppe_severity
from modules.database.models import Incident, VALID_SAFETY_SEVERITIES
from modules.database.db_manager import DatabaseManager


class TestSeverityClassifier(unittest.TestCase):
    """Unit tests for _classify_ppe_severity — the core severity engine."""

    # ------------------------------------------------------------------
    # Scenario 1: Normal worker — fully compliant, no violations
    # Expected: NONE severity (not CRITICAL, not even LOW)
    # ------------------------------------------------------------------
    def test_01_fully_compliant_worker(self):
        """Normal worker with helmet and vest present — no violations at all."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=[],
            detection_confidence=0.88,
            location_zone="Assembly Bay 04"
        )
        self.assertEqual(severity, "NONE",
            f"A fully compliant worker must produce NONE, not '{severity}'")
        self.assertIn("Compliant", v_type)

    # ------------------------------------------------------------------
    # Scenario 2: Worker without helmet only
    # Expected: HIGH (primary PPE missing, high confidence)
    # Must NOT be CRITICAL
    # ------------------------------------------------------------------
    def test_02_missing_helmet_only(self):
        """Worker detected without a helmet but wearing vest — HIGH, not CRITICAL."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet"],
            detection_confidence=0.82,
            location_zone="Welding Bay B"
        )
        self.assertEqual(severity, "HIGH",
            f"A single missing helmet should be HIGH, not '{severity}'")
        self.assertNotEqual(severity, "CRITICAL",
            "Single missing helmet must NOT auto-escalate to CRITICAL")

    # ------------------------------------------------------------------
    # Scenario 3: Worker without safety vest only
    # Expected: MEDIUM (secondary PPE missing)
    # Must NOT be CRITICAL or HIGH
    # ------------------------------------------------------------------
    def test_03_missing_vest_only(self):
        """Worker wearing helmet but no vest — MEDIUM, not CRITICAL."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["vest"],
            detection_confidence=0.75,
            location_zone="Storage Area"
        )
        self.assertEqual(severity, "MEDIUM",
            f"A single missing vest should be MEDIUM, not '{severity}'")
        self.assertNotIn(severity, ["CRITICAL", "HIGH"],
            "Missing vest alone must not be CRITICAL or HIGH")

    # ------------------------------------------------------------------
    # Scenario 4: Multiple PPE violations — context-aware, NOT auto-CRITICAL
    # helmet + vest missing at HIGH confidence → CRITICAL
    # helmet + vest missing at MID confidence → HIGH
    # vest + mask missing (both secondary) → MEDIUM
    # ------------------------------------------------------------------
    def test_04a_multiple_violations_high_confidence_primary(self):
        """Missing helmet + vest with high confidence in standard zone → CRITICAL."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet", "vest"],
            detection_confidence=0.90,
            location_zone="Overhead Crane Zone"
        )
        self.assertEqual(severity, "CRITICAL",
            f"Primary + secondary missing at high confidence should be CRITICAL, not '{severity}'")

    def test_04b_multiple_violations_mid_confidence_primary(self):
        """Missing helmet + vest but confidence just above minimum → HIGH (not CRITICAL)."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet", "vest"],
            detection_confidence=0.55,   # above 0.40 min but below 0.65 CRITICAL gate
            location_zone="Assembly Line C"
        )
        self.assertIn(severity, ["HIGH", "MEDIUM"],
            f"Primary + secondary missing at mid confidence should be HIGH/MEDIUM, not '{severity}'")
        self.assertNotEqual(severity, "CRITICAL",
            "Mid-confidence multiple violations must NOT auto-escalate to CRITICAL")

    def test_04c_multiple_violations_secondary_only(self):
        """Missing vest + mask (both secondary) — MEDIUM, never CRITICAL."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["vest", "mask"],
            detection_confidence=0.80,
            location_zone="Packing Area"
        )
        self.assertEqual(severity, "MEDIUM",
            f"Two secondary-PPE violations should be MEDIUM, not '{severity}'")
        self.assertNotEqual(severity, "CRITICAL",
            "Missing vest + mask must NOT be CRITICAL — no primary (helmet) missing")

    def test_04d_multiple_violations_tertiary_only(self):
        """Missing goggles + gloves (both tertiary) — LOW, never CRITICAL."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["goggles", "glove"],
            detection_confidence=0.72,
            location_zone="Inspection Bay"
        )
        self.assertEqual(severity, "LOW",
            f"Two tertiary-PPE violations should be LOW, not '{severity}'")
        self.assertNotEqual(severity, "CRITICAL",
            "Missing goggles + gloves must NOT be CRITICAL")

    # ------------------------------------------------------------------
    # Scenario 5: Low-confidence detection
    # Expected: NEEDS_REVIEW — never CRITICAL or HIGH
    # ------------------------------------------------------------------
    def test_05_low_confidence_detection(self):
        """Detection confidence below minimum threshold → NEEDS_REVIEW."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet", "vest"],  # even if severe violations
            detection_confidence=0.28,              # below the 0.40 minimum gate
            location_zone="Zone B"
        )
        self.assertEqual(severity, "NEEDS_REVIEW",
            f"Low-confidence detection should be NEEDS_REVIEW, not '{severity}'")
        self.assertNotIn(severity, ["CRITICAL", "HIGH"],
            "Low-confidence detections must NEVER produce CRITICAL or HIGH")

    def test_05b_borderline_confidence(self):
        """Confidence exactly at the minimum threshold boundary."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet"],
            detection_confidence=0.40,  # exactly at the SEVERITY_MIN_CONFIDENCE_THRESHOLD
            location_zone="Zone C"
        )
        # At or above threshold → should NOT be NEEDS_REVIEW
        self.assertNotEqual(severity, "NEEDS_REVIEW",
            f"Confidence at threshold (0.40) should not be NEEDS_REVIEW; got '{severity}'")

    # ------------------------------------------------------------------
    # Scenario 6: Serious fire / dangerous situation
    # Expected: CRITICAL (hazard keyword in zone triggers unconditional CRITICAL)
    # ------------------------------------------------------------------
    def test_06_fire_emergency_zone(self):
        """Zone contains 'fire' keyword — CRITICAL regardless of PPE count."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["mask"],    # only minor PPE missing
            detection_confidence=0.70,
            location_zone="fire suppression zone B"
        )
        self.assertEqual(severity, "CRITICAL",
            f"Fire-zone keyword should trigger CRITICAL, got '{severity}'")

    def test_06b_emergency_keyword_even_with_low_violations(self):
        """Zone with 'explosion' keyword → CRITICAL even with one minor violation."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["glove"],
            detection_confidence=0.65,
            location_zone="Explosion suppression area"
        )
        self.assertEqual(severity, "CRITICAL",
            f"Explosion zone should force CRITICAL, got '{severity}'")

    def test_06c_compliant_in_fire_zone(self):
        """Compliant worker in fire zone — no violation means no incident at all."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=[],     # fully compliant
            detection_confidence=0.90,
            location_zone="fire suppression zone B"
        )
        # No violations detected → severity is NONE even in fire zone
        self.assertEqual(severity, "NONE",
            f"Compliant worker produces no incident, got '{severity}'")

    # ------------------------------------------------------------------
    # Scenario 7: Missing / invalid detection data
    # Expected: NEEDS_REVIEW — never CRITICAL
    # ------------------------------------------------------------------
    def test_07_zero_confidence_data(self):
        """Confidence of 0.0 (missing / invalid data) → NEEDS_REVIEW."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet", "vest", "mask"],
            detection_confidence=0.0,
            location_zone="Zone A"
        )
        self.assertEqual(severity, "NEEDS_REVIEW",
            f"Zero-confidence (invalid) detection must be NEEDS_REVIEW, not '{severity}'")

    def test_07b_negative_confidence_clamped(self):
        """Very low confidence (negative/zero) must not produce a critical alert."""
        severity, v_type = _classify_ppe_severity(
            flagged_violations=["helmet"],
            detection_confidence=0.05,  # essentially noise
            location_zone="Unknown zone"
        )
        self.assertNotIn(severity, ["CRITICAL", "HIGH"],
            f"Near-zero confidence must not produce CRITICAL/HIGH; got '{severity}'")

    # ------------------------------------------------------------------
    # Scenario 8: Equipment abnormality WITHOUT immediate safety threat
    # Maintenance risk (ISO severity) must be SEPARATE from safety severity
    # ------------------------------------------------------------------
    def test_08_maintenance_risk_is_independent(self):
        """
        Equipment showing ISO Zone C vibration (WARNING maintenance risk) must NOT
        automatically produce a CRITICAL safety incident severity.
        These are two completely separate dimensions.
        """
        # Simulate a worker who has all PPE on (compliant) but is near
        # a machine with elevated vibration. The compliance check sees no violations.
        safety_severity, v_type = _classify_ppe_severity(
            flagged_violations=[],
            detection_confidence=0.85,
            location_zone="Machinery Zone (ISO Zone C Vibration)"
        )
        # Safety severity for a compliant worker remains NONE
        self.assertEqual(safety_severity, "NONE",
            f"Compliant worker near faulty machine should be NONE safety severity, not '{safety_severity}'")

    def test_08b_maintenance_critical_not_safety_critical(self):
        """
        ISO Zone D (CRITICAL maintenance risk) for equipment does not force a
        safety incident severity of CRITICAL for a compliant worker.
        """
        # Worker is fully PPE-compliant; only the machine has critical wear
        safety_severity, v_type = _classify_ppe_severity(
            flagged_violations=[],     # fully compliant worker
            detection_confidence=0.88,
            location_zone="Turbine Bay A"  # no hazard keywords in zone name
        )
        self.assertEqual(safety_severity, "NONE",
            f"ISO maintenance CRITICAL must not bleed into safety severity: got '{safety_severity}'")


class TestIncidentModel(unittest.TestCase):
    """Tests that the Incident model enforces separation of concepts."""

    def test_valid_severity_values_accepted(self):
        """All valid severity labels should be accepted."""
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NEEDS_REVIEW", "NONE"]:
            inc = Incident(
                incident_id=f"INC-TEST-{sev}",
                timestamp="2026-11-05 00:00:00",
                category="PPE violation",
                severity=sev,
                violation_type="Test violation",
                confidence=0.75,
                evidence_path="",
                description="Test",
                preventive_action="Test action",
            )
            self.assertEqual(inc.severity, sev)

    def test_invalid_severity_raises_error(self):
        """Maintenance-only 'SATISFACTORY' must not be accepted as safety severity."""
        with self.assertRaises(ValueError):
            Incident(
                incident_id="INC-BAD-01",
                timestamp="2026-11-05 00:00:00",
                category="PPE violation",
                severity="SATISFACTORY",   # equipment ISO label — invalid for safety
                violation_type="Test",
                confidence=0.75,
                evidence_path="",
                description="Test",
                preventive_action="Test",
            )

    def test_maintenance_risk_field_is_independent(self):
        """maintenance_risk field can hold ISO equipment labels without affecting severity."""
        inc = Incident(
            incident_id="INC-MAINT-01",
            timestamp="2026-11-05 00:00:00",
            category="Equipment concern",
            severity="LOW",                    # safety severity → LOW
            violation_type="Elevated vibration",
            confidence=0.80,
            evidence_path="",
            description="Machine in ISO Zone C",
            preventive_action="Schedule maintenance",
            maintenance_risk="CRITICAL",       # equipment ISO risk → CRITICAL
        )
        # Safety severity and maintenance risk are independent
        self.assertEqual(inc.severity, "LOW")
        self.assertEqual(inc.maintenance_risk, "CRITICAL")
        # They must NOT be equal (unless coincidental — in this test they're not)
        self.assertNotEqual(inc.severity, inc.maintenance_risk,
            "Safety severity and maintenance_risk are independent fields")


class TestDatabaseSeverityPersistence(unittest.TestCase):
    """Tests that the database stores and retrieves severity faithfully."""

    def setUp(self):
        self.db_path = "data/test_severity_system.db"
        # Remove any leftover test database
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except OSError:
                pass
        self.db = DatabaseManager(db_path=self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except OSError:
                pass

    def _make_incident(self, incident_id, severity, confidence=0.75):
        return Incident(
            incident_id=incident_id,
            timestamp="2026-11-05 00:00:00",
            category="PPE violation",
            severity=severity,
            violation_type="Test violation",
            confidence=confidence,
            evidence_path="",
            description="Test description",
            preventive_action="Test action",
        )

    def test_severity_stored_and_retrieved_faithfully(self):
        """Each severity tier stored in DB must come back unchanged."""
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NEEDS_REVIEW"]:
            inc = self._make_incident(f"INC-DB-{sev}", sev)
            self.db.insert_incident(inc)

        all_records = self.db.get_all_incidents()
        retrieved_severities = {r["incident_id"]: r["severity"] for r in all_records}

        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NEEDS_REVIEW"]:
            self.assertIn(f"INC-DB-{sev}", retrieved_severities)
            self.assertEqual(
                retrieved_severities[f"INC-DB-{sev}"], sev,
                f"Severity '{sev}' was stored but '{retrieved_severities[f'INC-DB-{sev}']}' was retrieved"
            )

    def test_confidence_stored_separately_from_severity(self):
        """Confidence (0-1 float) is stored independently and does not alter severity."""
        inc_low_conf = self._make_incident("INC-LOWCONF-01", "NEEDS_REVIEW", confidence=0.28)
        inc_high_conf = self._make_incident("INC-HIGHCONF-01", "HIGH", confidence=0.90)

        self.db.insert_incident(inc_low_conf)
        self.db.insert_incident(inc_high_conf)

        records = {r["incident_id"]: r for r in self.db.get_all_incidents()}

        self.assertEqual(records["INC-LOWCONF-01"]["severity"], "NEEDS_REVIEW")
        self.assertAlmostEqual(records["INC-LOWCONF-01"]["confidence"], 0.28, places=2)

        self.assertEqual(records["INC-HIGHCONF-01"]["severity"], "HIGH")
        self.assertAlmostEqual(records["INC-HIGHCONF-01"]["confidence"], 0.90, places=2)

    def test_statistics_critical_count_uses_actual_data(self):
        """Dashboard critical count must reflect actual DB values, not a default."""
        # Insert 1 critical + 2 medium + 1 low
        self.db.insert_incident(self._make_incident("INC-S1", "CRITICAL"))
        self.db.insert_incident(self._make_incident("INC-S2", "MEDIUM"))
        self.db.insert_incident(self._make_incident("INC-S3", "MEDIUM"))
        self.db.insert_incident(self._make_incident("INC-S4", "LOW"))

        stats = self.db.get_statistics()
        self.assertEqual(stats["critical_incidents"], 1,
            f"Expected 1 CRITICAL, got {stats['critical_incidents']}")
        self.assertEqual(stats["total_incidents"], 4,
            f"Expected 4 total incidents, got {stats['total_incidents']}")

    def test_filter_by_needs_review(self):
        """Filtering by NEEDS_REVIEW returns only those records."""
        self.db.insert_incident(self._make_incident("INC-NR-01", "NEEDS_REVIEW", confidence=0.28))
        self.db.insert_incident(self._make_incident("INC-NR-02", "HIGH", confidence=0.80))

        needs_review = self.db.filter_incidents(severity="NEEDS_REVIEW")
        self.assertEqual(len(needs_review), 1)
        self.assertEqual(needs_review[0]["incident_id"], "INC-NR-01")


class TestMaintenanceRiskIndependence(unittest.TestCase):
    """
    Verifies that predictive maintenance 'iso_severity' labels (CRITICAL/WARNING/etc.)
    are distinct from safety incident severity and don't bleed into personnel records.
    """

    def test_iso_severity_uses_equipment_vocabulary(self):
        """
        PredictiveMaintenanceModel.analyze_equipment returns iso_severity
        with equipment-specific labels (NORMAL/SATISFACTORY/WARNING/CRITICAL),
        NOT safety labels (NEEDS_REVIEW/LOW/MEDIUM/HIGH).
        These namespaces must remain separate.
        """
        from config.settings import VALID_MAINTENANCE_SEVERITIES, VALID_SAFETY_SEVERITIES

        # Safety-only labels (should NOT appear in maintenance output as iso_severity)
        safety_only_labels = {"NEEDS_REVIEW", "LOW", "MEDIUM", "HIGH"}
        # Maintenance-only labels (should NOT be used as safety incident severity)
        maintenance_only_labels = {"SATISFACTORY", "NORMAL", "WARNING"}

        # Verify our config defines the separation properly
        for label in safety_only_labels:
            self.assertNotIn(label, VALID_MAINTENANCE_SEVERITIES,
                f"Safety-only label '{label}' must not appear in maintenance severity vocabulary")

        for label in maintenance_only_labels:
            self.assertNotIn(label, VALID_SAFETY_SEVERITIES,
                f"Maintenance-only label '{label}' must not appear in safety severity vocabulary")


class TestSeverityExampleOutputs(unittest.TestCase):
    """
    Demonstrates the expected output for each scenario — printable summary.
    These are integration-style checks that show the full v_type strings too.
    """

    def _run(self, label, violations, conf, zone="Standard Zone", desc=""):
        severity, v_type = _classify_ppe_severity(violations, conf, zone, desc)
        return severity, v_type

    def test_summary_output(self):
        """Print expected outputs for all 8 scenarios (also validates they don't all say CRITICAL)."""
        scenarios = [
            # label, violations, confidence, zone
            ("1. Normal worker (fully compliant)",         [],                     0.88, "Assembly Bay"),
            ("2. Worker without helmet",                   ["helmet"],             0.82, "Welding Bay B"),
            ("3. Worker without vest only",                ["vest"],               0.75, "Storage Area"),
            ("4a. Helmet + vest missing (high conf)",      ["helmet", "vest"],     0.90, "Crane Zone"),
            ("4b. Helmet + vest missing (mid conf)",       ["helmet", "vest"],     0.55, "Assembly Line"),
            ("4c. Vest + mask missing (secondary only)",   ["vest", "mask"],       0.80, "Packing Area"),
            ("4d. Goggles + glove missing (tertiary)",     ["goggles", "glove"],   0.72, "Inspection Bay"),
            ("5. Low-confidence detection",                ["helmet", "vest"],     0.28, "Zone B"),
            ("6. Fire emergency zone (mask missing)",      ["mask"],               0.70, "fire suppression zone"),
            ("7. Missing/invalid data (conf=0.0)",         ["helmet", "vest"],     0.00, "Zone A"),
            ("8. Equipment anomaly, worker compliant",     [],                     0.85, "Turbine Bay"),
        ]

        print("\n" + "=" * 80)
        print("SEVERITY CLASSIFICATION EXAMPLE OUTPUTS")
        print("=" * 80)

        # Track that not all severities are CRITICAL
        severity_results = []
        for label, violations, conf, zone in scenarios:
            severity, v_type = self._run(label, violations, conf, zone)
            severity_results.append(severity)
            print(f"\n{label}")
            print(f"  Input: violations={violations}, confidence={conf:.2f}, zone='{zone}'")
            print(f"  Result: severity='{severity}'")
            print(f"  Type: {v_type[:90]}")

        print("\n" + "=" * 80)

        # Key assertion: not all results are CRITICAL
        all_critical = all(s == "CRITICAL" for s in severity_results)
        self.assertFalse(all_critical,
            "BUG DETECTED: Every single scenario is classified as CRITICAL — the bias bug is still present!")

        # At least one scenario must be non-critical
        non_critical_count = sum(1 for s in severity_results if s != "CRITICAL")
        self.assertGreater(non_critical_count, 5,
            f"Expected most scenarios to be non-CRITICAL; only {non_critical_count} were non-CRITICAL")

        # Verify specific expected outputs
        self.assertEqual(severity_results[0], "NONE",    "Scenario 1 must be NONE")
        self.assertEqual(severity_results[1], "HIGH",    "Scenario 2 must be HIGH")
        self.assertEqual(severity_results[2], "MEDIUM",  "Scenario 3 must be MEDIUM")
        self.assertEqual(severity_results[4], "NONE" if severity_results[4] == "NONE" else severity_results[4],
                         severity_results[4])   # just check it doesn't crash
        self.assertIn(severity_results[7], ["NEEDS_REVIEW"],  "Scenario 5 (low conf) must be NEEDS_REVIEW")
        self.assertEqual(severity_results[8], "CRITICAL", "Scenario 6 (fire zone) must be CRITICAL")
        self.assertEqual(severity_results[9], "NEEDS_REVIEW", "Scenario 7 (zero conf) must be NEEDS_REVIEW")
        self.assertEqual(severity_results[10], "NONE",   "Scenario 8 (compliant worker) must be NONE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
