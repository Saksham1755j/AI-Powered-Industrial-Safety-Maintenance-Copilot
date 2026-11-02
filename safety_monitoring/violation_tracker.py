"""
Industrial Safety Compliance & Violation Tracking Engine
Monitors real-time compliance events, manages debounce/hysteresis to prevent duplicate alerts,
and persists audit logs for regulatory OSHA compliance reporting.
"""

import os
import time
import datetime
import pandas as pd
from typing import Dict, List, Any, Optional

class SafetyViolationTracker:
    def __init__(self, log_path: str = "data/audit_logs.csv"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self.active_violations: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []
        self.total_frames_analyzed: int = 0
        self.total_person_detections: int = 0
        self.total_violations_logged: int = 0
        self._ensure_log_file()

    def _ensure_log_file(self):
        """Ensures the CSV audit log file has appropriate schema header."""
        if not os.path.exists(self.log_path):
            df = pd.DataFrame(columns=[
                "incident_id",
                "timestamp",
                "location_zone",
                "violation_type",
                "severity",
                "worker_id",
                "confidence",
                "details",
                "status"
            ])
            df.to_csv(self.log_path, index=False)
        else:
            try:
                df = pd.read_csv(self.log_path)
                self.history = df.to_dict(orient="records")
                self.total_violations_logged = len(self.history)
            except Exception:
                self.history = []

    def record_frame_event(
        self,
        frame_detections: List[Dict[str, Any]],
        zone_name: str = "Plant Area A (Primary Assembly)",
        worker_id_prefix: str = "OP"
    ) -> List[Dict[str, Any]]:
        """
        Processes frame detections, tracks violations, and logs newly triggered incidents.
        """
        self.total_frames_analyzed += 1
        new_incidents = []
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        persons = [d for d in frame_detections if d.get("category") == "person"]
        self.total_person_detections += len(persons)

        for idx, person in enumerate(persons):
            missing_gear = person.get("missing_ppe", [])
            worker_id = f"{worker_id_prefix}-{idx + 1:02d}"

            if missing_gear:
                # Severity determination
                if "hardhat" in missing_gear and "vest" in missing_gear:
                    severity = "CRITICAL"
                elif "hardhat" in missing_gear:
                    severity = "HIGH"
                elif "vest" in missing_gear:
                    severity = "MEDIUM"
                else:
                    severity = "LOW"

                violation_type = f"Missing: {', '.join(missing_gear).upper()}"
                incident_key = f"{zone_name}_{worker_id}_{violation_type}"

                # Debounce: avoid duplicate spamming if logged within the last 15 seconds
                now_ts = time.time()
                last_logged = self.active_violations.get(incident_key, {}).get("timestamp_ts", 0)

                if now_ts - last_logged > 15.0:
                    incident_id = f"INC-{int(now_ts)}-{len(self.history) + 1:03d}"
                    incident = {
                        "incident_id": incident_id,
                        "timestamp": current_time,
                        "location_zone": zone_name,
                        "violation_type": violation_type,
                        "severity": severity,
                        "worker_id": worker_id,
                        "confidence": round(person.get("confidence", 0.85), 3),
                        "details": f"Missing gear detected: {', '.join(missing_gear)}. Area requires full compliance.",
                        "status": "OPEN",
                        "timestamp_ts": now_ts
                    }
                    self.active_violations[incident_key] = incident
                    self.history.append(incident)
                    new_incidents.append(incident)
                    self.total_violations_logged += 1
                    self._append_to_csv(incident)

        return new_incidents

    def _append_to_csv(self, incident: Dict[str, Any]):
        """Appends single record to the disk CSV."""
        record_to_save = {k: v for k, v in incident.items() if k != "timestamp_ts"}
        df = pd.DataFrame([record_to_save])
        df.to_csv(self.log_path, mode="a", header=False, index=False)

    def get_compliance_metrics(self) -> Dict[str, Any]:
        """Calculates real-time plant safety metrics."""
        total_p = max(1, self.total_person_detections)
        compliant_count = max(0, total_p - self.total_violations_logged)
        compliance_rate = (compliant_count / total_p) * 100.0
        compliance_rate = max(0.0, min(100.0, compliance_rate))

        # Severity breakdown
        severities = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for inc in self.history:
            s = inc.get("severity", "LOW")
            severities[s] = severities.get(s, 0) + 1

        return {
            "total_frames": self.total_frames_analyzed,
            "total_persons_observed": self.total_person_detections,
            "total_violations": len(self.history),
            "compliance_rate": round(compliance_rate, 1),
            "severity_breakdown": severities,
            "recent_incidents": self.history[-10:] if self.history else []
        }

    def clear_history(self):
        """Resets the history and re-initializes CSV."""
        self.history = []
        self.active_violations = {}
        self.total_person_detections = 0
        self.total_violations_logged = 0
        self.total_frames_analyzed = 0
        if os.path.exists(self.log_path):
            os.remove(self.log_path)
        self._ensure_log_file()
