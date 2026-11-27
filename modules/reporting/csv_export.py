"""
CSV Export Module for Incident Logs
"""

import io
from typing import List, Dict, Any
import pandas as pd

def export_incidents_to_csv_bytes(incidents: List[Dict[str, Any]]) -> bytes:
    """Converts incident dictionaries to in-memory UTF-8 CSV bytes."""
    if not incidents:
        df = pd.DataFrame(columns=[
            "incident_id", "timestamp", "category", "severity", "violation_type",
            "confidence", "location_zone", "worker_id", "status", "description", "preventive_action"
        ])
    else:
        df = pd.DataFrame(incidents)

    buffer = io.BytesIO()
    df.to_csv(buffer, index=False, encoding="utf-8")
    return buffer.getvalue()
