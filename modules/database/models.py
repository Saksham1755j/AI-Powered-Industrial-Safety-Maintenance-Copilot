"""
Database Data Models and Schema Definitions
"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

@dataclass
class Incident:
    incident_id: str
    timestamp: str
    category: str
    severity: str
    violation_type: str
    confidence: float
    evidence_path: str
    description: str
    preventive_action: str
    status: str = "OPEN"
    location_zone: str = "Main Assembly Floor"
    worker_id: Optional[str] = "WORKER-01"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
