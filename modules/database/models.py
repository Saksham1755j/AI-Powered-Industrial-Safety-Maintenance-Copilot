"""
Database Data Models and Schema Definitions

Three concepts kept STRICTLY separate (never conflate them):
  - confidence        : detection model certainty (float 0-1)
  - severity          : incident safety severity (CRITICAL/HIGH/MEDIUM/LOW/NEEDS_REVIEW/NONE)
  - maintenance_risk  : equipment failure risk label (CRITICAL/WARNING/SATISFACTORY/NORMAL)
"""

from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, Any

# Valid safety severity values — ordered from most to least severe.
VALID_SAFETY_SEVERITIES = frozenset(
    ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NEEDS_REVIEW", "NONE"]
)


@dataclass
class Incident:
    incident_id: str
    timestamp: str
    category: str
    severity: str                           # safety hazard level (enum above)
    violation_type: str
    confidence: float                       # YOLO model detection confidence (0-1)
    evidence_path: str
    description: str
    preventive_action: str
    status: str = "OPEN"
    location_zone: str = "Main Assembly Floor"
    worker_id: Optional[str] = "WORKER-01"
    # maintenance_risk is a SEPARATE field — never copied into severity.
    # It reflects ISO 10816-1 / RUL-based equipment health (not personnel safety).
    maintenance_risk: Optional[str] = None

    def __post_init__(self):
        """Validate severity label to catch accidental mis-mappings early."""
        if self.severity not in VALID_SAFETY_SEVERITIES:
            raise ValueError(
                f"Invalid safety severity '{self.severity}'. "
                f"Valid values: {sorted(VALID_SAFETY_SEVERITIES)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
