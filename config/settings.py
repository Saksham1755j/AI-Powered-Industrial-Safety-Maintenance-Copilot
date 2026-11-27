"""
System Configuration & Settings
AI-Powered Industrial Safety & Maintenance Copilot
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Database configuration
DATABASE_PATH = os.path.join(BASE_DIR, "data", "incidents.db")

# Model Paths
YOLO_BASE_MODEL = os.path.join(BASE_DIR, "yolov8n.pt")
YOLO_PPE_MODEL = os.path.join(BASE_DIR, "models", "weights", "ppe_yolov8n.pt")
# Qualcomm PPE-Detection float ONNX release. The expected flat path is kept for
# a direct download; this checkout contains the official release bundle whose
# external tensor data lives beside gear_guard_net.onnx.
QUALCOMM_PPE_MODEL = os.path.join(BASE_DIR, "models", "weights", "qualcomm_ppe_detection.onnx")
QUALCOMM_PPE_BUNDLED_MODEL = os.path.join(
    BASE_DIR, "models", "weights", "gear_guard_net-onnx-float", "gear_guard_net.onnx"
)
# A fine-tuned candidate is never selected merely because it exists. The
# explicit promotion tool creates this manifest only after evaluation passes.
PPE_RELEASE_MANIFEST = os.path.join(BASE_DIR, "models", "weights", "ppe_model_release.json")
CLASSIFIER_MODEL_PATH = os.path.join(BASE_DIR, "models", "weights", "mobilenet_equipment.pt")
PLACE_CLASSIFIER_MODEL_PATH = os.path.join(BASE_DIR, "models", "weights", "place_classifier.pt")
NLP_MODEL_PATH = os.path.join(BASE_DIR, "models", "weights", "incident_classifier.pt")

# Detection Thresholds
DEFAULT_CONFIDENCE_THRESHOLD = 0.35
DEFAULT_IOU_THRESHOLD = 0.45
PPE_CLASSES = [
    "helmet", "no_helmet", "vest", "no_vest",
    "mask", "no_mask", "goggles", "no_goggles",
    "glove", "no_glove", "shoes", "no_shoes"
]

# Canonical names used by the association layer. Fine-tuning data frequently
# uses plural labels (gloves/boots) while the legacy checkpoint uses singular
# labels (glove/shoes); aliases are normalised at inference time.
PPE_CLASS_ALIASES = {
    "hardhat": "helmet",
    "no_hardhat": "no_helmet",
    "gloves": "glove",
    "no_gloves": "no_glove",
    "no_goggle": "no_goggles",
    "boots": "shoes",
    "no_boots": "no_shoes",
}

# File Upload Limits
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_FILE_SIZE_MB = 100

# Directories
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
EVIDENCE_DIR = os.path.join(BASE_DIR, "data", "evidence")
SAMPLE_IMAGES_DIR = os.path.join(BASE_DIR, "data", "sample_images")
SAMPLE_VIDEOS_DIR = os.path.join(BASE_DIR, "data", "sample_videos")
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")

# Ensure required directories exist
for directory in [REPORTS_DIR, EVIDENCE_DIR, SAMPLE_IMAGES_DIR, SAMPLE_VIDEOS_DIR, KNOWLEDGE_BASE_DIR]:
    os.makedirs(directory, exist_ok=True)

# =============================================================================
# SEVERITY CLASSIFICATION CONFIGURATION
# Three independent concepts — never conflate them:
#   1. detection_confidence : model certainty about a detected object (0–1 float)
#   2. incident_severity    : how serious the safety situation is (enum string)
#   3. maintenance_risk     : equipment failure probability (ISO / RUL-based string)
# =============================================================================

# Minimum detection confidence required before an incident is logged.
# Below this threshold the result is tagged NEEDS_REVIEW, never CRITICAL.
SEVERITY_MIN_CONFIDENCE_THRESHOLD = 0.40

# PPE items that constitute a primary (high-importance) hazard when missing.
# Missing any of these alone → HIGH; combined with another primary item → CRITICAL
# only when confidence is also high.
# NOTE: "hardhat" is an alias for "helmet" used in some detection models.
PRIMARY_PPE_ITEMS = {"helmet", "hardhat"}

# PPE items whose absence alone is a MEDIUM violation (significant but not
# immediately life-threatening in a standard zone).
SECONDARY_PPE_ITEMS = {"vest", "mask"}

# PPE items whose absence is a LOW violation (accessory/ancillary equipment).
TERTIARY_PPE_ITEMS = {"goggles", "glove", "shoes"}

# Confidence thresholds that gate severity escalation.
# A violation is NOT escalated beyond LOW if confidence is below the HIGH gate.
SEVERITY_HIGH_CONFIDENCE_GATE = 0.60   # required for HIGH
SEVERITY_CRITICAL_CONFIDENCE_GATE = 0.65  # required for CRITICAL

# Keywords in violation_type or description that indicate an imminent/fire hazard
# and warrant an unconditional CRITICAL classification regardless of PPE count.
CRITICAL_HAZARD_KEYWORDS = [
    "fire", "flame", "smoke", "explosion", "blast", "chemical spill",
    "electrocution", "arc flash", "confined space", "fall from height",
    "entrapment", "crush", "amputation", "emergency"
]

# Keywords identifying high-hazard operational zones where falling objects
# or heavy equipment make multiple PPE violations life-threatening (CRITICAL).
HIGH_HAZARD_ZONE_KEYWORDS = [
    "crane", "overhead", "high hazard", "danger", "heavy machinery",
    "turbine", "chemical", "pit", "rigging", "high voltage", "blast", "excavation"
]

# SEVERITY LABEL DEFINITIONS (for documentation / UI tooltips)
SEVERITY_DEFINITIONS = {
    "CRITICAL": "Imminent or life-threatening hazard requiring immediate emergency response.",
    "HIGH": "Significant hazard requiring prompt supervisory intervention.",
    "MEDIUM": "Non-immediate safety violation requiring corrective action.",
    "LOW": "Minor observation; no immediate safety threat.",
    "NEEDS_REVIEW": "Detection confidence too low to classify reliably; manual review required.",
    "NONE": "Fully compliant; no violation detected.",
}

# Valid safety severity values (ordered from most to least severe)
VALID_SAFETY_SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NEEDS_REVIEW", "NONE"]

# Maintenance-specific risk labels (ISO 10816-1 / RUL based) — these must NEVER
# be mapped to incident_severity in the safety database.
VALID_MAINTENANCE_SEVERITIES = ["CRITICAL", "WARNING", "SATISFACTORY", "NORMAL"]
