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
CLASSIFIER_MODEL_PATH = os.path.join(BASE_DIR, "models", "weights", "mobilenet_equipment.pt")
NLP_MODEL_PATH = os.path.join(BASE_DIR, "models", "weights", "incident_classifier.pt")

# Detection Thresholds
DEFAULT_CONFIDENCE_THRESHOLD = 0.35
DEFAULT_IOU_THRESHOLD = 0.45
PPE_CLASSES = [
    "helmet", "no_helmet", "vest", "no_vest",
    "mask", "no_mask", "goggles", "no_goggles",
    "glove", "no_glove", "shoes", "no_shoes"
]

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
