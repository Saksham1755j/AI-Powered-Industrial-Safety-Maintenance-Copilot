"""
General Helper Utilities for Computer Vision & Reporting
"""

import os
import time
import datetime
import uuid
import cv2
import numpy as np
from PIL import Image
from config.settings import EVIDENCE_DIR

def generate_incident_id(prefix: str = "INC") -> str:
    """Generates a human-readable unique incident ID with date."""
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    short_uuid = str(uuid.uuid4()).split("-")[0].upper()
    return f"{prefix}-{date_str}-{short_uuid}"

def save_evidence_image(image: np.ndarray, incident_id: str) -> str:
    """Saves a cropped or full evidence image to the evidence directory."""
    os.makedirs(EVIDENCE_DIR, exist_ok=True)
    filename = f"evidence_{incident_id}.jpg"
    filepath = os.path.join(EVIDENCE_DIR, filename)

    # Convert RGB to BGR if saving via cv2
    if len(image.shape) == 3 and image.shape[2] == 3:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(filepath, bgr)
    else:
        cv2.imwrite(filepath, image)

    return filepath

def compute_iou(box1, box2) -> float:
    """Computes Intersection over Union between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area

def format_timestamp(dt: Optional[datetime.datetime] = None) -> str:
    """Returns ISO format timestamp."""
    if dt is None:
        dt = datetime.datetime.now()
    return dt.strftime("%Y-%m-%d %H:%M:%S")
