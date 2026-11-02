"""
Computer Vision Object Detection Module
Implements dual YOLOv8 inference for Workers and Industrial PPE items.
"""

import os
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO
from config.settings import (
    YOLO_BASE_MODEL,
    YOLO_PPE_MODEL,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD
)

class ObjectDetector:
    def __init__(
        self,
        base_weights: str = YOLO_BASE_MODEL,
        ppe_weights: str = YOLO_PPE_MODEL,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # Load models
        self.base_model = self._load_model(base_weights)
        self.ppe_model = self._load_model(ppe_weights)

        # Inspect and cache class names
        self.base_classes = self.base_model.names if hasattr(self.base_model, "names") else {}
        self.ppe_classes = self.ppe_model.names if hasattr(self.ppe_model, "names") else {}

    def _load_model(self, path: str) -> YOLO:
        """Loads a YOLO model from local path or fallback."""
        if os.path.exists(path):
            return YOLO(path)
        # Fallback to yolov8n if path does not exist
        return YOLO("yolov8n.pt")

    def detect_objects(
        self,
        image_input: Any,
        conf: Optional[float] = None,
        iou: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Runs dual inference:
        1. Person detection using base YOLO (COCO class 0)
        2. Protective gear detection using dedicated PPE YOLO
        """
        conf = conf or self.conf_threshold
        iou = iou or self.iou_threshold

        # Normalize image to BGR numpy array
        if isinstance(image_input, Image.Image):
            rgb_arr = np.array(image_input.convert("RGB"))
            bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            bgr = image_input.copy()
        elif isinstance(image_input, str) and os.path.exists(image_input):
            bgr = cv2.imread(image_input)
        else:
            raise ValueError("Unsupported image input format.")

        # 1. Base inference (Person class)
        person_results = self.base_model.predict(
            source=bgr,
            conf=conf,
            iou=iou,
            classes=[0],  # Person in COCO
            verbose=False
        )

        detected_persons = []
        if person_results and len(person_results[0].boxes) > 0:
            for box in person_results[0].boxes:
                xyxy = [int(x) for x in box.xyxy[0].cpu().numpy().tolist()]
                score = float(box.conf[0].cpu().numpy())
                detected_persons.append({
                    "bbox": xyxy,
                    "confidence": round(score, 3),
                    "class_name": "person"
                })

        # 2. PPE inference
        ppe_results = self.ppe_model.predict(
            source=bgr,
            conf=conf,
            iou=iou,
            verbose=False
        )

        detected_ppe = []
        if ppe_results and len(ppe_results[0].boxes) > 0:
            names = self.ppe_classes
            for box in ppe_results[0].boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = names.get(cls_id, f"class_{cls_id}")
                xyxy = [int(x) for x in box.xyxy[0].cpu().numpy().tolist()]
                score = float(box.conf[0].cpu().numpy())

                detected_ppe.append({
                    "bbox": xyxy,
                    "confidence": round(score, 3),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "is_violation_label": cls_name.startswith("no_")
                })

        return {
            "image_bgr": bgr,
            "image_shape": bgr.shape,
            "persons": detected_persons,
            "ppe_items": detected_ppe,
            "total_persons": len(detected_persons),
            "total_ppe": len(detected_ppe)
        }
