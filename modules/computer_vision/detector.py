"""
Computer Vision Object Detection Module
Supports YOLOv8 PPE detection and Qualcomm PPE-Detection via ONNX Runtime.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO
from config.settings import (
    YOLO_BASE_MODEL,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    PPE_CLASS_ALIASES,
)
from .model_registry import resolve_active_ppe_model
from .qualcomm_ppe_detector import QualcommPPEDetector


class ObjectDetector:
    def __init__(
        self,
        base_weights: str = YOLO_BASE_MODEL,
        ppe_weights: Optional[str] = None,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.base_model = self._load_model(base_weights)

        # Resolve active PPE model (manifest approval, explicit weights, or default)
        active_path = None
        if ppe_weights:
            active_path = ppe_weights
        else:
            try:
                active_path = resolve_active_ppe_model()
            except Exception:
                pass

        # Check if active model is a PyTorch YOLO (.pt) or ONNX (.onnx)
        if active_path and str(active_path).endswith(".pt") and os.path.isfile(active_path):
            self.yolo_ppe = self._load_model(str(active_path))
            self.ppe_classes = self.yolo_ppe.names
            self.ppe_engine = "YOLOv8 PPE Detection (Trained)"
            self.ppe_runtime = "PyTorch / Ultralytics"
            self.ppe_detector = None
            self.ppe_model = self.yolo_ppe
        else:
            self.yolo_ppe = None
            self.ppe_detector = QualcommPPEDetector(
                model_path=active_path if (active_path and str(active_path).endswith(".onnx")) else None,
                confidence_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
            self.ppe_classes = self.ppe_detector.names
            self.ppe_engine = "Qualcomm PPE-Detection"
            self.ppe_runtime = "ONNX Runtime"
            self.ppe_model = self.ppe_detector

        # Inspect and cache class names
        self.base_classes = self.base_model.names if hasattr(self.base_model, "names") else {}

    def assessable_ppe_items(self) -> List[str]:
        """Return PPE items the active model can observe (both positive and negative)."""
        items = set()
        for label in self.ppe_classes.values():
            normalised = str(label).strip().lower().replace("-", "_").replace(" ", "_")
            normalised = PPE_CLASS_ALIASES.get(normalised, normalised)
            clean_name = normalised[3:] if normalised.startswith("no_") else normalised
            if clean_name not in ["person", "forklift"]:
                items.add(clean_name)
        return sorted(items)

    def _load_model(self, path: str) -> YOLO:
        """Loads the requested model artifact without changing its class semantics."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required YOLO model artifact was not found: {path}")
        return YOLO(path)

    def detect_objects(
        self,
        image_input: Any,
        conf: Optional[float] = None,
        iou: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Runs dual inference:
        1. Person detection using base YOLO (COCO class 0)
        2. PPE detection using active neural engine (YOLOv8 or Qualcomm ONNX)
        """
        conf = self.conf_threshold if conf is None else conf
        iou = self.iou_threshold if iou is None else iou
        if not 0.0 < conf <= 1.0:
            raise ValueError("conf must be in the range (0, 1]")
        if not 0.0 < iou <= 1.0:
            raise ValueError("iou must be in the range (0, 1]")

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

        # 2. PPE Detection Inference
        detected_ppe = []
        inference_ms = 0.0

        # Handle mock/fake detector in unit tests or when Qualcomm is active
        if hasattr(self, "ppe_detector") and self.ppe_detector is not None:
            detected_ppe = self.ppe_detector.detect(bgr, confidence=conf, iou=iou)
            for item in detected_ppe:
                if "is_violation_label" not in item:
                    item["is_violation_label"] = False
            inference_ms = getattr(self.ppe_detector, "last_inference_ms", 1.0)
            engine_name = getattr(self, "ppe_engine", "Qualcomm PPE-Detection")
            runtime_name = getattr(self, "ppe_runtime", "ONNX Runtime")
        elif hasattr(self, "yolo_ppe") and self.yolo_ppe is not None:
            t0 = time.perf_counter()
            ppe_preds = self.yolo_ppe.predict(
                source=bgr,
                conf=conf,
                iou=iou,
                verbose=False
            )
            inference_ms = (time.perf_counter() - t0) * 1000

            if ppe_preds and len(ppe_preds[0].boxes) > 0:
                for box in ppe_preds[0].boxes:
                    xyxy = [int(x) for x in box.xyxy[0].cpu().numpy().tolist()]
                    score = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = self.ppe_classes.get(cls_id, str(cls_id))

                    if cls_name.lower() in ["person", "forklift"]:
                        continue

                    is_bad = cls_name.startswith("no_")
                    detected_ppe.append({
                        "bbox": xyxy,
                        "confidence": round(score, 3),
                        "class_name": cls_name,
                        "is_violation_label": is_bad
                    })
            engine_name = getattr(self, "ppe_engine", "YOLOv8 PPE Detection (Trained)")
            runtime_name = getattr(self, "ppe_runtime", "PyTorch / Ultralytics")
        else:
            engine_name = "Unknown PPE Engine"
            runtime_name = "Unknown Runtime"

        return {
            "image_bgr": bgr,
            "image_shape": bgr.shape,
            "persons": detected_persons,
            "ppe_items": detected_ppe,
            "ppe_model_classes": list(self.ppe_classes.values()) if hasattr(self, "ppe_classes") else [],
            "total_persons": len(detected_persons),
            "total_ppe": len(detected_ppe),
            "ppe_engine": engine_name,
            "ppe_runtime": runtime_name,
            "ppe_inference_ms": round(inference_ms, 1),
        }
