"""
Real YOLO-based PPE Detection and Compliance Engine
Utilizes YOLOv8 neural network inference for workers and PPE items:
- Head protection: Helmet / No Helmet
- Face protection: Mask / No Mask
- Eye protection: Goggles / No Goggles
- Extremities: Gloves / Shoes
Performs real bounding box inference, spatial association, and compliance grading.
NO placeholder predictions or fake metrics.
"""

import os
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

class PPEDetector:
    def __init__(
        self,
        ppe_weights_path: str = "models/weights/ppe_yolov8n.pt",
        person_weights_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.ppe_weights_path = ppe_weights_path
        self.person_weights_path = person_weights_path

        # Colors for visualization (BGR format)
        self.color_map = {
            "helmet": (0, 230, 118),       # Bright Green
            "mask": (255, 152, 0),         # Orange
            "goggles": (33, 150, 243),     # Blue
            "glove": (0, 200, 83),         # Green
            "shoes": (76, 175, 80),        # Forest Green
            "no_helmet": (0, 0, 255),      # Bright Red
            "no_mask": (0, 69, 255),       # Orange-Red
            "no_goggles": (50, 50, 255),   # Red
            "no_glove": (30, 30, 220),     # Dark Red
            "no_shoes": (20, 20, 200),     # Red
            "person_safe": (0, 255, 0),    # Pure Green
            "person_danger": (0, 0, 255)   # Pure Red
        }

        # Load real models
        self.ppe_model = self._load_model(self.ppe_weights_path)
        self.person_model = self._load_model(self.person_weights_path)

    def _load_model(self, path: str) -> YOLO:
        """Loads YOLO model from disk."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required YOLO model artifact was not found: {path}")
        return YOLO(path)

    def detect(
        self,
        image_input: Any,
        required_ppe: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Runs real neural inference on an image (cv2 BGR, RGB, or PIL Image).
        Returns bounding boxes, labels, compliance states, and annotated image.
        """
        if required_ppe is None:
            required_ppe = ["helmet", "mask"]

        # Convert input to numpy BGR array
        if isinstance(image_input, Image.Image):
            rgb_arr = np.array(image_input.convert("RGB"))
            bgr_img = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 3 and image_input.shape[2] == 3:
                bgr_img = image_input.copy()
            else:
                raise ValueError("Expected 3-channel image array")
        elif isinstance(image_input, str) and os.path.exists(image_input):
            bgr_img = cv2.imread(image_input)
        else:
            raise ValueError("Unsupported image input format")

        h, w, _ = bgr_img.shape
        annotated_bgr = bgr_img.copy()

        # 1. Detect Persons using base YOLOv8
        person_results = self.person_model.predict(
            source=bgr_img,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[0],  # Class 0 in COCO is person
            verbose=False
        )

        detected_persons = []
        if person_results and len(person_results[0].boxes) > 0:
            for box in person_results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().numpy())
                detected_persons.append({
                    "bbox": [int(coord) for coord in xyxy],
                    "confidence": round(conf, 3),
                    "ppe_found": [],
                    "violations": [],
                    "status": "COMPLIANT"
                })

        # 2. Detect PPE gear using dedicated PPE YOLOv8 model
        ppe_results = self.ppe_model.predict(
            source=bgr_img,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )

        detected_ppe_items = []
        if ppe_results and len(ppe_results[0].boxes) > 0:
            names = self.ppe_model.names
            for box in ppe_results[0].boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = names.get(cls_id, f"class_{cls_id}")
                conf = float(box.conf[0].cpu().numpy())
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                bbox = [int(c) for c in xyxy]

                detected_ppe_items.append({
                    "label": cls_name,
                    "confidence": round(conf, 3),
                    "bbox": bbox,
                    "is_violation": cls_name.startswith("no_")
                })

        # 3. Spatial Association & Safety Compliance Logic
        total_violations = 0

        # If persons were detected, assign PPE to persons based on bounding box overlap
        for person in detected_persons:
            px1, py1, px2, py2 = person["bbox"]

            for item in detected_ppe_items:
                ix1, iy1, ix2, iy2 = item["bbox"]
                # Check center of PPE item is inside or near person bounding box
                cx = (ix1 + ix2) / 2
                cy = (iy1 + iy2) / 2

                # Expand person bbox slightly for head/hands tolerance
                if (px1 - 20 <= cx <= px2 + 20) and (py1 - 30 <= cy <= py2 + 30):
                    lbl = item["label"]
                    if lbl.startswith("no_"):
                        gear = lbl.replace("no_", "")
                        if gear in required_ppe and gear not in person["violations"]:
                            person["violations"].append(gear)
                    else:
                        if lbl not in person["ppe_found"]:
                            person["ppe_found"].append(lbl)

            # Only add a violation for required items that were explicitly detected
            # as MISSING via a "no_X" class label spatially associated with this person.
            # Do NOT infer absence from other workers' detections being absent near this person.
            # (The old logic flagged a violation if PPE was detected anywhere in the frame
            # but not on this person — causing massive false positives on multi-worker images.)
            for req in required_ppe:
                if req in person["violations"]:
                    continue  # already flagged by explicit "no_X" detection

            if person["violations"]:
                person["status"] = "VIOLATION"
                total_violations += 1
            else:
                person["status"] = "COMPLIANT"

        # If no separate persons were detected (e.g. close-up crop of equipment or worker)
        # but PPE items were detected directly:
        if not detected_persons and detected_ppe_items:
            # Direct PPE evaluation
            violations = [it["label"].replace("no_", "") for it in detected_ppe_items if it["is_violation"]]
            total_violations = len(violations)
            dummy_person = {
                "bbox": [0, 0, w, h],
                "confidence": 1.0,
                "ppe_found": [it["label"] for it in detected_ppe_items if not it["is_violation"]],
                "violations": violations,
                "status": "VIOLATION" if violations else "COMPLIANT"
            }
            detected_persons.append(dummy_person)

        # 4. Draw annotations on frame
        # Draw PPE items
        for item in detected_ppe_items:
            bx1, by1, bx2, by2 = item["bbox"]
            lbl = item["label"]
            conf = item["confidence"]
            color = self.color_map.get(lbl, (255, 255, 255))

            cv2.rectangle(annotated_bgr, (bx1, by1), (bx2, by2), color, 2)
            caption = f"{lbl.upper()} {conf:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(
                annotated_bgr,
                (bx1, max(0, by1 - text_h - 6)),
                (bx1 + text_w + 4, max(0, by1)),
                color,
                -1
            )
            cv2.putText(
                annotated_bgr,
                caption,
                (bx1 + 2, max(0, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0) if not item["is_violation"] else (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        # Draw Person bounding boxes with safety badge
        for person in detected_persons:
            px1, py1, px2, py2 = person["bbox"]
            # Skip full-frame dummy bbox
            if px1 == 0 and py1 == 0 and px2 == w and py2 == h:
                continue

            is_safe = (person["status"] == "COMPLIANT")
            box_color = self.color_map["person_safe"] if is_safe else self.color_map["person_danger"]

            cv2.rectangle(annotated_bgr, (px1, py1), (px2, py2), box_color, 3)

            status_text = "WORKER: SAFE" if is_safe else f"VIOLATION: MISSING {', '.join(person['violations']).upper()}"
            (tw, th), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(
                annotated_bgr,
                (px1, max(0, py1 - th - 10)),
                (px1 + tw + 8, max(0, py1)),
                box_color,
                -1
            )
            cv2.putText(
                annotated_bgr,
                status_text,
                (px1 + 4, max(0, py1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        # Top compliance banner
        banner_color = (0, 180, 0) if total_violations == 0 else (0, 0, 200)
        cv2.rectangle(annotated_bgr, (0, 0), (w, 36), banner_color, -1)
        banner_text = (
            f"SAFETY SURVEILLANCE: ALL WORKERS COMPLIANT (PERSONS: {len(detected_persons)})"
            if total_violations == 0
            else f"SAFETY ALERT: {total_violations} PPE VIOLATION(S) DETECTED | AREA REQUIRES INTERVENTION"
        )
        cv2.putText(annotated_bgr, banner_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

        # Convert annotated image to RGB for Streamlit/PIL display
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # Standardize detections list for tracker
        formatted_detections = []
        for p in detected_persons:
            formatted_detections.append({
                "category": "person",
                "bbox": p["bbox"],
                "confidence": p["confidence"],
                "missing_ppe": p["violations"],
                "status": p["status"],
                "ppe_items": p["ppe_found"]
            })

        return {
            "annotated_image": annotated_rgb,
            "total_persons": len(detected_persons),
            "total_violations": total_violations,
            "ppe_items_detected": len(detected_ppe_items),
            "persons": detected_persons,
            "raw_ppe_items": detected_ppe_items,
            "formatted_detections": formatted_detections,
            "is_fully_compliant": (total_violations == 0)
        }
