"""
Spatial PPE Compliance Engine
Performs spatial association between human workers and PPE bounding boxes.
Evaluates configurable compliance rules and assigns incident severity levels.
"""

import cv2
import numpy as np
from typing import Dict, List, Any, Optional
from utils.helpers import compute_iou, save_evidence_image, generate_incident_id, format_timestamp
from modules.database.models import Incident

class PPEComplianceEngine:
    def __init__(self):
        # Color palette (BGR)
        self.colors = {
            "compliant": (0, 230, 118),       # Bright Green
            "violation": (0, 0, 255),         # Pure Red
            "warning": (0, 180, 255),         # Amber/Orange
            "gear_ok": (0, 255, 128),
            "gear_missing": (50, 50, 255)
        }

    def evaluate_compliance(
        self,
        detection_result: Dict[str, Any],
        enforce_ppe: Optional[List[str]] = None,
        location_zone: str = "Assembly Floor",
        save_evidence: bool = True
    ) -> Dict[str, Any]:
        """
        Associates PPE objects to detected persons based on spatial intersection.
        Returns compliance summary, incident records, and annotated frame.
        """
        if enforce_ppe is None:
            enforce_ppe = ["helmet", "mask"]

        bgr = detection_result["image_bgr"].copy()
        h, w, _ = bgr.shape
        persons = detection_result["persons"]
        ppe_items = detection_result["ppe_items"]

        incidents_generated: List[Incident] = []
        worker_evaluations: List[Dict[str, Any]] = []

        # If persons detected, evaluate per person
        for idx, person in enumerate(persons):
            px1, py1, px2, py2 = person["bbox"]
            worker_id = f"WORKER-{idx+1:02d}"
            person_h = py2 - py1
            person_w = px2 - px1

            # Define spatial anatomical regions
            head_zone = [px1 - 15, py1 - 35, px2 + 15, int(py1 + 0.35 * person_h)]
            torso_zone = [px1 - 15, int(py1 + 0.25 * person_h), px2 + 15, int(py1 + 0.75 * person_h)]
            face_zone = [px1 - 10, int(py1 + 0.10 * person_h), px2 + 10, int(py1 + 0.40 * person_h)]

            found_gear = []
            flagged_violations = []

            # Check overlap of PPE items with this person's bounding box
            for ppe in ppe_items:
                bx1, by1, bx2, by2 = ppe["bbox"]
                cx = (bx1 + bx2) / 2
                cy = (by1 + by2) / 2
                lbl = ppe["class_name"]

                # Check if item is inside person's bounding box envelope
                if (px1 - 25 <= cx <= px2 + 25) and (py1 - 35 <= cy <= py2 + 35):
                    if lbl.startswith("no_"):
                        missing_item = lbl.replace("no_", "")
                        if missing_item in enforce_ppe and missing_item not in flagged_violations:
                            flagged_violations.append(missing_item)
                    else:
                        if lbl not in found_gear:
                            found_gear.append(lbl)

            # Rule evaluation: check if enforced gear was not detected
            for req in enforce_ppe:
                if req not in found_gear and req not in flagged_violations:
                    flagged_violations.append(req)

            # Severity classification
            if len(flagged_violations) >= 2:
                severity = "CRITICAL"
                v_type = f"Multiple Missing PPE ({', '.join(flagged_violations)})"
            elif "helmet" in flagged_violations:
                severity = "HIGH"
                v_type = "Missing Hardhat / Helmet"
            elif "vest" in flagged_violations:
                severity = "MEDIUM"
                v_type = "Missing High-Visibility Safety Vest"
            elif flagged_violations:
                severity = "LOW"
                v_type = f"Missing Equipment ({', '.join(flagged_violations)})"
            else:
                severity = "NONE"
                v_type = "Fully Compliant"

            is_compliant = (len(flagged_violations) == 0)
            worker_eval = {
                "worker_id": worker_id,
                "bbox": [px1, py1, px2, py2],
                "confidence": person["confidence"],
                "is_compliant": is_compliant,
                "found_gear": found_gear,
                "missing_gear": flagged_violations,
                "severity": severity,
                "violation_type": v_type
            }
            worker_evaluations.append(worker_eval)

            # If violation occurred, build formal Incident and save evidence
            if not is_compliant:
                inc_id = generate_incident_id(prefix="PPE")
                # Crop worker image as evidence
                cy1 = max(0, py1 - 20)
                cy2 = min(h, py2 + 20)
                cx1 = max(0, px1 - 20)
                cx2 = min(w, px2 + 20)
                crop = bgr[cy1:cy2, cx1:cx2]

                evidence_path = ""
                if save_evidence and crop.size > 0:
                    evidence_path = save_evidence_image(crop, inc_id)

                inc = Incident(
                    incident_id=inc_id,
                    timestamp=format_timestamp(),
                    category="PPE violation",
                    severity=severity,
                    violation_type=v_type,
                    confidence=person["confidence"],
                    evidence_path=evidence_path,
                    description=f"{worker_id} observed with safety non-compliance: {v_type} in {location_zone}.",
                    preventive_action=f"Mandatory PPE checkpoint verification for {', '.join(flagged_violations)} prior to station access.",
                    status="OPEN",
                    location_zone=location_zone,
                    worker_id=worker_id
                )
                incidents_generated.append(inc)

        # 2. Annotate BGR frame
        annotated = bgr.copy()

        # Draw PPE bounding boxes
        for ppe in ppe_items:
            bx1, by1, bx2, by2 = ppe["bbox"]
            lbl = ppe["class_name"]
            is_bad = ppe["is_violation_label"]
            box_col = self.colors["violation"] if is_bad else self.colors["compliant"]

            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), box_col, 2)
            cv2.putText(
                annotated,
                f"{lbl.upper()} {ppe['confidence']:.2f}",
                (bx1, max(15, by1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_col,
                1,
                cv2.LINE_AA
            )

        # Draw Worker bounding boxes
        for w_eval in worker_evaluations:
            px1, py1, px2, py2 = w_eval["bbox"]
            is_safe = w_eval["is_compliant"]
            box_col = self.colors["compliant"] if is_safe else self.colors["violation"]

            cv2.rectangle(annotated, (px1, py1), (px2, py2), box_col, 3)

            label = f"{w_eval['worker_id']}: {'SAFE' if is_safe else w_eval['severity']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(annotated, (px1, max(0, py1 - th - 10)), (px1 + tw + 6, max(0, py1)), box_col, -1)
            cv2.putText(annotated, label, (px1 + 2, max(0, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Draw top status banner
        total_violations = len(incidents_generated)
        banner_color = (0, 160, 0) if total_violations == 0 else (0, 0, 180)
        cv2.rectangle(annotated, (0, 0), (w, 36), banner_color, -1)

        banner_text = (
            f"PPE SURVEILLANCE: 100% COMPLIANT ({len(persons)} WORKERS)"
            if total_violations == 0
            else f"SAFETY ALERT: {total_violations} VIOLATION(S) DETECTED | ZONE: {location_zone}"
        )
        cv2.putText(annotated, banner_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # Convert annotated to RGB for Streamlit/Pillow
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        return {
            "annotated_image_rgb": annotated_rgb,
            "annotated_image_bgr": annotated,
            "worker_evaluations": worker_evaluations,
            "incidents": incidents_generated,
            "total_workers": len(persons),
            "total_violations": total_violations,
            "compliance_percentage": 100.0 if not persons else round(((len(persons) - total_violations) / len(persons)) * 100, 1)
        }
