"""Spatial PPE Compliance Engine.

Only explicit negative classes emitted by the dedicated PPE model are recorded as
safety breaches. Colour heuristics and absent positive detections are not reliable
enough to create a personnel incident; they remain manual-review signals.
"""

import cv2
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from utils.helpers import save_evidence_image, generate_incident_id, format_timestamp
from modules.database.models import Incident
from config.settings import (
    SEVERITY_MIN_CONFIDENCE_THRESHOLD,
    SEVERITY_HIGH_CONFIDENCE_GATE,
    SEVERITY_CRITICAL_CONFIDENCE_GATE,
    PRIMARY_PPE_ITEMS,
    SECONDARY_PPE_ITEMS,
    TERTIARY_PPE_ITEMS,
    CRITICAL_HAZARD_KEYWORDS,
    HIGH_HAZARD_ZONE_KEYWORDS,
    PPE_CLASS_ALIASES,
)


# ---------------------------------------------------------------------------
# Standalone severity classification function (also importable by tests)
# ---------------------------------------------------------------------------

def _classify_ppe_severity(
    flagged_violations: List[str],
    detection_confidence: float,
    location_zone: str = "",
    description: str = ""
) -> Tuple[str, str]:
    """
    Evidence-based, configurable severity classifier for PPE violations.

    Args:
        flagged_violations : list of missing PPE item names (e.g. ["helmet", "vest"])
        detection_confidence: YOLO person-detection confidence score (0.0 – 1.0).
                              This is model certainty, NOT incident severity.
        location_zone      : free-text zone label (used for keyword detection).
        description        : optional extra context for hazard keyword scanning.

    Returns:
        (severity_label, violation_type_string)

    Severity scale:
        NEEDS_REVIEW – confidence below minimum threshold; too uncertain to classify.
        NONE         – no violations detected; worker is fully compliant.
        LOW          – minor / tertiary gear missing (goggles, gloves, shoes).
        MEDIUM       – secondary gear missing (vest, mask) without primary missing.
        HIGH         – primary gear missing (helmet); OR multiple secondary items
                       missing but confidence < CRITICAL gate.
        CRITICAL     – imminent/life-threatening: hazard keyword detected,
                       OR primary + secondary missing with high confidence,
                       OR primary missing in a confirmed high-hazard zone
                       with confidence >= CRITICAL gate.
    """
    # --- Step 1: Low-confidence guard ---
    if detection_confidence < SEVERITY_MIN_CONFIDENCE_THRESHOLD:
        v_items = ", ".join(flagged_violations).upper() if flagged_violations else "N/A"
        return (
            "NEEDS_REVIEW",
            f"Low-Confidence Detection (conf={detection_confidence:.2f}); Items flagged: {v_items}"
        )

    # --- Step 2: No violations ---
    if not flagged_violations:
        return "NONE", "Fully Compliant"

    # --- Step 3: Critical hazard keyword scan ---
    combined_context = (location_zone + " " + description).lower()
    for kw in CRITICAL_HAZARD_KEYWORDS:
        if kw in combined_context:
            v_type = (
                f"CRITICAL HAZARD ZONE – {', '.join(flagged_violations).upper()} Missing "
                f"[Hazard: {kw.upper()} detected in zone context]"
            )
            return "CRITICAL", v_type

    # --- Step 4: Classify by which PPE items are missing ---
    primary_missing   = [v for v in flagged_violations if v in PRIMARY_PPE_ITEMS]
    secondary_missing = [v for v in flagged_violations if v in SECONDARY_PPE_ITEMS]
    tertiary_missing  = [v for v in flagged_violations if v in TERTIARY_PPE_ITEMS]

    has_primary   = len(primary_missing) > 0
    has_secondary = len(secondary_missing) > 0
    has_tertiary  = len(tertiary_missing) > 0
    all_missing   = primary_missing + secondary_missing + tertiary_missing

    # CRITICAL: primary + secondary both missing AND high confidence IN A HIGH-HAZARD ZONE
    # (e.g. overhead crane zone, heavy machinery, chemical pit).
    # In standard assembly zones without hazard keywords, multiple violations are HIGH.
    if has_primary and has_secondary and detection_confidence >= SEVERITY_CRITICAL_CONFIDENCE_GATE:
        is_high_hazard = any(hz in combined_context for hz in HIGH_HAZARD_ZONE_KEYWORDS)
        if is_high_hazard:
            v_type = (
                f"Multiple Critical PPE Missing: {', '.join(all_missing).upper()} "
                f"(conf={detection_confidence:.2f})"
            )
            return "CRITICAL", v_type
        else:
            v_type = (
                f"Multiple Missing PPE: {', '.join(all_missing).upper()} "
                f"(conf={detection_confidence:.2f})"
            )
            return "HIGH", v_type

    # HIGH: primary item (helmet) missing, OR multiple secondary at high confidence
    if has_primary:
        if detection_confidence >= SEVERITY_HIGH_CONFIDENCE_GATE:
            v_type = (
                f"Missing Primary Safety Equipment: {', '.join(primary_missing).upper()} "
                f"(conf={detection_confidence:.2f})"
            )
            # If secondary also missing but conf < CRITICAL gate → still HIGH, not CRITICAL
            if secondary_missing:
                v_type = (
                    f"Missing PPE: {', '.join(all_missing).upper()} "
                    f"(conf={detection_confidence:.2f})"
                )
            return "HIGH", v_type
        else:
            # Primary missing but low-mid confidence → MEDIUM (possible detection error)
            v_type = (
                f"Possible Missing Primary Equipment: {', '.join(primary_missing).upper()} "
                f"(conf={detection_confidence:.2f} – verify manually)"
            )
            return "MEDIUM", v_type

    # MEDIUM: secondary PPE missing (vest, mask) without helmet issue
    if has_secondary:
        v_type = (
            f"Missing Secondary Safety Gear: {', '.join(secondary_missing).upper()} "
            f"(conf={detection_confidence:.2f})"
        )
        return "MEDIUM", v_type

    # LOW: only tertiary / ancillary equipment missing
    if has_tertiary:
        v_type = (
            f"Missing Ancillary Equipment: {', '.join(tertiary_missing).upper()} "
            f"(conf={detection_confidence:.2f})"
        )
        return "LOW", v_type

    # Fallback: unrecognised items — LOW
    v_type = f"Missing Equipment: {', '.join(flagged_violations).upper()} (conf={detection_confidence:.2f})"
    return "LOW", v_type

class PPEComplianceEngine:
    def __init__(self):
        # Color palette (BGR format)
        self.colors = {
            "compliant": (0, 230, 118),       # Bright Green
            "violation": (0, 0, 255),         # Pure Red
            "warning": (0, 180, 255),         # Amber / Orange
            "vest_detected": (0, 255, 255),   # Yellow/Cyan
            "gear_ok": (0, 255, 128),
            "gear_missing": (50, 50, 255)
        }

    @staticmethod
    def _normalise_ppe_label(label: str) -> str:
        """Normalise model/config labels to the PPE vocabulary used by the UI."""
        normalised = str(label).strip().lower().replace("-", "_").replace(" ", "_")
        return PPE_CLASS_ALIASES.get(normalised, normalised)

    @staticmethod
    def _is_anatomically_associated(
        gear: str,
        relative_y: float,
        top_rel_y: Optional[float] = None,
        bottom_rel_y: Optional[float] = None
    ) -> bool:
        """Reject PPE detections that are not in the appropriate worker region."""
        if gear == "helmet":
            if relative_y <= 0.45:
                return True
            if top_rel_y is not None and top_rel_y <= 0.35:
                return True
            return False
        if gear in {"mask", "goggles"}:
            if 0.05 <= relative_y <= 0.50:
                return True
            if top_rel_y is not None and 0.05 <= top_rel_y <= 0.40:
                return True
            return False
        if gear == "vest":
            if 0.15 <= relative_y <= 0.80:
                return True
            if top_rel_y is not None and top_rel_y <= 0.50:
                return True
            return False
        if gear == "glove":
            return 0.25 <= relative_y <= 0.90
        if gear == "shoes":
            return relative_y >= 0.65 or (bottom_rel_y is not None and bottom_rel_y >= 0.70)
        return 0.0 <= relative_y <= 1.10

    def _analyze_high_vis_vest(
        self,
        bgr_image: np.ndarray,
        person_bbox: List[int]
    ) -> Tuple[bool, float, List[int]]:
        """
        Analyzes the person's torso region in HSV color space for ANSI/ISEA 107-2020
        high-visibility fluorescent pigment (lime/yellow, fluorescent orange) and
        retroreflective silver banding.
        Returns: (is_wearing_vest, vest_confidence, torso_bbox)
        """
        px1, py1, px2, py2 = person_bbox
        h_person = py2 - py1
        w_person = px2 - px1

        if h_person < 40 or w_person < 20:
            return False, 0.0, [0, 0, 0, 0]

        # Torso bounding box: middle 20% to 68% vertically, inner 80% horizontally
        tx1 = max(0, int(px1 + 0.08 * w_person))
        ty1 = max(0, int(py1 + 0.22 * h_person))
        tx2 = min(bgr_image.shape[1], int(px2 - 0.08 * w_person))
        ty2 = min(bgr_image.shape[0], int(py1 + 0.68 * h_person))

        torso_crop = bgr_image[ty1:ty2, tx1:tx2]
        if torso_crop.size == 0:
            return False, 0.0, [tx1, ty1, tx2, ty2]

        hsv = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2HSV)

        # 1. Fluorescent Yellow-Green / Lime (ANSI Class 2 / 3)
        # H: 20 to 50, S: 60 to 255, V: 90 to 255
        lower_lime = np.array([20, 60, 90], dtype=np.uint8)
        upper_lime = np.array([55, 255, 255], dtype=np.uint8)
        mask_lime = cv2.inRange(hsv, lower_lime, upper_lime)

        # 2. Fluorescent Orange / High-Vis Red
        # H: 5 to 18 or 165 to 180, S: 90 to 255, V: 90 to 255
        lower_orange1 = np.array([5, 90, 90], dtype=np.uint8)
        upper_orange1 = np.array([18, 255, 255], dtype=np.uint8)
        mask_orange1 = cv2.inRange(hsv, lower_orange1, upper_orange1)

        lower_orange2 = np.array([168, 90, 90], dtype=np.uint8)
        upper_orange2 = np.array([180, 255, 255], dtype=np.uint8)
        mask_orange2 = cv2.inRange(hsv, lower_orange2, upper_orange2)

        # 3. Retroreflective Silver Striping (High brightness, low saturation)
        # S: 0 to 45, V: 180 to 255
        lower_silver = np.array([0, 0, 180], dtype=np.uint8)
        upper_silver = np.array([180, 45, 255], dtype=np.uint8)
        mask_silver = cv2.inRange(hsv, lower_silver, upper_silver)

        # Combined high-vis mask
        total_pixels = torso_crop.shape[0] * torso_crop.shape[1]
        fluorescent_mask = mask_lime | mask_orange1 | mask_orange2
        fluorescent_pixels = np.count_nonzero(fluorescent_mask)
        fluorescent_ratio = fluorescent_pixels / float(total_pixels) if total_pixels > 0 else 0.0

        # Retroreflective silver striping requires fluorescent background fabric (lime/orange).
        # White shirts or light clothing alone do not constitute a high-vis safety vest.
        silver_pixels = np.count_nonzero(mask_silver)
        if fluorescent_ratio >= 0.12:
            high_vis_pixels = fluorescent_pixels + min(silver_pixels, int(fluorescent_pixels * 1.5))
        else:
            high_vis_pixels = 0

        ratio = high_vis_pixels / float(total_pixels) if total_pixels > 0 else 0.0

        # Threshold for high-vis vest compliance (10% coverage of torso)
        is_vest_present = bool(ratio >= 0.10)
        confidence = min(0.98, max(0.50, ratio * 2.5)) if is_vest_present else round(1.0 - ratio, 3)

        return is_vest_present, round(confidence, 3), [tx1, ty1, tx2, ty2]

    def _analyze_safety_helmet(
        self,
        bgr_image: np.ndarray,
        person_bbox: List[int]
    ) -> Tuple[bool, float, List[int], bool]:
        """
        Analyzes anatomical head region for standard industrial safety hardhats
        (ANSI Z89.1 / OSHA 1910.135) using multi-spectral HSV dome segmentation.
        Supports Yellow (Standard Class E/G), White (Supervisors/Engineers),
        Orange/Red (Safety Officers), and Industrial Blue hardhats.
        Returns: (is_wearing_helmet, helmet_confidence, head_bbox, is_head_visible)
        """
        px1, py1, px2, py2 = person_bbox
        h_person = py2 - py1
        w_person = px2 - px1

        self._last_helmet_is_chromatic = False
        self._last_helmet_chromatic_conf = 0.0

        if h_person < 30 or w_person < 20:
            return False, 0.0, [0, 0, 0, 0], False

        # Anatomical head region: top 0% to 35% vertically, inner 80% horizontally
        hx1 = max(0, int(px1 + 0.10 * w_person))
        hy1 = max(0, int(py1))
        hx2 = min(bgr_image.shape[1], int(px2 - 0.10 * w_person))
        hy2 = min(bgr_image.shape[0], int(py1 + 0.35 * h_person))

        # Check if head is truncated / out of frame
        is_head_visible = not (py1 <= 8 and (hy2 - hy1) < 40)

        head_crop = bgr_image[hy1:hy2, hx1:hx2]
        if head_crop.size == 0:
            return False, 0.0, [hx1, hy1, hx2, hy2], False

        hsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)

        # 1. Industrial Yellow Hardhat (Class E/G standard)
        lower_yellow = np.array([18, 70, 90], dtype=np.uint8)
        upper_yellow = np.array([38, 255, 255], dtype=np.uint8)
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 2. White Hardhat (Engineers / Supervisors)
        # S <= 35, V >= 180 (restricted to avoid faint room lighting)
        lower_white = np.array([0, 0, 180], dtype=np.uint8)
        upper_white = np.array([180, 35, 255], dtype=np.uint8)
        mask_white = cv2.inRange(hsv, lower_white, upper_white)

        # 3. High-Vis Orange / Red Hardhat
        lower_orange = np.array([4, 80, 90], dtype=np.uint8)
        upper_orange = np.array([18, 255, 255], dtype=np.uint8)
        mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

        # 4. Industrial Blue Hardhat (Technical workers / Electricians)
        lower_blue = np.array([95, 70, 65], dtype=np.uint8)
        upper_blue = np.array([130, 255, 255], dtype=np.uint8)
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        total_pixels = head_crop.shape[0] * head_crop.shape[1]

        # Distinct chromatic industrial hardhat colors (Yellow, Orange, Blue)
        # These safety colors almost never occur on background room walls
        mask_chromatic = mask_yellow | mask_orange | mask_blue
        chromatic_pixels = np.count_nonzero(mask_chromatic)
        chromatic_ratio = chromatic_pixels / float(total_pixels) if total_pixels > 0 else 0.0
        is_chromatic_helmet = bool(chromatic_ratio >= 0.12)
        chromatic_conf = min(0.96, max(0.60, chromatic_ratio * 2.8)) if is_chromatic_helmet else 0.0
        self._last_helmet_is_chromatic = is_chromatic_helmet
        self._last_helmet_chromatic_conf = chromatic_conf

        # White hardhats: Only accepted if moderate coverage (8% to 40%).
        # If > 45%, it represents an ambient white wall or ceiling, not a hardhat dome.
        white_pixels = np.count_nonzero(mask_white)
        white_ratio = white_pixels / float(total_pixels) if total_pixels > 0 else 0.0
        is_white_helmet = bool(0.08 <= white_ratio <= 0.40)
        white_conf = min(0.90, max(0.50, white_ratio * 2.5)) if is_white_helmet else 0.0

        is_helmet_present = is_chromatic_helmet or is_white_helmet
        conf = max(chromatic_conf, white_conf) if is_helmet_present else round(1.0 - max(chromatic_ratio, white_ratio), 3)

        return is_helmet_present, round(conf, 3), [hx1, hy1, hx2, hy2], is_head_visible

    def evaluate_compliance(
        self,
        detection_result: Dict[str, Any],
        enforce_ppe: Optional[List[str]] = None,
        location_zone: str = "Assembly Floor",
        save_evidence: bool = True
    ) -> Dict[str, Any]:
        """
        Associates dedicated-model PPE objects to workers by anatomical position.
        A missing item is only a confirmed violation when the model emits the
        corresponding ``no_<item>`` class for that worker.
        """
        if enforce_ppe is None:
            enforce_ppe = ["helmet", "vest"]

        bgr = detection_result["image_bgr"].copy()
        h, w, _ = bgr.shape
        persons = detection_result["persons"]
        ppe_items = detection_result["ppe_items"]
        model_classes = {
            self._normalise_ppe_label(label)
            for label in detection_result.get("ppe_model_classes", [])
        }
        # Hand-crafted/unit-test detections may not carry model metadata; their
        # explicit classes are still valid evidence for those individual items.
        model_classes.update(
            self._normalise_ppe_label(item.get("class_name", ""))
            for item in ppe_items
        )

        incidents_generated: List[Incident] = []
        worker_evaluations: List[Dict[str, Any]] = []
        annotated = bgr.copy()

        # Step 1: Draw direct raw PPE items from neural network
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

        # Step 2: Anatomical spatial association per worker
        for idx, person in enumerate(persons):
            px1, py1, px2, py2 = person["bbox"]
            worker_id = f"WORKER-{idx+1:02d}"
            h_p = py2 - py1
            w_p = px2 - px1

            found_gear = []
            negative_detections: Dict[str, float] = {}

            # Anatomical vertical ranges (relative to person height)
            # Head: [0.0, 0.35]
            # Face: [0.10, 0.40]
            # Torso: [0.20, 0.70]
            # Hands/Lower: [0.35, 0.85]
            # Shoes: [0.75, 1.05]

            for ppe in ppe_items:
                ix1, iy1, ix2, iy2 = ppe["bbox"]
                cx = (ix1 + ix2) / 2
                cy = (iy1 + iy2) / 2

                # Check horizontal alignment within person width (+ tolerance)
                if not (px1 - 0.20 * w_p <= cx <= px2 + 0.20 * w_p):
                    continue

                rel_y = (cy - py1) / float(h_p) if h_p > 0 else 0.5
                top_rel_y = (iy1 - py1) / float(h_p) if h_p > 0 else 0.0
                bottom_rel_y = (iy2 - py1) / float(h_p) if h_p > 0 else 1.0
                lbl = self._normalise_ppe_label(ppe["class_name"])
                is_negative = lbl.startswith("no_")
                gear = lbl[3:] if is_negative else lbl
                if gear not in enforce_ppe or not self._is_anatomically_associated(gear, rel_y, top_rel_y, bottom_rel_y):
                    continue

                if is_negative:
                    negative_detections[gear] = max(
                        negative_detections.get(gear, 0.0),
                        float(ppe["confidence"]),
                    )
                elif gear not in found_gear:
                    found_gear.append(gear)

            # Secondary anatomical / spectral validation for mandatory PPE:
            # Runs in TWO cases:
            #   (a) Neural detector missed the item entirely (not in found_gear or negative_detections)
            #   (b) Neural detector emitted a false-positive negative class BUT high-contrast chromatic
            #       safety gear (vivid yellow, orange, blue dome) is unequivocally present with higher confidence.
            #       NOTE: Ambient white walls or background lighting must NEVER override a neural no_helmet detection.
            if "helmet" in enforce_ppe and "helmet" not in found_gear:
                has_h, h_conf, h_box, head_vis = self._analyze_safety_helmet(bgr, [px1, py1, px2, py2])
                is_chromatic_h = getattr(self, "_last_helmet_is_chromatic", False)
                chrom_conf = getattr(self, "_last_helmet_chromatic_conf", 0.0)
                neural_said_no = "helmet" in negative_detections
                neural_neg_conf = negative_detections.get("helmet", 0.0)

                if neural_said_no:
                    # Explicit neural no_helmet: ONLY high-contrast chromatic dome (yellow/orange/blue)
                    # strictly exceeding the neural detector's certainty can override.
                    if is_chromatic_h and chrom_conf > neural_neg_conf:
                        found_gear.append("helmet")
                        del negative_detections["helmet"]
                        hx1, hy1, hx2, hy2 = h_box
                        cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), self.colors["compliant"], 2)
                        cv2.putText(
                            annotated,
                            f"HELMET {chrom_conf:.2f}",
                            (hx1, max(15, hy1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            self.colors["compliant"],
                            1,
                            cv2.LINE_AA
                        )
                elif has_h:
                    # No negative neural signal: spectral dome acts as positive confirmation
                    found_gear.append("helmet")
                    hx1, hy1, hx2, hy2 = h_box
                    cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), self.colors["compliant"], 2)
                    cv2.putText(
                        annotated,
                        f"HELMET {h_conf:.2f}",
                        (hx1, max(15, hy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        self.colors["compliant"],
                        1,
                        cv2.LINE_AA
                    )

            if "vest" in enforce_ppe and "vest" not in found_gear:
                has_v, v_conf, v_box = self._analyze_high_vis_vest(bgr, [px1, py1, px2, py2])
                neural_said_no_v = "vest" in negative_detections
                neural_neg_v_conf = negative_detections.get("vest", 0.0)

                if neural_said_no_v:
                    # Neural explicitly said no_vest: only strong fluorescent pigment exceeding neural can override
                    if has_v and v_conf > neural_neg_v_conf and v_conf >= 0.70:
                        found_gear.append("vest")
                        del negative_detections["vest"]
                        tx1, ty1, tx2, ty2 = v_box
                        cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), self.colors["vest_detected"], 2)
                        cv2.putText(
                            annotated,
                            f"VEST {v_conf:.2f}",
                            (tx1, max(15, ty1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            self.colors["vest_detected"],
                            1,
                            cv2.LINE_AA
                        )
                elif has_v:
                    found_gear.append("vest")
                    tx1, ty1, tx2, ty2 = v_box
                    cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), self.colors["vest_detected"], 2)
                    cv2.putText(
                        annotated,
                        f"VEST {v_conf:.2f}",
                        (tx1, max(15, ty1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        self.colors["vest_detected"],
                        1,
                        cv2.LINE_AA
                    )

            # Positive and negative labels for the same item are conflicting model
            # evidence, not proof of a breach. Require human review in that case.
            ambiguous_gear = set(found_gear).intersection(negative_detections)
            flagged_violations = [
                gear for gear in negative_detections
                if gear not in ambiguous_gear
            ]
            unsupported_gear = [
                req for req in enforce_ppe
                if req not in model_classes and f"no_{req}" not in model_classes
            ]
            unverified_gear = [
                req for req in enforce_ppe
                if req not in found_gear and req not in negative_detections and req not in unsupported_gear
            ]
            review_required_gear = sorted(set(unsupported_gear + unverified_gear + list(ambiguous_gear)))

            # ----------------------------------------------------------------
            # Severity Determination — evidence-based, context-aware
            # Three concepts kept STRICTLY separate:
            #   - detection_confidence : YOLO model certainty (float 0-1)
            #   - incident_severity    : safety hazard level (enum string)
            #   - maintenance_risk     : equipment failure risk (separate field)
            # ----------------------------------------------------------------
            # The severity confidence is the dedicated negative-PPE confidence,
            # not the unrelated person-detector confidence. All explicit missing
            # items must be reliable before escalating severity.
            det_confidence = min(negative_detections.values()) if negative_detections else person["confidence"]
            severity, v_type = _classify_ppe_severity(
                flagged_violations, det_confidence, location_zone
            )

            is_compliant = not flagged_violations and not review_required_gear

            worker_eval = {
                "worker_id": worker_id,
                "bbox": [px1, py1, px2, py2],
                "confidence": person["confidence"],
                "is_compliant": is_compliant,
                "found_gear": found_gear,
                "missing_gear": flagged_violations,
                "review_required_gear": review_required_gear,
                "unsupported_ppe": unsupported_gear,
                "severity": severity,
                "violation_type": v_type
            }
            worker_evaluations.append(worker_eval)

            # Draw Worker box
            box_col = (
                self.colors["compliant"] if is_compliant else
                self.colors["warning"] if review_required_gear else
                self.colors["violation"]
            )
            cv2.rectangle(annotated, (px1, py1), (px2, py2), box_col, 3)

            if flagged_violations:
                label_status = severity
            elif review_required_gear:
                label_status = "REVIEW"
            else:
                label_status = "SAFE"
            label = f"{worker_id}: {label_status}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(annotated, (px1, max(0, py1 - th - 10)), (px1 + tw + 6, max(0, py1)), box_col, -1)
            cv2.putText(annotated, label, (px1 + 2, max(0, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # Persist only confirmed dedicated-model negative evidence. A worker
            # that needs review is deliberately visible in the result but must
            # not become a formal safety incident.
            if flagged_violations:
                inc_id = generate_incident_id(prefix="PPE")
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
                    confidence=det_confidence,
                    evidence_path=evidence_path,
                    description=f"{worker_id} observed with safety non-compliance: {v_type} in {location_zone}.",
                    preventive_action=f"Mandatory PPE checkpoint verification for {', '.join(flagged_violations)} prior to station access.",
                    status="OPEN",
                    location_zone=location_zone,
                    worker_id=worker_id
                )
                incidents_generated.append(inc)

        # Draw top status banner
        total_violations = len(incidents_generated)
        review_count = sum(
            1 for worker in worker_evaluations if worker["review_required_gear"]
        )
        banner_color = (
            (0, 0, 180) if total_violations else
            (0, 165, 255) if review_count else
            (0, 160, 0)
        )
        cv2.rectangle(annotated, (0, 0), (w, 36), banner_color, -1)

        banner_text = (
            f"SAFETY ALERT: {total_violations} VIOLATION(S) DETECTED | ZONE: {location_zone}"
            if total_violations
            else f"PPE SURVEILLANCE: REVIEW REQUIRED ({review_count} WORKERS)"
            if review_count
            else f"PPE SURVEILLANCE: 100% COMPLIANT ({len(persons)} WORKERS)"
        )
        cv2.putText(annotated, banner_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        assessed_workers = [w for w in worker_evaluations if not w["review_required_gear"]]
        confirmed_compliant_workers = sum(1 for w in assessed_workers if w["is_compliant"])

        return {
            "annotated_image_rgb": annotated_rgb,
            "annotated_image_bgr": annotated,
            "worker_evaluations": worker_evaluations,
            "incidents": incidents_generated,
            "total_workers": len(persons),
            "total_violations": total_violations,
            "assessed_workers": len(assessed_workers),
            "review_required_workers": len(worker_evaluations) - len(assessed_workers),
            "compliance_percentage": (
                100.0 if not persons
                else round((confirmed_compliant_workers / len(assessed_workers)) * 100, 1)
                if assessed_workers else None
            )
        }
