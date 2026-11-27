"""ONNX Runtime adapter for Qualcomm AI Hub PPE-Detection (GearGuardNet).

The implementation follows Qualcomm AI Hub Models v0.65.0's GearGuardNetApp:
RGB float input in [0, 1], aspect-preserving resize/pad to 320x192, followed by
class-aware NMS over the graph's decoded ``xyxy`` boxes, scores, and class IDs.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from config.settings import QUALCOMM_PPE_BUNDLED_MODEL, QUALCOMM_PPE_MODEL


class QualcommPPEModelError(RuntimeError):
    """The Qualcomm model asset/session does not satisfy its verified contract."""


def resolve_qualcomm_model_path(model_path: str | os.PathLike[str] | None = None) -> str:
    """Locate the supplied Qualcomm float ONNX model without using another model."""
    candidates = [Path(model_path)] if model_path else [
        Path(QUALCOMM_PPE_MODEL), Path(QUALCOMM_PPE_BUNDLED_MODEL),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError(
        "Qualcomm PPE-Detection ONNX artifact was not found. Expected one of: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def _execution_providers() -> Tuple[str, ...]:
    """Use only locally available hardware providers; never assume a Qualcomm NPU."""
    available = set(ort.get_available_providers())
    providers: List[str] = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    # Azure EP is not selected: PPE inference must remain entirely local.
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    if not providers:
        raise QualcommPPEModelError("ONNX Runtime has no local CPU/GPU execution provider")
    return tuple(providers)


@lru_cache(maxsize=4)
def _load_session(model_path: str, providers: Tuple[str, ...]) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        return ort.InferenceSession(model_path, sess_options=options, providers=list(providers))
    except Exception as exc:  # ONNX Runtime errors vary by provider/platform.
        raise QualcommPPEModelError(f"Unable to load Qualcomm PPE ONNX model: {model_path}") from exc


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    left, top = max(float(first[0]), float(second[0])), max(float(first[1]), float(second[1]))
    right, bottom = min(float(first[2]), float(second[2])), min(float(first[3]), float(second[3]))
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    union = max(0.0, float(first[2] - first[0])) * max(0.0, float(first[3] - first[1]))
    union += max(0.0, float(second[2] - second[0])) * max(0.0, float(second[3] - second[1])) - overlap
    return overlap / union if union > 0 else 0.0


def class_aware_nms(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float) -> List[int]:
    """Return score-ranked indices after Qualcomm-reference equivalent class-aware NMS."""
    kept: List[int] = []
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        ranked = indices[np.argsort(scores[indices])[::-1]]
        selected: List[int] = []
        for index in ranked:
            if all(_iou(boxes[index], boxes[existing]) <= iou_threshold for existing in selected):
                selected.append(int(index))
        kept.extend(selected)
    return sorted(kept, key=lambda index: float(scores[index]), reverse=True)


class QualcommPPEDetector:
    """One-session Qualcomm PPE detector with a project-compatible detection contract."""

    EXPECTED_INPUT = (1, 3, 320, 192)  # NCHW: 320 high x 192 wide
    EXPECTED_OUTPUTS = {"boxes", "scores", "class_idx"}
    # This order is verified from Qualcomm's PPE labels file and
    # GearGuardNetApp._get_box_label(), not inferred from detections.
    VERIFIED_CLASS_NAMES = ("helmet", "vest")

    def __init__(self, model_path: str | None = None, confidence_threshold: float = 0.45,
                 iou_threshold: float = 0.70) -> None:
        self.model_path = resolve_qualcomm_model_path(model_path)
        self.available_providers = tuple(ort.get_available_providers())
        self.providers = _execution_providers()
        self.session = _load_session(self.model_path, self.providers)
        self.input_name, self.input_height, self.input_width = self._validate_graph()
        self.class_names = self._load_labels()
        self.names = {index: name for index, name in enumerate(self.class_names)}
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.last_inference_ms: float | None = None
        self._validate_thresholds(confidence_threshold, iou_threshold)

    def _validate_graph(self) -> Tuple[str, int, int]:
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1:
            raise QualcommPPEModelError(f"Expected one model input, found {len(inputs)}")
        input_info = inputs[0]
        if input_info.name != "image" or tuple(input_info.shape) != self.EXPECTED_INPUT or input_info.type != "tensor(float)":
            raise QualcommPPEModelError(
                f"Unexpected Qualcomm PPE input contract: {input_info.name} {input_info.shape} {input_info.type}"
            )
        output_map = {item.name: (tuple(item.shape), item.type) for item in outputs}
        required = {
            "boxes": ((1, 3780, 4), "tensor(float)"),
            "scores": ((1, 3780), "tensor(float)"),
            "class_idx": ((1, 3780), "tensor(uint8)"),
        }
        if output_map != required:
            raise QualcommPPEModelError(f"Unexpected Qualcomm PPE output contract: {output_map}")
        return input_info.name, self.EXPECTED_INPUT[2], self.EXPECTED_INPUT[3]

    def _load_labels(self) -> List[str]:
        labels_path = Path(self.model_path).with_name("labels.txt")
        metadata_path = Path(self.model_path).with_name("metadata.json")

        # Qualcomm's published ZIP release carries these sidecars. Validate them
        # whenever present, since they give an artifact-local class-map check.
        if labels_path.is_file():
            labels = [
                line.strip().lower()
                for line in labels_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if tuple(labels) != self.VERIFIED_CLASS_NAMES:
                raise QualcommPPEModelError(
                    "Qualcomm PPE labels do not match the verified helmet/vest float release"
                )
        elif Path(self.model_path).resolve() != Path(QUALCOMM_PPE_MODEL).resolve():
            raise QualcommPPEModelError(
                "A non-standard Qualcomm PPE model path requires the official labels.txt sidecar"
            )

        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise QualcommPPEModelError("Could not read Qualcomm PPE metadata.json") from exc
            declared_shape = (
                metadata.get("model_files", {})
                .get(Path(self.model_path).name, {})
                .get("inputs", {})
                .get("image", {})
                .get("shape")
            )
            if declared_shape is not None and declared_shape != [1, 3, 320, 192]:
                raise QualcommPPEModelError(
                    "Qualcomm PPE metadata does not match the verified float input contract"
                )

        # The user-facing deployment path is a standalone ONNX filename. Its
        # graph contract is checked above; labels are the official fixed mapping
        # verified from the supplied release and Qualcomm reference implementation.
        return list(self.VERIFIED_CLASS_NAMES)

    @staticmethod
    def _validate_thresholds(confidence: float, iou: float) -> None:
        if not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be in the range (0, 1]")
        if not 0.0 < iou <= 1.0:
            raise ValueError("iou must be in the range (0, 1]")

    def _preprocess(self, bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
            raise ValueError("Qualcomm PPE detector requires a non-empty three-channel BGR image")
        original_height, original_width = bgr.shape[:2]
        scale = min(self.input_width / original_width, self.input_height / original_height)
        # Qualcomm's resize_pad uses floor() and center padding with an odd
        # remainder placed right/bottom; retain that geometry exactly.
        resized_width = max(1, math.floor(original_width * scale))
        resized_height = max(1, math.floor(original_height * scale))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.input_height, self.input_width, 3), dtype=np.float32)
        pad_left = (self.input_width - resized_width) // 2
        pad_top = (self.input_height - resized_height) // 2
        canvas[pad_top:pad_top + resized_height, pad_left:pad_left + resized_width] = resized.astype(np.float32) / 255.0
        return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), scale, pad_left, pad_top

    def detect(self, bgr: np.ndarray, confidence: float | None = None, iou: float | None = None) -> List[Dict[str, Any]]:
        """Run local inference and return de-duplicated original-coordinate PPE boxes."""
        confidence = self.confidence_threshold if confidence is None else confidence
        iou = self.iou_threshold if iou is None else iou
        self._validate_thresholds(confidence, iou)
        tensor, scale, pad_left, pad_top = self._preprocess(bgr)
        original_height, original_width = bgr.shape[:2]
        started = time.perf_counter()
        try:
            boxes, scores, class_ids = self.session.run(["boxes", "scores", "class_idx"], {self.input_name: tensor})
        except Exception as exc:
            raise QualcommPPEModelError("Qualcomm PPE ONNX inference failed") from exc
        self.last_inference_ms = (time.perf_counter() - started) * 1000.0
        boxes, scores, class_ids = boxes[0], scores[0], class_ids[0].astype(np.int64)
        valid = np.isfinite(scores) & (scores >= confidence) & (class_ids >= 0) & (class_ids < len(self.class_names))
        valid &= np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
        detections: List[Dict[str, Any]] = []
        for index in class_aware_nms(boxes, scores, class_ids, iou):
            box = boxes[index]
            mapped = [
                (float(box[0]) - pad_left) / scale, (float(box[1]) - pad_top) / scale,
                (float(box[2]) - pad_left) / scale, (float(box[3]) - pad_top) / scale,
            ]
            x1, y1, x2, y2 = [int(round(value)) for value in mapped]
            x1, x2 = max(0, min(original_width, x1)), max(0, min(original_width, x2))
            y1, y2 = max(0, min(original_height, y1)), max(0, min(original_height, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            class_id = int(class_ids[index])
            detections.append({
                "class_id": class_id,
                "class_name": self.class_names[class_id],
                "confidence": round(float(scores[index]), 4),
                "bbox": [x1, y1, x2, y2],
                "original_image_size": {"width": original_width, "height": original_height},
            })
        return detections
