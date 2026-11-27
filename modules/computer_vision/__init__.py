"""
Computer Vision package for industrial safety inspection.
Provides YOLOv8/Qualcomm object detection, PPE compliance evaluation,
equipment defect classification, explainability (Grad-CAM), and
indoor place / location classification.

Submodules are loaded on demand via module-level __getattr__ (PEP 562)
to prevent import deadlock (_DeadlockError) under concurrent/multithreaded
frameworks like Streamlit.
"""

from typing import Any

__all__ = [
    "ObjectDetector",
    "PPEComplianceEngine",
    "VideoProcessor",
    "EquipmentClassifier",
    "EQUIPMENT_CLASSES",
    "GradCAMExplainer",
    "PlaceClassifier",
    "PLACE_CLASSES",
    "PLACE_TO_ZONE",
]


def __getattr__(name: str) -> Any:
    if name == "ObjectDetector":
        from .detector import ObjectDetector
        return ObjectDetector
    if name == "PPEComplianceEngine":
        from .ppe_compliance import PPEComplianceEngine
        return PPEComplianceEngine
    if name == "VideoProcessor":
        from .video_processor import VideoProcessor
        return VideoProcessor
    if name == "EquipmentClassifier":
        from .classifier import EquipmentClassifier
        return EquipmentClassifier
    if name == "EQUIPMENT_CLASSES":
        from .classifier import EQUIPMENT_CLASSES
        return EQUIPMENT_CLASSES
    if name == "GradCAMExplainer":
        from .explainability import GradCAMExplainer
        return GradCAMExplainer
    if name == "PlaceClassifier":
        from .place_classifier import PlaceClassifier
        return PlaceClassifier
    if name == "PLACE_CLASSES":
        from .place_classifier import PLACE_CLASSES
        return PLACE_CLASSES
    if name == "PLACE_TO_ZONE":
        from .place_classifier import PLACE_TO_ZONE
        return PLACE_TO_ZONE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
