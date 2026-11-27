"""Contract tests for Qualcomm PPE-Detection ONNX Runtime adaptation."""

import numpy as np

from modules.computer_vision.qualcomm_ppe_detector import QualcommPPEDetector, class_aware_nms


def test_class_aware_nms_suppresses_overlap_only_within_a_class():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [1, 1, 11, 11]], dtype=np.float32)
    scores = np.array([.9, .8, .7], dtype=np.float32)
    classes = np.array([0, 0, 1], dtype=np.int64)
    assert class_aware_nms(boxes, scores, classes, .5) == [0, 2]


def test_preprocess_matches_qualcomm_center_pad_geometry():
    detector = QualcommPPEDetector()
    # 100h x 200w -> scale .96 -> 96h x 192w, with 112px of top padding.
    tensor, scale, pad_left, pad_top = detector._preprocess(np.zeros((100, 200, 3), dtype=np.uint8))
    assert tensor.shape == (1, 3, 320, 192)
    assert scale == .96
    assert (pad_left, pad_top) == (0, 112)
    assert tensor.dtype == np.float32


def test_qualcomm_model_has_verified_local_contract():
    detector = QualcommPPEDetector()
    assert detector.names == {0: "helmet", 1: "vest"}
    assert detector.input_name == "image"
    assert (detector.input_height, detector.input_width) == (320, 192)
    assert "CPUExecutionProvider" in detector.session.get_providers()


def test_detection_objects_include_original_image_dimensions():
    detector = QualcommPPEDetector(confidence_threshold=.99)
    image = np.zeros((73, 151, 3), dtype=np.uint8)
    for detection in detector.detect(image):
        assert detection["class_name"] in {"helmet", "vest"}
        assert detection["original_image_size"] == {"width": 151, "height": 73}
