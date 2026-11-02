"""
Input & File Validation Utilities
"""

import os
from typing import Tuple
from config.settings import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_FILE_SIZE_MB
)

def validate_image_file(filename: str, file_size_bytes: int) -> Tuple[bool, str]:
    """Validates uploaded image file extension and size."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return False, f"Unsupported image format '{ext}'. Allowed: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if file_size_bytes > max_bytes:
        return False, f"File size exceeds limit of {MAX_FILE_SIZE_MB}MB."

    return True, "Valid image"

def validate_video_file(filename: str, file_size_bytes: int) -> Tuple[bool, str]:
    """Validates uploaded video file extension and size."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return False, f"Unsupported video format '{ext}'. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if file_size_bytes > max_bytes:
        return False, f"File size exceeds limit of {MAX_FILE_SIZE_MB}MB."

    return True, "Valid video"

def validate_confidence_threshold(conf: float) -> float:
    """Clamps confidence threshold between 0.05 and 0.95."""
    return max(0.05, min(0.95, float(conf)))
