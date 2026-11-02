"""
Video Processing Pipeline for Industrial PPE Surveillance
Extracts frames, subsamples to optimize FPS, runs inference, draws annotations,
records timestamped incidents, and encodes downloadable processed video.
"""

import os
import cv2
import numpy as np
from typing import Dict, List, Any, Optional, Callable
from modules.computer_vision.detector import ObjectDetector
from modules.computer_vision.ppe_compliance import PPEComplianceEngine
from modules.database.models import Incident

class VideoProcessor:
    def __init__(
        self,
        detector: ObjectDetector,
        compliance_engine: PPEComplianceEngine
    ):
        self.detector = detector
        self.compliance_engine = compliance_engine

    def process_video(
        self,
        video_input_path: str,
        output_dir: str = "data/sample_videos",
        frame_interval: int = 5,
        enforce_ppe: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Processes an input video file, writes an annotated MP4 video to disk,
        and aggregates frame-level detections and violation events.
        """
        if not os.path.exists(video_input_path):
            raise FileNotFoundError(f"Input video file not found: {video_input_path}")

        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(video_input_path))[0]
        output_video_path = os.path.join(output_dir, f"annotated_{base_name}.mp4")

        cap = cv2.VideoCapture(video_input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_input_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Use mp4v or H264 codec
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Target output fps accounts for frame interval stride
        out_fps = max(1.0, fps / frame_interval)
        writer = cv2.VideoWriter(output_video_path, fourcc, out_fps, (width, height))

        frame_idx = 0
        processed_frames_count = 0
        total_workers_observed = 0
        total_violations_flagged = 0
        all_incidents: List[Incident] = []
        timeline_events: List[Dict[str, Any]] = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Subsample: process every frame_interval-th frame
                if frame_idx % frame_interval == 0:
                    current_time_sec = frame_idx / fps
                    time_stamp_str = f"{int(current_time_sec // 60):02d}:{int(current_time_sec % 60):02d}"

                    # Detect
                    det_res = self.detector.detect_objects(frame)
                    # Evaluate compliance
                    comp_res = self.compliance_engine.evaluate_compliance(
                        det_res,
                        enforce_ppe=enforce_ppe,
                        location_zone=f"Video Stream ({time_stamp_str})"
                    )

                    annotated_bgr = comp_res["annotated_image_bgr"]
                    # Add video timestamp overlay
                    cv2.putText(
                        annotated_bgr,
                        f"TIME: {time_stamp_str} (Frame {frame_idx})",
                        (width - 260, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA
                    )

                    writer.write(annotated_bgr)
                    processed_frames_count += 1
                    total_workers_observed += comp_res["total_workers"]
                    total_violations_flagged += comp_res["total_violations"]

                    for inc in comp_res["incidents"]:
                        all_incidents.append(inc)
                        timeline_events.append({
                            "timestamp_str": time_stamp_str,
                            "frame_idx": frame_idx,
                            "severity": inc.severity,
                            "violation_type": inc.violation_type,
                            "worker_id": inc.worker_id
                        })

                    if progress_callback and total_frames > 0:
                        progress = min(1.0, frame_idx / total_frames)
                        progress_callback(progress, f"Processing frame {frame_idx}/{total_frames} ({time_stamp_str})...")

                frame_idx += 1

        finally:
            cap.release()
            writer.release()

        return {
            "output_video_path": output_video_path,
            "total_frames_in_video": total_frames,
            "processed_frames_count": processed_frames_count,
            "fps": fps,
            "duration_seconds": round(total_frames / fps, 1) if fps > 0 else 0,
            "total_workers_observed": total_workers_observed,
            "total_violations_flagged": total_violations_flagged,
            "incidents": all_incidents,
            "timeline_events": timeline_events
        }
