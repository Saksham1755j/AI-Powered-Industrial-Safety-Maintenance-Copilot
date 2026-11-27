"""
Video Processing Pipeline for Industrial PPE Surveillance
Extracts frames, subsamples to optimize FPS, runs inference, draws annotations,
records timestamped incidents, and encodes downloadable processed video.
"""

import os
import datetime
import cv2
import numpy as np
from typing import Dict, List, Any, Optional, Callable
from .detector import ObjectDetector
from .ppe_compliance import PPEComplianceEngine
from modules.database.models import Incident
from utils.helpers import save_evidence_image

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
        progress_callback: Optional[Callable[[float, str], None]] = None,
        event_debounce_seconds: float = 15.0,
        save_evidence: bool = True,
    ) -> Dict[str, Any]:
        """
        Processes an input video file, writes an annotated MP4 video to disk,
        and aggregates frame-level detections and violation events.
        """
        if isinstance(frame_interval, bool) or not isinstance(frame_interval, int) or frame_interval < 1:
            raise ValueError("frame_interval must be a positive integer")
        if event_debounce_seconds < 0:
            raise ValueError("event_debounce_seconds cannot be negative")
        if not os.path.exists(video_input_path):
            raise FileNotFoundError(f"Input video file not found: {video_input_path}")

        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(video_input_path))[0]
        output_suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_video_path = os.path.join(output_dir, f"annotated_{base_name}_{output_suffix}.mp4")

        cap = cv2.VideoCapture(video_input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_input_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total_frames <= 0 or width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Video contains no readable frames or has invalid dimensions")
        if not np.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError("Video has an invalid frame rate")

        # Use mp4v or H264 codec
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Target output fps accounts for frame interval stride
        out_fps = max(1.0, fps / frame_interval)
        writer = cv2.VideoWriter(output_video_path, fourcc, out_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            writer.release()
            raise RuntimeError(f"Could not open video writer for: {output_video_path}")

        frame_idx = 0
        processed_frames_count = 0
        total_workers_observed = 0
        total_violations_flagged = 0
        raw_violations_detected = 0
        total_review_required = 0
        all_incidents: List[Incident] = []
        timeline_events: List[Dict[str, Any]] = []
        last_logged_by_event: Dict[tuple, float] = {}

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
                        location_zone="Video Stream",
                        # Evidence is generated only after debounce accepts an
                        # event; otherwise every sampled frame leaks a crop.
                        save_evidence=False,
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
                    raw_violations_detected += comp_res["total_violations"]
                    total_review_required += comp_res.get("review_required_workers", 0)

                    missing_by_worker = {
                        evaluation["worker_id"]: tuple(sorted(evaluation["missing_gear"]))
                        for evaluation in comp_res["worker_evaluations"]
                        if evaluation["missing_gear"]
                    }
                    evaluation_by_worker = {
                        evaluation["worker_id"]: evaluation
                        for evaluation in comp_res["worker_evaluations"]
                    }
                    for inc in comp_res["incidents"]:
                        event_key = (inc.worker_id, missing_by_worker.get(inc.worker_id, (inc.violation_type,)))
                        last_logged = last_logged_by_event.get(event_key, float("-inf"))
                        if current_time_sec - last_logged < event_debounce_seconds:
                            continue

                        last_logged_by_event[event_key] = current_time_sec
                        if save_evidence:
                            bbox = evaluation_by_worker.get(inc.worker_id, {}).get("bbox")
                            if bbox:
                                x1, y1, x2, y2 = bbox
                                crop = frame[max(0, y1 - 20):min(height, y2 + 20), max(0, x1 - 20):min(width, x2 + 20)]
                                if crop.size > 0:
                                    inc.evidence_path = save_evidence_image(crop, inc.incident_id)

                        all_incidents.append(inc)
                        total_violations_flagged += 1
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
            "raw_violations_detected": raw_violations_detected,
            "total_review_required": total_review_required,
            "incidents": all_incidents,
            "timeline_events": timeline_events
        }
