"""
Generates a realistic 3-second sample industrial surveillance MP4 video for testing.
"""

import os
import cv2
import numpy as np

def create_sample_video(output_path: str = "data/sample_videos/sample_plant_surveillance.mp4"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fps = 20
    duration_sec = 3
    total_frames = fps * duration_sec
    w, h = 640, 480

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for f in range(total_frames):
        frame = np.full((h, w, 3), (35, 38, 45), dtype=np.uint8)

        # Draw industrial plant floor & background machines
        cv2.rectangle(frame, (0, 320), (w, h), (50, 55, 60), -1)
        cv2.line(frame, (0, 320), (w, 320), (120, 120, 130), 2)
        cv2.rectangle(frame, (50, 120), (180, 320), (70, 75, 80), -1)
        cv2.rectangle(frame, (450, 140), (580, 320), (60, 65, 70), -1)

        # Worker 1 (Moving across from left to right) - Compliant with Hardhat
        x1 = 120 + int(f * 3.5)
        # Body
        cv2.rectangle(frame, (x1, 230), (x1 + 50, 350), (0, 220, 255), -1)  # Safety vest (yellow)
        cv2.line(frame, (x1, 290), (x1 + 50, 290), (220, 220, 220), 4)      # Reflective stripe
        cv2.rectangle(frame, (x1 + 10, 350), (x1 + 22, 420), (30, 30, 40), -1)
        cv2.rectangle(frame, (x1 + 28, 350), (x1 + 40, 420), (30, 30, 40), -1)
        # Head & Hardhat
        cv2.circle(frame, (x1 + 25, 205), 18, (170, 195, 220), -1)
        cv2.ellipse(frame, (x1 + 25, 195), (22, 14), 0, 180, 360, (0, 200, 255), -1)  # Yellow hardhat

        # Worker 2 (Standing right) - NON-COMPLIANT (dark shirt, NO helmet)
        x2 = 380
        cv2.rectangle(frame, (x2, 240), (x2 + 45, 350), (45, 45, 50), -1)
        cv2.rectangle(frame, (x2 + 8, 350), (x2 + 20, 420), (30, 30, 35), -1)
        cv2.rectangle(frame, (x2 + 25, 350), (x2 + 37, 420), (30, 30, 35), -1)
        cv2.circle(frame, (x2 + 22, 215), 16, (170, 195, 220), -1)
        cv2.ellipse(frame, (x2 + 22, 203), (17, 10), 0, 180, 360, (20, 20, 25), -1)  # Dark hair, NO helmet

        # Timestamp in frame
        cv2.putText(frame, f"CAM-04 INDUSTRIAL FEED | Frame: {f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        writer.write(frame)

    writer.release()
    print(f"Sample video created at: {output_path} ({os.path.getsize(output_path)} bytes)")

if __name__ == "__main__":
    create_sample_video()
