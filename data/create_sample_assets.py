"""
Sample Industrial Assets Generator
Generates realistic factory floor images for PPE testing and fleet sensor telemetry CSVs.
"""

import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

def generate_sample_images():
    os.makedirs("data/sample_images", exist_ok=True)

    # 1. Image 1: Industrial Worker with Hardhat & Mask (Compliant Scene)
    img1 = np.full((500, 600, 3), (45, 45, 50), dtype=np.uint8)
    # Background industrial machinery
    cv2.rectangle(img1, (40, 100), (220, 480), (70, 70, 80), -1)
    cv2.rectangle(img1, (380, 150), (560, 480), (60, 60, 75), -1)
    # Pipes
    cv2.line(img1, (20, 80), (580, 80), (120, 120, 130), 12)
    cv2.line(img1, (130, 80), (130, 200), (100, 100, 110), 8)

    # Person body (Center)
    # Legs
    cv2.rectangle(img1, (270, 360), (295, 480), (30, 30, 40), -1)
    cv2.rectangle(img1, (305, 360), (330, 480), (30, 30, 40), -1)
    # Safety Boots
    cv2.rectangle(img1, (265, 460), (295, 485), (20, 20, 20), -1)
    cv2.rectangle(img1, (305, 460), (335, 485), (20, 20, 20), -1)
    # Torso (High-Vis Safety Vest: Fluorescent Yellow-Green with reflective stripes)
    cv2.rectangle(img1, (260, 210), (340, 360), (0, 230, 255), -1) # bright yellow/lime
    cv2.line(img1, (260, 260), (340, 260), (220, 220, 220), 8)     # reflective silver stripe
    cv2.line(img1, (260, 310), (340, 310), (220, 220, 220), 8)
    cv2.line(img1, (280, 210), (280, 360), (220, 220, 220), 6)
    cv2.line(img1, (320, 210), (320, 360), (220, 220, 220), 6)
    # Arms
    cv2.rectangle(img1, (240, 220), (260, 320), (30, 60, 120), -1)
    cv2.rectangle(img1, (340, 220), (360, 320), (30, 60, 120), -1)
    # Head & Neck
    cv2.rectangle(img1, (285, 185), (315, 210), (160, 190, 215), -1) # neck
    cv2.ellipse(img1, (300, 160), (28, 32), 0, 0, 360, (160, 190, 215), -1) # face
    # Face Mask (surgical white/blue)
    cv2.rectangle(img1, (282, 162), (318, 185), (235, 230, 210), -1)
    # Safety Hardhat (Industrial Yellow/Orange dome)
    cv2.ellipse(img1, (300, 138), (34, 22), 0, 180, 360, (0, 180, 255), -1)
    cv2.ellipse(img1, (300, 142), (40, 6), 0, 0, 360, (0, 160, 240), -1) # brim

    cv2.imwrite("data/sample_images/worker_compliant.jpg", img1)

    # 2. Image 2: Worker in restricted zone MISSING Hardhat & PPE
    img2 = np.full((500, 600, 3), (40, 42, 48), dtype=np.uint8)
    # Danger / Zone markings
    for x in range(0, 600, 60):
        cv2.line(img2, (x, 460), (x + 40, 500), (0, 180, 255), 14)

    # Person body (Civilian dark clothes, NO helmet, NO vest)
    cv2.rectangle(img2, (270, 360), (295, 480), (35, 35, 35), -1)
    cv2.rectangle(img2, (305, 360), (330, 480), (35, 35, 35), -1)
    # Dark jacket
    cv2.rectangle(img2, (260, 210), (340, 360), (30, 30, 35), -1)
    # Head with dark hair, bare head
    cv2.rectangle(img2, (285, 185), (315, 210), (160, 190, 215), -1)
    cv2.ellipse(img2, (300, 160), (26, 30), 0, 0, 360, (160, 190, 215), -1)
    cv2.ellipse(img2, (300, 138), (28, 16), 0, 180, 360, (20, 25, 30), -1) # dark hair, NO helmet

    cv2.imwrite("data/sample_images/worker_violation_no_ppe.jpg", img2)

    # 3. Image 3: Multi-worker Plant Bay Scene
    img3 = np.full((540, 720, 3), (35, 38, 42), dtype=np.uint8)
    # Floor perspective
    cv2.line(img3, (0, 380), (720, 380), (100, 100, 105), 3)
    cv2.rectangle(img3, (0, 380), (720, 540), (45, 48, 52), -1)

    # Worker 1 (Left - Compliant with Hardhat)
    cv2.rectangle(img3, (160, 250), (220, 420), (0, 210, 255), -1) # vest
    cv2.line(img3, (160, 320), (220, 320), (240, 240, 240), 6)
    cv2.ellipse(img3, (190, 210), (22, 26), 0, 0, 360, (160, 190, 215), -1) # face
    cv2.ellipse(img3, (190, 195), (26, 18), 0, 180, 360, (0, 220, 255), -1) # helmet
    cv2.rectangle(img3, (170, 420), (190, 500), (30, 30, 35), -1) # legs
    cv2.rectangle(img3, (195, 420), (215, 500), (30, 30, 35), -1)

    # Worker 2 (Right - In Violation, missing hardhat)
    cv2.rectangle(img3, (480, 260), (540, 430), (50, 40, 40), -1) # dark sweater
    cv2.ellipse(img3, (510, 220), (22, 26), 0, 0, 360, (160, 190, 215), -1) # face
    cv2.ellipse(img3, (510, 202), (24, 15), 0, 180, 360, (15, 20, 25), -1) # hair (no helmet)
    cv2.rectangle(img3, (490, 430), (510, 510), (30, 30, 35), -1)
    cv2.rectangle(img3, (515, 430), (535, 510), (30, 30, 35), -1)

    cv2.imwrite("data/sample_images/factory_floor_multiple_workers.jpg", img3)
    print("Sample images created successfully in data/sample_images/!")

def generate_sample_telemetry():
    os.makedirs("data/sample_telemetry", exist_ok=True)
    from models.predictive_maintenance import PredictiveMaintenanceEngine
    eng = PredictiveMaintenanceEngine()
    df = eng.generate_synthetic_telemetry(n_machines=15, seed=101)

    # 1. Full fleet telemetry
    df.to_csv("data/sample_telemetry/fleet_telemetry.csv", index=False)

    # 2. Critical warning equipment subset
    crit_df = df[df["failure_status"] == 2]
    crit_df.to_csv("data/sample_telemetry/critical_equipment_telemetry.csv", index=False)

    # 3. Healthy nominal equipment subset
    nominal_df = df[df["failure_status"] == 0]
    nominal_df.to_csv("data/sample_telemetry/nominal_equipment_telemetry.csv", index=False)
    print("Sample telemetry CSVs created successfully in data/sample_telemetry/!")

if __name__ == "__main__":
    generate_sample_images()
    generate_sample_telemetry()
