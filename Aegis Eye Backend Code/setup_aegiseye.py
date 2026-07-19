#!/usr/bin/env python3
"""
AegisEye Project Setup Script
Run this ONCE to create the entire project folder structure with starter code.

Usage:
    python setup_aegiseye.py

This will create an 'aegiseye/' folder in your current directory with
all files, folders, config, and starter code ready to go.
"""

import os

# ============================================================
# PROJECT ROOT
# ============================================================
ROOT = "aegiseye"

# ============================================================
# FOLDER STRUCTURE
# ============================================================
folders = [
    f"{ROOT}/models",
    f"{ROOT}/core",
    f"{ROOT}/services",
    f"{ROOT}/api",
    f"{ROOT}/frontend",
    f"{ROOT}/clips",
    f"{ROOT}/reports",
    f"{ROOT}/test_videos",
    f"{ROOT}/logs",
]

# ============================================================
# FILE CONTENTS
# ============================================================

files = {}

# ——————————————————————————————————————————————
# requirements.txt
# ——————————————————————————————————————————————
files[f"{ROOT}/requirements.txt"] = """\
ultralytics>=8.2.0
opencv-python>=4.9.0
numpy>=1.26.0
fastapi>=0.111.0
uvicorn[standard]>=0.30.0
fpdf2>=2.7.0
twilio>=9.0.0
ffmpeg-python>=0.2.0
python-multipart>=0.0.9
"""

# ——————————————————————————————————————————————
# config.py
# ——————————————————————————————————————————————
files[f"{ROOT}/config.py"] = '''\
"""
AegisEye Configuration
Edit these values for your setup.
"""

# ── Models ──────────────────────────────────────────────────
MODEL_A_PATH = "models/model_A_v2_best.pt"
MODEL_B_PATH = "models/model_B_best.pt"

# ── Detection ───────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.5   # minimum confidence to count as detection
FRAME_SKIP = 5               # process every Nth frame (5 = ~6fps from 30fps source)
BUFFER_SECONDS = 10          # seconds of pre-crash footage to keep
BUFFER_FPS = 30              # frames per second of source video

# ── Camera(s) ───────────────────────────────────────────────
CAMERAS = [
    {
        "id": "cam_01",
        "url": "test_videos/sample.mp4",          # change to rtsp:// for real camera
        "gps": {"lat": 31.5204, "lng": 74.3587},  # Lahore coords (change per camera)
    },
    # Add more cameras here:
    # {
    #     "id": "cam_02",
    #     "url": "rtsp://192.168.1.11/stream",
    #     "gps": {"lat": 31.53, "lng": 74.36},
    # },
]

# ── Twilio (Emergency Alerts) ──────────────────────────────
TWILIO_SID = "your_account_sid"         # from twilio.com/console
TWILIO_TOKEN = "your_auth_token"        # from twilio.com/console
TWILIO_FROM = "+1234567890"             # your Twilio phone number
EMERGENCY_TO = "+923001234567"          # who gets the SMS (for demo)

# ── Output Directories ─────────────────────────────────────
CLIPS_DIR = "clips"
REPORTS_DIR = "reports"
LOGS_DIR = "logs"
'''

# ——————————————————————————————————————————————
# core/__init__.py
# ——————————————————————————————————————————————
files[f"{ROOT}/core/__init__.py"] = ""

# ——————————————————————————————————————————————
# core/detector.py  (Step 1 — Core Detection Loop)
# ——————————————————————————————————————————————
files[f"{ROOT}/core/detector.py"] = '''\
"""
Step 1 — Core Detection Loop
Opens camera feed → runs Model A → if accident → runs Model B
This is the heart of AegisEye.
"""

import cv2
from ultralytics import YOLO
from datetime import datetime
from core.buffer import FrameBuffer
from core.severity import compute_severity
from core.blackbox import save_blackbox_clip
from services.alert import send_alert
from services.report import generate_report
import config


def run_detection_loop(camera: dict):
    """
    Main loop for one camera.
    Called once per camera (each in its own thread for multi-cam).
    """
    model_a = YOLO(config.MODEL_A_PATH)
    model_b = YOLO(config.MODEL_B_PATH)
    buffer = FrameBuffer(max_seconds=config.BUFFER_SECONDS, fps=config.BUFFER_FPS)

    cap = cv2.VideoCapture(camera["url"])
    if not cap.isOpened():
        print(f"[{camera['id']}] ERROR: Cannot open {camera['url']}")
        return

    print(f"[{camera['id']}] Detection loop started on {camera['url']}")
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print(f"[{camera['id']}] Stream ended or lost connection.")
            break

        # Always add to buffer (even skipped frames)
        buffer.add(frame)

        frame_count += 1
        if frame_count % config.FRAME_SKIP != 0:
            continue

        # ── Run Model A ─────────────────────────────────────
        results_a = model_a(frame, verbose=False)
        accident_detected = False
        accident_conf = 0.0

        for box in results_a[0].boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = results_a[0].names[class_id]

            if class_name == "accident" and conf > config.CONFIDENCE_THRESHOLD:
                accident_detected = True
                accident_conf = conf
                break

        if not accident_detected:
            continue

        # ── Run Model B (only on accident frames) ───────────
        results_b = model_b(frame, verbose=False)
        vehicles = []
        for box in results_b[0].boxes:
            vclass = results_b[0].names[int(box.cls[0])]
            vehicles.append(vclass)

        # ── Build event object ──────────────────────────────
        event = {
            "accident": True,
            "confidence": accident_conf,
            "vehicles": list(set(vehicles)),  # unique vehicle types
            "timestamp": datetime.now().isoformat(),
            "camera_id": camera["id"],
            "gps": camera["gps"],
            "frame": frame,
        }

        print(f"[{camera['id']}] 🚨 ACCIDENT — conf: {accident_conf:.2f}, vehicles: {event['vehicles']}")

        # ── Severity ────────────────────────────────────────
        pre_crash_frames = buffer.get_frames()
        severity = compute_severity(pre_crash_frames, len(vehicles))
        event["severity"] = severity
        print(f"[{camera['id']}] Severity: {severity}")

        # ── Blackbox clip ───────────────────────────────────
        clip_path = save_blackbox_clip(pre_crash_frames, output_dir=config.CLIPS_DIR)
        event["clip_path"] = clip_path
        print(f"[{camera['id']}] Blackbox saved: {clip_path}")

        # ── Alert ───────────────────────────────────────────
        try:
            send_alert(event)
            print(f"[{camera['id']}] Alert sent!")
        except Exception as e:
            print(f"[{camera['id']}] Alert failed: {e}")

        # ── Report ──────────────────────────────────────────
        report_path = generate_report(event, clip_path, output_dir=config.REPORTS_DIR)
        event["report_path"] = report_path
        print(f"[{camera['id']}] Report saved: {report_path}")

    cap.release()
    print(f"[{camera['id']}] Detection loop ended.")
'''

# ——————————————————————————————————————————————
# core/buffer.py  (Step 2 — Rolling Frame Buffer)
# ——————————————————————————————————————————————
files[f"{ROOT}/core/buffer.py"] = '''\
"""
Step 2 — Rolling Frame Buffer
Keeps the last N seconds of frames in memory at all times.
When accident detected, these frames become the pre-crash footage.
"""

from collections import deque


class FrameBuffer:
    def __init__(self, max_seconds: int = 10, fps: int = 30):
        """
        max_seconds: how many seconds of footage to keep
        fps: frames per second of the video source
        """
        self.buffer = deque(maxlen=max_seconds * fps)

    def add(self, frame):
        """Add a frame to the buffer. Old frames auto-removed."""
        self.buffer.append(frame.copy())

    def get_frames(self) -> list:
        """Return all frames currently in the buffer."""
        return list(self.buffer)

    def __len__(self):
        return len(self.buffer)
'''

# ——————————————————————————————————————————————
# core/severity.py  (Step 3 — Severity Engine)
# ——————————————————————————————————————————————
files[f"{ROOT}/core/severity.py"] = '''\
"""
Step 3 — Severity Engine (F3)
Uses OpenCV optical flow on pre-crash frames to estimate severity.
NOT a model — just math on pixel motion.
"""

import cv2
import numpy as np


def compute_severity(pre_crash_frames: list, vehicle_count: int) -> str:
    """
    Analyzes frames before the crash using optical flow.

    Args:
        pre_crash_frames: list of frames (numpy arrays) from the rolling buffer
        vehicle_count: number of vehicles detected by Model B

    Returns:
        "Low", "Medium", or "High"
    """
    if len(pre_crash_frames) < 2:
        return "Low"

    # Sample frames (don't process all 300 — too slow)
    step = max(1, len(pre_crash_frames) // 30)  # analyze ~30 frame pairs
    sampled = pre_crash_frames[::step]

    speeds = []
    for i in range(1, len(sampled)):
        prev_gray = cv2.cvtColor(sampled[i - 1], cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(sampled[i], cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        avg_speed = float(np.mean(magnitude))
        speeds.append(avg_speed)

    max_speed = max(speeds) if speeds else 0

    # ── Scoring ─────────────────────────────────────────
    score = 0

    # Speed component
    if max_speed > 15:
        score += 3      # high speed
    elif max_speed > 8:
        score += 2      # moderate speed
    else:
        score += 1      # low speed

    # Vehicle count component
    score += min(vehicle_count, 3)

    # ── Map to severity level ───────────────────────────
    if score >= 5:
        return "High"
    elif score >= 3:
        return "Medium"
    else:
        return "Low"
'''

# ——————————————————————————————————————————————
# core/blackbox.py  (Step 4 — Digital Blackbox)
# ——————————————————————————————————————————————
files[f"{ROOT}/core/blackbox.py"] = '''\
"""
Step 4 — Digital Blackbox (F4)
Dumps the rolling buffer to an MP4 file when accident detected.
Gives you a 10-second pre-crash clip automatically.
"""

import cv2
import os
from datetime import datetime


def save_blackbox_clip(frames: list, output_dir: str = "clips/", fps: int = 30) -> str:
    """
    Saves a list of frames to an MP4 video file.

    Args:
        frames: list of numpy array frames from the buffer
        output_dir: directory to save clips
        fps: frames per second for the output video

    Returns:
        path to the saved MP4 file
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"blackbox_{timestamp}.mp4")

    if not frames:
        print("WARNING: No frames in buffer to save.")
        return ""

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        filename,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    for frame in frames:
        writer.write(frame)

    writer.release()
    return filename
'''

# ——————————————————————————————————————————————
# services/__init__.py
# ——————————————————————————————————————————————
files[f"{ROOT}/services/__init__.py"] = ""

# ——————————————————————————————————————————————
# services/alert.py  (Step 5 — Twilio SMS)
# ——————————————————————————————————————————————
files[f"{ROOT}/services/alert.py"] = '''\
"""
Step 5 — Emergency Alert (F5)
Sends SMS via Twilio API when accident detected.
"""

import config

# Set to True once you've configured Twilio credentials in config.py
TWILIO_ENABLED = False


def send_alert(event: dict) -> str:
    """
    Sends an SMS alert with accident details.

    Args:
        event: dict with keys: severity, vehicles, gps, timestamp

    Returns:
        Twilio message SID (or "disabled" if Twilio not configured)
    """
    if not TWILIO_ENABLED:
        print(f"[ALERT] (Twilio disabled) Would send: "
              f"Severity={event['severity']}, "
              f"Vehicles={event['vehicles']}, "
              f"GPS={event['gps']}")
        return "disabled"

    from twilio.rest import Client

    client = Client(config.TWILIO_SID, config.TWILIO_TOKEN)
    message = client.messages.create(
        body=(
            f"\\U0001f6a8 AegisEye ACCIDENT ALERT\\n"
            f"Severity: {event['severity']}\\n"
            f"Vehicles: {', '.join(event['vehicles'])}\\n"
            f"Location: {event['gps']['lat']}, {event['gps']['lng']}\\n"
            f"Time: {event['timestamp']}"
        ),
        from_=config.TWILIO_FROM,
        to=config.EMERGENCY_TO,
    )
    return message.sid
'''

# ——————————————————————————————————————————————
# services/report.py  (Step 6 — PDF Report)
# ——————————————————————————————————————————————
files[f"{ROOT}/services/report.py"] = '''\
"""
Step 6 — Insurance Report (F6)
Auto-generates a PDF incident report after each accident.
"""

from fpdf import FPDF
import os
from datetime import datetime


def generate_report(event: dict, clip_path: str, output_dir: str = "reports/") -> str:
    """
    Generates a PDF incident report.

    Args:
        event: dict with keys: timestamp, camera_id, gps, severity, vehicles, confidence
        clip_path: path to the blackbox MP4 clip
        output_dir: directory to save reports

    Returns:
        path to the saved PDF file
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"incident_{timestamp}.pdf")

    pdf = FPDF()
    pdf.add_page()

    # ── Header ──────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(0, 15, "AegisEye Incident Report", ln=True, align="C")
    pdf.ln(5)

    # ── Divider line ────────────────────────────────────
    pdf.set_draw_color(200, 0, 0)
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(10)

    # ── Details ─────────────────────────────────────────
    pdf.set_font("Helvetica", "", 12)
    details = [
        ("Date / Time", event.get("timestamp", "N/A")),
        ("Camera ID", event.get("camera_id", "N/A")),
        ("GPS Location", f"{event['gps']['lat']}, {event['gps']['lng']}"),
        ("Severity", event.get("severity", "N/A")),
        ("Vehicles Involved", ", ".join(event.get("vehicles", []))),
        ("Detection Confidence", f"{event.get('confidence', 0):.0%}"),
        ("Blackbox Clip", clip_path if clip_path else "N/A"),
    ]

    for label, value in details:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(60, 10, f"{label}:")
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 10, str(value), ln=True)

    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 10, "This report was auto-generated by AegisEye.", ln=True, align="C")

    pdf.output(filename)
    return filename
'''

# ——————————————————————————————————————————————
# api/__init__.py
# ——————————————————————————————————————————————
files[f"{ROOT}/api/__init__.py"] = ""

# ——————————————————————————————————————————————
# api/server.py  (Step 7 — FastAPI Backend)
# ——————————————————————————————————————————————
files[f"{ROOT}/api/server.py"] = '''\
"""
Step 7 — FastAPI Backend (F7)
API server for the AegisEye web dashboard.

Run with:
    uvicorn api.server:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os

app = FastAPI(title="AegisEye Dashboard API", version="1.0.0")

# Allow frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory incident store (swap for SQLite later if needed) ──
incidents: list[dict] = []


def log_incident(event: dict):
    """Called by the detector when an accident is confirmed."""
    incidents.append(event)


@app.get("/")
def root():
    return {"status": "AegisEye API running", "incidents": len(incidents)}


@app.get("/api/incidents")
def get_incidents():
    """Returns all logged incidents (newest first)."""
    safe = []
    for inc in reversed(incidents):
        safe.append({k: v for k, v in inc.items() if k != "frame"})
    return safe


@app.get("/api/incidents/{index}/clip")
def download_clip(index: int):
    """Download the blackbox clip for an incident."""
    if index < 0 or index >= len(incidents):
        return {"error": "incident not found"}
    clip = incidents[index].get("clip_path", "")
    if clip and os.path.exists(clip):
        return FileResponse(clip, media_type="video/mp4", filename=os.path.basename(clip))
    return {"error": "clip not found"}


@app.get("/api/incidents/{index}/report")
def download_report(index: int):
    """Download the PDF report for an incident."""
    if index < 0 or index >= len(incidents):
        return {"error": "incident not found"}
    report = incidents[index].get("report_path", "")
    if report and os.path.exists(report):
        return FileResponse(report, media_type="application/pdf", filename=os.path.basename(report))
    return {"error": "report not found"}
'''

# ——————————————————————————————————————————————
# main.py  (Entry Point)
# ——————————————————————————————————————————————
files[f"{ROOT}/main.py"] = '''\
"""
AegisEye — Main Entry Point
Starts detection loops for all configured cameras.

Usage:
    python main.py
"""

import threading
import config
from core.detector import run_detection_loop


def main():
    print("=" * 60)
    print("  AegisEye — Real-Time Accident Detection System")
    print("=" * 60)
    print(f"  Cameras configured: {len(config.CAMERAS)}")
    print(f"  Model A: {config.MODEL_A_PATH}")
    print(f"  Model B: {config.MODEL_B_PATH}")
    print(f"  Frame skip: every {config.FRAME_SKIP}th frame")
    print(f"  Buffer: {config.BUFFER_SECONDS} seconds")
    print("=" * 60)

    if len(config.CAMERAS) == 1:
        # Single camera — run directly (no threading needed)
        run_detection_loop(config.CAMERAS[0])
    else:
        # Multi-camera — one thread per camera (Step 8)
        threads = []
        for cam in config.CAMERAS:
            t = threading.Thread(
                target=run_detection_loop,
                args=(cam,),
                daemon=True,
                name=f"thread-{cam['id']}",
            )
            t.start()
            threads.append(t)
            print(f"  Started thread for {cam['id']}")

        # Keep main thread alive
        for t in threads:
            t.join()


if __name__ == "__main__":
    main()
'''

# ——————————————————————————————————————————————
# .gitignore
# ——————————————————————————————————————————————
files[f"{ROOT}/.gitignore"] = """\
# Models (too large for GitHub — store on Google Drive)
*.pt
*.pth
*.onnx

# Datasets
/datasets/
*.zip

# Output files
/clips/
/reports/
/logs/

# Python
__pycache__/
*.pyc
.venv/
aegiseye-env/

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db
"""

# ——————————————————————————————————————————————
# README.md
# ——————————————————————————————————————————————
files[f"{ROOT}/README.md"] = """\
# AegisEye — Real-Time Accident Detection System

University of Lahore • FYP 2026

## Quick Start

```bash
# 1. Create virtual environment
python -m venv aegiseye-env
# Windows:
aegiseye-env\\Scripts\\activate
# Mac/Linux:
source aegiseye-env/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your trained models to models/ folder:
#    - models/model_A_v2_best.pt
#    - models/model_B_best.pt

# 4. Add a test video to test_videos/
#    (or change config.py to use a webcam/IP camera)

# 5. Run
python main.py
```

## Project Structure

```
aegiseye/
├── models/          ← trained YOLO .pt files (from Kaggle)
├── core/            ← detection loop, buffer, severity, blackbox
├── services/        ← Twilio alerts, PDF reports
├── api/             ← FastAPI dashboard backend
├── frontend/        ← React or Reflex dashboard UI
├── clips/           ← auto-saved blackbox MP4 clips
├── reports/         ← auto-saved PDF incident reports
├── config.py        ← all settings in one place
└── main.py          ← run this
```

## Team

- Muhammad Abu Bakar
- Daniyal & Team
- Supervisor: Sir Majid Hussain
"""

# ——————————————————————————————————————————————
# Placeholder files
# ——————————————————————————————————————————————
files[f"{ROOT}/models/PUT_YOUR_PT_FILES_HERE.txt"] = """\
Download from Kaggle and place here:
  - model_A_v2_best.pt
  - model_B_best.pt
"""

files[f"{ROOT}/test_videos/PUT_TEST_VIDEOS_HERE.txt"] = """\
Download any accident video from YouTube using yt-dlp:
  yt-dlp -o sample.mp4 "https://youtube.com/watch?v=VIDEO_ID"

Or use your phone as a camera with IP Webcam app (Android).
"""

files[f"{ROOT}/frontend/README.md"] = """\
# Frontend

Choose one:

## Option A — Reflex (Python only)
```bash
pip install reflex
cd frontend
reflex init
reflex run
```

## Option B — React (via Figma)
Design in Figma → export with Anima/Locofy → place files here
"""

# ============================================================
# CREATE EVERYTHING
# ============================================================
def setup():
    print("=" * 60)
    print("  AegisEye Project Setup")
    print("=" * 60)

    # Create folders
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"  📁 Created: {folder}/")

    # Create files
    for filepath, content in files.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  📄 Created: {filepath}")

    print()
    print("=" * 60)
    print("  ✅ Setup complete!")
    print("=" * 60)
    print()
    print("  Next steps:")
    print("  1. cd aegiseye")
    print("  2. python -m venv aegiseye-env")
    print("     Windows:  aegiseye-env\\Scripts\\activate")
    print("     Mac/Linux: source aegiseye-env/bin/activate")
    print("  3. pip install -r requirements.txt")
    print("  4. Put model_A_v2_best.pt and model_B_best.pt in models/")
    print("  5. Put a test video in test_videos/ and update config.py")
    print("  6. python main.py")
    print()


if __name__ == "__main__":
    setup()
