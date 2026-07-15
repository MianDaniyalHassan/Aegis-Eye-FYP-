# AegisEye — System Architecture

**Version:** 1.0 | **Date:** July 2026

---

## 1. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AEGISEYE SYSTEM                          │
│                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  Camera   │───>│  Ingestion   │───>│  Detection        │  │
│  │  Feeds    │    │  Service     │    │  Engine           │  │
│  │ (RTSP/IP) │    │ (OpenCV)     │    │ (YOLOv8/YOLO11)  │  │
│  └──────────┘    └──────────────┘    └────────┬─────────┘  │
│                                                │            │
│                                       ┌────────▼─────────┐ │
│                                       │  Post-Processing │ │
│                                       │  Pipeline        │ │
│                                       └────────┬─────────┘ │
│                          ┌─────────────────────┼──────┐    │
│                          │                     │      │    │
│                 ┌────────▼───┐  ┌──────────▼──┐ ┌───▼──┐  │
│                 │  Severity  │  │  Blackbox   │ │Alert │  │
│                 │  Engine    │  │  Clipper    │ │Dispatch│ │
│                 │ (Opt.Flow) │  │  (FFmpeg)   │ │(Twilio)│ │
│                 └────────┬───┘  └──────────┬──┘ └───┬──┘  │
│                          │                 │        │      │
│                 ┌────────▼─────────────────▼────────▼──┐  │
│                 │           FastAPI Backend             │  │
│                 │     (REST API + WebSocket)            │  │
│                 └────────────────┬──────────────────────┘  │
│                                  │                         │
│                 ┌────────────────▼──────────────────────┐  │
│                 │          Web Dashboard                 │  │
│                 │    (React via Figma / Reflex)          │  │
│                 └───────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## 2. Component Breakdown

### 2.1 Camera Ingestion Service

**Purpose:** Reads video streams from CCTV/IP cameras and converts to processable frames.

**Technology:** OpenCV (`cv2.VideoCapture`)

**Inputs:** RTSP stream URL, MP4 file path, or webcam device index

**Outputs:** Individual frames (numpy arrays) at configurable FPS

**Key Code Pattern:**

```python
import cv2

class CameraIngestion:
    def __init__(self, source: str, target_fps: int = 15):
        self.cap = cv2.VideoCapture(source)
        self.target_fps = target_fps

    def get_frames(self):
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame
```

### 2.2 Detection Engine

**Purpose:** Runs the AI model on each frame to detect accidents and identify vehicle types.

**Technology:** Ultralytics YOLOv8/YOLO11

**Architecture:** Two-model pipeline:

1. **Accident Detector** — Binary classification: accident vs. non-accident (Model #1, trained on Roboflow NTA + CCD datasets)
2. **Vehicle Classifier** — Multi-class detection: rickshaw, CNG, bike, car, bus, truck, loader (Model #5 UVH-26 fine-tuned on Sorokh-Poth + Auto-RickshawImageBD)

**Output Format (standardized across all models):**

```python
{
    "accident_detected": True,
    "confidence": 0.92,
    "vehicles": [
        {"type": "rickshaw", "bbox": [x1, y1, x2, y2], "confidence": 0.87},
        {"type": "car", "bbox": [x1, y1, x2, y2], "confidence": 0.95}
    ],
    "frame_timestamp": "2026-07-14T10:23:45.123Z",
    "camera_id": "cam_01"
}
```

### 2.3 Severity Engine

**Purpose:** Calculates Impact Severity Score (1-10) from detected accident frames.

**Technology:** OpenCV Farneback Optical Flow

**Factors:**

| Factor | Weight | Method |
|--------|--------|--------|
| Vehicle speed before impact | 0.35 | Optical flow magnitude between consecutive frames |
| Collision angle | 0.25 | Angle between velocity vectors of colliding vehicles |
| Number of vehicles involved | 0.20 | Count of detected vehicles in accident bounding box region |
| Pedestrian proximity | 0.20 | Distance from nearest detected person to accident center |

**Formula:**

```
severity = (0.35 * normalized_speed) + (0.25 * angle_factor)
         + (0.20 * vehicle_count_factor) + (0.20 * pedestrian_proximity_factor)

# Scale to 1-10
severity_score = round(severity * 10, 1)
```

### 2.4 Digital Blackbox Clipper

**Purpose:** Extracts the 10-second pre-crash video segment and watermarks it.

**Technology:** FFmpeg (via subprocess)

**Process:**

1. Maintain a rolling 15-second buffer of raw frames in memory
2. On accident detection, extract the buffer
3. Encode to MP4 with timestamp + camera ID watermark
4. Store with unique incident ID

```python
import subprocess

def clip_blackbox(input_source, accident_time, output_path, camera_id):
    start_time = accident_time - 10  # 10 seconds before
    cmd = [
        'ffmpeg', '-ss', str(start_time), '-t', '10',
        '-i', input_source,
        '-vf', f"drawtext=text='{camera_id} | %{{pts\\:hms}}':x=10:y=10:fontsize=16:fontcolor=white",
        '-c:v', 'libx264', '-y', output_path
    ]
    subprocess.run(cmd, check=True)
```

### 2.5 Alert Dispatch Service

**Purpose:** Sends SMS/call alerts to emergency services.

**Technology:** Twilio API

**Alert contains:** Camera ID, GPS location, severity score, vehicle types detected, blackbox clip URL

### 2.6 FastAPI Backend

**Purpose:** Central API server connecting all modules.

**Key Endpoints:**

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/cameras` | List configured camera feeds |
| POST | `/api/cameras` | Add a new camera feed |
| GET | `/api/alerts` | Get alert history (paginated) |
| GET | `/api/alerts/{id}` | Get specific alert details + blackbox clip |
| GET | `/api/reports/{id}` | Download insurance report PDF |
| WS | `/ws/live` | WebSocket for real-time detection feed to dashboard |

### 2.7 Web Dashboard

**Purpose:** User-facing monitoring interface.

**Technology:** React (exported from Figma) OR Reflex (Python)

**Pages:**

1. **Live Monitor** — Grid of camera feeds with detection overlay boxes
2. **Alert Feed** — Real-time list of detected accidents with severity badges
3. **Incident Detail** — Single alert: blackbox video, severity breakdown, vehicle types, map location
4. **Reports** — List of generated insurance reports, downloadable as PDF
5. **Settings** — Camera management, alert thresholds, emergency contact numbers

## 3. Data Flow

```
Camera Feed → Frame Extraction (15 FPS)
    → Accident Detection (YOLOv8) → Is accident? 
        NO → Continue monitoring
        YES → 
            → Vehicle Classification (UVH-26) → Vehicle types
            → Severity Engine (Optical Flow) → Severity score
            → Blackbox Clipper (FFmpeg) → 10-sec clip
            → Alert Dispatch (Twilio) → SMS to emergency services
            → Report Generator → Insurance PDF
            → WebSocket → Dashboard update
            → Database → Store incident record
```

## 4. Directory Structure

```
aegiseye/
├── models/                    # Trained model weights (.pt files)
│   ├── accident_detector.pt
│   └── vehicle_classifier.pt
├── src/
│   ├── ingestion/            # Camera feed handling
│   │   └── camera.py
│   ├── detection/            # AI model inference
│   │   ├── accident.py
│   │   └── vehicle.py
│   ├── severity/             # Impact severity scoring
│   │   └── engine.py
│   ├── blackbox/             # Video clipping
│   │   └── clipper.py
│   ├── alerts/               # Twilio dispatch
│   │   └── dispatcher.py
│   ├── reports/              # Insurance report generation
│   │   └── generator.py
│   └── api/                  # FastAPI routes
│       ├── main.py
│       ├── routes/
│       └── websocket.py
├── frontend/                 # React dashboard (from Figma export)
│   ├── src/
│   ├── public/
│   └── package.json
├── training/                 # Colab notebooks (reference copies)
│   ├── train_accident_detector.ipynb
│   └── train_vehicle_classifier.ipynb
├── data/                     # NOT committed to git
│   └── .gitkeep
├── tests/
│   ├── test_detection.py
│   ├── test_severity.py
│   └── test_api.py
├── docs/
│   ├── Architecture.md
│   ├── Requirements.md
│   └── API.md
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```

## 5. Deployment Architecture (Final Demo)

```
┌─────────────────┐     ┌─────────────────────────┐
│  CCTV Camera    │────>│  AegisEye Server         │
│  (or video file)│     │  (Ubuntu Linux)          │
└─────────────────┘     │                          │
                        │  FastAPI + YOLO Models   │
                        │  (runs on CPU for demo,  │
                        │   GPU for production)    │
                        └──────────┬───────────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
              ┌─────▼────┐  ┌─────▼────┐  ┌─────▼────┐
              │ Dashboard│  │  Twilio  │  │ Storage  │
              │ (Browser)│  │  (SMS)   │  │ (Clips)  │
              └──────────┘  └──────────┘  └──────────┘
```

For the FYP demo: run everything on a single laptop. FastAPI serves both the API and the React frontend. Use a pre-recorded video file instead of a live CCTV stream.
