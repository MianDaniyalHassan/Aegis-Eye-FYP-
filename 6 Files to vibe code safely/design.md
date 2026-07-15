# AegisEye — Design Document

**Version:** 1.0 | **Date:** July 2026

This document covers UI/UX design decisions, AI model design choices, and data pipeline design.

---

## 1. Frontend Design

### 1.1 Design Approach: Figma → React (Recommended)

**Why Figma:** Free for students, industry-standard, hundreds of free dashboard UI kits, and multiple plugins (Anima, Locofy, Builder.io) that export real React code. This gives you a professional result without being a frontend expert.

**Recommended Figma UI Kits (free):**

- Search Figma Community for "Admin Dashboard" or "Monitoring Dashboard"
- Look for kits with: sidebar navigation, data cards, charts, tables, video embed areas
- Customize colors to AegisEye branding (suggested: dark theme with red/orange accents for alerts)

**Export Workflow:**

1. Design all pages in Figma
2. Install Anima or Locofy plugin in Figma
3. Select frames → Export as React
4. Clean up generated code (fix responsive issues, add data binding)
5. Connect React components to FastAPI endpoints

### 1.2 Dashboard Pages

#### Page 1: Live Monitor

```
┌────────────────────────────────────────────────┐
│  AegisEye Dashboard          [Settings] [Logout]│
├──────┬─────────────────────────────────────────┤
│      │                                          │
│ Cam1 │  ┌──────────┐  ┌──────────┐             │
│ Cam2 │  │ Camera 1 │  │ Camera 2 │             │
│ Cam3 │  │ [LIVE]   │  │ [LIVE]   │             │
│ Cam4 │  │ overlay  │  │ overlay  │             │
│      │  └──────────┘  └──────────┘             │
│ +Add │  ┌──────────┐  ┌──────────┐             │
│      │  │ Camera 3 │  │ Camera 4 │             │
│      │  │ [LIVE]   │  │ [IDLE]   │             │
│      │  └──────────┘  └──────────┘             │
│      │                                          │
│      │  Recent Alerts                           │
│      │  ■ Cam1 | Severity 7.2 | 2 min ago     │
│      │  ■ Cam3 | Severity 3.1 | 45 min ago    │
├──────┴─────────────────────────────────────────┤
│  Status: 3 cameras active | 0 active alerts     │
└────────────────────────────────────────────────┘
```

#### Page 2: Alert Detail

```
┌────────────────────────────────────────────────┐
│  ← Back to Alerts     Incident #AE-2026-0042   │
├────────────────────────────────────────────────┤
│                                                 │
│  ┌─────────────────┐  Severity: ████████░░ 7.2 │
│  │                  │                           │
│  │  Blackbox Video  │  Camera: Cam-01 (Mall Rd) │
│  │  [▶ Play]        │  Time: 14 Jul, 10:23 AM  │
│  │                  │  Vehicles: Rickshaw, Car  │
│  └─────────────────┘  Pedestrians nearby: Yes   │
│                                                 │
│  Severity Breakdown:                            │
│  Speed factor:     ████████░░  8.1              │
│  Collision angle:  ██████░░░░  6.0              │
│  Vehicle count:    ████████░░  8.0 (2 vehicles) │
│  Ped. proximity:   ██████░░░░  6.5              │
│                                                 │
│  [Download Report PDF]  [Download Blackbox Clip]│
│                                                 │
│  Alert Status: Dispatched ✓                     │
│  SMS sent to: Rescue 1122 at 10:23:47 AM        │
└────────────────────────────────────────────────┘
```

#### Page 3: Reports

Table listing all past incidents with columns: Date/Time, Camera, Severity, Vehicle Types, Status, Actions (Download PDF, View Clip).

#### Page 4: Settings

- Camera Management: Add/remove CCTV streams (RTSP URL + name + GPS coordinates)
- Alert Configuration: Emergency contact numbers, severity threshold for alerts
- Model Settings: Confidence threshold slider, detection FPS

### 1.3 Color Scheme

| Element | Color | Usage |
|---------|-------|-------|
| Background | #0F1117 (dark) | Main background |
| Surface | #1A1D27 | Cards, panels |
| Primary | #3B82F6 (blue) | Navigation, buttons |
| Danger/Alert | #EF4444 (red) | Active alerts, severity high |
| Warning | #F59E0B (amber) | Medium severity |
| Success | #22C55E (green) | Normal status, resolved alerts |
| Text | #E5E7EB (light gray) | Body text |

### 1.4 Responsive Design

Primary target: desktop (1280px+) for control room use. Secondary: tablet (768px) for field officers. Mobile is nice-to-have but not required for FYP demo.

## 2. AI Model Design

### 2.1 Two-Model Architecture

Rather than one model that does everything, AegisEye uses two specialized models in a pipeline:

```
Frame → Model A (Accident Detection) → "Is this an accident?"
                                              │
                                    YES ──────┤
                                              │
Frame → Model B (Vehicle Classification) → "What vehicles are involved?"
```

**Why two models instead of one:**

- Simpler to train and debug independently
- Can upgrade one without retraining the other
- Accident detection data and vehicle classification data come from different sources
- If Model A says "no accident", Model B doesn't run (saves compute)

### 2.2 Model A: Accident Detector

**Base:** YOLOv8m (medium) pretrained on COCO

**Classes:** `[accident, non-accident]`

**Training data:** NTA Roboflow (9,950) + Roboflow accident-detection (3,140) + CCD frames

**Target:** >=85% accuracy, >=80% recall (missing fewer accidents is more important than false alarms)

**Inference:** Runs on every frame at 15 FPS

### 2.3 Model B: Vehicle Classifier

**Base:** YOLO11-S pretrained with UVH-26 weights

**Classes:** `[rickshaw, cng_qingqi, motorcycle, car, bus, truck, loader, van, bicycle, pedestrian]`

**Training data:** UVH-26 (26,646) + Sorokh-Poth (9,809) + Auto-RickshawImageBD (1,331)

**Target:** >=80% mAP@50 on each local vehicle class

**Inference:** Runs only on frames where Model A detected an accident

### 2.4 Class Mapping (How Datasets Map to AegisEye Classes)

| AegisEye Class | Sorokh-Poth | UVH-26 | Auto-RickshawImageBD |
|---------------|-------------|--------|---------------------|
| rickshaw | Auto-rickshaw, Rickshaw | 3-Wheeler | auto-rickshaw (Class 1) |
| cng_qingqi | CNG | — | — |
| motorcycle | Bike | 2-Wheeler | — |
| car | Car | Car | non-auto-rickshaw (partial) |
| bus | Bus | Bus | — |
| truck | Truck | HCV, LCV | — |
| loader | Leguna | — | — |
| van | Van | Van | — |
| bicycle | Bicycle | — | — |

### 2.5 Data Augmentation Strategy

Apply during training to increase robustness:

- **Brightness/contrast jitter** (simulates day/night/cloudy conditions)
- **Gaussian noise** (simulates low-quality CCTV)
- **Random crop/resize** (simulates different camera distances)
- **Horizontal flip** (doubles effective dataset)
- **Mosaic augmentation** (built into YOLO training, combines 4 images)

Do NOT apply: vertical flip (traffic doesn't appear upside down), heavy rotation (>15 degrees).

## 3. Data Pipeline Design

### 3.1 Dataset Preparation Pipeline

```
Raw Dataset (Mendeley/Kaggle/Roboflow/HuggingFace)
    │
    ▼
Verify Format → Is it YOLO format?
    │                │
    YES              NO → Upload to Roboflow → Annotate → Export as YOLOv8
    │                                              │
    ▼                                              ▼
Map Classes → Rename to AegisEye taxonomy
    │
    ▼
Merge → Combine into single dataset folder
    │
    ▼
Split → 70% train / 15% val / 15% test
    │
    ▼
Create data.yaml → Path + class names config
    │
    ▼
Upload to Google Drive → Ready for Colab training
```

### 3.2 Inference Pipeline Design

```
Video Frame (640x640, resized by YOLO)
    │
    ├── Model A inference (~15ms on T4 GPU)
    │   └── Output: accident probability
    │
    ├── If accident_prob > threshold (0.5 default):
    │   ├── Model B inference (~15ms)
    │   │   └── Output: vehicle bounding boxes + types
    │   │
    │   ├── Optical Flow (previous 5 frames)
    │   │   └── Output: speed vectors, collision angle
    │   │
    │   ├── Severity calculation (~1ms)
    │   │   └── Output: score 1-10
    │   │
    │   ├── FFmpeg clip trigger (async, ~2s)
    │   │   └── Output: MP4 file
    │   │
    │   └── Twilio SMS (async, ~1s)
    │       └── Output: SMS delivery confirmation
    │
    └── Total latency: <500ms for detection, <5s for full alert cycle
```

## 4. API Design

### REST Endpoints

```
GET    /api/health              → System status
GET    /api/cameras             → List cameras
POST   /api/cameras             → Add camera {name, rtsp_url, lat, lng}
DELETE /api/cameras/{id}        → Remove camera
GET    /api/incidents           → List incidents (paginated, filterable)
GET    /api/incidents/{id}      → Incident detail
GET    /api/incidents/{id}/clip → Download blackbox clip
GET    /api/incidents/{id}/report → Download insurance PDF
GET    /api/stats               → Dashboard statistics
PUT    /api/settings            → Update alert settings
```

### WebSocket

```
WS /ws/live → Real-time stream of detection events

Message format:
{
    "type": "detection",
    "camera_id": "cam_01",
    "accident_detected": true,
    "confidence": 0.92,
    "severity_score": 7.2,
    "vehicles": ["rickshaw", "car"],
    "timestamp": "2026-07-14T10:23:45Z"
}
```

## 5. Database Schema (SQLite for dev, PostgreSQL for production)

```sql
CREATE TABLE cameras (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    rtsp_url TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    status TEXT DEFAULT 'active',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE incidents (
    id TEXT PRIMARY KEY,
    camera_id TEXT REFERENCES cameras(id),
    detected_at TIMESTAMP NOT NULL,
    severity_score REAL,
    speed_factor REAL,
    angle_factor REAL,
    vehicle_count INTEGER,
    pedestrian_proximity REAL,
    vehicles_json TEXT,           -- JSON array of vehicle types
    clip_path TEXT,               -- path to blackbox clip
    report_path TEXT,             -- path to insurance PDF
    alert_status TEXT DEFAULT 'pending',
    alert_sent_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE alert_contacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    phone TEXT NOT NULL,
    type TEXT DEFAULT 'emergency',  -- emergency, insurance, admin
    active BOOLEAN DEFAULT TRUE
);
```
