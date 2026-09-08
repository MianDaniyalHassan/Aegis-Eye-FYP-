<div align="center">

# 🚨 AegisEye

### Real-Time Road Accident Detection & Emergency Response System

*Turning existing CCTV cameras into life-saving first responders.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLO](https://img.shields.io/badge/YOLOv8%2FYOLOv10-Detection-00FFFF?logo=ultralytics&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Status](https://img.shields.io/badge/Status-In%20Development-yellow)]()
[![License](https://img.shields.io/badge/License-MIT-lightgrey)]()

</div>

---

## 📖 Overview

Pakistan has one of the world's highest road accident fatality rates — and the biggest killer isn't just the crash, it's the delay after it. Evidence gets lost, dispatch is slow, and every incident gets treated the same whether it's a fender-bender or a rollover.

**AegisEye** plugs straight into the CCTV/IP camera infrastructure that's already on the road and turns every feed into a silent first responder. It watches, it detects, it scores the severity, and it tells the right people — instantly.

No new hardware. No manual monitoring. Just vision models doing the watching so humans don't have to.

---

## ⚡ Core Features

| Module | What it does |
|---|---|
| 🎯 **Real-Time Detection** | YOLOv8/YOLOv10-based CV model classifies accident vs. normal traffic straight from live CCTV/IP camera feeds |
| 📊 **Impact Severity Score** | Quantifies the crash using vehicle speed (optical flow), collision angle, vehicle count & pedestrian proximity — not just a binary "accident" flag |
| 📦 **Digital Blackbox** | Auto-clips, watermarks & stores the 10 seconds *before* impact as tamper-proof evidence |
| 🚑 **Instant Dispatch Alerts** | Fires real-time alerts to ambulance, police & insurance systems via Twilio |
| 🧾 **Auto Incident Reports** | Insurance-ready, auto-populated reports with visual evidence — cuts claim disputes from months to days |
| 🔌 **Zero Hardware Replacement** | Works with existing CCTV/IP camera infrastructure — pure software pipeline |

---

## 🛠️ Tech Stack

```
Vision & ML     → OpenCV · YOLOv8 / YOLOv10 · Optical Flow (Farneback)
Backend         → Python · Flask / FastAPI
Media Pipeline  → FFmpeg (blackbox clipping)
Alerts          → Twilio API (SMS / Calls)
```

---

## 🧠 How It Works

```
 CCTV / IP Camera Feed
         │
         ▼
 ┌─────────────────────┐
 │  YOLO Detection      │  → accident vs. normal traffic
 └─────────┬────────────┘
           ▼
 ┌─────────────────────┐
 │  Severity Engine     │  → speed · angle · vehicles · pedestrian proximity
 └─────────┬────────────┘
           ▼
 ┌─────────────────────┐
 │  Digital Blackbox    │  → clips + watermarks pre-crash footage
 └─────────┬────────────┘
           ▼
 ┌─────────────────────┐
 │  Dispatch Layer      │  → Twilio alerts to police / ambulance / insurance
 └─────────────────────┘
```

---

## 📚 Datasets

- **[D2-City](https://www.kaggle.com)** — 10,000+ dashcam accident clips
- **CADP** — labeled CCTV-perspective crash videos
- **DETRAC** — vehicle detection & tracking in traffic scenes
- Kaggle CNN/YOLO accident-detection notebooks used as baselines for benchmarking

---

## 🎯 Why AegisEye?

Accident detection isn't new. What no existing open system combines is:

1. **Severity quantification** from fixed CCTV angles (not just dashcams)
2. **Automated digital blackbox** clipping + dispatch, no human in the loop for evidence capture
3. **Insurance-ready metadata** output straight out of the detection pipeline

Every fender-bender doesn't need an ambulance sprinting through traffic. Every rollover can't wait for a human to notice. AegisEye scores it so dispatch actually matches the emergency.

---

## 🚀 Getting Started

```bash
git clone https://github.com/MianDaniyalHassan/aegiseye.git
cd aegiseye
pip install -r requirements.txt
python app.py
```

*(Full setup & model weights instructions coming as the pipeline solidifies.)*

---

## 🗺️ Roadmap

- [x] Dataset collection & preprocessing (D2-City, CADP, DETRAC)
- [x] Pivot to software-only pipeline (hardware dependency dropped)
- [ ] YOLO detection model — train & benchmark
- [ ] Severity scoring engine (optical flow + collision angle)
- [ ] Digital Blackbox clipping module
- [ ] Twilio dispatch integration
- [ ] Insurance report auto-generation

---

<div align="center">

**Built by Mian Daniyal Hassan , Muhammad Abu Bakar & team** · Final Year Project, University of Lahore
*Supervisor: Sir Majid Hussain*

⭐ Star this repo if you believe every second matters after a crash.

</div>
