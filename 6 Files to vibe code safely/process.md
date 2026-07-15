# AegisEye — Development Process

**Version:** 1.0 | **Date:** July 2026

This document defines the step-by-step process for building AegisEye from zero to deployment.

---

## 1. Project Phases Overview

```
Phase 1: Foundation (Jul-Aug 2026)    → Setup + data collection
Phase 2: Core Models (Sep-Oct 2026)   → Train accident + vehicle detectors
Phase 3: Pipeline (Nov-Dec 2026)      → Severity + blackbox + alerts + frontend skeleton
   └── 7TH SEMESTER 30% CODE SUBMISSION (Dec 2026)
Phase 4: Integration (Jan-Feb 2027)   → Full end-to-end pipeline
Phase 5: Polish (Mar-Apr 2027)        → Testing, optimization, documentation
Phase 6: Deployment (May 2027)        → Final demo + thesis submission
   └── 8TH SEMESTER FINAL SUBMISSION
```

## 2. Phase 1: Foundation (Summer — July-August 2026)

### Week 1-2: Environment Setup

**Every team member does this:**

1. Create accounts: GitHub, Google (for Colab/Drive), Kaggle, Roboflow, Hugging Face
2. Set up GitHub repo: one person creates `aegiseye` repo, adds others as collaborators
3. Set up `.gitignore` (see Rules.md for what to exclude)
4. Create shared Google Drive folder: `AegisEye/datasets/`, `AegisEye/checkpoints/`, `AegisEye/clips/`
5. Run "Hello World" in Google Colab: mount Drive, enable GPU, train a tiny YOLO model on 10 images
6. Set up Trello/Notion board with columns: Backlog, To Do, In Progress, Review, Done
7. Install Python 3.10+ locally for frontend work only

**Deliverable:** Everyone can run a Colab notebook with GPU and push code to GitHub.

### Week 3-4: Data Collection

**Data Engineer leads, everyone helps:**

1. Download Sorokh-Poth from Mendeley (9,809 images) → upload to shared Drive
2. Download Auto-RickshawImageBD from Mendeley (1,331 images) → upload to Drive
3. Download NTA Accident dataset from Roboflow (9,950 images, export as YOLOv8)
4. Download UVH-26 dataset (follow instructions from arxiv paper)
5. Download HuggingFace Motorcycle Accident dataset (136 videos)
6. Download SAFE DRIVE dataset from Kaggle
7. Explore Roboflow YOLOproject severity dataset (41,200 images) — download if storage allows

**For each dataset:**

- Verify download integrity (file count matches description)
- Check annotation format (YOLO txt? COCO json? Raw images?)
- Convert to YOLO format if needed (upload to Roboflow → export as YOLOv8)
- Document in a spreadsheet: name, source, size, format, classes, license

**Deliverable:** All datasets downloaded, verified, and documented. Stored on shared Google Drive.

## 3. Phase 2: Core Models (September-October 2026)

### Month 1: Accident Detection Model

**Model Engineer leads:**

1. Fork the YOLOv8 Accident Detection notebook from Kaggle
2. Understand the existing code (spend a day reading, don't change anything yet)
3. Create `aegiseye_accident.yaml` config with your combined dataset
4. Merge accident datasets: NTA (9,950) + Roboflow accident sets
5. Split: 70% train / 15% val / 15% test
6. Train YOLOv8m on combined data: start with 50 epochs, evaluate
7. Record results: accuracy, precision, recall, confusion matrix
8. If accuracy < 85%, try: more epochs, larger model (YOLOv8l), data augmentation
9. Save best checkpoint to Google Drive

**Parallel — Data Engineer:**

- Prepare vehicle detection dataset: merge Sorokh-Poth + Auto-RickshawImageBD + UVH-26
- Resolve class name conflicts (map to unified taxonomy)
- Create `aegiseye_vehicles.yaml` config

**Deliverable:** Accident detection model with >=85% accuracy. Training log documented.

### Month 2: Vehicle Detection Model

**Model Engineer leads:**

1. Load UVH-26 pretrained weights
2. Fine-tune on merged South Asian vehicle dataset
3. Evaluate on held-out test set: mAP@50 for each vehicle class
4. Ensure rickshaw, CNG, motorcycle classes achieve >=80% mAP
5. Save best checkpoint

**Parallel — Backend person:**

- Start building FastAPI skeleton: basic endpoints, project structure
- Implement camera ingestion module (OpenCV VideoCapture)
- Create the standardized output format (see Rules.md)

**Deliverable:** Vehicle classifier detecting 7+ local vehicle types. FastAPI skeleton running.

## 4. Phase 3: Pipeline + 30% Milestone (November-December 2026)

### Severity Engine (Backend person)

1. Implement Farneback optical flow in OpenCV
2. Calculate speed magnitude from flow vectors
3. Calculate collision angle between detected vehicle bounding boxes
4. Count vehicles in frame
5. Combine into weighted severity score (1-10)
6. Unit test with known video clips

### Digital Blackbox (Backend person)

1. Implement rolling 15-second frame buffer
2. On accident trigger, dump buffer to FFmpeg
3. Add timestamp watermark
4. Save clip with unique incident ID

### Alert Dispatch (Backend person)

1. Set up Twilio account (free trial)
2. Implement SMS sender: incident ID, location, severity, vehicle types
3. Mock the alert in development (print to console + log to file)
4. Test with real SMS on one number

### Frontend Skeleton (Frontend person)

1. If using Figma → React: find a free dashboard UI kit on Figma Community, customize with AegisEye branding, export via Anima/Locofy
2. If using Reflex: `reflex init`, create basic pages (Live Monitor, Alerts, Settings)
3. Connect to FastAPI backend via API calls
4. Display: one video feed, detection overlay, alert list

### 30% Code Submission Checklist

- [ ] Datasets collected and cleaned
- [ ] Accident detection model trained (>=85% accuracy)
- [ ] Vehicle detection model trained (>=80% mAP on local vehicles)
- [ ] System architecture diagram
- [ ] FastAPI backend with basic endpoints running
- [ ] Frontend skeleton displaying video feed
- [ ] Severity engine module (even if not fully tuned)
- [ ] Documentation: PRD, Architecture, initial thesis chapters

## 5. Phase 4: Integration (January-February 2027)

### Full Pipeline Integration

1. Connect all modules: ingestion → detection → severity → blackbox → alert → dashboard
2. End-to-end test: feed a video → get accident detected → severity scored → clip saved → alert sent → dashboard updated
3. Fix timing issues (buffering, latency)
4. Handle edge cases: no accident for long periods, multiple accidents in quick succession, camera disconnect

### Insurance Report Module

1. Design report template (PDF): timestamp, location, severity breakdown, vehicle types, blackbox clip link, map screenshot
2. Implement with ReportLab
3. Add download endpoint to API

### Dashboard Enhancement

1. Multi-camera grid view
2. Alert history with filtering
3. Severity heatmap / chart over time
4. Settings page (add cameras, set thresholds, manage contacts)
5. Login/authentication (basic)

## 6. Phase 5: Polish (March-April 2027)

### Testing

1. Create comprehensive test suite: unit tests for each module, integration tests for pipeline
2. Test with diverse video clips: day/night, rain, congestion, different camera angles
3. Calculate final metrics on untouched test set
4. Build confusion matrix and ROC curves for thesis
5. Performance benchmarking: FPS, latency, memory usage

### Optimization

1. Model optimization: try ONNX export for faster inference
2. Reduce false positives: tune confidence thresholds
3. Handle edge cases found during testing

### Documentation

1. Complete thesis writing: all chapters
2. API documentation (Swagger auto-generated by FastAPI)
3. User manual for dashboard
4. Deployment guide

## 7. Phase 6: Deployment & Demo (May 2027)

### Final Demo Setup

1. Deploy on a single laptop (or university server if available)
2. Prepare 3-5 demo video clips showing different scenarios
3. Rehearse the demo: run full pipeline, show dashboard, show alert, show report
4. Prepare for supervisor/panel questions (see Defence Q&A document)

### Submission Checklist

- [ ] Fully working end-to-end system
- [ ] Complete thesis document
- [ ] Presentation slides
- [ ] Demo video (recorded backup in case live demo fails)
- [ ] GitHub repo (clean, documented, with README)
- [ ] All model weights on Google Drive (shared with supervisor)

## 8. Sprint Cycle (Throughout)

Each week follows this cycle:

```
Monday:    Plan — decide what each person works on this week
Tue-Thu:   Build — heads-down development
Friday:    Review — code review PRs, test what was built
Weekend:   Buffer — catch up, document, or rest
```

Weekly standup format (async in group chat):

```
DONE: [what I completed]
NEXT: [what I'll do next week]
BLOCKED: [what's stopping me, if anything]
```
