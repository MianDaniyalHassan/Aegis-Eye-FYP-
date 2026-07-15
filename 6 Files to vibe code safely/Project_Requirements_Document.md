# AegisEye — Project Requirements Document (PRD)

**Version:** 1.0  
**Date:** July 2026  
**Team:** Muhammad Abu Bakar (Lead), Daniyal, Member 3  
**Supervisor:** Sir Majid Hussain — University of Lahore

---

## 1. Project Overview

AegisEye is an AI-based real-time road accident detection and alert system that uses existing CCTV/IP camera infrastructure to detect collisions, estimate severity, clip evidence, and dispatch emergency alerts — with a unique focus on detecting accidents involving South Asian local vehicles (rickshaws, tuk-tuks, loaders, 70cc bikes).

## 2. Problem Statement

Pakistan has one of the world's highest road accident fatality rates. Emergency response times are slow because no automated system monitors CCTV feeds for accidents. Evidence is lost or tampered with, and insurance claims take months. Existing traffic monitoring systems (e-Challan, Hikvision) detect violations or motion but do not detect actual accidents, estimate severity, or alert emergency services automatically.

## 3. Objectives

1. Detect road accidents in real-time from CCTV video streams with >=85% accuracy
2. Identify local vehicle types (rickshaw, tuk-tuk, CNG, loader, 70cc bike) involved in accidents
3. Estimate accident severity using a multi-factor Impact Severity Score
4. Auto-clip 10-second pre-crash video as tamper-evident digital evidence
5. Dispatch instant alerts (SMS/call) to ambulance/police with location and severity
6. Generate insurance-ready incident reports with visual evidence
7. Provide a professional web dashboard for monitoring and management

## 4. Functional Requirements

### 4.1 Core Detection Module

| ID | Requirement | Priority | Status |
|----|------------|----------|--------|
| FR-01 | System shall process CCTV/IP camera video streams in real-time (>=15 FPS) | Must Have | Planned |
| FR-02 | System shall classify video frames as "accident" or "normal traffic" | Must Have | Planned |
| FR-03 | System shall detect and classify vehicle types: rickshaw, tuk-tuk/CNG, bike/motorcycle, car, bus, truck, loader | Must Have | Planned |
| FR-04 | System shall achieve >=85% accuracy on accident detection (measured on held-out test set) | Must Have | Planned |
| FR-05 | System shall support multiple simultaneous camera feeds | Should Have | Planned |

### 4.2 Severity Scoring Module

| ID | Requirement | Priority | Status |
|----|------------|----------|--------|
| FR-06 | System shall estimate vehicle speed before impact using optical flow | Must Have | Planned |
| FR-07 | System shall calculate collision angle between vehicles | Must Have | Planned |
| FR-08 | System shall count number of vehicles involved | Must Have | Planned |
| FR-09 | System shall detect pedestrian proximity to accident | Should Have | Planned |
| FR-10 | System shall output a composite Impact Severity Score (1-10 scale) | Must Have | Planned |

### 4.3 Digital Blackbox Module

| ID | Requirement | Priority | Status |
|----|------------|----------|--------|
| FR-11 | System shall auto-clip 10 seconds of video preceding detected accident | Must Have | Planned |
| FR-12 | Clip shall be watermarked with timestamp, camera ID, and location | Should Have | Planned |
| FR-13 | Clip shall be stored as an immutable evidence file | Must Have | Planned |

### 4.4 Alert Dispatch Module

| ID | Requirement | Priority | Status |
|----|------------|----------|--------|
| FR-14 | System shall send SMS alert to configured emergency numbers on accident detection | Must Have | Planned |
| FR-15 | Alert shall include GPS location and severity level | Must Have | Planned |
| FR-16 | System shall support configurable alert thresholds (e.g., only alert on severity >= 5) | Should Have | Planned |

### 4.5 Insurance Report Module

| ID | Requirement | Priority | Status |
|----|------------|----------|--------|
| FR-17 | System shall generate an incident report with: timestamp, location, severity, vehicle types, blackbox link | Must Have | Planned |
| FR-18 | Report shall be downloadable as PDF | Should Have | Planned |

### 4.6 Web Dashboard

| ID | Requirement | Priority | Status |
|----|------------|----------|--------|
| FR-19 | Dashboard shall display live camera feeds with detection overlays | Must Have | Planned |
| FR-20 | Dashboard shall show alert history with severity, location, and status | Must Have | Planned |
| FR-21 | Dashboard shall allow adding/removing camera feeds | Should Have | Planned |
| FR-22 | Dashboard shall display severity heatmap over time | Nice to Have | Planned |
| FR-23 | Dashboard shall support user authentication (admin login) | Should Have | Planned |

## 5. Non-Functional Requirements

| ID | Requirement | Category |
|----|------------|----------|
| NFR-01 | Detection latency shall be <2 seconds from accident frame to alert trigger | Performance |
| NFR-02 | System shall run on commodity hardware (no specialized GPU required for inference after model optimization) | Scalability |
| NFR-03 | Only 10-second crash clips shall be retained; continuous footage shall not be stored | Privacy |
| NFR-04 | Dashboard shall be responsive (desktop + tablet) | Usability |
| NFR-05 | System shall be deployable on a standard Linux server with Python 3.10+ | Deployment |
| NFR-06 | All API endpoints shall be documented with Swagger/OpenAPI | Maintainability |

## 6. Data Requirements

### Training Datasets Required

| Dataset | Source | Size | Purpose |
|---------|--------|------|---------|
| Sorokh-Poth | Mendeley | 9,809 images, 10 classes | Local vehicle detection training |
| Auto-RickshawImageBD | Mendeley | 1,331 images | Rickshaw detection boost |
| NTA Accident (Roboflow) | Roboflow | 9,950 images | Accident detection training |
| UVH-26 | arxiv/GitHub | 26,646 images | South Asian vehicle baseline |
| YOLOproject Severity | Roboflow | 41,200 images | Severity classification |
| HuggingFace Motorcycle | HuggingFace | 136 videos | Motorcycle crash video classification |
| SAFE DRIVE | Kaggle | Annotated | Pakistan-shot validation data |

## 7. Technology Stack

| Layer | Technology |
|-------|-----------|
| AI Model | YOLOv8 / YOLO11 (Ultralytics) |
| Motion Analysis | OpenCV + Farneback Optical Flow |
| Training | Google Colab / Kaggle Notebooks (T4 GPU) |
| Backend API | FastAPI (Python) |
| Alert System | Twilio API (SMS/Calls) |
| Video Processing | FFmpeg |
| Frontend | React (exported from Figma via Anima/Locofy) OR Reflex (Python) |
| Database | SQLite (dev) / PostgreSQL (production) |
| Version Control | Git + GitHub |

## 8. Milestones

| Milestone | Semester | Deliverable | Deadline |
|-----------|----------|-------------|----------|
| M1: Data Collection + Baseline Model | 7th (Aug-Dec 2026) | Datasets merged, YOLOv8 trained, 83%+ accuracy | Oct 2026 |
| M2: 30% Code Submission | 7th | Working detection + local vehicle classifier + frontend skeleton | Dec 2026 |
| M3: Full Documentation | 7th | Complete thesis documentation, architecture, test reports | Dec 2026 |
| M4: Integrated Pipeline | 8th (Jan-May 2027) | Severity + blackbox + alerts working end-to-end | Mar 2027 |
| M5: Final Deployment | 8th | Fully deployed, tested, demoed system | May 2027 |

## 9. Risks & Mitigations

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|-----------|
| No labeled Pakistani vehicle crash clips exist | High | Confirmed | Use composite detection (vehicle detector + accident detector separately) |
| Free Colab GPU limits hit during training | Medium | Likely | Rotate between Colab and Kaggle; save checkpoints frequently |
| Model accuracy below 85% target | Medium | Possible | Try multiple model variants (YOLOv8n/m/l/x), increase training data, tune hyperparameters |
| Team coordination failures | Medium | Possible | Git branches, weekly standups, Trello board |
| Twilio API costs for alerts | Low | Possible | Use Twilio free tier for demo; mock alerts in development |

## 10. Acceptance Criteria

The project is considered complete when:

1. The system detects accidents from CCTV video with >=85% accuracy on a held-out test set
2. The system correctly identifies at least 4 local vehicle types (rickshaw, motorcycle, CNG, truck)
3. Severity scoring produces consistent, reasonable scores across test scenarios
4. Digital blackbox clips are generated and stored for detected accidents
5. Alert SMS is sent within 5 seconds of detection
6. The web dashboard displays live feeds, alerts, and reports
7. Full documentation and thesis are submitted
