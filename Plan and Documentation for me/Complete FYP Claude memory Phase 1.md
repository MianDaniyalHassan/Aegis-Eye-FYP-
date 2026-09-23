# AegisEye — Complete Project Journey (Master Memory)
**Covers:** Project inception → dataset work → model training → pipeline design → backend build → documentation
**Purpose:** Single reference file to re-establish full context in any new session

## How to use this file (read this first, AI assistant)

Paste this entire file at the start of a new conversation to fully onboard on the AegisEye project. After reading it, you should know: who's on the team, what's been built, what decisions were made and why, what's explicitly forbidden (Section 12 — Hard Rules), and what's still open (Section 11 — On the Horizon).

Before doing any new work, briefly re-confirm with the user:
1. Which part of the system they want to touch (model training / core detection loop / severity / alerts / dashboard / documentation).
2. Whether the "Hard Rules" in Section 12 constrain the request (most code changes do — check there first).
3. Whether they're working from the GitHub repo directly or from files pasted into chat, and which branch (`Aegis-Eye-Complete-Code-Backend-Version-1` vs `Hammad's-Frontend-Version-1`) — the `#` in the backend folder name needs quoting in shell commands.
4. If the request is documentation-related, remember the no-hallucination rule (Section 9) — never invent facts, metrics, or citations.

Don't ask the user to re-explain anything already answered below — that's the point of this file.

## Table of Contents
1. [Project Identity](#1-project-identity) — team, roles, repo, branches
2. [Phase 1 — Proof of Concept](#2-phase-1--proof-of-concept-mid-july-2026) — first model, datasets assembled
3. [Phase 2 — Two-Model Pipeline Decision](#3-phase-2--two-model-pipeline-decision) — why two models, not one
4. [Phase 3 — Model A Training Iterations](#4-phase-3--model-a-training-iterations) — v1/v2/v3.1, scores, final pick
5. [Phase 4 — Model B Training](#5-phase-4--model-b-training-two-session-progressive-strategy) — 2-session fine-tuning, custom XML converter
6. [Phase 5 — Pipeline Finalization](#6-phase-5--pipeline-finalization-18-july-2026) — the production data flow
7. [Phase 6 — Backend Build](#7-phase-6--backend-build-19-july-2026-onward) — every module, every bug fixed
8. [Phase 7 — Frontend](#8-phase-7--frontend-react-dashboard-separate-branch) — React dashboard
9. [Phase 8 — Documentation](#9-phase-8--documentation-fyp-phase-i-ongoing-as-of-this-snapshot) — FYP Phase-I status
10. [Current Status Snapshot](#10-current-status-snapshot) — feature checklist
11. [On the Horizon](#on-the-horizon) — open work
12. [Hard Rules & Constraints](#12-hard-rules--constraints-read-before-touching-code) — never violate these
13. [Repository & Folder Structure](#13-repository--folder-structure) — every file, what it does
14. [Quick Reference — Model Files & Config](#14-quick-reference--model-files--config)
15. [Ideas for Future Development](#15-ideas-for-future-development-not-yet-decided)

---

## 1. Project Identity

**Name:** AegisEye
**What it is:** AI-based real-time road accident detection system using CCTV cameras. Detects accidents, classifies involved vehicles (including local Pakistani vehicle types), estimates crash severity, preserves pre-crash video as digital blackbox evidence, sends automated emergency alerts, and generates PDF insurance reports.
**Context:** Final Year Project (FYP), BS Computer Science, University of Lahore.

### Team
| Role | Name | ID | Contribution |
|------|------|-----|--------------|
| Leader | Muhammad Abu Bakar | 70149605 | ~25% — restructured codebase into professional package layout, built camera management tools, FastAPI skeleton, settings UI |
| Primary developer | Mian Daniyal Hassan | 70150006 | ~70% — trained both models, built entire detection pipeline, severity engine, blackbox, alerts, multi-camera system |
| Member | Hammad-Ur-Rehman | 70138719 | ~5% — minimal confirmed contribution |
| Supervisor | Sir Majid Hussain | SAP: 15793 | — |
| First proposal evaluator | Mam Shella Saeed | — | — |

### Repository
- GitHub: `https://github.com/MianDaniyalHassan/Aegis-Eye-FYP-`
- Backend branch: `Aegis-Eye-Complete-Code-Backend-Version-1` (note the `#` in the original folder name — requires quoting in shell/paths)
- Frontend branch: `Hammad's-Frontend-Version-1`

---

## 2. Phase 1 — Proof of Concept (mid-July 2026)

- Connected Kaggle API, downloaded and organized all training datasets to Google Drive under `/MyDrive/aegiseye/`.
- Trained a first quick model — `best.pt` — YOLOv8m-cls, binary classification (accident vs non-accident), 989 images, **94.9% accuracy**. This was a proof-of-concept only, not used in the final system.
- Learned early lessons:
  - Colab GPU quota runs out fast and disconnects — switched to Kaggle for all serious training (background execution, doesn't die when tab closes).
  - Downloading datasets straight to Drive then copying locally was far too slow (45+ min, ~0.1 MB/s read); downloading directly to `/kaggle/working/` was fast.
  - Roboflow `data.yaml` files ship with relative paths — must be rewritten with absolute paths before training or `ultralytics` finds zero images.

### Datasets assembled
**For Model A (accident detection):**
| Dataset | Source | Size | Classes |
|---|---|---|---|
| Severity Dataset | Roboflow (`yoloproject-xvrzl/accident-952g1`) | 28,135 train | Accident, Mild, Moderate, Noaccident, Severe, Vehicle |
| NTA Accident | Roboflow (`nta-hiqre/accident-z1fpf`) | 6,803 train | Accident, Non Accident |
| Rickshaw Accident | Roboflow (`saumilyajj/accident-lv8ox`) | 357 total | Accident, Auto-rickshaw, Cars, E-rickshaw, Motorcycle, Truck |
| CCTV Accident Footage | Kaggle (`ckay16/accident-detection-from-cctv-footage`) | 249MB | Accident, Non Accident |

**For Model B (local vehicle classification):**
| Dataset | Source | Size | Classes |
|---|---|---|---|
| Auto-RickshawImageBD | Mendeley (`bg6wvvhsjh`) | 1,331 images | auto-rickshaw |
| Sorokh-Poth | Mendeley (`7xvcvxgphb`) | 9,809 images | Bike, Bus, Car, CNG, Leguna, Rickshaw, AutoRickshaw, Van, BiCycle |

- Datasets rejected: DCSASS (general crime, not road accidents, empty folders), CCD (7.61GB raw video needing frame extraction — too costly for the timeline).

---

## 3. Phase 2 — Two-Model Pipeline Decision

The architecture settled on **two separate YOLO models**, not one, because no single dataset combines accident labels with local-vehicle labels (the only one that tries — Rickshaw Accident — has just 177 usable images, too small to train alone).

```
CCTV Frame → Model A (accident detector) → if accident → Model B (vehicle classifier) → Severity Engine → Blackbox → Alert → Report → Dashboard
```

- **Model A** decides "accident or not" on every checked frame.
- **Model B** only runs when Model A fires — saves processing power, since most frames are normal traffic.
- Analogy used throughout: Model A is the triage nurse, Model B is the specialist doctor.

Severity was originally going to be a YOLO class (Mild/Moderate/Severe), but the severity labels in the dataset were badly imbalanced (Mild = 134 boxes out of 36,510 total). Decision: collapse Model A to **binary** (accident/noaccident) and compute severity separately via **optical flow physics**, which turned out more accurate than a label guess anyway.

---

## 4. Phase 3 — Model A Training Iterations

### v1 (17 July 2026)
- Severity Dataset only, remapped 6 classes → 3 (accident, noaccident, vehicle).
- YOLO11m, 30 epochs, batch 32, dual T4, ~5.4 hours.
- Result: mAP50 **0.628**, mAP50-95 **0.470**. Per-class: accident 0.984, noaccident 0.581, vehicle 0.318 (vehicle class was too sparse/noisy).

### v2 (18 July 2026) — merged datasets, binary classes
- Merged **Severity Dataset + NTA Accident**, remapped to strictly binary: `0: accident`, `1: noaccident` (Vehicle class dropped entirely — that became Model B's job).
- Merge stats: Severity contributed 33,080 images after remap (3,352 boxes dropped as Vehicle-class, 382 went empty and were skipped); NTA contributed 7,776 images. Combined: 34,621 train / 4,113 valid / 2,122 test = 40,856 total images.
- Class balance: accident 79.1%, noaccident 20.9% (workable minority class).
- YOLO11m, 30 epochs, batch 32, dual T4, ~6.3 hours.
- Result: mAP50 **0.859**, mAP50-95 **0.701**. Per-class: accident 0.983, noaccident 0.730.
- File: `model_A_v2_best.pt` (38.6 MB).

### v3.1 (18–19 July 2026) — same data, more epochs
- Identical merged dataset as v2, but 45 epochs instead of 30, ~9.9 hours training time.
- Result: mAP50 **0.856**, mAP50-95 **0.698** — marginally *worse* than v2 despite more epochs (overfitting past ~30 epochs, diminishing/reversing returns).
- **Decision: Model A v2 was kept as final** over v3, specifically because v2 generalized slightly better despite v3's longer training — more epochs did not equal better model here.

**Final Model A: `model_A_v2_best.pt`, YOLO11m, binary (accident/noaccident), mAP50 = 85.9%.**

---

## 5. Phase 4 — Model B Training (two-session progressive strategy)

Final class list (8 classes): `rickshaw, e-rickshaw, cng, motorcycle, car, bus, truck, van`

### Session 1 (18 July 2026) — small, high-quality data
- Datasets: Rickshaw Accident (176 usable) + Auto-RickshawImageBD (1,331, all remapped to `rickshaw` class since it's a single-class dataset).
- Merged: 1,240 train / 133 valid / 134 test = 1,507 total. Rickshaw dominated at 86.6% of boxes; e-rickshaw, cng, bus, van, all near-zero — intentional, those were left for Session 2 to fill in.
- YOLO11m, 40 epochs (early-stopped at epoch 25 by patience=10), ~31 min on dual T4.
- Result: mAP50 **0.827** (rickshaw-only meaningful metric at this stage, since other classes had ~0 training examples).
- File: `model_B_s1/weights/best.pt`, uploaded as a Kaggle Dataset to carry into Session 2.

### Session 2 (18 July 2026) — fine-tune on Sorokh-Poth
- Downloaded the large Sorokh-Poth dataset (9.8GB, Bangladeshi road vehicles) directly from Mendeley via a signed S3 URL (expires in 5 min — had to be regenerated each session).
- Wrote a **custom Pascal VOC XML → YOLO label converter** (parses `<object><name>`, `<bndbox>` tags, normalizes to YOLO cx/cy/w/h format) since Sorokh-Poth ships XML annotations, not YOLO txt.
- Freed disk space aggressively mid-run: deleted augmentation zips, deleted each class zip immediately after extraction, moved (not copied) images to save space.
- Final merged dataset: 3,151 train / 398 valid / 396 test images, with much better class coverage (rickshaw, cng, motorcycle, car, bus, truck, van all populated; e-rickshaw stayed at 0 — no dataset ever had e-rickshaw examples).
- Loaded Session 1's `best.pt` as the starting weights (`YOLO(SESSION1_MODEL)`) instead of fresh COCO weights — true fine-tuning, not retraining from scratch.
- YOLO11m, 30 epochs, batch 32, dual T4, ~44 minutes.
- **Final result: mAP50 = 0.958**, mAP50-95 = 0.753. Per-class breakdown: rickshaw 0.894, cng 0.988, motorcycle 0.994, car 0.928, bus 0.970, truck 0.981, van 0.949.
- File: `model_B_final/weights/best.pt` (38.6 MB).

**Final Model B: YOLO11m, 8-class local vehicle detector, mAP50 = 95.8%. e-rickshaw class remains untrained (zero examples across every dataset used) — a known limitation.**

Both models are exported to **ONNX** (opset 12, simplified) via `export_onnx.py` for CPU-only inference — no GPU needed on the deployment machine.

---

## 6. Phase 5 — Pipeline Finalization (18 July 2026)

`AegisEye_Pipeline_FINAL_ver_2.md` was written and declared the single source of truth ("if it's not in this file, it's not the plan").

Final production pipeline:
```
CCTV/IP camera → cv2.VideoCapture (process every 5th–10th frame)
  → Model A (accident/noaccident)
      → noaccident: loop, do nothing
      → accident: → Model B (vehicle classes)
          → F3 Severity Engine (optical flow, NOT a YOLO model)
          → F4 Digital Blackbox (10s pre-crash buffer → FFmpeg MP4)
          → F5 Emergency Alert (email, not SMS — see below)
          → F6 Insurance PDF Report
          → F7 Web Dashboard (FastAPI + frontend)
```
Clarified division: only Model A and Model B need GPU (training, already done on Kaggle). Everything from F3 onward is plain Python running on a laptop — no GPU, no cloud dependency after training.

---

## 7. Phase 6 — Backend Build (19 July 2026 onward)

Built in dependency order per `AegisEye_Backend_Build_Guide.md`:

1. **Core detection loop** (`Vehicle_Detector.py`) — became a **3-thread broadcast-delay architecture**: Reader thread (pulls every frame), Inference thread (runs Model A every `FRAME_SKIP`th frame, Model B + full pipeline only on confirmed accidents), Display thread (holds each frame until `t_produced + DISPLAY_DELAY_SECONDS`, plays at real FPS). This was necessary because CPU inference (~0.6–0.8s/frame) is far slower than the 33ms/frame display budget — naive single-threaded display froze the window entirely ("Not Responding"). Broadcast delay (like live TV) trades a few seconds of latency for perfectly smooth annotated playback at full inference quality.
2. **Rolling frame buffer** (`buffer.py`) — `collections.deque(maxlen=300)` (10s at 30fps), every frame copied in regardless of whether inference runs that frame, so evidence never depends on the frame-skip cadence.
3. **Severity Engine** (`Severity_Estimator.py`) — `cv2.calcOpticalFlowFarneback` on ROI-cropped pre-crash frames (accident bbox + 40px padding). Weighted score: motion spike 40%, accident confidence 30%, motion magnitude 20%, vehicle bonus 10%. Thresholds: ≥0.60 High, ≥0.35 Medium, else Low. Fully auditable — every component printed and embedded in the PDF report table.
4. **Digital Blackbox** (`Blackbox.py`) — first attempt used `cv2.VideoWriter` with `mp4v` codec; produced files that **no player could open** (`0xc00d36c4` error — obsolete codec). Fixed by switching to `imageio_ffmpeg.write_frames` piping raw BGR frames to real FFmpeg (`libx264`), bundled so no system FFmpeg install is needed.
5. **Vehicle Classifier wrapper** (`Vehicle_Classifier.py`) — runs Model B on the accident frame; if zero vehicles detected (crash frames are often motion-blurred wreckage), falls back to scanning the buffer at the 25%/50%/75% marks where the same vehicles were still intact and clearly visible. This fallback turned "Vehicles: None detected" into real classifications on every test video.
6. **Emergency Alert** (`SMS_Alert.py`) — see transport history below; final implementation is HTML-formatted Gmail SMTP email, severity color-coded, with the PDF report and MP4 clip attached directly (not linked).
7. **PDF Report** (`report.py`) — `fpdf2`, includes a clickable `file:///` link to the blackbox clip and the full severity-breakdown score table.
8. **FastAPI backend** (`server.py`) — in-memory incident store (not persisted across restarts — a known future-work item), three endpoints: `GET /api/incidents`, `GET /api/incidents/{index}/clip`, `GET /api/incidents/{index}/report`.
9. **Multi-camera demo** — since 4 simultaneous live inferences is impossible on the target CPU, this was solved by splitting time rather than resources: `annotated_export.py` pre-processes each video headless through the full pipeline, writing annotated MP4s plus `_events.json` sidecars (frame number, severity, vehicles, buffer range for every detection). `multi_playback.py` then does pure zero-inference grid playback (1/2/4-camera layouts). `playback_alerts.py`'s `PlaybackAlertManager` watches the playback frame counter and fires the full alert pipeline (clip re-extraction, PDF, email, on-screen fading red banner) in a background thread exactly when the pre-recorded accident frame is reached — so playback never stutters.

### Emergency alert transport — history of failures
1. **Twilio SMS** — blocked by Pakistani ISP DNS / free-trial restrictions.
2. **SendPK SMS** — failed due to dynamic IP whitelist issues.
3. **Telegram Bot API** — the API domain itself was blocked by the ISP.
4. **Gmail SMTP** — finally worked; became the permanent solution. All three earlier attempts are preserved as commented-out reference implementations inside `SMS_Alert.py`.

### Hard technical rules established (must never be violated in later code work)
- Inference must always run at **native 640×640 resolution**. A downscale-to-320×240 "for speed" experiment silently destroyed Model B's accuracy (it had never seen that input distribution during training) — this was a real, diagnosed bug, now fixed permanently.
- No single-threaded display — the 3-thread broadcast delay architecture is required.
- Cooldown and buffer-fill gates are counted in **video frames, not wall-clock seconds** — because frame-skipping decouples processing speed from video time; a wall-clock cooldown produced both "machine-gun" duplicate alerts and a "1-second blackbox clip" bug before this fix.
- ONNX loading + buffer fallback scan must be kept.
- Severity must be computed via optical flow, never YOLO class labels.
- Core files (`Vehicle_Classifier.py`, `Severity_Estimator.py`, `buffer.py`, `Blackbox.py`, `report.py`) are treated as untouchable unless absolutely necessary.
- The settings/presets system was built at one point, found to be the *cause* of the resolution-downscaling bug, and removed entirely.

### Known open issue
- Hardcoded Gmail and Twilio credentials are currently visible in the public repo's `config.py` and `SMS_Alert.py`. Flagged multiple times — must be scrubbed (moved to environment variables / `.env`) before any public sharing of the repo.

---

## 8. Phase 7 — Frontend (React dashboard, separate branch)

- Built as `aegiseye-frontend`: React 18 + TypeScript + Vite, Tailwind CSS (dark theme), Framer Motion, TanStack Query, Recharts, Zustand, React Router v6.
- Talks to the FastAPI backend's three live endpoints (`/api/incidents`, `/clip`, `/report`); a `/api/cameras` endpoint doesn't exist yet on the backend, so `cameras.ts` returns mock data until the backend adds it.
- Ships a "Demo Mode" (on by default) with rich simulated data so the team can present without a running backend.
- Pages: Dashboard, Live Cameras, Incidents (list + detail), Analytics, Settings.
- Explicitly documented as frontend-only — camera streaming, AI inference, severity scoring, blackbox generation, and PDF creation stay exclusively in the backend; the dashboard only displays results.

---

## 9. Phase 8 — Documentation (FYP Phase-I, ongoing as of this snapshot)

- Working from the university's official `FYP Phase-I Documentation Template`.
- Hard rule: **no hallucination** — every documentation claim must trace to real, verified facts from the project files or GitHub repo, never invented.
- For sections that don't apply to a product-based project (Research Hypothesis, Conceptual Framework, etc.), the doc marks them "Not applicable" with a one-line justification rather than inventing content.
- Workflow: unzip the DOCX → edit `word/document.xml` directly via paraId anchors → re-zip → validate with `validate.py` + LibreOffice headless → render with `pdftoppm` for visual proof before delivering. Each chapter is delivered as its own standalone PDF extracted from the filled DOCX.
- Progress as of last update: front matter (cover page, declaration, statement of submission, dedication) done; Chapters 1–3 done; Chapter 4 (System Design) partially complete.
- Two placeholders still unconfirmed: exact Project ID (`[TBD]`) and exact BSCS session years (`[confirm exact session]`).
- A Google Form for official university project registration was partially handled — ready-to-paste responses prepared for the Project Topic and Dataset Description fields (per `fyp_email.txt`, deadline was end of Dec 2026 / early Jan 2027, form due the Friday after receiving the email).

---

## 10. Current Status Snapshot

| # | Feature | Status |
|---|---------|--------|
| F1 | Accident Detection (Model A) | ✅ Done — mAP50 85.9% |
| F2 | Local Vehicle Recognition (Model B) | ✅ Done — mAP50 95.8% |
| F3 | Severity Score (optical flow) | ✅ Done |
| F4 | Digital Blackbox | ✅ Done |
| F5 | Emergency Alert (Gmail SMTP) | ✅ Done |
| F6 | Insurance PDF Report | ✅ Done |
| F7 | Web Dashboard (FastAPI + React) | 🟡 Backend done (3 endpoints); frontend built but camera endpoint still mocked |
| F8 | Multi-Camera Support | ✅ Done (pre-process + synchronized grid playback) |
| FYP Phase-I docs | Front matter + Ch.1–3 done, Ch.4 in progress | 🟡 |

## On the Horizon
- Finish Chapter 4 (System Design) and remaining Phase-I chapters.
- Confirm Project ID and exact BSCS session years.
- Wire the real `/api/cameras` endpoint into the frontend (currently mocked).
- Scrub hardcoded credentials from the public repo before wider sharing.
- SQLite persistence for the incident store (currently in-memory, resets on restart).
- Demo day preparation.

---

## 12. Hard Rules & Constraints (read before touching code)

These were each learned from a real, diagnosed bug — don't reintroduce them:

1. **Inference must always run at native 640×640 resolution.** Downscaling silently destroys Model B's accuracy (out-of-distribution input). Never resize a frame before it reaches Ultralytics.
2. **No single-threaded display.** The 3-thread broadcast-delay architecture (Reader → Inference → Display) is mandatory — a single thread trying to do both inference and display froze the window.
3. **Cooldown and buffer-fill gates are counted in video frames, never wall-clock seconds.** Frame-skipping decouples processing speed from video time; wall-clock timing caused both duplicate "machine-gun" alerts and a 1-second (near-empty) blackbox clip bug.
4. **ONNX loading + buffer fallback scan must be kept** in `Vehicle_Classifier.py`.
5. **Severity is computed via optical flow only — never a YOLO class label.** Severity classes were tried early and abandoned due to bad class imbalance in the training data.
6. **Core files are untouchable unless absolutely necessary:** `Vehicle_Classifier.py`, `Severity_Estimator.py`, `buffer.py`, `Blackbox.py`, `report.py`.
7. **No settings/presets system for resolution or quality.** One was built, found to be the direct cause of the downscaling bug (#1), and removed entirely — don't rebuild it without addressing why it failed.
8. **Documentation: no hallucination, ever.** Every claim, metric, or citation in FYP docs must trace to a real file or the repo. Unclear/inapplicable sections get "Not applicable" + a one-line reason, never invented content.
9. **Known unscrubbed secrets:** `config.py` and `SMS_Alert.py` currently contain hardcoded Gmail and Twilio credentials in the public repo. Don't add more hardcoded secrets, and flag this again if asked to prep the repo for public sharing.

---

## 13. Repository & Folder Structure

Two branches: `Aegis-Eye-Complete-Code-Backend-Version-1` (Python backend — note the `#` in the original folder name needs shell-quoting) and `Hammad's-Frontend-Version-1` (React dashboard).

### Backend (`aegiseye/`)
```
aegiseye/
├── main.py                      # Entry point — tkinter video-select GUI, settings, multi-camera demo launcher
├── config.py                    # All paths, thresholds, camera registry, Gmail/Twilio credentials (⚠️ unscrubbed)
├── export_onnx.py                # One-time .pt → .onnx converter for CPU inference
├── detect_cameras.py             # Standalone tool: scan webcams/IP streams, save GPS metadata to camera_locations.json
├── check_dependencies.py         # Pre-flight check: verifies all pip deps installed, auto-installs missing ones
│
├── core/                         # The detection engine
│   ├── Vehicle_Detector.py       #   3-thread pipeline (reader/inference/display); orchestrates everything
│   ├── Vehicle_Classifier.py     #   Model B wrapper + buffer fallback scan (untouchable core file)
│   ├── Severity_Estimator.py     #   Optical-flow severity scoring (untouchable core file)
│   ├── buffer.py                 #   Rolling deque frame buffer — the blackbox "memory" (untouchable core file)
│   ├── annotated_export.py       #   Headless pre-processing → annotated MP4 + _events.json sidecar
│   ├── multi_playback.py         #   Zero-inference 2x2 grid playback of pre-annotated videos
│   └── playback_alerts.py        #   Frame-accurate deferred alert firing during grid playback
│
├── services/                     # Triggered by a confirmed detection
│   ├── Blackbox.py                #   H.264 evidence clip via imageio-ffmpeg (untouchable core file)
│   ├── report.py                  #   PDF incident report via fpdf2 (untouchable core file)
│   └── SMS_Alert.py                #   Email alert — Gmail SMTP, HTML + PDF/clip attachments
│
├── api/
│   └── server.py                  # FastAPI: /api/incidents, /api/incidents/{i}/clip, /api/incidents/{i}/report
│
├── models/                        # Trained weights (git-ignored — too large for GitHub)
│   ├── Model_A.pt / Model_A.onnx  #   = model_A_v2_best.pt, renamed
│   └── Model_B.pt / Model_B.onnx  #   = model_B_final/weights/best.pt, renamed
│
├── Storage/                       # Runtime outputs (git-ignored)
│   ├── BlackBox-Clips/
│   ├── Reports/
│   ├── Annotated-Videos/          #   + matching *_events.json sidecars
│   └── Logs/
│
├── test_videos/                   # Sample accident footage for demo/testing
├── camera_locations.json          # Written by detect_cameras.py
├── settings.json                  # User's Frame Skip / Display Delay, git-ignored
└── requirements.txt
```

### Training notebooks (Kaggle, not part of the running app)
```
Documentation/NoteBooks/
├── aegiseye-model-a.ipynb              # Model A v1 — 3-class, then remapped to 3-class binary-ish, mAP50 0.628
├── aegiseye-model-a (2).ipynb          # Model A v2 — merged Severity+NTA, binary, mAP50 0.859 ← FINAL
├── model-a-v3-1.ipynb                  # Model A v3.1 — same data, 45 epochs, mAP50 0.856 (not used)
├── aegiseye-model-b-v3-session1.ipynb  # Model B session 1 — Rickshaw Accident + Auto-RickshawImageBD
└── model-b-session2 compete.ipynb      # Model B session 2 — fine-tune on Sorokh-Poth, mAP50 0.958 ← FINAL
```

### Frontend (`aegiseye-frontend/`)
```
aegiseye-frontend/
├── src/
│   ├── api/
│   │   ├── client.ts              # Base fetch client, reads VITE_API_BASE_URL
│   │   ├── incidents.ts           # Wraps GET /api/incidents, /clip, /report
│   │   ├── reports.ts             # Re-exports incidentService
│   │   └── cameras.ts             # ⚠️ MOCK DATA — /api/cameras doesn't exist on backend yet
│   ├── types/                     # Incident, Camera TS interfaces
│   ├── hooks/                     # useIncidents, useCameras (React Query)
│   ├── data/                      # Mock/demo data for Demo Mode
│   ├── store/                     # Zustand global state (demo mode, sidebar, API URL)
│   ├── layouts/DashboardLayout.tsx
│   ├── components/                # incidents/, cameras/, analytics/, demo/, shared/
│   └── pages/
│       ├── Dashboard.tsx
│       ├── LiveCameras.tsx
│       ├── Incidents.tsx
│       ├── IncidentDetail.tsx
│       ├── Analytics.tsx
│       └── Settings.tsx
├── package.json                   # React 18, Vite, Tailwind, Framer Motion, TanStack Query, Recharts, Zustand
├── vite.config.ts                 # Proxies /api → VITE_API_BASE_URL (default localhost:8000)
└── .env / .env.example            # VITE_API_BASE_URL
```

### Documentation
```
Documentation/
├── FYP_Phase-I_Documentation_Template_updated.docx   # Official university template being filled in
├── 0_..._FrontMatter_pages1-4.pdf                    # Cover, declaration, submission, dedication — done
├── 1_..._Chapter1_Introduction.pdf                   # Done
├── 2_..._Chapter2_LiteratureReview.pdf               # Done
├── 3_..._Chapter3_RequirementsAnalysis.pdf           # Done
├── 4_..._Chapter4_SystemDesign.pdf                   # In progress
├── 5_..._Chapter5_Implementation_OLD.pdf             # Superseded draft
├── frontend_screen_shots.pdf / backend_screen_shots.pdf
└── Submitted_Google_Form.pdf                         # University project-registration form
```

---

## 14. Quick Reference — Model Files & Config

### Final trained models
| File | Model | Classes | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `model_A_v2_best.pt` → `Model_A.pt` | YOLO11m | accident, noaccident | 0.859 | 0.701 |
| `model_B_final/weights/best.pt` → `Model_B.pt` | YOLO11m | rickshaw, e-rickshaw, cng, motorcycle, car, bus, truck, van | 0.958 | 0.753 |
| `best.pt` (early POC, unused in final system) | YOLOv8m-cls | accident, non-accident | 0.949 (accuracy, not mAP) | — |

### Key config values (`config.py`)
- `CONFIDENCE_THRESHOLD = 0.5` (Model A accident trigger)
- `MODEL_B_CONFIDENCE = 0.3` (deliberately permissive — crash-frame vehicles are often occluded)
- `COOLDOWN_SECONDS = 30` (counted in video frames, not wall-clock)
- `BUFFER_SECONDS = 10` (rolling blackbox buffer)
- `FRAME_SKIP = 15` (Model A runs every 15th frame — ~2 checks/sec at 30fps)
- `DISPLAY_DELAY_SECONDS = 3` (broadcast delay)
- Camera GPS default: University of Lahore (31.3656, 74.2190)

### Stack
Python, OpenCV, Ultralytics YOLO11m, ONNX Runtime, FastAPI, `smtplib` (Gmail SMTP), `fpdf2`, `imageio-ffmpeg`, `onnxruntime`. Frontend: React 18 + TypeScript + Vite + Tailwind.

---

## 15. Ideas for Future Development (not yet decided)

Brainstormed directions worth raising with the user before building — none of these are committed:

- **e-rickshaw class fix:** every dataset used for Model B had zero e-rickshaw examples. A small targeted scrape/labeling pass (even ~100–200 images) would close the one real gap in Model B's class coverage.
- **SQLite (or lightweight Postgres) for incident persistence** — the FastAPI store is in-memory and resets on every restart; already flagged as a known gap, but worth scoping as an actual task (schema: incident id, timestamp, camera_id, gps, severity, vehicles, clip_path, report_path).
- **`/api/cameras` real endpoint** — frontend is fully wired for it and just needs the backend route + `camera_locations.json` exposed via FastAPI.
- **Credential scrubbing** — move Gmail/Twilio secrets out of `config.py`/`SMS_Alert.py` into a `.env` file (`python-dotenv`), matching the "Open issue" already flagged; good first task if the repo is going public before submission.
- **WebSocket or SSE push** for live incident notifications on the dashboard, instead of polling — would make the "real-time" claim in the docs more literally true for the frontend too.
- **Night/low-light retraining data for Model A** — current datasets skew daytime; worth flagging as a documented limitation either way, but a small night-footage fine-tune could be a good "future work" chapter item even if not built this cycle.
- **Severity engine validation set** — the optical-flow weights (40/30/20/10) were tuned empirically; a small labeled validation set (human-rated Low/Medium/High on a handful of test videos) would let the docs cite an actual accuracy number for F3 instead of just describing the method.
- **Camera health/heartbeat** — `camera_locations.json` currently only stores static metadata; a simple "last frame seen" timestamp per camera would let the dashboard show true online/offline status instead of Demo Mode's simulated status.
