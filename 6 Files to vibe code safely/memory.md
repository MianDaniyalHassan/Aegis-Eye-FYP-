# AegisEye — Project Memory

**Version:** 1.0 | **Date:** July 2026

This document is the project's institutional memory — decisions made, lessons learned, resources discovered, and context that shouldn't be lost when team members forget or when handing off to future contributors.

---

## 1. Project Identity

- **Project Name:** AegisEye
- **Full Title:** AI-Based Accident Detection & Alert System with Digital Blackbox
- **Team Leader:** Muhammad Abu Bakar (ID: 70149605)
- **2nd Member:** ID 70150006
- **3rd Member:** ID 70138719
- **Supervisor:** Sir Majid Hussain (SAP ID: 15793)
- **Institution:** University of Lahore
- **Email:** 70150006@student.uol.edu.pk
- **Proposal submitted:** April 30, 2026 (Google Forms)
- **Status:** Proposal accepted, 6th semester completed, summer vacation active

## 2. Timeline Context

| Event | Date | Notes |
|-------|------|-------|
| Proposal idea form submitted | Apr 30, 2026 | Via Google Forms to FYP coordinator |
| 6th semester ended | ~June 2026 | FYP idea accepted |
| Summer vacation | Jul-Aug 2026 | Current phase — preparation and data collection |
| 7th semester starts | ~Aug 2026 | 30% code + full documentation due by end |
| 7th semester ends | ~Dec 2026 | 30% code submission deadline |
| 8th semester | Jan-May 2027 | Full deployed working project due |

## 3. Key Decisions Made

### Decision 1: Use Pretrained Models, Not Train From Scratch

**Why:** Team has no prior deep learning project experience. Training from scratch requires massive data, compute, and expertise. Fine-tuning pretrained models is industry standard and achievable on free Colab GPUs within the timeline.

**Impact:** Entire model strategy built around YOLOv8/YOLO11 fine-tuning.

### Decision 2: Two-Model Pipeline (Accident + Vehicle Detection)

**Why:** No single dataset has both accident labels AND local vehicle labels. Separating the models allows training each on its best available data and combining at inference time.

**Impact:** Backend must handle two model outputs and merge them.

### Decision 3: CCTV-Focused, Not Dashcam

**Why:** Pakistan's infrastructure has CCTV cameras at intersections; dashcam adoption is negligible. CCTV gives fixed-angle overhead views which are more consistent for detection. This also differentiates from most existing research (which is dashcam-based).

**Impact:** Prioritize CCTV-angle datasets (UVH-26, PyTorch CNN CCTV) over dashcam datasets (CCD, DAD).

### Decision 4: Web Frontend (Not Mobile App)

**Why:** The target users (traffic police, control rooms) use desktop monitors. A web dashboard is also simpler to build and demo. Mobile app is out of scope for FYP.

### Decision 5: Software-Only (No Hardware)

**Why:** Team only has laptops with integrated graphics. No Raspberry Pi, no edge devices. All training on cloud (Colab/Kaggle), inference on CPU for demo.

## 4. Datasets Inventory

### Confirmed for Use

| Dataset | Source | Size | Format | Local Vehicle Classes | Accident Labels | Status |
|---------|--------|------|--------|----------------------|----------------|--------|
| Sorokh-Poth | Mendeley | 9,809 imgs | YOLO-compatible | rickshaw, CNG, leguna, bike, bus, car, truck, van, bicycle | No | To download |
| Auto-RickshawImageBD | Mendeley | 1,331 imgs | YOLO format | auto-rickshaw | No | To download |
| UVH-26 | arxiv/GitHub | 26,646 imgs | YOLO | 3-wheeler, bike, van, LCV, HCV, bus, car | No | To download |
| NTA Accident (Roboflow) | Roboflow | 9,950 imgs | YOLOv8 | No | Yes (binary) | To download |
| YOLOproject Severity | Roboflow | 41,200 imgs | YOLOv8 | No | Yes (Mild/Moderate/Severe) | To download |
| HuggingFace Motorcycle | HuggingFace | 136 videos | Video classification | motorcycle | Yes (binary) | To download |
| SAFE DRIVE | Kaggle | Annotated | Varies | Pakistan-specific | Yes | To download |

### Discovered But Not Yet Evaluated

| Dataset | Source | Notes |
|---------|--------|-------|
| saumilyajj/accident | Roboflow | 177 images with BOTH accident + rickshaw labels — rare, use for validation |
| Poribohon-BD | GitHub | Bangladesh vehicle dataset, rickshaw/CNG classes |
| DAD (Dashcam Accident) | arxiv | 678 users, motorcycle-heavy, dashcam angle |
| CADP | Academic | CCTV-perspective crash videos |
| DETRAC | Academic | Vehicle detection + tracking benchmark |
| D2-City | Academic | 10,000+ dashcam accident clips |

## 5. Model Selection Rationale

| Rank | Model | Why Selected | Why Not Higher |
|------|-------|-------------|----------------|
| #1 | YOLOv8 Accident (~91%) | Best accuracy, most beginner-friendly, huge community | — |
| #2 | Roboflow Hosted | Zero training needed, instant demo | Can't customize, no local vehicle support |
| #5 | UVH-26 | Only model pre-trained on South Asian vehicles | Requires more ML experience to fine-tune |

## 6. Technical Challenges Identified

| Challenge | Status | Planned Solution |
|-----------|--------|-----------------|
| No Pakistani vehicle crash clips exist | Confirmed gap | Composite detection: separate vehicle + accident models |
| Colab GPU session limits (12h free) | Known | Rotate Colab ↔ Kaggle, checkpoint every 10 epochs |
| Team has no deep learning project experience | Known | Follow starter book step-by-step, use proven notebooks |
| Laptops have only integrated graphics | Known | All training on cloud, only frontend runs locally |
| YOLO format inconsistencies between datasets | Expected | Standardize through Roboflow upload/export pipeline |
| Optical flow speed estimation from fixed CCTV may be inaccurate | Expected | Calibrate with known distances in frame, test extensively |

## 7. Competitor Analysis (from Proposal Defence)

| Competitor | What It Does | What It Lacks (AegisEye's Advantage) |
|-----------|-------------|-------------------------------------|
| e-Challan (Pakistan) | ANPR, traffic violations, digital challans | No accident detection, no severity scoring, no evidence clipping |
| Hikvision Smart Surveillance | Object detection, motion alerts, cloud storage | No accident-specific detection, no emergency alert integration |
| Manual CCTV Monitoring | Operators watch screens | Human fatigue, 24/7 coverage impossible, no automation |

**AegisEye USP:** Only system that detects accidents + estimates severity + auto-clips evidence + alerts emergency services — all automatically, with local vehicle awareness.

## 8. Supervisor Defence Preparation

Key questions the supervisor will likely ask, and the answers:

- **"Has this been done before?"** → Accident detection exists in research, but no system combines severity scoring from fixed CCTV + digital blackbox + emergency dispatch + local vehicle awareness.
- **"What about false positives?"** → Confidence thresholding, confusion matrix evaluation, human verification step before real alert dispatch.
- **"What's the research contribution?"** → Novel severity quantification model + first accident detection system trained on South Asian local vehicles.
- **"What about privacy?"** → Only 10-second clips retained, no continuous storage, faces can be blurred.

## 9. Links & Resources

### Project References

- Claude research chat: https://claude.ai/share/1df60a05-3fc6-489d-bc00-b383906990ee
- Ultralytics YOLOv8 docs: https://docs.ultralytics.com/
- Ultralytics YOLO11 docs: https://docs.ultralytics.com/models/yolo11/
- OpenCV optical flow: https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
- FastAPI docs: https://fastapi.tiangolo.com/
- Twilio Python SDK: https://www.twilio.com/docs/sms/quickstart/python
- FFmpeg documentation: https://ffmpeg.org/documentation.html
- Reflex framework: https://reflex.dev/
- Figma (free for students): https://www.figma.com/education/
- Anima (Figma to React): https://www.animaapp.com/

### Figma Dashboard UI Kits (free, for reference)

- Search Figma Community: "admin dashboard", "monitoring dashboard", "analytics dashboard"
- Look for dark-themed kits with sidebar navigation

### Academic References

- UVH-26 paper: arxiv.org/abs/2511.02563
- DAD dataset paper: arxiv.org/pdf/2505.07611
- A3D dataset paper: arxiv.org/pdf/1903.00618

## 10. Lessons Learned (Update as project progresses)

*This section should be updated throughout the project.*

| Date | Lesson | Context |
|------|--------|---------|
| Jul 2026 | Start with the simplest working version, not the perfect one | Planning phase — temptation to build everything at once |
| Jul 2026 | No dataset exists for the exact problem — and that's actually the contribution | Dataset research phase |
| — | *(add lessons as you learn them)* | — |

## 11. Glossary

| Term | Meaning |
|------|---------|
| YOLO | You Only Look Once — a fast object detection model architecture |
| mAP | Mean Average Precision — standard metric for object detection accuracy |
| Fine-tuning | Taking a pretrained model and training it further on your specific data |
| Transfer learning | Using knowledge from one task (general object detection) to help with another (accident detection) |
| Optical flow | Technique to estimate motion between consecutive video frames |
| RTSP | Real Time Streaming Protocol — how IP cameras stream video |
| Bounding box | Rectangle drawn around a detected object in an image |
| Epoch | One complete pass through the entire training dataset |
| Batch size | Number of images processed together in one training step |
| Checkpoint | Saved snapshot of model weights during training |
| Inference | Running a trained model on new data to get predictions |
| Confidence threshold | Minimum prediction probability to consider a detection valid |
| Confusion matrix | Table showing correct vs. incorrect predictions for each class |
| F1 Score | Harmonic mean of precision and recall — balances both |
| COCO | Common Objects in Context — large dataset YOLO is pretrained on |
| ONNX | Open Neural Network Exchange — format for optimized model deployment |
