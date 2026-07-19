# AegisEye — Complete Project Memory
**Last Updated:** 17 July 2026  
**Continue in new chat by pasting this entire file**

---

## Team
| Role | Name | ID |
|------|------|-----|
| Leader | Muhammad Abu Bakar | 70149605 |
| Member | Mian Daniyal Hassan | 70150006 |
| Member | (3rd member) | 70138719 |
| Supervisor | Sir Majid Hussain | SAP: 15793 |
| University | University of Lahore | — |
| Email | 70150006@student.uol.edu.pk | — |

---

## Project: AegisEye
AI-based real-time road accident detection system using CCTV cameras. Detects accidents, estimates severity, clips pre-crash video (digital blackbox), sends alerts to emergency services, generates insurance reports. Unique feature: detects local Pakistani vehicles (rickshaw, tuk-tuk, CNG, loader, 70cc bike).

---

## Current Status (17 July 2026)
- ✅ Kaggle API connected and working
- ✅ First model trained — best.pt — 94.9% accuracy (YOLOv8m-cls, 989 images, accident vs non-accident)
- ✅ best.pt saved to Google Drive at /MyDrive/aegiseye/best.pt
- ✅ All datasets downloaded and extracted to Google Drive
- ✅ Severity dataset downloaded to Kaggle-ready format
- ❌ Colab GPU quota exhausted — switch to Kaggle
- ❌ Model A (main model) not trained yet — start here next session
- ❌ Model B (local vehicles) not trained yet

---

## Accounts & API Keys
| Platform | Account | API Key / Notes |
|----------|---------|-----------------|
| Google Colab | University School account | 112GB Drive, T4 GPU free |
| Kaggle | Connected | API key: yaKW2WD4jE3VCxujcgI9 (kaggle.json on Drive) |
| Roboflow | daniyalhassan6390@gmail.com | API key: yaKW2WD4jE3VCxujcgI9 |
| GitHub | MianDaniyalHassan | Repo exists |

---

## Google Drive Structure
```
/MyDrive/aegiseye/
├── best.pt                          ← First model (94.9% accuracy, proof of concept)
├── PROGRESS.txt                     ← Progress log
├── memory.md                        ← This file
├── AegisEye_YOLO_Test.ipynb        ← Main Colab notebook
└── datasets/
    ├── nta_accident/                ← 6,803 train + 650 val + 326 test
    │   ├── train/images/ + labels/
    │   ├── valid/images/ + labels/
    │   ├── test/images/ + labels/
    │   └── data.yaml
    ├── severity_dataset/            ← 28,135 train + 3,513 val + 1,062 test
    │   ├── train/images/ + labels/  ← labels ARE there, yaml was wrong
    │   ├── valid/images/ + labels/
    │   ├── test/images/ + labels/
    │   └── data.yaml (FIXED with absolute paths)
    ├── rickshaw_accident/           ← 357 files
    │   ├── train/
    │   └── data.yaml
    ├── motorcycle_accident/         ← 15 video files (needs frame extraction)
    └── local_vehicles/
        ├── auto_rickshaw_bd/        ← 2,662 files (Images/ + Labels/)
        └── sorokh_poth_extracted/   ← 14,262 files (29 class folders)
```

---

## Dataset Links & Details

### Accident Detection Datasets (for Model A)

| Dataset | Link | Size | Classes | Format | Status |
|---------|------|------|---------|--------|--------|
| NTA Accident | https://universe.roboflow.com/nta-hiqre/accident-z1fpf | 6,803 train | Accident, Non Accident | YOLO detection | ✅ On Drive |
| Severity Dataset | https://universe.roboflow.com/yoloproject-xvrzl/accident-952g1 | 28,135 train | Accident, Mild, Moderate, Noaccident, Severe, Vehicle | YOLO detection | ✅ On Drive + downloaded to Colab /content/ |
| Rickshaw Accident | https://universe.roboflow.com/saumilyajj/accident-lv8ox | 357 total | Accident, Auto-rickshaw, Cars, E-rickshaw, Motorcycle, Truck | YOLO detection | ✅ On Drive |
| CCTV Accident Footage | https://kaggle.com/datasets/ckay16/accident-detection-from-cctv-footage | 249MB | Accident, Non Accident | Image classification | ✅ On Drive (zip) |

### Local Vehicle Datasets (for Model B)

| Dataset | Link | Size | Classes | Format | Status |
|---------|------|------|---------|--------|--------|
| Auto-RickshawImageBD | https://data.mendeley.com/datasets/bg6wvvhsjh/1 | 1,331 images | auto-rickshaw | Images + Labels | ✅ On Drive extracted |
| Sorokh-Poth | https://data.mendeley.com/datasets/7xvcvxgphb/1 | 9,809 images | Bike, Bus, Car, CNG, Leguna, Rickshaw, AutoRickshaw, Van, Truck, BiCycle | Separate folders per class | ✅ On Drive extracted |

### Download Commands

```python
# Severity Dataset (PRIMARY — use this for Model A)
from roboflow import Roboflow
rf = Roboflow(api_key="yaKW2WD4jE3VCxujcgI9")
project = rf.workspace("yoloproject-xvrzl").project("accident-952g1")
project.version(1).download("yolov8", location="/kaggle/working/severity_dataset")

# NTA Accident
project = rf.workspace("nta-hiqre").project("accident-z1fpf")
project.version(1).download("yolov8", location="/kaggle/working/nta_accident")

# Rickshaw Accident (has both accident + local vehicle labels)
project = rf.workspace("saumilyajj").project("accident-lv8ox")
project.version(3).download("yolov8", location="/kaggle/working/rickshaw_accident")

# CCTV Accident (Kaggle)
!kaggle datasets download -d ckay16/accident-detection-from-cctv-footage
```

---

## Models Plan

### Two Model Pipeline
```
CCTV Frame
    |
    v
Model A — Accident + Severity Detector
"Is this an accident? Mild/Moderate/Severe?"
    |
    v (only if accident detected)
Model B — Local Vehicle Classifier
"Rickshaw? CNG? Motorcycle? Loader?"
    |
    v
Severity Engine (optical flow)
    |
    v
Digital Blackbox (FFmpeg)
    |
    v
Twilio Alert
    |
    v
Web Dashboard
```

### Model A — Accident + Severity (TRAIN THIS FIRST)
- Architecture: YOLO11m
- Dataset: Severity Dataset (28,135 images)
- Classes: Accident, Mild, Moderate, Noaccident, Severe, Vehicle
- Epochs: 50
- Expected accuracy: 85-90%
- Builds AegisEye features: F1 (detection) + F3 (severity)
- Save as: model_A_best.pt

### Model B — Local Vehicle Detector (TRAIN SECOND)
- Architecture: YOLO11m
- Dataset: Rickshaw Accident + Auto-RickshawImageBD + Sorokh-Poth
- Classes: Auto-rickshaw, E-rickshaw, Motorcycle, Car, Truck, CNG, Loader
- Epochs: 50
- Expected accuracy: 80-85%
- Builds AegisEye feature: F2 (local vehicle recognition)
- Save as: model_B_best.pt

### Model Already Done (proof of concept only)
- best.pt — 94.9% accuracy — YOLOv8m-cls — accident vs non-accident only — 989 images

---

## Complete Kaggle Notebook (Next Session — Run This)

```python
# ============================================
# CELL 1 — Install
# ============================================
!pip install ultralytics roboflow --quiet
from ultralytics import YOLO
print("Ready ✅")
```

```python
# ============================================
# CELL 2 — Download Severity Dataset
# PRIMARY dataset for Model A
# 28,135 images — Accident/Mild/Moderate/Severe
# ============================================
from roboflow import Roboflow
rf = Roboflow(api_key="yaKW2WD4jE3VCxujcgI9")
project = rf.workspace("yoloproject-xvrzl").project("accident-952g1")
project.version(1).download(
    "yolov8",
    location="/kaggle/working/severity_dataset"
)
print("Dataset downloaded ✅")
```

```python
# ============================================
# CELL 3 — Fix data.yaml (Roboflow uses relative paths)
# ============================================
yaml_content = """
path: /kaggle/working/severity_dataset
train: train/images
val: valid/images
test: test/images
nc: 6
names:
  - Accident
  - Mild
  - Moderate
  - Noaccident
  - Severe
  - Vehicle
"""
with open('/kaggle/working/severity_dataset/data.yaml', 'w') as f:
    f.write(yaml_content)
print("yaml fixed ✅")
```

```python
# ============================================
# CELL 4 — Verify dataset before training
# ============================================
import os
for split in ['train', 'valid', 'test']:
    img_count = len(os.listdir(f'/kaggle/working/severity_dataset/{split}/images'))
    lbl_count = len(os.listdir(f'/kaggle/working/severity_dataset/{split}/labels'))
    print(f"{split}: {img_count} images, {lbl_count} labels")
```

```python
# ============================================
# CELL 5 — Train Model A
# YOLO11m — latest model, best accuracy
# 50 epochs — runs overnight on Kaggle
# Saves to /kaggle/working/model_A/weights/best.pt
# ============================================
from ultralytics import YOLO

model = YOLO('yolo11m.pt')

model.train(
    data='/kaggle/working/severity_dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    project='/kaggle/working',
    name='model_A'
)
print("Training complete ✅")
```

```python
# ============================================
# CELL 6 — Check results after training
# ============================================
import os
print("Model saved at:")
print("/kaggle/working/model_A/weights/best.pt")

# Show final accuracy
!cat /kaggle/working/model_A/results.csv | tail -1
```

---

## Kaggle Instructions
1. Go to kaggle.com/code → New Notebook
2. Right panel → Settings → Accelerator → GPU T4 x2
3. Right panel → Internet → On
4. Run cells 1-5 in order
5. Click Save & Run All (Commit) — runs in background even if tab closed
6. Come back when done → Download best.pt from output files
7. Upload best.pt to Google Drive at /MyDrive/aegiseye/model_A_best.pt

---

## Workflow Learned (What Works, What Doesn't)

### What Works
- Download datasets directly to /content/ or /kaggle/working/ (fast)
- Save only trained models (.pt files) to Google Drive (permanent)
- Fix Roboflow data.yaml absolute paths before training
- Validate dataset before training to catch errors early
- Use Kaggle for long training runs (background execution)

### What Doesn't Work
- Downloading datasets to Drive then copying to local (too slow, 45+ min)
- Training from Drive directly (0.1 MB/s read speed, 10x slower)
- Colab for long training (GPU quota runs out, disconnects)
- DCSASS dataset (general crime, not road accidents, empty folders)
- CCD dataset for training (7.61GB raw video, needs frame extraction)

### Common Errors Fixed
| Error | Cause | Fix |
|-------|-------|-----|
| No images found in train/images | data.yaml has relative paths | Rewrite yaml with absolute paths |
| Version number 1 is not found | Dataset version doesn't exist on Roboflow | Check project.versions() first |
| BadZipFile | Roboflow sent individual files not zip | Data was downloaded, just check folder |
| Cannot connect to GPU backend | Colab daily GPU quota exceeded | Switch to Kaggle |
| Runtime disconnected | Colab session timeout | Use Kaggle background execution |

---

## AegisEye Features Status
| # | Feature | Description | Status |
|---|---------|-------------|--------|
| F1 | Real-Time Accident Detection | Detect accident vs normal traffic | ⏳ Model A training next |
| F2 | Local Vehicle Recognition | Rickshaw, CNG, tuk-tuk, loader | ⏳ Model B after Model A |
| F3 | Impact Severity Score | Mild/Moderate/Severe classification | ⏳ Model A training next |
| F4 | Digital Blackbox | 10-second pre-crash clip via FFmpeg | ⬜ Not started |
| F5 | Emergency Alert | SMS via Twilio API | ⬜ Not started |
| F6 | Insurance Report | PDF report generation | ⬜ Not started |
| F7 | Web Dashboard | React or Reflex frontend | ⬜ Not started |
| F8 | Multi-Camera Support | Multiple CCTV streams | ⬜ Not started |

---

## Book Reference
- Primary model: Book Model #1 (YOLOv8) upgraded to YOLO11m
- Local vehicle model: Book Model #5 (UVH-26) + Model #6 (Auto-Rickshaw)
- Pipeline: Book Architecture.md Section 2.2
- Datasets: Book Part 3, Sections 3.1 and 3.2
- FYP Starter Book v2 saved to Drive: AegisEye_FYP_Starter_Book_v2
