# AegisEye — Model A: Accident Detection

**Task:** Binary object detection — `accident` vs `noaccident`

**Architecture:** YOLO11m (Ultralytics)

**Production Version:** v2 (mAP50: 85.9%)

**Weight File Size:** 38.6 MB

**Training Platform:** Kaggle (2× Tesla T4 GPUs)

---

## What This Model Does

Model A is AegisEye's primary detection model. It watches every frame of a CCTV feed and answers one question: **is there an accident happening in this frame?** It draws bounding boxes around accident regions and non-accident (normal traffic) regions, outputting a confidence score for each detection.

Model A does not identify vehicle types, estimate severity, or do anything else — those are handled by downstream components (Model B for vehicles, optical flow engine for severity). This separation of concerns is deliberate: a single model trying to detect accidents AND classify vehicles AND score severity would need far more training data and would be harder to debug.

---

## Training History

Three versions of Model A were trained. Each iteration improved the dataset strategy.

### v1 — Single Dataset, 3 Classes (discarded)

| Parameter | Value |
|-----------|-------|
| Notebook | `aegiseye-model-a.ipynb` |
| Dataset | YOLOproject Severity (Roboflow) — 33,462 images |
| Classes | 3 — `accident`, `noaccident`, `vehicle` |
| Epochs | 30 |
| Batch Size | 32 |
| Image Size | 640×640 |
| GPUs | 2× Tesla T4 |
| Best mAP50 | 62.8% |

**Why it was discarded:** The 3-class approach (accident/noaccident/vehicle) diluted the model's focus. The "vehicle" class competed with "accident" for attention — a frame showing a crash also contains vehicles, creating ambiguous label conflicts. The model couldn't decide whether to label a crashing car as "accident" or "vehicle." Precision was only 55.7%.

**Lesson learned:** Accident detection should be strictly binary. Vehicle identification belongs in a separate model.

---

### v2 — Merged Datasets, Binary Classes (PRODUCTION)

| Parameter | Value |
|-----------|-------|
| Notebook | `aegiseye-model-a__2_.ipynb` |
| Datasets | YOLOproject Severity (Roboflow) + NTA Accident (Roboflow) |
| Classes | 2 — `accident` (class 0), `noaccident` (class 1) |
| Epochs | 30 |
| Batch Size | 32 |
| Image Size | 640×640 |
| GPUs | 2× Tesla T4 |
| Training Time | ~6.5 hours |
| **Best mAP50** | **85.9%** |
| Best mAP50-95 | 70.1% |
| Best Precision | 81.3% |
| Best Recall | 85.7% |

**This is the production model.** It outperformed v3 on generalization despite v3 using identical data with more epochs.

---

### v3 — Same Data, More Epochs (slightly worse)

| Parameter | Value |
|-----------|-------|
| Notebook | `model-a-v3-1.ipynb` |
| Datasets | Same as v2 (YOLOproject Severity + NTA Accident) |
| Classes | 2 — `accident`, `noaccident` |
| Epochs | 45 (15 more than v2) |
| Batch Size | 32 |
| Image Size | 640×640 |
| GPUs | 2× Tesla T4 |
| Best mAP50 | 85.6% |
| Best mAP50-95 | 69.8% |

**Why v2 was kept over v3:** v3 trained 50% longer but scored 0.3% lower on mAP50 (85.6% vs 85.9%). More epochs didn't help — the model had already converged by epoch 27. v2 generalizes slightly better on unseen YouTube test videos (Honda 125 crashes, rickshaw clips), likely because the shorter training avoided mild overfitting to the validation set.

---

## Datasets

Two datasets were merged into a single 40,856-image training corpus.

### Dataset 1: YOLOproject Severity (Roboflow)

| Property | Value |
|----------|-------|
| Source | Roboflow — workspace `yoloproject-xvrzl`, project `accident-952g1`, version 1 |
| Original Classes | 6 — Accident, Mild, Moderate, Noaccident, Severe, Vehicle |
| Original Size | 33,462 images (28,135 train / 3,513 valid / 1,814 test) |
| Original Boxes | 36,510 total |
| Format | YOLOv8 (images + `.txt` label files) |
| Download | Via Roboflow Python SDK |

**Remapping applied:** The 6 original severity classes were collapsed to 2 binary classes. All accident-related labels (Accident, Mild, Moderate, Severe) were remapped to class 0 (`accident`). Noaccident was remapped to class 1 (`noaccident`). The "Vehicle" class was **dropped entirely** (3,352 boxes removed) — vehicle detection is Model B's job.

| Original Class | Boxes | Remapped To |
|---------------|-------|-------------|
| Accident | 198 | → `accident` (0) |
| Mild | 134 | → `accident` (0) |
| Moderate | 6,586 | → `accident` (0) |
| Severe | 21,022 | → `accident` (0) |
| Noaccident | 5,928 | → `noaccident` (1) |
| Vehicle | 2,642 | → **DROPPED** |

After remapping: 33,080 images copied (382 images dropped because all their boxes were "Vehicle"-only, leaving empty labels).

### Dataset 2: NTA Accident (Roboflow)

| Property | Value |
|----------|-------|
| Source | Roboflow — workspace `nta-hiqre`, project `accident-z1fpf`, version 1 |
| Original Classes | 2 — Accident, Non Accident |
| Original Size | 7,779 images (6,803 train / ~650 valid / ~326 test) |
| Format | YOLOv8 |
| Download | Via Roboflow Python SDK |

**Remapping applied:** Already binary — Accident → class 0 (`accident`), Non Accident → class 1 (`noaccident`). No boxes dropped. 7,776 images copied (3 dropped due to empty labels).

### Merged Dataset Summary

| Split | Images |
|-------|--------|
| Train | 34,621 |
| Valid | 4,113 |
| Test | 2,122 |
| **Total** | **40,856** |

| Class | Train Boxes | Percentage |
|-------|------------|------------|
| `accident` (0) | 35,637 | 79.1% |
| `noaccident` (1) | 9,404 | 20.9% |

The class imbalance (4:1 accident-heavy) is intentional — the model needs to be aggressive about detecting accidents and conservative about dismissing them. Missing a real accident is far worse than a false alarm.

---

## Training Configuration

```yaml
model: yolo11m.pt          # YOLO11 medium — pretrained on COCO
data: model_a_merged/data.yaml
epochs: 30
imgsz: 640                  # MUST match inference resolution
batch: 32                   # Split across 2× T4 GPUs
device: [0, 1]              # Dual GPU training
patience: 10                # Early stopping if no improvement for 10 epochs
optimizer: AdamW (auto)     # Ultralytics auto-selects
augmentation: randaugment   # Default Ultralytics augmentation pipeline
amp: True                   # Mixed precision training
```

**Why YOLO11m?** The "medium" variant balances accuracy and inference speed. YOLO11n (nano) is faster but less accurate. YOLO11l/x are more accurate but too slow for real-time CPU inference on the target i5-6300U hardware. YOLO11m at 38.6 MB gives the best tradeoff for this project.

**Why 640×640?** This is YOLO11's default and optimal training resolution. All inference in the backend **must** run at native 640px to match. Downscaling to 320×240 for speed was tested and discarded — it destroyed detection accuracy (see v0.1–v0.2 in the backend README).

---

## Final Metrics (v2 Production)

```
Last 5 epochs:
 epoch  precision  recall  mAP50   mAP50-95
    26    0.800    0.857   0.857    0.700
    27    0.813    0.849   0.859    0.701    ← best mAP50
    28    0.810    0.849   0.857    0.700
    29    0.807    0.854   0.858    0.700
    30    0.808    0.855   0.857    0.699
```

The model converged around epoch 27. Additional training beyond this point showed no improvement and slight regression, confirming that 30 epochs was the right training length.

---

## .pt vs .onnx — What's the Difference and Why Both?

### `.pt` (PyTorch) — The Training Format

The `.pt` file is a native PyTorch checkpoint. It contains the model architecture definition, all learned weights, and training metadata. This is what Ultralytics produces during training and what you load with `YOLO('model.pt')`.

**Pros:** Full feature support (training, fine-tuning, export). Direct Ultralytics compatibility.
**Cons:** Slower inference on CPU. Requires the full PyTorch runtime (~500 MB of dependencies).

### `.onnx` (Open Neural Network Exchange) — The Deployment Format

The `.onnx` file is an exported, optimized version of the same model. It strips out training-specific metadata and represents the model as a static computation graph that can be executed by lightweight runtimes like `onnxruntime`.

**Pros:** 2–4× faster inference on CPU. Smaller runtime dependency (~30 MB for onnxruntime vs ~500 MB for PyTorch). Cross-platform (runs on Windows, Linux, ARM).
**Cons:** Cannot be fine-tuned or retrained. Export is a one-way conversion.

### How AegisEye Uses Both

```
Training (Kaggle):     yolo11m.pt → train → model_A_v2_best.pt
Export (one-time):     model_A_v2_best.pt → export_onnx.py → Model_A.onnx
Inference (runtime):   _load_model() checks for .onnx first → falls back to .pt
```

The backend's `_load_model()` function automatically prefers the ONNX file when it exists next to the `.pt` file. On the i5-6300U target hardware, ONNX inference runs at ~150ms per frame vs ~400ms for PyTorch — the difference between usable and unusable real-time performance.

### Export Command

```bash
python aegiseye/export_onnx.py
```

This converts both Model A and Model B from `.pt` to `.onnx` (opset 12, simplified). Run once after downloading the `.pt` files.

---

## How to Reproduce Training

1. Create a Kaggle notebook with **2× Tesla T4 GPU** accelerator
2. Add your Roboflow API key as a Kaggle secret named `Roboflow api key`
3. Upload `aegiseye-model-a__2_.ipynb` and run all cells in order
4. Training takes ~6.5 hours on dual T4
5. Download `best.pt` from the Kaggle Output tab
6. Rename to `Model_A.pt` and place in the `models/` directory

---

## Inference Configuration (Backend)

| Parameter | Value | Set In |
|-----------|-------|--------|
| Confidence threshold | 0.5 | `config.py → CONFIDENCE_THRESHOLD` |
| Inference resolution | Native 640px | Hardcoded (never downscale) |
| Frame skip | Every 15th frame | `config.py → FRAME_SKIP` |
| Cooldown | 30 seconds | `config.py → COOLDOWN_SECONDS` |
| Format preference | ONNX > PyTorch | `_load_model()` in `Vehicle_Detector.py` |
