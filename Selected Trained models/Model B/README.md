# AegisEye — Model B: Pakistani Vehicle Classification

**Task:** Multi-class object detection — 8 South Asian vehicle types

**Architecture:** YOLO11m (Ultralytics)

**Production Version:** Final (mAP50: 95.8%)

**Weight File Size:** 38.6 MB

**Training Platform:** Kaggle (2× Tesla T4 GPUs)

**Training Strategy:** 2-session progressive fine-tuning

---

## What This Model Does

Model B is AegisEye's vehicle classification model. When Model A detects an accident, Model B runs on the same frame to identify **which vehicles are involved**. It detects and classifies 8 vehicle types commonly found on Pakistani and South Asian roads — including rickshaws, CNGs, and motorcycles that Western-trained models completely miss.

This is the project's core differentiator. Existing accident detection systems are trained on datasets filmed in the US, Europe, or China. They recognize cars and trucks but have never seen a CNG auto-rickshaw, a Qingqi loader, or a Honda CD-70. Model B fills that gap.

---

## Training Strategy: 2-Session Progressive Fine-Tuning

Model B was trained across two separate Kaggle sessions because the combined dataset (~14 GB) exceeds Kaggle's 19.5 GB disk limit. The solution: train on the smaller datasets first, then fine-tune that model on the larger dataset in a second session.

```
Session 1: COCO pretrained yolo11m.pt
     │
     │  Train on Rickshaw Accident + Auto-RickshawImageBD
     │  (1,507 images, 40 epochs)
     │
     ▼
Session 1 Output: model_B_s1/best.pt (mAP50: 81.6%)
     │
     │  Upload to Kaggle as a Dataset
     │  Attach to Session 2 notebook via "Add Data"
     │
     ▼
Session 2: Fine-tune model_B_s1/best.pt
     │
     │  Train on Sorokh-Poth (4,449 images, 30 epochs)
     │
     ▼
Session 2 Output: model_B_final/best.pt (mAP50: 95.8%)  ← PRODUCTION
```

This progressive approach worked better than it had any right to — Session 1's rickshaw-heavy dataset gave the model a strong foundation for South Asian vehicles, and Session 2's balanced Sorokh-Poth dataset rounded out the other classes.

---

## Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | `rickshaw` | Traditional human-pulled and auto-rickshaws |
| 1 | `e-rickshaw` | Electric rickshaws (battery-powered) |
| 2 | `cng` | CNG-powered auto-rickshaws (3-wheelers) |
| 3 | `motorcycle` | Motorcycles and bikes (Honda CD-70, Honda 125, etc.) |
| 4 | `car` | Cars of all types |
| 5 | `bus` | Buses (city buses, intercity coaches) |
| 6 | `truck` | Trucks and heavy vehicles |
| 7 | `van` | Vans, microbuses, and Legunas |

---

## Session 1: Foundation Training

| Parameter | Value |
|-----------|-------|
| Notebook | `aegiseye-model-b-v3-session1.ipynb` |
| Base Model | `yolo11m.pt` (COCO pretrained) |
| Datasets | Rickshaw Accident (Roboflow) + Auto-RickshawImageBD (Mendeley) |
| Total Images | 1,507 (1,240 train / 133 valid / 134 test) |
| Epochs | 40 |
| Batch Size | 32 |
| Image Size | 640×640 |
| GPUs | 2× Tesla T4 |
| Patience | 10 (early stopping) |
| Best mAP50 | 81.6% |

### Session 1 — Dataset 1: Rickshaw Accident (Roboflow)

| Property | Value |
|----------|-------|
| Source | Roboflow — workspace `saumilyajj`, project `accident-lv8ox`, version 3 |
| Original Classes | 6 — Accident, Auto-rickshaw, Cars, E-rickshaw, Motorcycle, Truck |
| Original Size | ~180 images (177 train) |
| Total Boxes | 502 |
| Format | YOLOv8 |

**Remapping applied:**

| Original Class | Boxes | Remapped To |
|---------------|-------|-------------|
| Accident | 79 | → **DROPPED** (accident detection is Model A's job) |
| Auto-rickshaw | 90 | → `rickshaw` (0) |
| Cars | 120 | → `car` (4) |
| E-rickshaw | 2 | → `e-rickshaw` (1) |
| Motorcycle | 34 | → `motorcycle` (3) |
| Truck | 177 | → `truck` (6) |

After remapping: 423 boxes kept, 79 "Accident" boxes dropped.

### Session 1 — Dataset 2: Auto-RickshawImageBD (Mendeley)

| Property | Value |
|----------|-------|
| Source | Mendeley Data — DOI: `10.17632/bg6wvvhsjh.1` |
| Citation | Auto-RickshawImageBD: An Image Dataset for Auto-Rickshaw Detection |
| Original Classes | 1 — auto-rickshaw (Pascal VOC XML annotations) |
| Original Size | 1,331 images + 1,331 XML annotation files |
| Download Size | 3.64 GB |
| Format | Pascal VOC XML (converted to YOLO format in notebook) |

**Conversion:** Each XML annotation was parsed for bounding box coordinates, converted from Pascal VOC format (xmin/ymin/xmax/ymax absolute pixels) to YOLO format (center_x/center_y/width/height normalized), and assigned class ID 0 (`rickshaw`).

### Session 1 — Merged Dataset

| Split | Images |
|-------|--------|
| Train | 1,240 |
| Valid | 133 |
| Test | 134 |

| Class | Train Boxes | Note |
|-------|------------|------|
| `rickshaw` (0) | 2,154 (86.6%) | Dominant class — intentional for foundation |
| `e-rickshaw` (1) | 2 (0.1%) | Near-zero — relies on Session 2 |
| `cng` (2) | 0 (0.0%) | Zero — will learn from Sorokh-Poth in Session 2 |
| `motorcycle` (3) | 34 (1.4%) | Low — will improve in Session 2 |
| `car` (4) | 120 (4.8%) | — |
| `bus` (5) | 0 (0.0%) | Zero — will learn from Sorokh-Poth in Session 2 |
| `truck` (6) | 177 (7.1%) | — |
| `van` (7) | 0 (0.0%) | Zero — will learn from Sorokh-Poth in Session 2 |

**Session 1 was intentionally rickshaw-heavy.** Three classes (cng, bus, van) had zero training examples at this stage. The goal was to give the model a strong South Asian vehicle foundation, then balance it with Sorokh-Poth in Session 2.

### Session 1 — Results

```
Last 5 epochs:
 epoch  precision  recall  mAP50   mAP50-95
    31    0.795    0.747   0.816    0.444
    32    0.831    0.690   0.800    0.440
    33    0.775    0.726   0.785    0.435
    34    0.825    0.729   0.799    0.445
    35    0.823    0.733   0.804    0.437
```

mAP50 of 81.6% with 3 classes having zero training data is a strong Session 1 result. The model learned rickshaw detection very well and transferred some COCO knowledge for cars and trucks.

---

## Session 2: Fine-Tuning on Sorokh-Poth

| Parameter | Value |
|-----------|-------|
| Notebook | `model-b-session2_compete.ipynb` |
| Base Model | `model_B_s1/best.pt` (Session 1 output, uploaded as Kaggle Dataset) |
| Dataset | Sorokh-Poth (Mendeley) — balanced Bangladeshi road vehicle dataset |
| Total Images | 4,449 (3,561 train / 444 valid / 444 test) |
| Epochs | 30 |
| Batch Size | 32 |
| Image Size | 640×640 |
| GPUs | 2× Tesla T4 |
| Patience | 10 |
| **Best mAP50** | **95.8%** |
| Best mAP50-95 | 75.4% |

### Session 2 — Dataset: Sorokh-Poth (Mendeley)

| Property | Value |
|----------|-------|
| Source | Mendeley Data — DOI: `10.17632/7xvcvxgphb.1` |
| Citation | Sorokh-Poth: A Balanced Bangladeshi Road Vehicle Image Dataset |
| Original Classes | 10 folders — AutoRickshaw, BiCycle, Bike, Bus, Car, CNG, Leguna, Rickshaw, Truck, VAN |
| Original Size | ~5,000 images + Pascal VOC XML annotations per class |
| Download Size | 9.38 GB |
| Format | Pascal VOC XML (converted to YOLO format in notebook) |

**Remapping applied:**

| Sorokh-Poth Folder | Images | Annotations | Remapped To |
|-------------------|--------|-------------|-------------|
| AutoRickshaw | 501 | 501 | → `rickshaw` (0) |
| BiCycle | — | — | → **SKIPPED** (not in our class list) |
| Bike | 502 | 501 | → `motorcycle` (3) |
| Bus | 591 | 591 | → `bus` (5) |
| Car | 570 | 570 | → `car` (4) |
| CNG | 524 | 524 | → `cng` (2) |
| Leguna | 321 | 321 | → `van` (7) |
| Rickshaw | 381 | 375 | → `rickshaw` (0) |
| Truck | 537 | 537 | → `truck` (6) |
| VAN | 519 | 519 | → `van` (7) |

After merging with Session 1's remapped data:

| Class | Train Boxes | Session 1 | Sorokh-Poth |
|-------|------------|-----------|-------------|
| `rickshaw` (0) | 314 | ✅ 2,154 | +876 |
| `e-rickshaw` (1) | 0 | 2 only | 0 |
| `cng` (2) | 421 | 0 | +524 |
| `motorcycle` (3) | 396 | 34 | +501 |
| `car` (4) | 459 | 120 | +570 |
| `bus` (5) | 473 | 0 | +591 |
| `truck` (6) | 413 | 177 | +537 |
| `van` (7) | 685 | 0 | +840 |

Sorokh-Poth filled all the gaps from Session 1. Every class except `e-rickshaw` now has substantial training data. The e-rickshaw class relies entirely on COCO transfer learning and the 2 examples from Session 1.

### Session 2 — Results

```
Last 5 epochs:
 epoch  precision  recall  mAP50   mAP50-95
    26    0.907    0.908   0.950    0.730
    27    0.917    0.900   0.951    0.734
    28    0.924    0.906   0.954    0.739
    29    0.921    0.916   0.959    0.750     ← best mAP50
    30    0.929    0.913   0.957    0.754
```

**14.2% mAP50 improvement** over Session 1 (81.6% → 95.8%). Precision jumped from 82.3% to 92.9%, and recall from 73.3% to 91.6%. The progressive fine-tuning strategy worked.

---

## Complete Dataset Summary

### All Sources Combined

| # | Dataset | Source | Images | Role |
|---|---------|--------|--------|------|
| 1 | Rickshaw Accident | Roboflow (`saumilyajj/accident-lv8ox` v3) | 177 | Session 1 — vehicle annotations from accident scenes |
| 2 | Auto-RickshawImageBD | Mendeley (`10.17632/bg6wvvhsjh.1`) | 1,331 | Session 1 — pure rickshaw detection corpus |
| 3 | Sorokh-Poth | Mendeley (`10.17632/7xvcvxgphb.1`) | ~4,500 | Session 2 — balanced 10-class Bangladeshi vehicles |

**Total unique images across both sessions:** ~6,000
**Total download size:** ~13 GB
**Region:** All three datasets are from South Asia (Bangladesh/Pakistan) — this is critical because Western datasets don't contain rickshaws, CNGs, or Legunas.

---

## .pt vs .onnx — What's the Difference and Why Both?

### `.pt` (PyTorch) — The Training Format

The `.pt` file is a native PyTorch checkpoint containing the model's architecture, learned weights, optimizer state, and training metadata. This is the format Ultralytics produces during training.

**Use case:** Training, fine-tuning, exporting to other formats.
**Inference speed (i5-6300U CPU):** ~400ms per frame.
**Runtime dependency:** Full PyTorch (~500 MB installed).

### `.onnx` (Open Neural Network Exchange) — The Deployment Format

The `.onnx` file is an exported, frozen computation graph optimized for inference. It strips all training metadata and represents the model as a static sequence of tensor operations that `onnxruntime` can execute with hardware-specific optimizations (CPU vectorization, memory layout).

**Use case:** Production inference only. Cannot be retrained.
**Inference speed (i5-6300U CPU):** ~150ms per frame (2–4× faster than `.pt`).
**Runtime dependency:** `onnxruntime` (~30 MB installed).

### Why AegisEye Ships Both

The `.pt` file is the source of truth — you need it if you ever want to retrain or export to a new format. The `.onnx` file is what actually runs in production because the i5-6300U CPU cannot sustain real-time inference at PyTorch speeds. The backend's `_load_model()` function checks for `.onnx` first and falls back to `.pt`:

```python
def _load_model(pt_path):
    onnx_path = pt_path.replace(".pt", ".onnx")
    if os.path.exists(onnx_path):
        return YOLO(onnx_path, task="detect")   # 2-4x faster
    return YOLO(pt_path)                         # fallback
```

### Export Command

```bash
python aegiseye/export_onnx.py
```

Converts both Model A and Model B to ONNX (opset 12, simplified). Run once after placing `.pt` files in `models/`.

---

## Training Configuration

### Session 1

```yaml
model: yolo11m.pt                # COCO pretrained
data: model_b_dataset/data.yaml
epochs: 40
imgsz: 640
batch: 32
device: [0, 1]                   # Dual T4
patience: 10
```

### Session 2

```yaml
model: model_B_s1/best.pt        # Session 1 output (NOT COCO)
data: model_b_dataset/data.yaml
epochs: 30
imgsz: 640
batch: 32
device: [0, 1]
patience: 10
```

The key difference: Session 2 starts from Session 1's weights, not from COCO. This is progressive fine-tuning — the model retains its rickshaw expertise while learning new classes.

---

## How to Reproduce Training

### Session 1

1. Create a Kaggle notebook with **2× Tesla T4 GPU** accelerator
2. Add your Roboflow API key as a Kaggle secret named `Roboflow api key`
3. Upload `aegiseye-model-b-v3-session1.ipynb` and run all cells
4. For `Auto-RickshawImageBD`: go to [Mendeley](https://data.mendeley.com/datasets/bg6wvvhsjh/1), click Download, copy the URL (expires in 5 min), and paste into Cell 2
5. Training takes ~3 hours on dual T4
6. **Do not download `best.pt` to your computer.** Instead, use Kaggle's "Add Input" feature from Session 2's notebook to link directly to Session 1's output. This avoids the `.pt` re-extraction issue (Kaggle auto-extracts `.pt` files because they're internally zip archives).

### Session 2

1. Create a new Kaggle notebook with **2× Tesla T4 GPU**
2. Attach Session 1's output via **+ Add Data → Your Work → Session 1 notebook**
3. Upload `model-b-session2_compete.ipynb` and run all cells
4. For `Sorokh-Poth`: go to [Mendeley](https://data.mendeley.com/datasets/7xvcvxgphb/1), click Download, copy the URL (expires in 5 min), and paste into Cell 2
5. Training takes ~4 hours on dual T4
6. Download `best.pt` from the Output tab → rename to `Model_B.pt`

---

## Inference Configuration (Backend)

| Parameter | Value | Set In |
|-----------|-------|--------|
| Confidence threshold | 0.3 | `config.py → MODEL_B_CONFIDENCE` |
| Inference resolution | Native 640px | Hardcoded (never downscale) |
| When it runs | Only after Model A detects an accident | `Vehicle_Detector.py` |
| Format preference | ONNX > PyTorch | `_load_model()` |

Model B's lower confidence threshold (0.3 vs Model A's 0.5) is intentional — when an accident is confirmed, we want to catch every vehicle in the scene even at lower confidence, since the cost of missing a vehicle is higher than a false classification.

---

## Known Limitations

1. **`e-rickshaw` has near-zero training data** (2 examples total) — detection of electric rickshaws is unreliable. Would need a dedicated e-rickshaw dataset to fix.
2. **BiCycle class was skipped** — pedal bicycles are not detected. Could be added as a 9th class with a bicycle dataset.
3. **Sorokh-Poth is Bangladeshi, not Pakistani** — the vehicles are visually similar but not identical (different license plates, paint schemes). Performance on specifically Pakistani footage may vary slightly.
4. **Annotation format conversion** — Sorokh-Poth and Auto-RickshawImageBD use Pascal VOC XML, which had to be converted to YOLO format. Some corrupt JPEGs were auto-repaired during training.
