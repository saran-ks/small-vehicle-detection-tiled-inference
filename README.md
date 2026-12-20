# Small-Vehicle Detection in Drone Imagery using Tiled Inference

<!-- After creating the Zenodo release, replace XXXXXXX with your record number -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Pattern Recognition project (Phase 2), MSc Software Engineering, University of Europe for Applied Sciences**
Group 4: **Kalanivas Sabukuttan Nair Saran** and **Serene Kizhakkekara Jose** · Supervisor: **Prof. Dr. Raja Hashim Ali**

A CNN object detector (YOLOv8s) is trained on drone images to detect small vehicles. We compare:

1. **Transfer learning vs training from scratch:** the same YOLOv8s CNN, initialised from COCO-pretrained weights or from random weights.
2. **Full-frame vs tiled inference:** running the detector once on the whole image (downscaled or at native resolution) versus cutting the image into overlapping 640-px tiles and merging the results (SAHI-style).

A **web front end** (Gradio) lets you upload a drone image and compare both inference modes interactively.
**Live demo:** https://huggingface.co/spaces/kssaran/small-vehicle-detection (Hugging Face Spaces, free ZeroGPU).

![Web front end: tiled inference on a VisDrone image (640-px tile grid, 65 vehicles detected)](figures/app_screenshot.png)

---

## Research questions

| | Question |
|---|---|
| RQ1 | How well can an object detection model using full-frame inference detect small vehicles in drone images? |
| RQ2 | Can dividing an image into smaller parts help the model detect small vehicles better than using the full image? |
| RQ3 | How does tiled inference affect inference latency compared with full-frame inference? |
| RQ4 | To what extent do duplicate detections occur near tile boundaries after post-processing in tiled inference? |
| RQ5 | How much does transfer learning improve the CNN compared with training the same architecture from scratch? |

## Dataset

**VisDrone2019-DET** ([official repository](https://github.com/VisDrone/VisDrone-Dataset); downloaded automatically from the
[Ultralytics mirror](https://github.com/ultralytics/assets/releases)): RGB drone images, 960 × 540 to 2,000 × 1,500 px, 10 classes
(pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor). All ten classes are used for training and the per-class report; the full-frame vs tiled comparison uses the eight vehicle classes;
"small" = box area < 32 × 32 px (COCO definition).

| Split | Images | Labelled objects | Small | Use |
|---|---|---|---|---|
| train | 6,471 | 343,204 | 60 % | training |
| val | 548 | 38,759 | 69 % | model selection, analysis |
| test-dev | 1,610 | 75,102 | 68 % | final held-out evaluation |

The dataset is **not** included in this repository (licence: non-commercial research use); the notebooks download it.

## Method

| Step | Details |
|---|---|
| Preprocessing | VisDrone annotations → YOLO format (ignored regions removed); letterbox resizing to 1,280 px; pixel normalisation to [0, 1] |
| Augmentation | mosaic, random scale (±50 %) and translation (±10 %), horizontal flip, HSV colour jitter (training only) |
| CNN | YOLOv8s: CSPDarknet backbone (C2f, SPPF), PAN-FPN neck, anchor-free detection head; 11.1 M parameters |
| Training | Model A from scratch (random weights, 7 h) vs Model B transfer learning (COCO-pretrained, 8 h); same data and hyper-parameters; Kaggle Tesla T4 |
| Inference | Full-frame (640 px, 1,280 px, native) vs tiled (640-px tiles, 0 % / 20 % overlap; greedy NMM-IoS or IoU-NMS merging) |
| Metrics | mAP50, mAP50-95, AP_small, per-class precision/recall/AP, confusion matrix, small-vehicle recall, duplicates per image, latency |

## Results

**Transfer learning (1,280 px input):**

| Model | Initial weights | Val mAP50 | Val mAP50-95 | Test-dev mAP50 | Test-dev mAP50-95 | Test-dev precision / recall |
|---|---|---|---|---|---|---|
| A – from scratch | random | 0.482 | 0.291 | 0.398 | 0.231 | 0.513 / 0.415 |
| B – transfer learning | COCO-pretrained | **0.544** | **0.337** | **0.435** | **0.258** | **0.557 / 0.445** |

Transfer learning improves test-dev mAP50-95 by 12 % overall and by most on rare classes (bicycle +41 %, people +21 %,
pedestrian +19 %, truck +18 %); it also converges much faster (val mAP50-95 0.226 after one epoch vs 0.028 from scratch).

![Training curves: from scratch vs transfer learning](figures/05_training_curves.png)

**Full-frame vs tiled inference with Model B (VisDrone test-dev, eight vehicle classes):**

| Method | AP | AP_small | Small-vehicle recall | Duplicates / image | Count MAE | GPU latency |
|---|---|---|---|---|---|---|
| Full-frame, 640 px | 0.175 | 0.060 | 43 % | 0.95 | 8.85 | 12 ms |
| Full-frame, 1,280 px | 0.261 | 0.144 | 66 % | 1.18 | 5.28 | 37 ms |
| Full-frame, native resolution | **0.268** | **0.151** | 68 % | 1.11 | **5.09** | 49 ms |
| Tiled 640 px, 0 % overlap (NMM-IoS) | 0.231 | 0.132 | 68 % | 2.18 | 5.95 | 78 ms |
| Tiled 640 px, 20 % overlap (NMM-IoS) | 0.238 | 0.136 | 69 % | 2.36 | 5.77 | 80 ms |
| Tiled 640 px, 20 % overlap (IoU-NMS) | 0.255 | 0.143 | **70 %** | 2.50 | 7.04 | 80 ms |

![Full-frame vs tiled inference](figures/10_full_frame_vs_tiled.png)

Tiling recovers the small vehicles lost by downscaling (small-vehicle recall 43 % → 69 %), but with a fine-tuned model,
native-resolution single-pass inference gives the best AP and count error at lower latency. Tiled inference roughly doubles the
number of duplicate boxes (objects cut by tile boundaries are detected twice), and the merging rule trades recall against
over-counting. All figures and tables are produced by `notebooks/03_evaluation_and_analysis.ipynb` (see `figures/`).

## Repository structure

```
├── notebooks/
│   ├── 01_train_transfer_learning.ipynb   # Model B: fine-tune COCO-pretrained YOLOv8s on VisDrone
│   ├── 02_train_from_scratch.ipynb        # Model A: train YOLOv8s from random weights
│   └── 03_evaluation_and_analysis.ipynb   # dataset, preprocessing, augmentation, curves, test evaluation,
│                                          # confusion matrices, classification report, full-frame vs tiled,
│                                          # EigenCAM, error analysis
├── src/tiled_inference.py                 # full-frame / tiled inference and merging (used by notebook and app)
├── app/app.py                             # Gradio web front end
├── weights/                               # trained weights (see weights/README.md)
├── figures/                               # generated figures (see figures/README.md)
├── docs/Phase2_Proposal_Group4.docx       # project proposal
├── requirements.txt · LICENSE · CITATION.cff
```

## How to run

### 1. Notebooks (Kaggle, recommended)
Kaggle notebooks (with all outputs):
- Model B – transfer learning: https://www.kaggle.com/code/kssaran/finetune-yolov8s-visdrone
- Model A – from scratch: https://www.kaggle.com/code/kssaran/train-yolov8s-from-scratch-on-visdrone2019-det-no
- Evaluation and analysis: https://www.kaggle.com/code/kssaran/small-vehicle-detection-in-drone-imagery-using-til

1. `01_train_transfer_learning.ipynb` and `02_train_from_scratch.ipynb`: GPU T4, Internet on, **Save & Run All (Commit)** (about 8 h and 7 h).
2. `03_evaluation_and_analysis.ipynb`: add the two training notebooks as **inputs**, GPU T4, Internet on, Save & Run All (about 30 min).
   It writes all figures and tables to `outputs/` and `course_outputs.zip`. Set `TRAIN_MODELS = True` to train both models inside this notebook instead.

### 2. Web front end
Online (no installation): https://huggingface.co/spaces/kssaran/small-vehicle-detection

Locally:
```bash
git clone https://github.com/saran-ks/small-vehicle-detection-tiled-inference.git
cd small-vehicle-detection-tiled-inference
pip install -r requirements.txt
python app/app.py          # open http://127.0.0.1:7860
```
Upload a drone image, choose the inference mode (tiled, full-frame native / 1,280 / 640 px), the tile overlap, the merging rule and the
confidence threshold, then press **Detect**. The app shows the detections, the tile grid, the vehicle count per class and the processing time.
A GPU is optional; on a CPU, tiled inference of a 2,000 × 1,500 image takes a few seconds.

### 3. Use the detection code in Python
```python
import cv2, sys; sys.path.insert(0, "src")
from ultralytics import YOLO
from tiled_inference import detect, draw
model = YOLO("weights/visdrone_ft_best.pt")
img = cv2.imread("drone.jpg")
res = detect(model, img, mode="tiled", tile=640, overlap=0.2, conf=0.25, merge_method="nmm_ios")
cv2.imwrite("result.jpg", draw(img, res, model.names))
```

## References

- P. Zhu et al., "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI*, 2022 (VisDrone).
- F. C. Akyon, S. O. Altinuc and A. Temizel, "Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection," *IEEE ICIP*, 2022 (SAHI).
- G. Jocher et al., Ultralytics YOLOv8, https://github.com/ultralytics/ultralytics.

## Licence and citation

Code: MIT licence (see `LICENSE`). VisDrone data and images: subject to the VisDrone licence (non-commercial research use).
To cite this repository, use `CITATION.cff` or the Zenodo DOI above.

*AI assistance (Claude, Anthropic) was used for parts of the code and documentation; all results were produced and checked by the authors.*
