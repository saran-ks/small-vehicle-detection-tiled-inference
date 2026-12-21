# Small-Vehicle Detection in Drone Imagery using Tiled Inference

<!-- After creating the Zenodo release, replace XXXXXXX with your record number -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)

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
| Training | Model A from scratch (random weights) vs Model B transfer learning (COCO-pretrained); same data, input size, batch, augmentation and seed; time budgets 7 h vs 8 h and early-stopping patience 30 vs 20 (neither run stopped early: 76 vs 79 epochs); Kaggle Tesla T4 |
| Inference | Full-frame (640 px, 1,280 px, native) vs tiled (640-px tiles, nominal 0 / 10 / 20 / 30 % overlap; NMM-IoS, IoU-NMS, IoS-NMS, no merging, class-agnostic NMM) |
| Metrics | COCO AP / AP50 / AP_small; class-aware one-to-one recall (overall and by size); error taxonomy (duplicates, tile fragments, class confusion, other false positives, misses); duplicates by distance from internal tile edges; count error; latency (mean / median / P95); paired bootstrap 95 % CIs |

## Results

**Transfer learning (1,280 px input):**

| Model | Initial weights | Val mAP50 | Val mAP50-95 | Test-dev mAP50 | Test-dev mAP50-95 | Test-dev precision / recall |
|---|---|---|---|---|---|---|
| A – from scratch | random | 0.482 | 0.291 | 0.398 | 0.231 | 0.513 / 0.415 |
| B – transfer learning | COCO-pretrained | **0.544** | **0.337** | **0.435** | **0.258** | **0.557 / 0.445** |

Transfer learning improves test-dev mAP50-95 by 12 % overall and by most on rare classes (bicycle +41 %, people +21 %,
pedestrian +19 %, truck +18 %); it also converges much faster (val mAP50-95 0.226 after one epoch vs 0.028 from scratch).

![Training curves: from scratch vs transfer learning](figures/05_training_curves.png)

**Full-frame vs tiled inference with Model B (VisDrone test-dev: 1,610 images, 47,720 vehicles of the eight vehicle classes):**

| Method | AP | AP_small | Small-vehicle recall | Count MAE | Median latency |
|---|---|---|---|---|---|
| Full-frame, 640 px | 0.175 | 0.060 | 35.0 % | 8.85 | 12 ms |
| Full-frame, 1,280 px | 0.261 | 0.144 | 56.5 % | 5.28 | 39 ms |
| Full-frame, native resolution | **0.268** | **0.151** | 58.3 % | 5.09 | 44 ms |
| Tiled 640 px, nominal 0 % overlap (NMM-IoS) | 0.231 | 0.132 | 58.6 % | 5.95 | 85 ms |
| Tiled 640 px, 10 % overlap (NMM-IoS) | 0.238 | 0.135 | 59.4 % | 5.80 | 86 ms |
| Tiled 640 px, 20 % overlap (NMM-IoS) | 0.238 | 0.136 | 59.5 % | 5.77 | 86 ms |
| Tiled 640 px, 30 % overlap (NMM-IoS) | 0.238 | 0.136 | 59.4 % | 5.79 | 86 ms |
| Tiled 640 px, 20 % overlap (IoU-NMS) | 0.255 | 0.143 | **60.7 %** | 7.04 | 85 ms |
| Tiled 640 px, 20 % overlap (NMM-IoS, class-agnostic) | 0.215 | 0.122 | 56.6 % | **4.88** | – |

![Full-frame vs tiled inference](figures/10_full_frame_vs_tiled.png)

**Extra and missing boxes per 100 vehicles** (score ≥ 0.25, after merging):

| Method | Duplicates | Tile fragments | Class confusion | Other false positives | Missed |
|---|---|---|---|---|---|
| Full-frame, native resolution | 0.10 | – | 13.3 | 11.6 | 32.2 |
| Tiled 20 % (NMM-IoS) | 0.06 | 1.13 | 16.9 | 17.4 | 31.7 |
| Tiled 20 % (IoU-NMS) | 0.37 | 5.58 | 17.1 | 19.8 | 30.5 |
| Tiled nominal 0 % (NMM-IoS) | 0.04 | 2.62 | 16.3 | 17.6 | 32.7 |
| Tiled 20 % (no merging) | 76.4 | 8.45 | 31.2 | 30.3 | 30.1 |

**Near tile boundaries (RQ4, exploratory):** 9,868 vehicles (21 %) cross an internal tile edge of the 20 % grid. After NMM-IoS
merging they receive 5.4 fragment boxes per 100 vehicles (5.2 % of them affected, against 0.1 % under native full-frame
inference); with IoU-NMS 26.9 per 100 (24 % affected). Vehicles that do not cross an edge, even within 0–10 px of one, show
practically no fragments (≤ 0.14 per 100) and no more duplicates than native inference.

![Duplicates, fragments and recall by distance from internal tile edges](figures/14_boundary_bands.png)

**Findings.** Downscaling to 640 px loses most small vehicles; tiling recovers them (class-aware small-vehicle recall
35 % → 59.5 %). With this fine-tuned model, however, a single full-frame pass at native resolution is almost as good
(58.3 %; tiled 20 % is +1.2 points, 95 % CI [0.8, 1.6]), has the highest AP and the lowest count error, and is about twice
as fast. After merging, same-class duplicates are negligible for every merging rule; the boundary cost of tiling is
**fragments** of vehicles cut by internal tile edges, plus more class confusion and false positives overall. The merging
rule matters more than the overlap: IoU-NMS gives the best recall but five times more fragments than NMM-IoS, and
class-agnostic NMM gives the lowest count error but lower recall.

**Metric definitions.** AP, AP50 and AP_small are standard COCO metrics (pycocotools, class-aware, detections at score ≥ 0.05,
VisDrone ignored regions removed); they are not comparable with the official VisDrone leaderboard. Recall uses class-aware,
confidence-ordered one-to-one matching at IoU ≥ 0.5 and score ≥ 0.25 (small = box < 32 × 32 px). A **duplicate** is an extra
box of the same class on an already matched vehicle (IoU ≥ 0.5), **class confusion** a box at IoU ≥ 0.5 with a vehicle of
another class, a **tile fragment** a box with IoU < 0.5 that lies ≥ 80 % inside one vehicle and comes from a box touching an
internal edge of its tile. **Latency**: Tesla T4, FP32, from the decoded image to the final merged boxes, 500-image subset.
**Overlap**: because the last tile of each row and column is shifted back inside the image (as in SAHI), neighbouring
tiles overlap even at a nominal 0 % (mean effective overlap 37–40 % horizontally and 65 % vertically for every setting), which
is why the nominal overlap changes the results so little. Full tables with 95 % confidence intervals: `course_outputs.zip`
of the Kaggle evaluation notebook (`T1`–`T6`, per-image CSV files, versions and model hashes).

**Disclosure.** All detection parameters are Ultralytics / SAHI defaults fixed before any test-set evaluation. The error
taxonomy and the boundary analysis were designed after earlier test-dev results had been seen; they select no parameters
but are retrospective and exploratory.

## Repository structure

```
├── notebooks/
│   ├── 01_train_transfer_learning.ipynb   # Model B: fine-tune COCO-pretrained YOLOv8s on VisDrone
│   ├── 02_train_from_scratch.ipynb        # Model A: train YOLOv8s from random weights
│   └── 03_evaluation_and_analysis.ipynb   # dataset, preprocessing, augmentation, curves, test evaluation,
│                                          # confusion matrices, classification report, full-frame vs tiled,
│                                          # EigenCAM, error analysis
├── src/tiled_inference.py                 # full-frame / tiled inference and merging (used by notebook and app)
├── src/evaluation.py                     # matching, error taxonomy, tile-boundary bands, bootstrap (notebook 03)
├── tests/test_evaluation.py              # synthetic unit tests (python -m pytest -q tests/)
├── app/app.py                             # Gradio web front end
├── weights/                               # trained weights (see weights/README.md)
├── figures/                               # generated figures (see figures/README.md)
├── docs/Phase2_Proposal_Group4.docx       # project proposal
├── requirements.txt · LICENSE (AGPL-3.0) · NOTICE · CITATION.cff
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

Code, trained weights and web app: **GNU AGPL-3.0** (see `LICENSE` and `NOTICE`), because the project is built on Ultralytics YOLOv8 (AGPL-3.0). VisDrone data and images: subject to the VisDrone terms (academic, non-commercial research use); the dataset is not redistributed here.
To cite this repository, use `CITATION.cff` or the Zenodo DOI above.

*AI assistance (Claude, Anthropic) was used for parts of the code and documentation; all results were produced and checked by the authors.*
