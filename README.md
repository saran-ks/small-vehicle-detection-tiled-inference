# Small-Vehicle Detection in Drone Imagery using Tiled Inference

![Python](https://img.shields.io/badge/python-3.10--3.13-blue) ![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25540496.svg)](https://doi.org/10.5281/zenodo.25540496)

**Pattern Recognition project, MSc Software Engineering, University of Europe for Applied Sciences**
Group 4: **Kalanivas Sabukuttan Nair Saran** and **Serene Kizhakkekara Jose** · Supervisor: **Prof. Dr. Raja Hashim Ali**

A CNN object detector (YOLOv8s) is trained on drone images to detect small vehicles. We compare:

1. **Transfer learning vs training from scratch:** the same YOLOv8s CNN, initialised from COCO-pretrained weights or from random weights, plus the COCO-pretrained model without any drone training as a reference.
2. **Full-frame vs tiled inference:** running the detector once on the whole image (downscaled or at native resolution) versus cutting the image into overlapping 640-px tiles and merging the results (SAHI-style).

**Main result in one sentence:** resolution and fine-tuning decide small-vehicle detection; with a fine-tuned model, tiled
inference finds far more small vehicles than downscaled 640-px full-frame inference, but not more than full-frame inference
at native resolution once both are compared at the same precision; it takes about 1.8 × as long, and its errors at tile
boundaries are decided by the merging rule.

A **web front end** (Gradio) lets you upload a drone image and compare both inference modes interactively.
**Live demo:** https://huggingface.co/spaces/kssaran/small-vehicle-detection (Hugging Face Spaces; runs on CPU, no account needed, a few seconds or less per image).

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
| Reference model | Model C: the COCO-pretrained YOLOv8s **without** drone training (inference only), on the 5 classes COCO and VisDrone share |
| Metrics | COCO AP / AP50 / AP_small / AP_medium / AP_large; class-aware one-to-one recall at score 0.25 (overall and by size); small-vehicle recall **at matched precision** and **at a matched detection budget** (precision–recall curves); error taxonomy (duplicates, tile fragments, merges of neighbouring vehicles, class confusion, other false positives, misses); per-vehicle tile visibility; merge-only controls; count error; latency (mean / median / P95); paired image-level bootstrap 95 % CIs (1,000 resamples) for every difference, Holm correction within each table family |

## Results

**Transfer learning (1,280 px input):**

| Model | Initial weights | Val mAP50 | Val mAP50-95 | Test-dev mAP50 | Test-dev mAP50-95 | Test-dev precision / recall |
|---|---|---|---|---|---|---|
| A – from scratch | random | 0.482 | 0.291 | 0.398 | 0.231 | 0.513 / 0.415 |
| B – transfer learning | COCO-pretrained | **0.544** | **0.337** | **0.435** | **0.258** | **0.557 / 0.445** |

Validation values are the final re-validation of each `best.pt` at the end of training notebooks 01 and 02 (Kaggle outputs
`finetune_summary.json` and `scratch_summary.json`); the per-epoch maxima during training (`convergence.csv`) are 0.295 / 0.339,
a separate validation pass. Test-dev values come from notebook 03.

Transfer learning improves test-dev mAP50-95 by 12 % overall and by most on rare classes (bicycle +41 %, people +21 %,
pedestrian +19 %, truck +18 %); it also converges much faster (val mAP50-95 0.226 after one epoch vs 0.028 from scratch).

![Training curves: from scratch vs transfer learning](figures/05_training_curves.png)

**Transfer learning on small vehicles** (8 vehicle classes, full-frame 1,280 px, test-dev): the improvement is clearest for
small vehicles (AP_small +16 %, small-vehicle recall +4.5 points); for large vehicles the difference is not statistically clear.

| Model | AP | AP_small | AP_large | Small-vehicle recall | Large-vehicle recall |
|---|---|---|---|---|---|
| A – from scratch | 0.237 | 0.124 | 0.415 | 52.0 % | 81.6 % |
| B – transfer learning | **0.261** | **0.144** | **0.452** | **56.5 %** | **82.8 %** |
| B − A (95 % CI) | +0.024 [0.019, 0.030] | +0.020 [0.014, 0.027] | +0.037 [−0.007, 0.077] | +4.5 points [3.9, 5.1] | +1.2 points [−0.3, 2.7] |

**Is drone training needed at all?** Model C, the COCO-pretrained YOLOv8s used directly, on the 5 classes both datasets share
(bicycle, car, truck, bus, motor; 40,820 vehicles, 22,501 small):

| Model | AP_small | Small-vehicle recall, full-frame 1,280 | Small-vehicle recall, tiled 640 / 20 % |
|---|---|---|---|
| A – from scratch | 0.152 | 55.8 % | 59.1 % |
| B – transfer learning | **0.174** | **60.3 %** | **63.1 %** |
| C – COCO weights, no drone training | 0.038 | 14.4 % | 18.9 % |

Fine-tuning on drone images is essential (B − C: +45.9 recall points [44.5, 47.3]); tiling cannot make up for a detector that
was never trained on top-down views. (Five-class numbers are not comparable with the eight-class tables.)

![Three models on small vehicles](figures/15_three_models_small_vehicles.png)

**Full-frame vs tiled inference with Model B** (test-dev: 1,610 images, 47,720 vehicles of the eight vehicle classes; recall
and count error at score ≥ 0.25):

| Method | AP | AP_small | Small-vehicle recall | Precision | Count MAE | Median latency |
|---|---|---|---|---|---|---|
| Full-frame, 640 px | 0.175 | 0.060 | 35.0 % | 0.686 | 8.85 | 12 ms |
| Full-frame, 1,280 px | 0.261 | 0.144 | 56.5 % | 0.727 | 5.28 | 39 ms |
| Full-frame, native resolution | **0.268** | **0.151** | 58.3 % | **0.731** | 5.09 | 44 ms |
| Tiled 640 px, nominal 0 % overlap (NMM-IoS) | 0.231 | 0.132 | 58.6 % | 0.648 | 5.95 | 81 ms |
| Tiled 640 px, 10 % overlap (NMM-IoS) | 0.238 | 0.135 | 59.4 % | 0.658 | 5.80 | 83 ms |
| Tiled 640 px, 20 % overlap (NMM-IoS) | 0.238 | 0.136 | 59.5 % | 0.658 | 5.77 | 82 ms |
| Tiled 640 px, 30 % overlap (NMM-IoS) | 0.238 | 0.136 | 59.4 % | 0.658 | 5.79 | 82 ms |
| Tiled 640 px, 20 % overlap (IoU-NMS) | 0.255 | 0.143 | **60.7 %** | 0.618 | 7.04 | 82 ms |
| Tiled 640 px, 20 % overlap (NMM-IoS, class-agnostic) | 0.215 | 0.122 | 56.6 % | 0.701 | **4.88** | – |

![Full-frame vs tiled inference](figures/10_full_frame_vs_tiled.png)

**Does tiling really find more small vehicles? Compared at the same precision, no.** The results use four kinds of comparison,
which answer different questions:

| Comparison | What it measures | Tiled 20 % NMM-IoS vs native full-frame |
|---|---|---|
| Recall at a fixed score threshold (0.25) | vehicles found at one operating point; ignores how many false boxes come with them | +1.2 points, but precision 0.658 vs 0.731 |
| AP_small | ranking quality over all thresholds (COCO) | −0.015 |
| Recall at matched precision | vehicles found when both methods are equally precise | −4.6 to −5.9 points (precision 0.60–0.80) |
| Recall at a matched detection budget | vehicles found when both methods may output the same number of boxes | −3.9 points |

A higher recall at a fixed threshold is therefore not evidence that tiling is better: tiling outputs more boxes at lower
precision, so its higher recall is largely a different operating point. Against downscaled 640-px full-frame inference,
tiling does help clearly (small-vehicle recall 59.5 % vs 35.0 %, AP_small 0.136 vs 0.060). Compared fairly with native
and 1,280-px full-frame inference (pooled precision–recall curves, IoU 0.5, COCO small range; differences in points with
95 % CIs):

| Comparison (Model B) | Δ AP_small | Small-vehicle recall at precision ≥ 0.70 | at the same number of detections* |
|---|---|---|---|
| Tiled 20 % NMM-IoS − native | −0.015 [−0.019, −0.011] | −5.7 [−6.5, −5.0] | −3.9 [−4.3, −3.5] |
| Tiled 20 % IoU-NMS − native | −0.008 [−0.012, −0.005] | −7.5 [−8.6, −6.6] | −4.6 [−5.0, −4.2] |
| Tiled 20 % NMM-IoS − full-frame 1,280 | −0.007 [−0.013, −0.002] | −3.9 [−4.7, −3.1] | −2.4 [−2.9, −2.0] |
| Tiled 20 % IoU-NMS − full-frame 1,280 | −0.0004 [−0.006, 0.005] | −5.6 [−6.7, −4.6] | −3.2 [−3.6, −2.7] |

\* every method keeps as many detections as native full-frame keeps at score ≥ 0.25 (44,278).

![Small-vehicle precision–recall curves](figures/17_small_vehicle_pr_curves.png)

**Merge-only control.** Applying NMM-IoS to the *full-frame* boxes alone costs AP −0.014 [−0.016, −0.011] and 0.8 points of
small-vehicle recall: the rule sometimes fuses neighbouring vehicles into one box (≈ 0.8 vehicles lost per 100). That is
about half of the AP that tiled NMM-IoS loses against native full-frame (−0.030), so a large part of that loss comes from the
merging rule, not from tiling itself. IoU-NMS applied to full-frame boxes changes nothing.

**Duplicates near tile boundaries (RQ4).** With 20 % overlap, most vehicles appear whole in about two tiles, so **before
merging** there are 76–79 duplicate boxes per 100 vehicles. **After merging**, true duplicates almost vanish: 0.05–0.10 per
100 vehicles with NMM-IoS and 0.2–0.9 with IoU-NMS (higher only for the 55 large vehicles that no tile contains whole). The remaining boundary errors are of two other kinds:

| After merging (tiled 20 %, per 100 vehicles) | NMM-IoS | IoU-NMS |
|---|---|---|
| True duplicates | 0.06 | 0.37 |
| Tile fragments, all vehicles | 1.1 | 5.6 |
| Tile fragments, vehicles cut by one tile but whole in another | 5.4 per 100 such vehicles | 26.8 per 100 such vehicles |
| Vehicles lost because two neighbours were merged into one box | 0.85 | 0.03 |
| Vehicles detected before merging but no longer after merging (any reason) | 1.65 | 0.46 |

In short: a **duplicate** is a second box on a vehicle that is already detected; a **fragment** is a box covering only the
part of a vehicle that lies inside one tile; an **incorrect merge** fuses boxes of two neighbouring vehicles into one box,
so one of them is lost; all other unmatched boxes are **false positives** (wrong class or background).

How the tile grid sees each vehicle matters more than distance to a tile edge: 88 % of small vehicles are never cut and
12 % are cut by one tile but whole in another; **no small or medium vehicle is cut in every tile** (2.4 % of large ones are).
Being cut by one tile edge costs small vehicles no measurable recall (−0.6 points [−1.8, 0.6] vs native; over all sizes
−0.7 [−1.2, −0.1]). The only clear recall loss is
for the 55 large vehicles that no tile contains whole (−20 points; small group). Overlap matters in one specific way: at a
nominal 0 % overlap, 2.4 % of small vehicles are cut in every tile; at 20 % none are.

![RQ4: errors after merging by size and visibility](figures/18_rq4_visibility.png)

**Findings by research question.**
* **RQ1** – Full-frame detection depends strongly on input resolution: small-vehicle recall 35.0 % at 640 px, 56.5 % at
  1,280 px, 58.3 % at native resolution (AP_small 0.060 → 0.144 → 0.151).
* **RQ2** – With a fine-tuned model, tiling does **not** detect small vehicles better than full-frame inference at native
  resolution. Its higher recall at score 0.25 (+1.2 points) comes with lower precision; at equal precision (0.60–0.80) or an
  equal number of detections, tiling finds about 4–11 points fewer small vehicles than native full-frame (2–9 fewer than
  full-frame 1,280). AP_small is lower than native full-frame for both merging rules; against full-frame 1,280 px it is
  lower with NMM-IoS (−0.007 [−0.013, −0.002]) and indistinguishable with IoU-NMS (−0.0004 [−0.006, 0.005]). Against
  downscaled 640-px full-frame, tiling clearly helps (small-vehicle recall 59.5 % vs 35.0 %). Tiling also lowers AP for large
  vehicles (−0.061 [−0.098, −0.038] vs native) and takes about 1.8 × as long.
* **RQ3** – Tiled inference takes about 1.8 × as long as full-frame inference at native resolution (median 82 vs 44 ms per
  image on a Tesla T4, 500 images) and about 7 × as long as full-frame 640 px (12 ms). Latency was measured in one run on one
  GPU type; absolute times will differ on other hardware.
* **RQ4** – After merging, true duplicates at tile boundaries are rare (≤ 0.4 per 100 vehicles for every merging rule).
  The boundary cost of tiling is fragments (NMM-IoS 1.1, IoU-NMS 5.6 per 100 vehicles) and, with NMM-IoS, merges of
  neighbouring vehicles; the merging rule decides which error dominates. Vehicles cut by one tile are whole in a
  neighbouring tile and lose little or no recall.
* **RQ5** – Transfer learning improves every metric, most clearly for small vehicles (AP_small +16 %, small-vehicle recall
  +4.5 points). The training budgets were not identical (7 h vs 8 h) and each model was trained once; the direction is
  certain (B after 10 epochs already beats A's best validation score), the exact size is specific to these budgets.

**Metric definitions.** AP values are standard COCO metrics (pycocotools, class-aware, maxDets 1,000, detections at score
≥ 0.05, predictions ≥ 50 % inside VisDrone ignored regions removed); they are not comparable with the official VisDrone
leaderboard (10 classes, maxDets 500, its own ignore rule). Recall uses class-aware, confidence-ordered one-to-one matching at
IoU ≥ 0.5 and score ≥ 0.25; small = box area < 32 × 32 px (COCO; pycocotools also counts exactly 32 × 32 as small, which affects
20 of 47,720 boxes). Matched-precision and matched-budget recall use pooled precision–recall curves of all eight classes at
IoU 0.5 and COCO's small-object convention. A **duplicate** is an extra box of the same class on an already matched vehicle
(IoU ≥ 0.5), **class confusion** a box at IoU ≥ 0.5 with a vehicle of another class, a **tile fragment** a box with IoU < 0.5
that lies ≥ 80 % inside one vehicle and comes from a box touching an internal edge of its tile, a **neighbour merge** a merged
box whose pre-merge members belong to two or more different vehicles. **Latency**: Tesla T4, FP32, from the decoded image to
the final merged boxes, 500-image subset. **Overlap**: the last tile of each row and column is shifted back inside the image
(as in SAHI), so for VisDrone image sizes the nominal 10, 20 and 30 % settings give almost the same grids: only the position
of the middle tile boundaries moves, the share of the image covered by two or more tiles stays at 68 %, and the rows are
identical (table T1b). The "effective overlap" columns of table T1 (37–40 % / 65 %) are a mean that depends only on the
number of tiles and do not describe the grids; use T1b instead. Confidence intervals: paired image-level bootstrap (1,000 resamples,
seed 0); with 1,000 resamples Holm-adjusted p-values cannot fall below about 0.05, so the intervals are the evidence to read.
Full tables: `course_outputs.zip` of the Kaggle evaluation notebook (`T1`–`T21`, per-image CSV files, versions, model hashes).


**Scope and limitations.**
* *Planned vs added analyses.* The core design (Models A and B, full-frame vs tiled inference, tile overlap, merging
  rules, latency, duplicates at tile boundaries) was planned from the start. The matched-precision and matched-budget
  comparisons, merge-only controls, tile-visibility analysis, before/after-merging accounting and the Model C reference were
  added in later evaluation runs (the last one, v7) after earlier results had been seen; read them as exploratory analyses,
  not as pre-registered tests.
* *One training run per model, one dataset.* Each model was trained once (seed 0). The confidence intervals resample
  test images only; they do not include training randomness, so differences between Models A and B are specific to these two
  runs. All results are for VisDrone2019-DET test-dev and YOLOv8s and may not transfer to other datasets or detectors.
* *Unequal training budgets.* Model A (from scratch) had a 7 h budget and patience 30, Model B (transfer learning) 8 h and
  patience 20 (76 vs 79 epochs; neither stopped early). The size of the transfer-learning gain is therefore approximate;
  its direction is not in doubt (B after 10 epochs already exceeds A's best validation score).

## Repository structure

```
├── notebooks/
│   ├── 01_train_transfer_learning.ipynb   # Model B: fine-tune COCO-pretrained YOLOv8s on VisDrone
│   ├── 02_train_from_scratch.ipynb        # Model A: train YOLOv8s from random weights
│   └── 03_evaluation_and_analysis.ipynb   # dataset, preprocessing, augmentation, curves, test evaluation,
│                                          # confusion matrices, classification report, full-frame vs tiled,
│                                          # EigenCAM, error analysis, three-model comparison (A, B, C),
│                                          # matched-precision comparison, merge controls, tile visibility (v7)
├── src/tiled_inference.py                 # full-frame / tiled inference and merging (used by notebook and app)
├── src/evaluation.py                      # matching, error taxonomy, tile visibility, exact bootstrap AP, statistics
├── tests/test_evaluation.py               # 34 unit tests (python -m pytest -q tests/)
├── app/app.py                             # Gradio web front end
├── weights/                               # trained weights (see weights/README.md)
├── figures/                               # generated figures (see figures/README.md)
├── docs/Group4_Saran_and_Serene_Phase2_Proposal.pdf       # project proposal
├── requirements.txt · LICENSE (AGPL-3.0) · NOTICE · CITATION.cff
```

## How to run

### 1. Notebooks (Kaggle, recommended)
Kaggle notebooks (with all outputs):
- Model B – transfer learning: https://www.kaggle.com/code/kssaran/finetune-yolov8s-visdrone
- Model A – from scratch: https://www.kaggle.com/code/kssaran/train-yolov8s-from-scratch-on-visdrone2019-det-no
- Evaluation and analysis: https://www.kaggle.com/code/kssaran/small-vehicle-detection-in-drone-imagery-using-til

1. `01_train_transfer_learning.ipynb` and `02_train_from_scratch.ipynb`: GPU T4, Internet on, **Save & Run All (Commit)** (about 8 h and 7 h).
2. `03_evaluation_and_analysis.ipynb`: add the two training notebooks as **inputs**, GPU T4, Internet on, Save & Run All (about 1.5–2.5 h; 1.6 h in our run).
   It runs the unit tests first, checks the model hashes, writes all figures and tables to `outputs/` and `course_outputs.zip`,
   and the raw predictions to `prediction_cache.zip`. Set `TRAIN_MODELS = True` to train both models inside this notebook instead.

### 2. Web front end
Online (no installation, no account): https://huggingface.co/spaces/kssaran/small-vehicle-detection.
The Space runs the same `app/app.py` and `src/tiled_inference.py` as this repository. It is set to run every detection on the
CPU (Space variable `USE_GPU=0`), so visitors never hit a GPU quota; a detection takes a few seconds or less.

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

All detection logic is in one file, **`src/tiled_inference.py`**. The evaluation notebook (`03_evaluation_and_analysis.ipynb`)
and the web front end (`app/app.py`) import exactly this file, so running it yourself gives the same detections as the
reported experiments. This section explains how to use it, step by step.

#### 3.1 What you need

* **Python 3.10 to 3.13** (the pinned NumPy version has no wheels for 3.14) and the packages in `requirements.txt` (Ultralytics YOLOv8, PyTorch, OpenCV, NumPy, …).
* **The trained weights**, already included in the repository:

  | File | Model | Use |
  |---|---|---|
  | `weights/visdrone_ft_best.pt` | **Model B**: COCO-pretrained YOLOv8s fine-tuned on VisDrone (transfer learning) | main model, used for all full-frame vs tiled results |
  | `weights/visdrone_scratch_best.pt` | **Model A**: YOLOv8s trained from random weights | baseline for the transfer-learning comparison |

* **A GPU is optional.** Everything runs on a normal laptop CPU, only more slowly (see 3.12).
* **Your own drone image** (`.jpg` or `.png`). The models were trained on VisDrone, i.e. top-down or oblique views of urban
  scenes from drones; results on very different images (e.g. street-level photos) will be worse.

#### 3.2 Install

```bash
git clone https://github.com/saran-ks/small-vehicle-detection-tiled-inference.git
cd small-vehicle-detection-tiled-inference
python -m venv .venv                     # optional: a separate environment for this project
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
The first `pip install` downloads PyTorch and can take several minutes. **All commands and scripts below must be run from
this repository folder**, because the code uses the relative paths `src/` and `weights/`.

#### 3.3 Quick start: detect vehicles in one image

Copy your image into the repository folder (here it is called `drone.jpg`), save the code below as `run_detection.py` in the
same folder and run:
```bash
python run_detection.py
```

```python
import sys
import cv2
sys.path.insert(0, "src")                         # makes src/tiled_inference.py importable
from ultralytics import YOLO
from tiled_inference import detect, draw, count_by_class

model = YOLO("weights/visdrone_ft_best.pt")       # Model B: COCO-pretrained YOLOv8s fine-tuned on VisDrone
img = cv2.imread("drone.jpg")                     # your drone image (OpenCV loads it in BGR colour order)
if img is None:
    raise FileNotFoundError("drone.jpg not found - check the file name and the current folder")

res = detect(model, img, mode="tiled", tile=640, overlap=0.2, conf=0.25, merge_method="nmm_ios")

print(f"{len(res['boxes'])} vehicles found in {res['ms']:.0f} ms using {len(res['tiles'])} tiles")
print(count_by_class(res, model.names))           # e.g. {'car': 41, 'motor': 12, ...}
cv2.imwrite("result.jpg", draw(img, res, model.names))
print("saved result.jpg")
```

**What each part does**

| Line(s) | Explanation |
|---|---|
| `sys.path.insert(0, "src")` | Adds the `src` folder to Python's search path so that `import tiled_inference` finds `src/tiled_inference.py`. |
| `YOLO("weights/visdrone_ft_best.pt")` | Loads the trained detector (about 22 MB). On the first call Ultralytics chooses the GPU if one is available, otherwise the CPU. |
| `cv2.imread("drone.jpg")` | Reads the image as a NumPy array of shape (height, width, 3) in **BGR** order, which is what `detect()` expects. It returns `None` (no error) if the file cannot be read, hence the check. |
| `detect(...)` | Runs tiled inference: 640 × 640 tiles, 20 % overlap, keeps detections with score ≥ 0.25, merges duplicates from overlapping tiles with NMM-IoS. These are the settings of the main experiments. |
| `count_by_class(...)` | Counts the detected vehicles per class, sorted from most to least frequent. |
| `draw(...)` + `cv2.imwrite(...)` | Draws the labelled boxes and the tile grid (thin white lines) on a copy of the image and saves it as `result.jpg`. |

**Example output** (your numbers depend on the image):
```
93 vehicles found in 3429 ms using 8 tiles
{'car': 63, 'van': 13, 'truck': 6, 'bus': 4, 'motor': 4, 'bicycle': 2, 'awning-tricycle': 1}
saved result.jpg
```

#### 3.4 How the detection works

**Full-frame inference (`mode="full"`).** The whole image is resized so that its long side equals `imgsz` (640 px, 1,280 px,
or the image's own size with `imgsz="native"`) without changing its aspect ratio, padded with grey borders to a
multiple of 32 pixels (letterbox) and passed through the network once. Downscaling a large drone image to 640 px makes small vehicles even smaller, which is why the
resolution matters so much (RQ1).

**Tiled inference (`mode="tiled"`)** works in four steps:

1. **Make the tile grid** (`make_tiles`). Tiles of `tile` × `tile` pixels are placed with a step of
   `tile × (1 − overlap)` pixels (512 px for 640-px tiles and 20 % overlap). The last tile of each row and column is
   shifted back so that it ends exactly at the image border, so every pixel is covered and no tile sticks out. Examples at
   20 % overlap:

   | Image size | Tiles | Tile column starts (x) | Tile row starts (y) |
   |---|---|---|---|
   | 1,920 × 1,080 | 8 (4 × 2) | 0, 512, 1,024, 1,280 | 0, 440 |
   | 1,360 × 765 | 6 (3 × 2) | 0, 512, 720 | 0, 125 |
   | 2,000 × 1,500 | 12 (4 × 3) | 0, 512, 1,024, 1,360 | 0, 512, 860 |

   Because of the shifted last tile, neighbouring tiles overlap even at `overlap=0.0`.
2. **Detect in every tile.** Each tile is cropped from the original image *without* resizing, so vehicles keep their real
   pixel size, and all tiles of the image are passed to the network together (up to 32 per batch). Inside each tile,
   Ultralytics already removes duplicate boxes with its own NMS.
3. **Map boxes back to the image.** A box found in a tile is shifted by the tile's top-left corner:
   `x_image = x_tile + tile_x0`, `y_image = y_tile + tile_y0`. The index of the tile is stored for each box (`tile_ids`).
4. **Merge boxes from overlapping tiles** (`merge`). A vehicle in an overlap area is detected in two or more tiles, and a
   vehicle cut by a tile edge can produce partial boxes. Boxes of the **same class** are processed from the highest score
   down; every remaining box that overlaps the current box by more than `merge_thr` (0.5) joins its group. Then:

   | `merge_method` | Overlap measure | What happens to a group |
   |---|---|---|
   | `"nmm_ios"` (default, SAHI's rule) | intersection over the **smaller** box (IoS) | replaced by **one box enclosing all members** (merging); good for joining a partial box with the full box |
   | `"nms_iou"` | intersection over union (IoU) | only the highest-scoring box is kept (classic non-maximum suppression) |
   | `"nms_ios"` | IoS | only the highest-scoring box is kept |
   | `"none"` | – | nothing is merged; all tile boxes are returned (useful to see the raw duplicates) |

   The merged box keeps the score and class of the highest-scoring member.

Finally, with `vehicles_only=True`, pedestrians and people are removed, so only the eight vehicle classes remain.

#### 3.5 Parameters of `detect(model, image_bgr, ...)`

| Parameter | Default | Values | Meaning and advice |
|---|---|---|---|
| `model` | – | a loaded `YOLO` model | Model B (`visdrone_ft_best.pt`) or Model A (`visdrone_scratch_best.pt`). |
| `image_bgr` | – | NumPy array (H, W, 3) | The image as returned by `cv2.imread`. If you load it with PIL or matplotlib (RGB), convert it first: `cv2.cvtColor(img, cv2.COLOR_RGB2BGR)`. |
| `mode` | `"tiled"` | `"tiled"`, `"full"` | Tiled or full-frame inference. |
| `imgsz` | `1280` | `640`, `1280`, `"native"`, other multiples of 32 | Full-frame input size; ignored in tiled mode (tiles are always processed at `tile` px). `"native"` = no downscaling. |
| `tile` | `640` | e.g. `512`, `640`, `800` | Tile size in pixels. 640 is the setting used in the experiments. |
| `overlap` | `0.2` | `0.0`–`0.5` | Nominal overlap of neighbouring tiles. At VisDrone image sizes 0.1–0.3 give almost the same grid. |
| `conf` | `0.25` | `0.0`–`1.0` | Minimum confidence. Lower → more vehicles found but more false boxes; higher → fewer, more reliable boxes. 0.25 is the operating point used for recall and counts. |
| `merge_method` | `"nmm_ios"` | see the table in 3.4 | How boxes from overlapping tiles are combined (tiled mode only). |
| `merge_thr` | `0.5` | `0.0`–`1.0` | Overlap above which two same-class boxes are merged. |
| `vehicles_only` | `True` | `True`, `False` | `False` also returns pedestrians and people. |
| `device` | `None` | `None`, `0`, `"cpu"` | `None` lets Ultralytics choose; `0` = first GPU; `"cpu"` forces the CPU. |

#### 3.6 What `detect()` returns

A dictionary:

| Key | Type | Content |
|---|---|---|
| `boxes` | NumPy array (n, 4) | one row per vehicle: `x0, y0, x1, y1` (top-left and bottom-right corner) in **original-image pixels** |
| `scores` | NumPy array (n,) | confidence score of each box (0–1) |
| `classes` | NumPy array (n,) | class id of each box; `model.names[id]` gives the name |
| `tiles` | list | the tiles `(x0, y0, x1, y1)`; in full-frame mode one "tile" covering the whole image |
| `tile_ids` | NumPy array (n,) | for each box, the index (into `tiles`) of the tile it came from |
| `ms` | float | processing time in milliseconds: tiling, pre-processing, inference, NMS and merging (reading the file is not included) |

Class ids of both models: `0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck, 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor`
(ids 2–9 are the vehicle classes).

Reading individual detections, for example to print them or to find small vehicles (COCO definition: area below
32 × 32 pixels):
```python
for (x0, y0, x1, y1), s, c in zip(res["boxes"], res["scores"], res["classes"]):
    print(f"{model.names[int(c)]:16s} score {s:.2f}  box ({x0:.0f}, {y0:.0f}) – ({x1:.0f}, {y1:.0f})")

areas = (res["boxes"][:, 2] - res["boxes"][:, 0]) * (res["boxes"][:, 3] - res["boxes"][:, 1])
print("small vehicles (< 32 × 32 px):", int((areas < 32 * 32).sum()))
```

#### 3.7 Full-frame inference

```python
res = detect(model, img, mode="full", imgsz="native", conf=0.25)      # or imgsz=640 / imgsz=1280
cv2.imwrite("result_fullframe.jpg", draw(img, res, model.names, show_tiles=False))
```
Full-frame inference does not merge across tiles, so `merge_method` has no effect, and `res["tiles"]` contains a single
tile covering the whole image.

#### 3.8 Compare several settings on the same image

```python
settings = {
    "full-frame 640 px":    dict(mode="full", imgsz=640),
    "full-frame 1,280 px":  dict(mode="full", imgsz=1280),
    "full-frame native":    dict(mode="full", imgsz="native"),
    "tiled 640, 20 %, NMM": dict(mode="tiled", tile=640, overlap=0.2, merge_method="nmm_ios"),
    "tiled 640, 20 %, NMS": dict(mode="tiled", tile=640, overlap=0.2, merge_method="nms_iou"),
}
detect(model, img, mode="full", imgsz=640)        # warm-up call, so the first timing is not inflated
for name, kw in settings.items():
    res = detect(model, img, conf=0.25, **kw)
    print(f"{name:22s} {len(res['boxes']):4d} vehicles  {res['ms']:7.0f} ms")
```
The number of boxes alone does not tell you which setting is more accurate (more boxes can also mean more false
detections). Accuracy can only be judged against ground-truth annotations, as in notebook 03.

#### 3.9 Process a whole folder and save the detections as CSV

Put your images into a folder `my_images/`, save this as `batch_detection.py` and run `python batch_detection.py`. It
writes an annotated copy of every image and one CSV file with all detections to `my_results/`.
```python
import csv
import sys
from pathlib import Path

import cv2
sys.path.insert(0, "src")
from ultralytics import YOLO
from tiled_inference import detect, draw, count_by_class

IN_DIR, OUT_DIR = Path("my_images"), Path("my_results")      # input folder with .jpg/.png images, output folder
OUT_DIR.mkdir(exist_ok=True)
model = YOLO("weights/visdrone_ft_best.pt")

rows = []
for path in sorted(p for p in IN_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
    img = cv2.imread(str(path))
    if img is None:
        print("skipped (not readable):", path.name); continue
    res = detect(model, img, mode="tiled", tile=640, overlap=0.2, conf=0.25, merge_method="nmm_ios")
    cv2.imwrite(str(OUT_DIR / f"{path.stem}_result.jpg"), draw(img, res, model.names))
    for (x0, y0, x1, y1), s, c, t in zip(res["boxes"], res["scores"], res["classes"], res["tile_ids"]):
        rows.append(dict(image=path.name, cls=model.names[int(c)], score=round(float(s), 3),
                         x0=round(float(x0), 1), y0=round(float(y0), 1), x1=round(float(x1), 1), y1=round(float(y1), 1),
                         tile=int(t)))
    print(f"{path.name}: {len(res['boxes'])} vehicles, {res['ms']:.0f} ms, {count_by_class(res, model.names)}")

with open(OUT_DIR / "detections.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["image", "cls", "score", "x0", "y0", "x1", "y1", "tile"])
    w.writeheader(); w.writerows(rows)
print(f"saved {len(rows)} detections to {OUT_DIR / 'detections.csv'}")
```
The CSV has one row per detected vehicle:
```
image,cls,score,x0,y0,x1,y1,tile
a.jpg,car,0.917,471.0,920.4,566.7,1013.4,4
a.jpg,car,0.903,1545.7,919.5,1605.1,978.5,6
```
`tile` is the index of the tile the box came from (for merged boxes, the tile of the highest-scoring member).

#### 3.10 Drawing and counting helpers

* `draw(image_bgr, res, model.names, show_tiles=True, label=True)` returns a **copy** of the image with coloured boxes
  (one colour per class), labels "class score" and, if `show_tiles=True` and there is more than one tile, the tile grid.
  Use `label=False` for crowded images where labels overlap.
* `count_by_class(res, model.names)` returns a dictionary `{class name: number of vehicles}`, sorted by count.

#### 3.11 Using the model trained from scratch

Replace the weights file:
```python
model = YOLO("weights/visdrone_scratch_best.pt")      # Model A, no transfer learning
```
Everything else stays the same. Model B (`visdrone_ft_best.pt`) is the more accurate model and the one used for the
full-frame vs tiled results.

#### 3.12 Speed

* `res["ms"]` measures only the detection itself. The very first call is slower because the model is loaded onto the
  device, so time later calls (or make one warm-up call first, as in 3.8).
* On a GPU, our measurements (Tesla T4, FP32, median per image over VisDrone test-dev) were about 39 ms full-frame at
  1,280 px, 44 ms full-frame at native resolution and 82 ms tiled (640-px tiles, 20 % overlap). On a laptop CPU, expect a few seconds per image for tiled inference; tiled inference is slower than full-frame
  because the network runs once per tile.
* To check whether a GPU is used: `python -c "import torch; print(torch.cuda.is_available())"`.

#### 3.13 Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'tiled_inference'` | The script was not started from the repository folder, or `sys.path.insert(0, "src")` is missing. |
| `FileNotFoundError` for `weights/visdrone_ft_best.pt` | Wrong folder, or the weights were not downloaded with the repository; see `weights/README.md`. |
| `FileNotFoundError: drone.jpg not found` | `cv2.imread` could not read the image: check the file name, the folder and the format (`.jpg`/`.png`). |
| Colours of the result look swapped | The image was loaded as RGB (e.g. with PIL); convert it to BGR before calling `detect()`. |
| Very slow | Running on the CPU; this is expected. Use `device=0` on a machine with an NVIDIA GPU and CUDA-enabled PyTorch. |
| `CUDA out of memory` | Use `device="cpu"`, or close other programs using the GPU. |
| Many false boxes / missed vehicles | Increase / decrease `conf`. Images that look very different from VisDrone drone views give weaker results. |

### 4. Run the unit tests
```bash
python -m pytest -q tests/
```
All 34 tests should pass. They check the matching, error types, tile geometry, merging and statistics with small
hand-made examples whose correct answers are known.

## References

- P. Zhu et al., "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI*, 2022 (VisDrone).
- F. C. Akyon, S. O. Altinuc and A. Temizel, "Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection," *IEEE ICIP*, 2022 (SAHI).
- G. Jocher et al., Ultralytics YOLOv8, https://github.com/ultralytics/ultralytics.

## Licence and citation

Code, trained weights and web app: **GNU AGPL-3.0** (see `LICENSE` and `NOTICE`), because the project is built on Ultralytics YOLOv8 (AGPL-3.0). VisDrone data and images: subject to the VisDrone terms (academic, non-commercial research use); the dataset is not redistributed here.
To cite this repository, use `CITATION.cff` (GitHub's "Cite this repository" button) or the archived release: https://doi.org/10.5281/zenodo.25540496
