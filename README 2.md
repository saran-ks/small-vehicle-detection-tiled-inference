# Small-Vehicle Detection in Drone Imagery using Tiled Inference

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)

**Pattern Recognition project, MSc Software Engineering, University of Europe for Applied Sciences**
Group 4: **Kalanivas Sabukuttan Nair Saran** and **Serene Kizhakkekara Jose** · Supervisor: **Prof. Dr. Raja Hashim Ali**

A CNN object detector (YOLOv8s) is trained on drone images to detect small vehicles. We compare:

1. **Transfer learning vs training from scratch:** the same YOLOv8s CNN, initialised from COCO-pretrained weights or from random weights, plus the COCO-pretrained model without any drone training as a reference.
2. **Full-frame vs tiled inference:** running the detector once on the whole image (downscaled or at native resolution) versus cutting the image into overlapping 640-px tiles and merging the results (SAHI-style).

**Main result in one sentence:** resolution and fine-tuning decide small-vehicle detection; with a fine-tuned model, tiled
inference does not find more small vehicles than full-frame inference at native resolution once both are compared at the
same precision, costs about twice the time, and its errors at tile boundaries are decided by the merging rule.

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
| Reference model | Model C: the COCO-pretrained YOLOv8s **without** drone training (inference only), on the 5 classes COCO and VisDrone share |
| Metrics | COCO AP / AP50 / AP_small / AP_medium / AP_large; class-aware one-to-one recall at score 0.25 (overall and by size); small-vehicle recall **at matched precision** and **at a matched detection budget** (precision–recall curves); error taxonomy (duplicates, tile fragments, merges of neighbouring vehicles, class confusion, other false positives, misses); per-vehicle tile visibility; merge-only controls; count error; latency (mean / median / P95); paired image-level bootstrap 95 % CIs (1,000 resamples) for every difference, Holm correction within each table family |

## Results

**Transfer learning (1,280 px input):**

| Model | Initial weights | Val mAP50 | Val mAP50-95 | Test-dev mAP50 | Test-dev mAP50-95 | Test-dev precision / recall |
|---|---|---|---|---|---|---|
| A – from scratch | random | 0.482 | 0.291 | 0.398 | 0.231 | 0.513 / 0.415 |
| B – transfer learning | COCO-pretrained | **0.544** | **0.337** | **0.435** | **0.258** | **0.557 / 0.445** |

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

**Does tiling really find more small vehicles? Compared at the same precision, no.** At score 0.25 tiling outputs more boxes
at lower precision, so its higher recall is partly a different operating point. Compared fairly (pooled precision–recall
curves, IoU 0.5, COCO small range; differences in points with 95 % CIs):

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
| Tile fragments (vehicle cut by one tile, whole in another) | 5.4 per 100 such vehicles | 26.8 per 100 such vehicles |
| Vehicles lost because two neighbours were merged into one box | 0.85 | 0.03 |

How the tile grid sees each vehicle matters more than distance to a tile edge: 88 % of small vehicles are never cut and
12 % are cut by one tile but whole in another; **no small or medium vehicle is cut in every tile** (2.4 % of large ones are).
Being cut by one tile edge costs small vehicles no recall (−0.6 points [−1.8, 0.6] vs native). The only clear recall loss is
for the 55 large vehicles that no tile contains whole (−20 points; small group). Overlap matters in one specific way: at a
nominal 0 % overlap, 2.4 % of small vehicles are cut in every tile; at 20 % none are.

![RQ4: errors after merging by size and visibility](figures/18_rq4_visibility.png)

**Findings by research question.**
* **RQ1** – Full-frame detection depends strongly on input resolution: small-vehicle recall 35.0 % at 640 px, 56.5 % at
  1,280 px, 58.3 % at native resolution (AP_small 0.060 → 0.144 → 0.151).
* **RQ2** – With a fine-tuned model, tiling does **not** detect small vehicles better than full-frame inference at native
  resolution. Its higher recall at score 0.25 (+1.2 points) comes with lower precision; at equal precision (0.60–0.80) or an
  equal number of detections, tiling finds about 4–11 points fewer small vehicles than native full-frame (2–9 fewer than
  full-frame 1,280), and AP_small is lower. Tiling also lowers AP for large
  vehicles (−0.061 vs native) and doubles latency.
* **RQ3** – Tiled inference takes about twice as long as full-frame inference at native resolution (median 82 vs 44 ms per
  image on a Tesla T4) and about 7 × as long as full-frame 640 px; latency varies by about 10 % between runs.
* **RQ4** – After merging, true duplicates at tile boundaries are rare (≤ 0.4 per 100 vehicles for every merging rule).
  The boundary cost of tiling is fragments (NMM-IoS 1.1, IoU-NMS 5.6 per 100 vehicles) and, with NMM-IoS, merges of
  neighbouring vehicles; the merging rule decides which error dominates. Vehicles cut by one tile are whole in a
  neighbouring tile and lose no recall.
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
of the middle tile boundary moves, the share of the image covered by two or more tiles stays at 68 %, and the rows are
identical. The earlier "effective overlap" figure (37–40 % / 65 %) is a mean that depends only on the number of tiles and
does not describe the grids; it has been replaced. Confidence intervals: paired image-level bootstrap (1,000 resamples,
seed 0); with 1,000 resamples Holm-adjusted p-values cannot fall below about 0.05, so the intervals are the evidence to read.
Full tables: `course_outputs.zip` of the Kaggle evaluation notebook (`T1`–`T21`, per-image CSV files, versions, model hashes).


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
2. `03_evaluation_and_analysis.ipynb`: add the two training notebooks as **inputs**, GPU T4, Internet on, Save & Run All (about 1.5–2.5 h; 1.6 h in our run).
   It runs the unit tests first, checks the model hashes, writes all figures and tables to `outputs/` and `course_outputs.zip`,
   and the raw predictions to `prediction_cache.zip`. Set `TRAIN_MODELS = True` to train both models inside this notebook instead.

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

The detection code in `src/tiled_inference.py` is the same code that the evaluation notebook and the web app use, so you can
run full-frame or tiled inference on your own images with a few lines of Python.

**Requirements.** Python 3.10 or newer and the packages in `requirements.txt`. A GPU is optional: everything runs on a CPU,
only slower. The trained weights are already in `weights/` (see `weights/README.md`).

**Step 1: get the code and install the packages** (skip if you already did this for the web front end)
```bash
git clone https://github.com/saran-ks/small-vehicle-detection-tiled-inference.git
cd small-vehicle-detection-tiled-inference
pip install -r requirements.txt
```

**Step 2: detect vehicles in one image.** Put a drone image into the repository folder (here called `drone.jpg`), save the
following code as `run_detection.py` in the same folder and run `python run_detection.py`. Run it **from the repository
folder**, because `src` and `weights/...` are relative paths.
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
The script prints the number of vehicles, the processing time, the number of tiles and the count per class, and saves
`result.jpg` with labelled boxes and the tile grid (white lines).

**What the code does.** In tiled mode, `detect()` cuts the image into 640 × 640 tiles at the original resolution (the last
tile of each row and column is shifted back inside the image), runs the detector on all tiles, shifts every box back to
original-image coordinates and merges the boxes of overlapping tiles. In full-frame mode it runs the detector once on the
whole image. Only the eight vehicle classes are returned.

**Parameters of `detect(model, image_bgr, ...)`**

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `"tiled"` | `"tiled"` (cut into tiles) or `"full"` (whole image in one pass) |
| `imgsz` | `1280` | full-frame input size: `640`, `1280` or `"native"` (the image's own size, rounded up to a multiple of 32); not used in tiled mode |
| `tile` | `640` | tile size in pixels (tiled mode) |
| `overlap` | `0.2` | nominal overlap between neighbouring tiles (0.0–0.3 were evaluated) |
| `conf` | `0.25` | minimum confidence score of a detection |
| `merge_method` | `"nmm_ios"` | how boxes from overlapping tiles are combined: `"nmm_ios"` (SAHI's non-maximum merging), `"nms_iou"` (standard NMS), `"nms_ios"` (NMS with intersection over smaller), `"none"` (keep all boxes) |
| `merge_thr` | `0.5` | overlap threshold for merging |
| `vehicles_only` | `True` | return only the eight vehicle classes (drop pedestrian and people) |
| `device` | `None` | `None` = automatic, `0` = first GPU, `"cpu"` = force CPU |

**Return value**: a dictionary with

| Key | Content |
|---|---|
| `boxes` | NumPy array (n, 4), boxes as `x0, y0, x1, y1` in original-image pixels |
| `scores` | confidence score of each box |
| `classes` | class id of each box (names in `model.names`, e.g. 3 = car) |
| `tiles` | list of tiles `(x0, y0, x1, y1)`; one tile covering the whole image in full-frame mode |
| `tile_ids` | for each box, the index of the tile it came from |
| `ms` | processing time in milliseconds (tiling, inference, NMS and merging; reading the file is not included) |

`draw(img, res, model.names, show_tiles=True, label=True)` returns a copy of the image with the boxes drawn on it;
`count_by_class(res, model.names)` returns the number of vehicles per class.

**Step 3 (optional): compare inference settings on the same image**
```python
settings = {
    "full-frame 640 px":    dict(mode="full", imgsz=640),
    "full-frame 1,280 px":  dict(mode="full", imgsz=1280),
    "full-frame native":    dict(mode="full", imgsz="native"),
    "tiled 640, 20 %, NMM": dict(mode="tiled", tile=640, overlap=0.2, merge_method="nmm_ios"),
    "tiled 640, 20 %, NMS": dict(mode="tiled", tile=640, overlap=0.2, merge_method="nms_iou"),
}
for name, kw in settings.items():
    res = detect(model, img, conf=0.25, **kw)
    print(f"{name:22s} {len(res['boxes']):4d} vehicles  {res['ms']:7.0f} ms")
```
To use the model trained from scratch instead, load `weights/visdrone_scratch_best.pt`.

**Notes and common problems**
* `ModuleNotFoundError: No module named 'tiled_inference'` or a missing weights file: the script was not started from the
  repository folder.
* The first call is slower because the model is loaded onto the device (warm-up); time later calls for a fair comparison.
* On a CPU, tiled inference of a 1,920 × 1,080 image takes several seconds; on a GPU it takes well under a second. The
  latencies reported above were measured on a Tesla T4 GPU.
* Numbers on single images vary; the reported results come from the full test-dev evaluation in notebook 03.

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
To cite this repository, use `CITATION.cff`.
