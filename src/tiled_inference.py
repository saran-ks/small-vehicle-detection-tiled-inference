"""
Full-frame and tiled (SAHI-style) vehicle detection with a YOLOv8 model.

Used by the course notebook and by the web front end (app/app.py).

Full-frame inference : the whole image goes through the detector once (resized to `imgsz`).
Tiled inference      : the image is cut into overlapping tiles at original resolution, every tile is
                       detected separately, boxes are shifted back to image coordinates and merged.
Merging rules        : "nmm_ios" (greedy non-maximum merging with intersection-over-smaller, SAHI default),
                       "nms_iou" (classic non-maximum suppression), "nms_ios", "none" (keep all tile boxes).
"""
import math
import time

import cv2
import numpy as np

VEHICLE_NAMES = {"bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"}   # the 8 VisDrone vehicle classes


# ----------------------------------------------------------------------------------------------- tiles
def make_tiles(width, height, tile=640, overlap=0.2):
    """SAHI-style grid: stride = tile * (1 - overlap); the last tile is shifted back inside the image."""
    stride = max(1, int(round(tile * (1 - overlap))))

    def starts(length):
        if length <= tile:
            return [0]
        s = list(range(0, length - tile, stride))
        s.append(length - tile)
        return sorted(set(s))

    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height) for x in starts(width)]


# ------------------------------------------------------------------------------------------- box maths
def area(b):
    return np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)


def _inter(a, b):
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return w * h


def iou(a, b):
    i = _inter(a, b)
    u = area(a)[:, None] + area(b)[None, :] - i
    return np.where(u > 0, i / np.maximum(u, 1e-9), 0.0)


def ios(a, b):
    """Intersection over the smaller box (catches a fragment lying inside a full box)."""
    i = _inter(a, b)
    m = np.minimum(area(a)[:, None], area(b)[None, :])
    return np.where(m > 0, i / np.maximum(m, 1e-9), 0.0)


def merge(boxes, scores, classes, method="nmm_ios", thr=0.5, class_agnostic=False, return_groups=False):
    """Greedy merging of boxes coming from overlapping tiles. Returns (boxes, scores, classes).

    With return_groups=True a fourth value is returned: for every output box the indices of the input boxes it was
    built from (first index = the kept / highest-scoring box). Used to keep track of which tile each box came from.
    """
    n = len(boxes)
    if method == "none" or n == 0:
        return (boxes, scores, classes, [np.array([i]) for i in range(n)]) if return_groups else (boxes, scores, classes)
    m = iou(boxes, boxes) if method == "nms_iou" else ios(boxes, boxes)
    if not class_agnostic:
        m = np.where(classes[:, None] == classes[None, :], m, 0.0)
    alive = np.ones(n, bool)
    out_b, out_s, out_c, groups = [], [], [], []
    for i in np.argsort(-scores):
        if not alive[i]:
            continue
        alive[i] = False
        js = np.where(alive & (m[i] > thr))[0]
        alive[js] = False
        groups.append(np.r_[i, js])
        if method == "nmm_ios" and len(js):          # merge: union box of the matched group
            grp = np.r_[i, js]
            out_b.append([boxes[grp, 0].min(), boxes[grp, 1].min(), boxes[grp, 2].max(), boxes[grp, 3].max()])
        else:                                        # suppress: keep the highest-scoring box
            out_b.append(boxes[i].tolist())
        out_s.append(scores[i]); out_c.append(classes[i])
    out = np.array(out_b, float).reshape(-1, 4), np.array(out_s), np.array(out_c, int)
    return (*out, groups) if return_groups else out


# --------------------------------------------------------------------------------------------- detect
def _vehicle_ids(model):
    return np.array(sorted(k for k, v in model.names.items() if v in VEHICLE_NAMES))


def _yolo(model, images, imgsz, conf, device, batch=32):
    res = []
    for i in range(0, len(images), batch):
        for r in model.predict(images[i:i + batch], imgsz=imgsz, conf=conf, device=device, verbose=False, max_det=1000):
            b = r.boxes
            res.append((b.xyxy.cpu().numpy().astype(float), b.conf.cpu().numpy().astype(float), b.cls.cpu().numpy().astype(int)))
    return res


def detect(model, image_bgr, mode="tiled", imgsz=1280, tile=640, overlap=0.2, conf=0.25, merge_method="nmm_ios",
           merge_thr=0.5, vehicles_only=True, device=None):
    """
    mode: "full" (imgsz = model input size, or "native" for the image's own size) or "tiled".
    Returns dict(boxes, scores, classes, tiles, tile_ids, ms); tile_ids[k] = index in `tiles` of the tile that box k came
    from (for merged boxes: the tile of the kept, highest-scoring box).
    """
    h, w = image_bgr.shape[:2]
    t0 = time.perf_counter()
    if mode == "full":
        size = int(math.ceil(max(w, h) / 32) * 32) if imgsz == "native" else int(imgsz)
        b, s, c = _yolo(model, [image_bgr], size, conf, device)[0]
        tiles = [(0, 0, w, h)]
        t = np.zeros(len(b), int)
    else:
        tiles = make_tiles(w, h, tile, overlap)
        crops = [image_bgr[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
        parts = _yolo(model, crops, tile, conf, device)
        B, S, C, T = [], [], [], []
        for k, ((x0, y0, _, _), (b, s, c)) in enumerate(zip(tiles, parts)):
            B.append(b + [x0, y0, x0, y0]); S.append(s); C.append(c); T.append(np.full(len(b), k))
        b, s, c, t = np.concatenate(B).reshape(-1, 4), np.concatenate(S), np.concatenate(C), np.concatenate(T).astype(int)
        b, s, c, groups = merge(b, s, c, merge_method, merge_thr, return_groups=True)
        t = np.array([t[g[0]] for g in groups], int)
    if vehicles_only:
        keep = np.isin(c, _vehicle_ids(model))
        b, s, c, t = b[keep], s[keep], c[keep], t[keep]
    return dict(boxes=b, scores=s, classes=c, tiles=tiles, tile_ids=t, ms=1000 * (time.perf_counter() - t0))


# ----------------------------------------------------------------------------------------------- draw
PALETTE = [(48, 125, 224), (48, 114, 244), (0, 184, 148), (0, 166, 242), (172, 127, 238),
           (23, 138, 0), (204, 102, 0), (128, 0, 128), (0, 128, 255), (60, 60, 200)]


def draw(image_bgr, result, names, show_tiles=True, label=True):
    """Draw detections (and the tile grid) on a copy of the image; colours are BGR."""
    out = image_bgr.copy()
    if show_tiles and len(result["tiles"]) > 1:
        for x0, y0, x1, y1 in result["tiles"]:
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1, cv2.LINE_AA)
    th = max(1, round(min(out.shape[:2]) / 600))
    for (x0, y0, x1, y1), s, c in zip(result["boxes"].astype(int), result["scores"], result["classes"]):
        col = PALETTE[int(c) % len(PALETTE)]
        cv2.rectangle(out, (x0, y0), (x1, y1), col, th, cv2.LINE_AA)
        if label:
            txt = f"{names[int(c)]} {s:.2f}"
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(out, (x0, max(0, y0 - tht - 4)), (x0 + tw + 2, y0), col, -1)
            cv2.putText(out, txt, (x0 + 1, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def count_by_class(result, names):
    counts = {}
    for c in result["classes"]:
        counts[names[int(c)]] = counts.get(names[int(c)], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
