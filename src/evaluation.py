"""
Evaluation metrics for full-frame vs tiled detection (used by notebooks/03_evaluation_and_analysis.ipynb).

All functions work on one image at a time with plain numpy arrays:
  boxes  (n, 4) xyxy in original-image pixels,  scores (n,),  classes (n,) int
  ground truth: gt_boxes (m, 4) xyxy, gt_classes (m,) int

Definitions (see the notebook text for the full description):
  * Standard recall: class-aware, confidence-ordered, one-to-one matching at IoU >= 0.5 (COCO-style greedy).
  * Localisation recall (diagnostic): the same matching ignoring the class.
  * Every unmatched prediction gets exactly one error type, checked in this order:
      duplicate        IoU >= 0.5 with a ground-truth box of the same class that is already matched
      class_confusion  IoU >= 0.5 with a ground-truth box of a different class
      fragment         IoU < 0.5 with every ground-truth box, but >= 80 % of the prediction's own area lies inside one
                       ground-truth box (intersection / prediction area), its centre lies inside that box, every other
                       ground-truth box contains < 50 % of it (neighbouring-vehicle guard), and at least one of the raw
                       boxes it was built from touches an internal edge of its own source tile (tile provenance)
      other_fp         everything else
  * Boundary proximity: finite internal tile-edge segments (tile sides that do not lie on the image border); each
    ground-truth box is "crossing" if a segment runs through its interior, otherwise it gets the distance to the nearest
    segment, grouped into bands.
"""
import numpy as np

IOU_THR = 0.5          # match threshold
CONTAIN_THR = 0.8      # fragment: share of the prediction inside one ground-truth box
SECOND_THR = 0.5       # fragment: maximum share inside any other ground-truth box (neighbouring-vehicle guard)
EDGE_TOL = 2.0         # fragment: a raw box "touches" a tile edge if it is within this many pixels of it
BANDS = ["crossing", "0-10", "10-20", "20-40", "40-80", ">80", "no internal edge"]
BAND_EDGES = [10, 20, 40, 80]
TYPES = ["tp", "duplicate", "class_confusion", "fragment", "other_fp"]


# ------------------------------------------------------------------------------------------------ box maths
def _as_boxes(b):
    return np.asarray(b, float).reshape(-1, 4)


def area(b):
    b = _as_boxes(b)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def intersection(a, b):
    a, b = _as_boxes(a), _as_boxes(b)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return w * h


def iou_matrix(a, b):
    i = intersection(a, b)
    u = area(a)[:, None] + area(b)[None, :] - i
    return np.where(u > 0, i / np.maximum(u, 1e-9), 0.0)


def containment(pred, gt):
    """Share of each prediction's own area that lies inside each ground-truth box: intersection / area(prediction)."""
    return intersection(pred, gt) / np.maximum(area(pred), 1e-9)[:, None]


# ------------------------------------------------------------------------------------------------ matching
def match_one_to_one(pb, ps, pc, gb, gc, iou_thr=IOU_THR, class_aware=True):
    """Greedy COCO-style matching: predictions in descending score order each take the still-unmatched ground-truth
    box (of the same class if class_aware) with the highest IoU >= iou_thr.
    Returns pred_gt (index of the matched ground-truth box or -1) and gt_matched (bool)."""
    pb, gb = _as_boxes(pb), _as_boxes(gb)
    pred_gt = np.full(len(pb), -1, int)
    gt_matched = np.zeros(len(gb), bool)
    if len(pb) == 0 or len(gb) == 0:
        return pred_gt, gt_matched
    M = iou_matrix(pb, gb)
    if class_aware:
        M = np.where(np.asarray(pc)[:, None] == np.asarray(gc)[None, :], M, -1.0)
    for i in np.argsort(-np.asarray(ps, float), kind="stable"):
        cand = np.where(gt_matched, -1.0, M[i])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            pred_gt[i], gt_matched[j] = j, True
    return pred_gt, gt_matched


def _touches_internal_edge(box, tile, width, height, tol=EDGE_TOL):
    """True if a raw box (original-image coordinates) touches a side of its source tile that lies inside the image."""
    bx0, by0, bx1, by1 = box
    tx0, ty0, tx1, ty1 = tile
    return ((tx0 > 0 and bx0 - tx0 <= tol) or (tx1 < width and tx1 - bx1 <= tol) or
            (ty0 > 0 and by0 - ty0 <= tol) or (ty1 < height and ty1 - by1 <= tol))


def classify_predictions(pb, ps, pc, gb, gc, provenance=None, width=None, height=None,
                         iou_thr=IOU_THR, contain_thr=CONTAIN_THR, second_thr=SECOND_THR, edge_tol=EDGE_TOL):
    """Error taxonomy for one image.

    provenance: None for full-frame inference (no tiles, so no fragments), otherwise a list with one entry per
                prediction: a list of (raw_box, tile_xyxy) pairs - the raw member boxes the prediction was built from
                (one pair after NMS; all group members after NMM) and their source tiles.
    Returns dict(pred_type, pred_gt, gt_matched, gt_dup, gt_frag, gt_cls): pred_type is one of TYPES, pred_gt the
    ground-truth box each prediction is attached to (-1 for other_fp), gt_* counts per ground-truth box.
    """
    pb, gb = _as_boxes(pb), _as_boxes(gb)
    pc, gc = np.asarray(pc, int).reshape(-1), np.asarray(gc, int).reshape(-1)
    n, m = len(pb), len(gb)
    pred_gt, gt_matched = match_one_to_one(pb, ps, pc, gb, gc, iou_thr, class_aware=True)
    pred_type = np.array(["tp" if g >= 0 else "other_fp" for g in pred_gt], dtype=object)
    if n and m:
        M = iou_matrix(pb, gb)
        Cn = containment(pb, gb)
        same = pc[:, None] == gc[None, :]
        for i in np.where(pred_gt < 0)[0]:
            ms = np.where(same[i], M[i], -1.0)
            if ms.max() >= iou_thr:                                   # same class, vehicle already matched
                pred_type[i], pred_gt[i] = "duplicate", int(np.argmax(ms)); continue
            md = np.where(~same[i], M[i], -1.0)
            if md.max() >= iou_thr:                                   # right place, wrong class
                pred_type[i], pred_gt[i] = "class_confusion", int(np.argmax(md)); continue
            if provenance is None:
                continue
            order = np.argsort(-Cn[i]); g = int(order[0])
            second = Cn[i, order[1]] if m > 1 else 0.0
            cx, cy = (pb[i, 0] + pb[i, 2]) / 2, (pb[i, 1] + pb[i, 3]) / 2
            inside = gb[g, 0] <= cx <= gb[g, 2] and gb[g, 1] <= cy <= gb[g, 3]
            if Cn[i, g] >= contain_thr and second < second_thr and inside and \
                    any(_touches_internal_edge(rb, t, width, height, edge_tol) for rb, t in provenance[i]):
                pred_type[i], pred_gt[i] = "fragment", g
    gt_dup = np.bincount(pred_gt[pred_type == "duplicate"], minlength=m)[:m] if m else np.zeros(0, int)
    gt_frag = np.bincount(pred_gt[pred_type == "fragment"], minlength=m)[:m] if m else np.zeros(0, int)
    gt_cls = np.bincount(pred_gt[pred_type == "class_confusion"], minlength=m)[:m] if m else np.zeros(0, int)
    pred_gt = np.where(pred_type == "other_fp", -1, pred_gt)
    return dict(pred_type=pred_type, pred_gt=pred_gt, gt_matched=gt_matched, gt_dup=gt_dup, gt_frag=gt_frag, gt_cls=gt_cls)


# ------------------------------------------------------------------------------------------------ tile geometry
def internal_edges(tiles, width, height):
    """Finite internal tile-edge segments: every tile side that does not lie on the image border.
    Returns an array of (orientation, position, start, end) with orientation 0 = vertical (x = position, y in
    [start, end]) and 1 = horizontal (y = position, x in [start, end]). Duplicate segments are removed."""
    segs = set()
    for x0, y0, x1, y1 in tiles:
        if x0 > 0: segs.add((0, x0, y0, y1))
        if x1 < width: segs.add((0, x1, y0, y1))
        if y0 > 0: segs.add((1, y0, x0, x1))
        if y1 < height: segs.add((1, y1, x0, x1))
    return np.array(sorted(segs), float).reshape(-1, 4)


def edge_relation(gb, segs):
    """For each ground-truth box: (crossing, distance). crossing = an internal edge segment runs through the box
    interior; distance = shortest distance between the box and any segment (0 if touching or crossing, inf if the
    image has no internal edges)."""
    gb = _as_boxes(gb)
    if len(segs) == 0 or len(gb) == 0:
        return np.zeros(len(gb), bool), np.full(len(gb), np.inf)
    o, p, s, e = (segs[:, k][None, :] for k in range(4))
    bx0, by0, bx1, by1 = (gb[:, k][:, None] for k in range(4))
    # vertical segment x = p, y in [s, e]; horizontal segment y = p, x in [s, e]
    lo_a = np.where(o == 0, bx0, by0); hi_a = np.where(o == 0, bx1, by1)      # box extent across the segment
    lo_b = np.where(o == 0, by0, bx0); hi_b = np.where(o == 0, by1, bx1)      # box extent along the segment
    across = np.maximum(np.maximum(lo_a - p, p - hi_a), 0)                     # gap perpendicular to the segment
    along = np.maximum(np.maximum(lo_b - e, s - hi_b), 0)                      # gap along the segment direction
    dist = np.hypot(across, along).min(1)
    crossing = ((lo_a < p) & (p < hi_a) & (s < hi_b) & (e > lo_b)).any(1)
    return crossing, np.where(crossing, 0.0, dist)


def band_of(crossing, dist):
    """Boundary band label for each ground-truth box (see BANDS)."""
    out = np.empty(len(dist), dtype=object)
    for k, (c, d) in enumerate(zip(crossing, dist)):
        if c: out[k] = "crossing"
        elif not np.isfinite(d): out[k] = "no internal edge"
        elif d <= 10: out[k] = "0-10"
        elif d <= 20: out[k] = "10-20"
        elif d <= 40: out[k] = "20-40"
        elif d <= 80: out[k] = "40-80"
        else: out[k] = ">80"
    return out


def effective_overlap(tiles):
    """Mean overlap between neighbouring tile columns (x) and rows (y), as a share of the tile size (nan if the image
    has a single column / row)."""
    def ov(spans):
        spans = sorted(set(spans))
        r = [max(0, a1 - b0) / max(a1 - a0, 1) for (a0, a1), (b0, _) in zip(spans, spans[1:])]
        return float(np.mean(r)) if r else float("nan")
    return ov([(x0, x1) for x0, _, x1, _ in tiles]), ov([(y0, y1) for _, y0, _, y1 in tiles])


# ------------------------------------------------------------------------------------------------ statistics
def bootstrap_ratio(num, den, num2=None, den2=None, n_boot=1000, seed=0, alpha=0.05):
    """Paired image-level bootstrap of sum(num) / sum(den) (and, if a second configuration on the same images is given,
    of the difference ratio1 - ratio2). Returns (estimate, low, high) for the ratio or the difference."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = num.sum() / max(den.sum(), 1e-9)
    if num2 is not None:
        num2, den2 = np.asarray(num2, float), np.asarray(den2, float)
        est -= num2.sum() / max(den2.sum(), 1e-9)
    if len(num) == 0:
        return est, float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(num), (n_boot, len(num)))
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)
    if num2 is not None:
        b -= num2[idx].sum(1) / np.maximum(den2[idx].sum(1), 1e-9)
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return float(est), float(lo), float(hi)


# ------------------------------------------------------------------------------------------------ object size
SIZE_EDGES = (32 ** 2, 96 ** 2)       # COCO area thresholds in original-image pixels: small < 1,024 <= medium < 9,216 <= large
SIZE_NAMES = ("small", "medium", "large")


def size_bin(boxes):
    """0 = small, 1 = medium, 2 = large, from the box area in original-image pixels (COCO definition)."""
    return np.digitize(area(boxes), SIZE_EDGES)


# ------------------------------------------------------------------------------------------------ common classes
# Supplementary three-model comparison (fine-tuned / from-scratch VisDrone models vs the original COCO-pretrained
# YOLOv8s). Only the five vehicle classes that exist in both label sets are evaluated; VisDrone vans, tricycles and
# awning-tricycles have no COCO counterpart and are treated as ignore regions for every model.
COMMON_CLASSES = ("bicycle", "car", "truck", "bus", "motor")
VISDRONE_TO_COMMON = {2: 0, 3: 1, 5: 2, 8: 3, 9: 4}            # model ids of our VisDrone models (= VisDrone category - 1)
COCO_TO_COMMON = {1: 0, 2: 1, 7: 2, 5: 3, 3: 4}               # COCO ids: bicycle, car, truck, bus, motorcycle
VISDRONE_EXCLUDED = (4, 6, 7)                                  # van, tricycle, awning-tricycle (model ids)
VAN, CAR = 4, 3


def class_map_for(names):
    """Mapping from a model's class ids to the common ids, derived from its class names (VisDrone or COCO naming)."""
    alias = {"motorcycle": "motor"}
    out = {}
    for k, v in names.items():
        v = alias.get(v, v)
        if v in COMMON_CLASSES:
            out[int(k)] = COMMON_CLASSES.index(v)
    return out


def map_predictions(boxes, scores, classes, cmap, van_as_car=False):
    """Keep only predictions of classes in cmap and convert them to common ids. With van_as_car=True a VisDrone model's
    'van' predictions count as 'car' (sensitivity analysis; only meaningful for VisDrone-trained models)."""
    classes = np.asarray(classes, int)
    if van_as_car:
        classes = np.where(classes == VAN, CAR, classes)
    keep = np.isin(classes, list(cmap))
    mapped = np.array([cmap[c] for c in classes[keep]], int)
    return _as_boxes(boxes)[keep], np.asarray(scores, float)[keep], mapped


def split_ground_truth(G, van_as_car=False):
    """G: (m, 5) ground truth with VisDrone model ids in column 4. Returns (boxes, common ids) of the evaluated vehicles and
    the boxes of excluded vehicle classes, which become ignore regions."""
    G = np.asarray(G, float).reshape(-1, 5)
    cls = G[:, 4].astype(int)
    if van_as_car:
        cls = np.where(cls == VAN, CAR, cls)
    keep = np.isin(cls, list(VISDRONE_TO_COMMON))
    excl = np.isin(cls, VISDRONE_EXCLUDED)
    return G[keep, :4], np.array([VISDRONE_TO_COMMON[c] for c in cls[keep]], int), G[excl, :4]


# ================================================================================================ v7 additions
# Added for notebook 03 v7 (RQ2 / RQ4 evidence). Nothing above this line was changed.

# ------------------------------------------------------------------------------------------------ statistics
def bootstrap_indices(n, n_boot=1000, seed=0):
    """The image resamples used by bootstrap_ratio (same generator, same seed -> the same resamples)."""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def bootstrap_diff(num, den, num2, den2, n_boot=1000, seed=0, alpha=0.05):
    """Paired image-level bootstrap of sum(num)/sum(den) - sum(num2)/sum(den2), with the same resamples as
    bootstrap_ratio. Returns (estimate, low, high, p) where p is the two-sided bootstrap p-value for 'difference = 0'."""
    num, den, num2, den2 = (np.asarray(x, float) for x in (num, den, num2, den2))
    est = num.sum() / max(den.sum(), 1e-9) - num2.sum() / max(den2.sum(), 1e-9)
    if len(num) == 0:
        return float(est), float("nan"), float("nan"), float("nan")
    idx = bootstrap_indices(len(num), n_boot, seed)
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9) - num2[idx].sum(1) / np.maximum(den2[idx].sum(1), 1e-9)
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return float(est), float(lo), float(hi), bootstrap_p(b)


def bootstrap_p(samples):
    """Two-sided bootstrap p-value for 'the statistic is 0': 2 x the smaller tail share, with the +1 correction."""
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return float("nan")
    tail = min((s <= 0).sum(), (s >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (len(s) + 1)))


def holm(pvals):
    """Holm step-down adjusted p-values (family-wise error control); nan entries are left as nan."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok], kind="mergesort")]
    m, run = len(order), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


# ------------------------------------------------------------------------------------------------ COCO AP on resamples
class FastCOCOAP:
    """Exact re-implementation of pycocotools' COCOeval.accumulate() for any multiset of images.

    Built from a COCOeval object after evaluate() (its per-image match records); `precision(idx)` returns the precision
    array that accumulate() would give for a dataset made of the images idx (in this order, repeats allowed, as in a
    bootstrap resample), for the largest maxDets value. Same concatenation order, same mergesort, same envelope and
    recall-threshold lookup as pycocotools, so the result is identical, not approximate (checked in the notebook).
    """

    def __init__(self, E):
        p = E.params
        self.iouThrs, self.recThrs, self.maxDet = np.asarray(p.iouThrs), np.asarray(p.recThrs), p.maxDets[-1]
        self.K, self.A, self.I = len(p.catIds), len(p.areaRng), len(p.imgIds)
        T = len(self.iouThrs)
        self.rec = {}
        for k in range(self.K):
            for a in range(self.A):
                sc, dm, di, n_det, n_gt, present = [], [], [], [], [], []
                for i in range(self.I):
                    e = E.evalImgs[k * self.A * self.I + a * self.I + i]
                    if e is None:
                        n_det.append(0); n_gt.append(0); present.append(False); continue
                    s = np.asarray(e["dtScores"][:self.maxDet], float)
                    sc.append(s)
                    dm.append(np.asarray(e["dtMatches"][:, :self.maxDet]).reshape(T, -1) > 0)
                    di.append(np.asarray(e["dtIgnore"][:, :self.maxDet], bool).reshape(T, -1))
                    n_det.append(len(s)); n_gt.append(int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))); present.append(True)
                n_det = np.array(n_det, int)
                self.rec[k, a] = dict(
                    scores=np.concatenate(sc) if sc else np.zeros(0),
                    match=np.concatenate(dm, axis=1) if dm else np.zeros((T, 0), bool),
                    ignore=np.concatenate(di, axis=1) if di else np.zeros((T, 0), bool),
                    n_det=n_det, start=np.r_[0, np.cumsum(n_det)[:-1]], n_gt=np.array(n_gt, int),
                    present=np.array(present, bool))

    @staticmethod
    def _gather(r, idx):
        idx = np.asarray(idx, int)
        idx = idx[r["present"][idx]]                       # pycocotools drops images without a record (no gt, no dt)
        lens = r["n_det"][idx]
        tot = int(lens.sum())
        if tot == 0:
            return np.zeros(0, int), int(r["n_gt"][idx].sum()), len(idx)
        pos = np.repeat(r["start"][idx] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(tot)
        return pos, int(r["n_gt"][idx].sum()), len(idx)

    def precision(self, idx=None):
        idx = np.arange(self.I) if idx is None else np.asarray(idx, int)
        T, R = len(self.iouThrs), len(self.recThrs)
        P = -np.ones((T, R, self.K, self.A))
        for (k, a), r in self.rec.items():
            pos, npig, n_rec = self._gather(r, idx)
            if n_rec == 0 or npig == 0:
                continue
            o = np.argsort(-r["scores"][pos], kind="mergesort")
            dtm, dig = r["match"][:, pos[o]], r["ignore"][:, pos[o]]
            q = np.zeros((T, R))
            nd = dtm.shape[1]
            if nd:
                tp = np.cumsum(dtm & ~dig, axis=1).astype(float)
                fp = np.cumsum(~dtm & ~dig, axis=1).astype(float)
                rc, pr = tp / npig, tp / (fp + tp + np.spacing(1))
                pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                for t in range(T):
                    ins = np.searchsorted(rc[t], self.recThrs, side="left")
                    v = ins < nd
                    q[t, v] = pr[t, ins[v]]
            P[:, :, k, a] = q
        return P

    def summary(self, idx=None):
        """AP, AP50, AP_small, AP_medium, AP_large as in the notebook's coco_ap / coco_eval."""
        P = self.precision(idx)

        def ap(t=slice(None), a=0):
            x = P[t, :, :, a]
            x = x[x > -1]
            return float(x.mean()) if x.size else float("nan")
        return dict(AP=ap(), AP50=ap(0), AP_small=ap(a=1), AP_medium=ap(a=2), AP_large=ap(a=3))

    def pooled(self, idx=None, a=0, t=0):
        """Detections of all categories pooled and sorted by score (mergesort, pycocotools' tie order) at IoU threshold
        index t and area range index a. Returns dict(scores, tp, fp, n_gt) with cumulative tp/fp counts."""
        idx = np.arange(self.I) if idx is None else np.asarray(idx, int)
        sc, tp, ig, npig = [], [], [], 0
        for k in range(self.K):
            r = self.rec[k, a]
            pos, n, _ = self._gather(r, idx)
            npig += n
            sc.append(r["scores"][pos]); tp.append(r["match"][t, pos]); ig.append(r["ignore"][t, pos])
        sc, tp, ig = np.concatenate(sc), np.concatenate(tp), np.concatenate(ig)
        keep = ~ig
        sc, tp = sc[keep], tp[keep]
        o = np.argsort(-sc, kind="mergesort")
        sc, tp = sc[o], tp[o]
        return dict(scores=sc, tp=np.cumsum(tp).astype(float), fp=np.cumsum(~tp).astype(float), n_gt=npig)


def recall_at_precision(curve, p):
    """Largest recall reached while precision >= p (nan if precision p is never reached)."""
    if len(curve["tp"]) == 0 or curve["n_gt"] == 0:
        return float("nan")
    pr = curve["tp"] / (curve["tp"] + curve["fp"])
    ok = pr >= p
    return float(curve["tp"][ok].max() / curve["n_gt"]) if ok.any() else float("nan")


def score_for_budget(curve, n_det):
    """Score threshold at which this curve keeps n_det detections (the n_det-th highest score)."""
    if n_det <= 0 or len(curve["scores"]) == 0:
        return float("inf")
    return float(curve["scores"][min(n_det, len(curve["scores"])) - 1])


def recall_at_score(curve, s):
    """Recall and number of kept detections when every detection with score >= s is kept."""
    n = int(np.searchsorted(-curve["scores"], -s, side="right"))
    if curve["n_gt"] == 0:
        return float("nan"), n
    return (float(curve["tp"][n - 1] / curve["n_gt"]) if n else 0.0), n


# ------------------------------------------------------------------------------------------------ tile visibility
VISIBILITY = ("never cut", "cut in a tile, whole in another", "cut in every tile")
MARGIN_BANDS = ("0-20", "20-80", "80-160", ">160", "no internal side", "not whole in any tile")
MARGIN_EDGES = (20, 80, 160)


def tile_visibility(gb, tiles, width, height):
    """How each ground-truth box is seen by the tile grid.

    n_full: tiles that contain the box completely; n_partial: tiles that overlap only part of it (positive area);
    visibility: 0 never cut (n_partial = 0), 1 cut in some tile but whole in another, 2 cut in every tile (n_full = 0);
    best_margin: over the tiles that contain the box, the largest distance from the box to that tile's nearest internal
    side (a side not on the image border); inf if such a tile has no internal side, nan if no tile contains the box.
    """
    g = _as_boxes(gb)
    t = np.asarray(tiles, float).reshape(-1, 4)
    if len(g) == 0:
        z = np.zeros(0)
        return dict(n_full=z.astype(int), n_partial=z.astype(int), visibility=z.astype(int), best_margin=z)
    inter = intersection(g, t)
    full = (g[:, None, 0] >= t[None, :, 0]) & (g[:, None, 1] >= t[None, :, 1]) & \
           (g[:, None, 2] <= t[None, :, 2]) & (g[:, None, 3] <= t[None, :, 3])
    partial = (inter > 0) & ~full
    marg = np.full((len(g), len(t)), np.inf)
    for k, (x0, y0, x1, y1) in enumerate(t):
        sides = []
        if x0 > 0: sides.append(g[:, 0] - x0)
        if x1 < width: sides.append(x1 - g[:, 2])
        if y0 > 0: sides.append(g[:, 1] - y0)
        if y1 < height: sides.append(y1 - g[:, 3])
        if sides:
            marg[:, k] = np.min(sides, 0)
    marg = np.where(full, marg, -np.inf)
    best = marg.max(1)
    n_full, n_part = full.sum(1), partial.sum(1)
    vis = np.where(n_full == 0, 2, np.where(n_part == 0, 0, 1))
    return dict(n_full=n_full, n_partial=n_part, visibility=vis, best_margin=np.where(n_full > 0, best, np.nan))


def margin_band(best_margin):
    """Band label of the best-tile margin (see MARGIN_BANDS)."""
    out = np.empty(len(best_margin), dtype=object)
    for k, m in enumerate(np.asarray(best_margin, float)):
        if np.isnan(m): out[k] = "not whole in any tile"
        elif np.isinf(m): out[k] = "no internal side"
        else: out[k] = MARGIN_BANDS[int(np.digitize(m, MARGIN_EDGES, right=True))]
    return out


def grid_descriptors(tiles, width, height):
    """Descriptors of one tile grid that, unlike effective_overlap, depend on where the tiles lie: smallest and largest
    overlap between neighbouring columns / rows (share of the tile size), number of columns / rows, and the share of
    image pixels covered by two or more tiles."""
    t = np.asarray(tiles, int).reshape(-1, 4)
    out = {}
    cov = {}
    for ax, (lo, hi, L) in {"x": (0, 2, width), "y": (1, 3, height)}.items():
        spans = sorted(set(map(tuple, t[:, [lo, hi]])))
        ov = [max(0, a1 - b0) / max(a1 - a0, 1) for (a0, a1), (b0, _) in zip(spans, spans[1:])]
        out[f"n_{ax}"] = len(spans)
        out[f"min_overlap_{ax}"] = min(ov) if ov else float("nan")
        out[f"max_overlap_{ax}"] = max(ov) if ov else float("nan")
        c = np.zeros(int(L), int)
        for a0, a1 in spans:
            c[a0:a1] += 1
        cov[ax] = c
    single = (cov["x"] == 1).mean() * (cov["y"] == 1).mean()      # grid = every column x every row
    out["share_pixels_in_2plus_tiles"] = float(1 - single)
    return out


# ------------------------------------------------------------------------------------------------ merge diagnostics
def neighbour_merges(raw_boxes, raw_classes, groups, gb, gc, iou_thr=IOU_THR):
    """Merges that fused different vehicles.

    Every raw (pre-merge) box is assigned to the same-class ground-truth box with which it has the highest IoU >= iou_thr
    (not one-to-one: this asks which vehicle a box shows). A merge group is a neighbour merge if its members are assigned
    to two or more different vehicles. Returns (is_neighbour_merge per group, per ground-truth box the number of
    neighbour-merge groups that contain a member assigned to it).
    """
    rb, g = _as_boxes(raw_boxes), _as_boxes(gb)
    rc, gcl = np.asarray(raw_classes, int).reshape(-1), np.asarray(gc, int).reshape(-1)
    flag = np.zeros(len(groups), bool)
    per_gt = np.zeros(len(g), int)
    if len(rb) == 0 or len(g) == 0:
        return flag, per_gt
    M = np.where(rc[:, None] == gcl[None, :], iou_matrix(rb, g), -1.0)
    who = np.where(M.max(1) >= iou_thr, M.argmax(1), -1)
    for k, grp in enumerate(groups):
        v = np.unique(who[np.asarray(grp, int)])
        v = v[v >= 0]
        if len(v) >= 2:
            flag[k] = True
            per_gt[v] += 1
    return flag, per_gt
