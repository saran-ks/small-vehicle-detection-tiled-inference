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
