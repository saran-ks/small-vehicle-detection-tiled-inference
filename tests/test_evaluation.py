"""Synthetic unit tests for src/evaluation.py and the tiling / merging code in src/tiled_inference.py.
Run with:  python -m pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import (band_of, bootstrap_ratio, classify_predictions, containment, edge_relation,  # noqa: E402
                        effective_overlap, internal_edges, match_one_to_one)
from tiled_inference import make_tiles, merge  # noqa: E402

CAR, VAN = 3, 4
W, H = 1280, 640
TILES = [(0, 0, 640, 640), (640, 0, 1280, 640)]          # two tiles, one internal vertical edge at x = 640
A = np.array


def run(pb, ps, pc, gb, gc, prov=None):
    return classify_predictions(A(pb, float), A(ps, float), A(pc), A(gb, float), A(gc), prov, W, H)


# ------------------------------------------------------------------------------------------- matching
def test_exact_match_is_tp():
    r = run([[100, 100, 140, 130]], [0.9], [CAR], [[100, 100, 140, 130]], [CAR])
    assert list(r["pred_type"]) == ["tp"] and r["gt_matched"].all()


def test_class_mismatch_is_not_a_detection_but_is_localised():
    pb, gb = A([[100, 100, 140, 130]], float), A([[100, 100, 140, 130]], float)
    _, matched = match_one_to_one(pb, [0.9], [VAN], gb, [CAR], class_aware=True)
    _, loc = match_one_to_one(pb, [0.9], [VAN], gb, [CAR], class_aware=False)
    assert not matched.any() and loc.all()
    r = run(pb, [0.9], [VAN], gb, [CAR])
    assert list(r["pred_type"]) == ["class_confusion"] and r["gt_cls"][0] == 1 and not r["gt_matched"].any()


def test_duplicate_same_class():
    r = run([[100, 100, 140, 130], [101, 101, 141, 131]], [0.9, 0.8], [CAR, CAR], [[100, 100, 140, 130]], [CAR])
    assert list(r["pred_type"]) == ["tp", "duplicate"] and r["gt_dup"][0] == 1


def test_second_box_with_other_class_is_class_confusion_not_duplicate():
    r = run([[100, 100, 140, 130], [101, 101, 141, 131]], [0.9, 0.8], [CAR, VAN], [[100, 100, 140, 130]], [CAR])
    assert list(r["pred_type"]) == ["tp", "class_confusion"] and r["gt_dup"][0] == 0


def test_one_to_one_highest_score_wins():
    pred_gt, _ = match_one_to_one(A([[0, 0, 10, 10], [0, 0, 10, 10]], float), [0.2, 0.9], [CAR, CAR],
                                  A([[0, 0, 10, 10]], float), [CAR])
    assert list(pred_gt) == [-1, 0]


def test_neighbouring_vehicles_each_matched_once():
    gb = [[100, 100, 140, 130], [142, 100, 182, 130]]
    r = run([[100, 100, 140, 130], [142, 100, 182, 130]], [0.9, 0.8], [CAR, CAR], gb, [CAR, CAR])
    assert list(r["pred_type"]) == ["tp", "tp"] and r["gt_matched"].all() and r["gt_dup"].sum() == 0


def test_empty_predictions():
    r = run(np.zeros((0, 4)), [], [], [[100, 100, 140, 130]], [CAR])
    assert len(r["pred_type"]) == 0 and not r["gt_matched"].any()


def test_empty_ground_truth():
    r = run([[100, 100, 140, 130]], [0.9], [CAR], np.zeros((0, 4)), np.zeros(0, int))
    assert list(r["pred_type"]) == ["other_fp"] and len(r["gt_matched"]) == 0


# ------------------------------------------------------------------------------------------- fragments
GT_CUT = [[600, 100, 700, 140]]                 # a car crossing the internal edge at x = 640
FRAG = [600, 100, 640, 140]                     # left 40 %, cut by tile 0's right edge (IoU 0.4)


def test_fragment_at_tile_edge():
    r = run([FRAG], [0.7], [CAR], GT_CUT, [CAR], prov=[[(FRAG, TILES[0])]])
    assert list(r["pred_type"]) == ["fragment"] and r["gt_frag"][0] == 1


def test_no_fragments_without_tiles():
    r = run([FRAG], [0.7], [CAR], GT_CUT, [CAR], prov=None)          # full-frame: provenance None
    assert list(r["pred_type"]) == ["other_fp"]


def test_partial_box_in_tile_interior_is_not_a_fragment():
    gt, part = [[200, 100, 300, 140]], [200, 100, 240, 140]           # partial box far from any internal edge
    r = run([part], [0.7], [CAR], gt, [CAR], prov=[[(part, TILES[0])]])
    assert list(r["pred_type"]) == ["other_fp"]


def test_box_at_outer_image_border_is_not_a_fragment():
    gt, part = [[0, 100, 100, 140]], [0, 100, 40, 140]                # touches x = 0, the image border
    r = run([part], [0.7], [CAR], gt, [CAR], prov=[[(part, TILES[0])]])
    assert list(r["pred_type"]) == ["other_fp"]


def test_fragment_needs_most_of_the_prediction_inside_the_vehicle():
    big = [560, 60, 640, 180]                                         # only ~1/3 of it inside the vehicle
    r = run([big], [0.7], [CAR], GT_CUT, [CAR], prov=[[(big, TILES[0])]])
    assert containment(A([big], float), A(GT_CUT, float))[0, 0] < 0.8
    assert list(r["pred_type"]) == ["other_fp"]


def test_fragment_between_two_neighbouring_vehicles_is_not_attributed():
    gts = [[600, 100, 700, 140], [600, 141, 700, 181]]                # two cars touching
    straddle = [610, 120, 640, 160]                                   # half in each car
    r = run([straddle], [0.7], [CAR], gts, [CAR, CAR], prov=[[(straddle, TILES[0])]])
    assert list(r["pred_type"]) == ["other_fp"]


def test_nmm_member_provenance_is_used():
    merged = [600, 100, 645, 140]                                     # merged box (IoU 0.45) no longer touches x = 640
    members = [(FRAG, TILES[0]), ([641, 100, 645, 140], TILES[1])]
    r = run([merged], [0.7], [CAR], GT_CUT, [CAR], prov=[members])
    assert list(r["pred_type"]) == ["fragment"]


# ------------------------------------------------------------------------------------------- tile geometry
def test_internal_edges_exclude_image_border():
    segs = internal_edges(TILES, W, H)
    assert segs.tolist() == [[0, 640, 0, 640]]                       # only the shared vertical edge


def test_internal_edges_are_finite_segments():
    tiles = make_tiles(1920, 1080, 640, 0.0)                          # second row starts at y = 440
    segs = internal_edges(tiles, 1920, 1080)
    horiz = segs[segs[:, 0] == 1]
    assert set(horiz[:, 1]) == {440, 640}                             # both start (440) and end (640) edges
    vert = segs[segs[:, 0] == 0]
    assert vert[:, 2].min() == 0 and vert[:, 3].max() == 1080         # vertical segments span their tiles only


def test_edge_relation_crossing_near_far():
    segs = internal_edges(TILES, W, H)
    gb = A([[620, 100, 660, 140],        # crosses x = 640
            [600, 100, 635, 140],        # 5 px left of the edge
            [100, 100, 140, 140]], float)  # far away
    crossing, dist = edge_relation(gb, segs)
    assert crossing.tolist() == [True, False, False]
    assert dist[1] == pytest.approx(5) and dist[2] == pytest.approx(500)
    assert band_of(crossing, dist).tolist() == ["crossing", "0-10", ">80"]


def test_box_beyond_the_end_of_a_finite_segment_does_not_cross_it():
    segs = A([[0, 640, 0, 300]], float)                              # vertical segment only for y in [0, 300]
    crossing, dist = edge_relation(A([[620, 400, 660, 440]], float), segs)
    assert not crossing[0] and dist[0] == pytest.approx(100)


def test_no_internal_edge():
    crossing, dist = edge_relation(A([[1, 1, 5, 5]], float), internal_edges([(0, 0, 640, 480)], 640, 480))
    assert band_of(crossing, dist).tolist() == ["no internal edge"]


def test_effective_overlap_of_nominal_zero_is_not_zero():
    ox, oy = effective_overlap(make_tiles(1920, 1080, 640, 0.0))
    assert ox == pytest.approx(0) and oy == pytest.approx(200 / 640)
    ox, _ = effective_overlap(make_tiles(1360, 765, 640, 0.0))
    assert ox > 0.4                                                   # last column shifted back inside the image


# ------------------------------------------------------------------------------------------- merging / stats
def test_merge_groups_keep_highest_score_first_and_match_plain_merge():
    b = A([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
    s, c = A([0.5, 0.9, 0.8]), A([CAR, CAR, CAR])
    plain = merge(b, s, c, "nmm_ios")
    with_groups = merge(b, s, c, "nmm_ios", return_groups=True)
    assert all(np.array_equal(x, y) for x, y in zip(plain, with_groups[:3]))
    assert [g.tolist() for g in with_groups[3]] == [[1, 0], [2]]


def test_merge_none_returns_singleton_groups():
    b = A([[0, 0, 10, 10], [1, 1, 10, 10]], float)
    *_, groups = merge(b, A([0.5, 0.9]), A([CAR, CAR]), "none", return_groups=True)
    assert [g.tolist() for g in groups] == [[0], [1]]


def test_bootstrap_paired_difference():
    num1, num2, den = np.ones(50), np.zeros(50), np.ones(50)
    est, lo, hi = bootstrap_ratio(num1, den, num2, den, n_boot=200)
    assert est == pytest.approx(1) and lo == pytest.approx(1) and hi == pytest.approx(1)


# ------------------------------------------------------------------------------------------- supplementary: sizes, classes
from evaluation import (COMMON_CLASSES, class_map_for, map_predictions, size_bin,  # noqa: E402
                        split_ground_truth)

VIS_NAMES = {0: "pedestrian", 1: "people", 2: "bicycle", 3: "car", 4: "van", 5: "truck", 6: "tricycle",
             7: "awning-tricycle", 8: "bus", 9: "motor"}
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck"}


def test_size_bins_follow_coco_area_thresholds():
    sq = lambda s: [0, 0, s, s]
    assert size_bin(A([sq(31), sq(32), sq(95), sq(96)], float)).tolist() == [0, 1, 1, 2]
    assert size_bin(A([[0, 0, 50, 15]], float)).tolist() == [0]           # area rule: 750 px² is small


def test_class_maps_for_both_naming_schemes():
    vis, coco = class_map_for(VIS_NAMES), class_map_for(COCO_NAMES)
    assert {VIS_NAMES[k]: COMMON_CLASSES[v] for k, v in vis.items()} == \
        {"bicycle": "bicycle", "car": "car", "truck": "truck", "bus": "bus", "motor": "motor"}
    assert {COCO_NAMES[k]: COMMON_CLASSES[v] for k, v in coco.items()} == \
        {"bicycle": "bicycle", "car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motor"}
    assert 4 not in vis and 0 not in coco                                  # van and person are not evaluated


def test_map_predictions_drops_other_classes_and_maps_ids():
    b, s, c = map_predictions(A([[0, 0, 5, 5]] * 4, float), A([0.9, 0.8, 0.7, 0.6]), A([3, 0, 7, 9]), class_map_for(VIS_NAMES))
    assert c.tolist() == [1, 4] and s.tolist() == [0.9, 0.6]               # car, motor kept; person, awning dropped
    _, _, c2 = map_predictions(A([[0, 0, 5, 5]], float), A([0.9]), A([4]), class_map_for(VIS_NAMES), van_as_car=True)
    assert c2.tolist() == [1]                                               # van counted as car in the sensitivity run


def test_split_ground_truth_excluded_classes_become_ignore():
    G = A([[0, 0, 10, 10, 3], [20, 0, 30, 10, 4], [40, 0, 50, 10, 6], [60, 0, 70, 10, 9], [80, 0, 90, 10, 0]], float)
    gb, gc, ign = split_ground_truth(G)
    assert gc.tolist() == [1, 4] and len(ign) == 2                          # car, motor kept; van, tricycle ignored
    gb2, gc2, ign2 = split_ground_truth(G, van_as_car=True)
    assert gc2.tolist() == [1, 1, 4] and len(ign2) == 1                     # pedestrian is neither kept nor ignored


# ================================================================================================ v7 additions
from evaluation import (FastCOCOAP, bootstrap_diff, bootstrap_p, grid_descriptors, holm, margin_band,  # noqa: E402
                        neighbour_merges, recall_at_precision, recall_at_score, score_for_budget, tile_visibility)


def _coco_eval(images, gts, dets, cats):
    import contextlib, io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    imgs, anns, dl, aid = [], [], [], 1
    for i, ((gb, gc), (b, s, c)) in enumerate(zip([gts[j] for j in images], [dets[j] for j in images])):
        imgs.append(dict(id=i, width=1000, height=1000))
        for (x0, y0, x1, y1), cc in zip(gb, gc):
            anns.append(dict(id=aid, image_id=i, category_id=int(cc), bbox=[x0, y0, x1 - x0, y1 - y0],
                             area=(x1 - x0) * (y1 - y0), iscrowd=0)); aid += 1
        dl += [dict(image_id=i, category_id=int(cc), bbox=[bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]], score=float(ss))
               for bb, ss, cc in zip(b, s, c)]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = dict(images=imgs, annotations=anns, categories=[dict(id=c) for c in cats]); gt.createIndex()
        E = COCOeval(gt, gt.loadRes(dl), "bbox"); E.params.maxDets = [1, 100, 1000]; E.evaluate(); E.accumulate()
    return E


def _synthetic(n_img=12, seed=1):
    rng = np.random.default_rng(seed)
    gts, dets = [], []
    for _ in range(n_img):
        m = rng.integers(0, 9)
        xy = rng.uniform(0, 900, (m, 2)); wh = rng.choice([8, 20, 40, 120], (m, 2)) * rng.uniform(0.8, 1.2, (m, 2))
        gb = np.c_[xy, xy + wh]; gc = rng.integers(1, 4, m)
        keep = rng.random(m) < 0.7
        jit = rng.normal(0, 2, (keep.sum(), 4))
        fp_n = rng.integers(0, 5); fxy = rng.uniform(0, 900, (fp_n, 2))
        b = np.vstack([gb[keep] + jit, np.c_[fxy, fxy + 30]])
        s = np.r_[rng.uniform(0.3, 1, keep.sum()), rng.uniform(0.05, 0.9, fp_n)]
        s[: min(2, len(s))] = 0.5                                  # force tied scores across images
        c = np.r_[gc[keep], rng.integers(1, 4, fp_n)]
        gts.append((gb, gc)); dets.append((b, s, c))
    return gts, dets


def test_fast_coco_ap_equals_pycocotools_full_and_resampled():
    gts, dets = _synthetic()
    E = _coco_eval(list(range(len(gts))), gts, dets, [1, 2, 3])
    F = FastCOCOAP(E)
    P = E.eval["precision"][..., -1]
    assert np.array_equal(F.precision(), P)
    for idx in ([3, 3, 0, 7, 7, 7, 11, 1, 1, 5, 9, 2], [0] * 12, [4, 2, 9, 9, 6, 1, 0, 0, 3, 10, 8, 8]):
        E2 = _coco_eval(idx, gts, dets, [1, 2, 3])
        assert np.array_equal(F.precision(idx), E2.eval["precision"][..., -1]), idx


def test_recall_at_precision_budget_and_score():
    cur = dict(scores=np.array([0.9, 0.8, 0.7, 0.6]), tp=np.array([1., 2., 2., 3.]), fp=np.array([0., 0., 1., 1.]), n_gt=4)
    assert recall_at_precision(cur, 0.7) == 0.75                    # precision 3/4 at the last point
    assert recall_at_precision(cur, 0.8) == 0.5                     # only the first two points reach 0.8
    assert np.isnan(recall_at_precision(cur, 1.01))
    assert score_for_budget(cur, 3) == 0.7
    assert recall_at_score(cur, 0.7) == (0.5, 3)


def test_tile_visibility_classes_and_margin():
    tiles = [(0, 0, 640, 640), (512, 0, 1152, 640)]                 # overlap strip 512-640
    gb = np.array([[100, 100, 120, 120],                             # only in tile 0, 100 px... inside
                   [520, 100, 560, 120],                             # inside the overlap strip: whole in both tiles
                   [620, 100, 660, 120],                             # cut by tile 0's right side, whole in tile 1
                   [1100, 300, 1152, 340]], float)                   # whole in tile 1 only
    v = tile_visibility(gb, tiles, 1152, 640)
    assert list(v["visibility"]) == [0, 0, 1, 0]
    assert list(v["n_full"]) == [1, 2, 1, 1] and list(v["n_partial"]) == [0, 0, 1, 0]
    assert v["best_margin"][0] == 520                                 # tile 0's only internal side is x = 640
    assert v["best_margin"][2] == 108                                 # tile 1: 620 - 512
    big = tile_visibility(np.array([[400, 100, 800, 200.]]), [(0, 0, 640, 640), (640, 0, 1280, 640)], 1280, 640)
    assert big["visibility"][0] == 2 and np.isnan(big["best_margin"][0])
    one = tile_visibility(np.array([[10, 10, 20, 20.]]), [(0, 0, 500, 400)], 500, 400)
    assert np.isinf(one["best_margin"][0])
    assert list(margin_band(np.array([5, 20, 21, 80, 159, 161, np.inf, np.nan]))) == \
        ["0-20", "0-20", "20-80", "20-80", "80-160", ">160", "no internal side", "not whole in any tile"]


def test_grid_descriptors_move_with_tile_positions():
    g20 = grid_descriptors(make_tiles(1400, 788, 640, 0.2), 1400, 788)
    g30 = grid_descriptors(make_tiles(1400, 788, 640, 0.3), 1400, 788)
    assert g20["n_x"] == g30["n_x"] == 3
    assert abs(g20["min_overlap_x"] - 128 / 640) < 1e-12 and abs(g30["min_overlap_x"] - 192 / 640) < 1e-12
    assert abs(g20["share_pixels_in_2plus_tiles"] - g30["share_pixels_in_2plus_tiles"]) < 1e-12   # same coverage


def test_neighbour_merges():
    raw = np.array([[0, 0, 10, 10], [11, 0, 21, 10], [0, 0, 10, 11]], float); cls = np.array([CAR, CAR, CAR])
    gb = np.array([[0, 0, 10, 10], [11, 0, 21, 10]], float); gc = np.array([CAR, CAR])
    flag, per = neighbour_merges(raw, cls, [np.array([0, 1]), np.array([2])], gb, gc)
    assert list(flag) == [True, False] and list(per) == [1, 1]
    flag, per = neighbour_merges(raw, cls, [np.array([0, 2]), np.array([1])], gb, gc)
    assert list(flag) == [False, False] and list(per) == [0, 0]


def test_bootstrap_diff_matches_bootstrap_ratio_and_holm():
    rng = np.random.default_rng(3)
    a, b, n = rng.integers(0, 10, 50), rng.integers(0, 10, 50), rng.integers(10, 20, 50)
    e, lo, hi = bootstrap_ratio(a, n, b, n, n_boot=500, seed=0)
    e2, lo2, hi2, p = bootstrap_diff(a, n, b, n, n_boot=500, seed=0)
    assert (e, lo, hi) == (e2, lo2, hi2) and 0 < p <= 1
    assert bootstrap_p(np.ones(99)) == 0.02
    assert np.allclose(holm([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan], equal_nan=True)
