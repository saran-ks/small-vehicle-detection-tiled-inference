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
