import numpy as np
import pytest

from detection.decode_nms import (
    Detections,
    OutputLayout,
    decode,
    decode_yolov8_raw,
    nms,
    pairwise_ios,
    pairwise_iou,
)
from detection.matching import match_predictions, recall_of_subset, small_mask


def D(boxes, scores, cls):
    return Detections(np.array(boxes, float), np.array(scores, float), np.array(cls), frame="frame")


def test_iou_and_ios_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 0, 15, 10], [0, 0, 5, 5], [20, 20, 30, 30]])
    np.testing.assert_allclose(pairwise_iou(a, b)[0], [50 / 150, 25 / 100, 0])
    np.testing.assert_allclose(pairwise_ios(a, b)[0], [0.5, 1.0, 0])


def test_nms_class_aware_vs_agnostic():
    d = D([[0, 0, 10, 10], [1, 0, 11, 10]], [0.9, 0.8], [0, 1])
    assert list(nms(d, 0.5)) == [0, 1]
    assert list(nms(d, 0.5, class_agnostic=True)) == [0]


def test_nms_tie_breaking_is_deterministic_and_permutation_invariant():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [2, 0, 12, 10]]
    d = D(boxes, [0.5, 0.5, 0.5, 0.5], [0, 0, 0, 0])
    kept = d.boxes[nms(d, 0.3)]
    perm = [3, 2, 1, 0]
    d2 = D([boxes[i] for i in perm], [0.5] * 4, [0] * 4)
    kept2 = d2.boxes[nms(d2, 0.3)]
    np.testing.assert_array_equal(kept, kept2)
    np.testing.assert_array_equal(kept[0], [0, 0, 10, 10])  # equal scores -> smallest x1 wins


def test_decode_yolov8_raw():
    nc, n = 3, 4
    out = np.zeros((1, 4 + nc, n), np.float32)
    out[0, :4, 0] = [50, 50, 20, 10]
    out[0, 4 + 2, 0] = 0.9
    out[0, :4, 1] = [100, 100, 10, 10]
    out[0, 4 + 0, 1] = 0.1  # below threshold
    d = decode_yolov8_raw(out, nc, 0.25)
    assert len(d) == 1 and d.class_ids[0] == 2
    np.testing.assert_allclose(d.boxes[0], [40, 45, 60, 55])
    with pytest.raises(ValueError):
        decode_yolov8_raw(out, nc + 1, 0.25)


def test_decode_rejects_unknown_class_ids():
    raw = {"boxes": np.array([[0, 0, 1, 1]]), "scores": np.array([0.9]), "class_ids": np.array([7])}
    with pytest.raises(ValueError, match="class mapping"):
        decode(
            raw,
            OutputLayout.DECODED_XYXY,
            num_classes=3,
            conf_threshold=0.1,
            nms_iou=0.5,
            max_det=10,
        )


def test_matching_duplicates_and_ignore():
    gt = np.array([[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 300, 300]])
    gtc = np.array([0, 0, 0])
    ign = np.array([False, False, True])
    pred = D(
        [[0, 0, 10, 10], [0.5, 0, 10.5, 10], [210, 210, 220, 220], [50, 50, 60, 60]],
        [0.9, 0.8, 0.7, 0.6],
        [0, 0, 0, 0],
    )
    m = match_predictions(pred, gt, gtc, ign, iou_threshold=0.5)
    assert list(m.pred_status) == ["tp", "dup", "ignored", "fp"]
    assert m.n_tp == 1 and m.n_fp == 2
    assert list(m.gt_matched) == [True, False, False]


def test_matching_class_aware():
    gt = np.array([[0, 0, 10, 10]])
    m = match_predictions(D([[0, 0, 10, 10]], [0.9], [1]), gt, np.array([0]))
    assert m.n_tp == 0 and m.n_fp == 1


def test_matching_highest_confidence_wins_regardless_of_input_order():
    gt = np.array([[0, 0, 10, 10]])
    m = match_predictions(D([[0, 0, 9, 9], [0, 0, 10, 10]], [0.6, 0.9], [0, 0]), gt, np.array([0]))
    assert list(m.pred_status) == ["dup", "tp"]


def test_recall_of_empty_subset_is_none_not_zero():
    gt = np.array([[0, 0, 100, 100]])
    m = match_predictions(Detections.empty("frame"), gt, np.array([0]))
    sm = small_mask(gt, 32 * 32)
    assert recall_of_subset(m, sm, np.array([False])) is None


def test_ap_perfect_and_half():
    from evaluation.coco_ap import evaluate
    from records import Box, Prediction

    gts = {"a": [Box(xyxy=(0, 0, 10, 10), class_id=0), Box(xyxy=(20, 20, 30, 30), class_id=0)]}

    def P(b, c=0.9):
        return Prediction(
            image_id="a",
            box_xyxy=b,
            class_id=0,
            confidence=c,
            source_action_id="base",
            device_backend="t",
        )

    perfect = evaluate([P((0, 0, 10, 10)), P((20, 20, 30, 30))], gts)
    assert perfect["AP50"] == pytest.approx(1.0) and perfect["AR"] == pytest.approx(1.0)
    half = evaluate([P((0, 0, 10, 10))], gts)
    assert half["AR"] == pytest.approx(0.5)
    assert 0.49 < half["AP50"] < 0.52
    pc = half["per_class"]  # per-class AP50 averages to the reported mean
    assert sum(v["AP50"] for v in pc.values()) / len(pc) == pytest.approx(half["AP50"])
    assert sum(v["n_gt"] for v in pc.values()) == half["n_gt"]
    assert evaluate([], {"a": []})["AP50"] is None


def test_precision_recall_at_threshold():
    from evaluation.coco_ap import evaluate
    from records import Box, Prediction

    gts = {"a": [Box(xyxy=(0, 0, 10, 10), class_id=0), Box(xyxy=(20, 20, 30, 30), class_id=0)]}

    def P(b, c):
        return Prediction(
            image_id="a",
            box_xyxy=b,
            class_id=0,
            confidence=c,
            source_action_id="base",
            device_backend="t",
        )

    # one TP at 0.9, one FP at 0.9 and one TP at 0.1: above 0.25 there are 2 predictions, 1 correct
    preds = [P((0, 0, 10, 10), 0.9), P((50, 50, 60, 60), 0.9), P((20, 20, 30, 30), 0.1)]
    r = evaluate(preds, gts, pr_conf=0.25)
    assert r["P"] == pytest.approx(0.5) and r["R"] == pytest.approx(0.5)
    assert r["pr_conf"] == pytest.approx(0.25)
    # the low-confidence TP is counted once the threshold drops below it
    r2 = evaluate(preds, gts, pr_conf=0.05)
    assert r2["P"] == pytest.approx(2 / 3) and r2["R"] == pytest.approx(1.0)
    # a class without a prediction above the threshold counts as precision zero
    assert evaluate(preds, gts, pr_conf=0.99)["P"] == pytest.approx(0.0)
    assert "P" not in evaluate(preds, gts)


def test_headless_dfl_decode_known_distances():
    from detection.decode_nms import decode_yolov8_headless, make_anchors

    hw = (64, 64)
    anchors, strides = make_anchors(hw)
    n = len(anchors)
    assert n == 8 * 8 + 4 * 4 + 2 * 2
    box = np.full((1, 64, n), -50.0, np.float32)
    # anchor 0 (stride 8, center 4,4): one-hot distances l=1, t=2, r=3, b=4 bins
    for side, k in enumerate((1, 2, 3, 4)):
        box[0, side * 16 + k, 0] = 50.0
    cls = np.zeros((1, 3, n), np.float32)
    cls[0, 2, 0] = 0.9
    d = decode_yolov8_headless(box, cls, hw, conf_threshold=0.5)
    assert len(d) == 1 and d.class_ids[0] == 2
    np.testing.assert_allclose(d.boxes[0], [4 - 8, 4 - 16, 4 + 24, 4 + 32], atol=1e-6)


def test_headless_decode_infers_p2_strides():
    from detection.decode_nms import decode_yolov8_headless, infer_strides, make_anchors

    hw = (64, 64)
    assert infer_strides(hw, 84) == (8, 16, 32)
    anchors, st = make_anchors(hw, (4, 8, 16))
    n = len(anchors)
    assert infer_strides(hw, n) == (4, 8, 16)
    box = np.zeros((1, 4, n), np.float32)
    cls = np.zeros((1, 1, n), np.float32)
    box[0, :, 0] = [1.0, 1.0, 1.0, 1.0]
    cls[0, 0, 0] = 0.9
    d = decode_yolov8_headless(box, cls, hw, 0.25, reg_max=1)
    np.testing.assert_allclose(
        d.boxes[0], [2 - 4, 2 - 4, 2 + 4, 2 + 4]
    )  # stride-4 anchor at (2, 2)
    with pytest.raises(ValueError):
        infer_strides(hw, 85)


def test_headless_decode_without_dfl_reg_max_1():
    from detection.decode_nms import decode_yolov8_headless, make_anchors

    anchors, st = make_anchors((64, 64))
    n = len(anchors)
    box = np.zeros((1, 4, n), np.float32)
    cls = np.zeros((1, 2, n), np.float32)
    box[0, :, 5] = [1.0, 2.0, 3.0, 4.0]  # ltrb in stride units
    cls[0, 1, 5] = 0.9
    d = decode_yolov8_headless(box, cls, (64, 64), 0.25, reg_max=1)
    (ax, ay), s = anchors[5], st[5]
    np.testing.assert_allclose(d.boxes[0], [ax - 1 * s, ay - 2 * s, ax + 3 * s, ay + 4 * s])
    assert d.class_ids.tolist() == [1] and d.scores[0] == pytest.approx(0.9)


def test_raw_decode_multi_label_and_per_class_cap():
    from detection.decode_nms import OutputLayout, decode

    # 3 anchors, 2 classes; anchor 0 scores high on both classes, anchors 1-2 duplicate it
    out = np.zeros((1, 6, 3), np.float32)
    out[0, :4, :] = np.array([[50, 50, 20, 20]] * 3, np.float32).T
    out[0, 4:, 0] = [0.9, 0.6]
    out[0, 4:, 1] = [0.8, 0.1]
    out[0, 4:, 2] = [0.1, 0.7]
    kw = dict(num_classes=2, conf_threshold=0.05, nms_iou=0.7, max_det=10)
    single = decode(out, OutputLayout.YOLOV8_RAW, **kw)
    assert sorted(single.class_ids.tolist()) == [0, 1]  # anchor 0 -> cls 0, anchor 2 -> cls 1
    multi = decode(out, OutputLayout.YOLOV8_RAW, multi_label=True, **kw)
    assert sorted(zip(multi.class_ids.tolist(), multi.scores.round(2).tolist(), strict=True)) == [
        (0, 0.9),
        (1, 0.7),
    ]
    out[0, :4, 1] = [150, 150, 20, 20]  # anchor 1 no longer overlaps: two class-0 boxes survive
    capped = decode(out, OutputLayout.YOLOV8_RAW, multi_label=True, max_per_class=1, **kw)
    assert (capped.class_ids == 0).sum() == 1 and (capped.class_ids == 1).sum() == 1


def test_decode_headless_passes_dfl_margin():
    """decode() forwards the model's DFL margin to the host-side headless decoder (boards)."""
    from detection.decode_nms import OutputLayout, decode

    n = 80 * 80 + 40 * 40 + 20 * 20
    box = np.full((1, 4 * 8, n), -20.0, np.float32)
    box[0, 2::8, :] = 20.0  # every side: all mass on bin 2 -> distance 2 strides
    cls = np.full((1, 1, n), -20.0, np.float32)
    cls[0, 0, 0] = 5.0  # one confident anchor (first P3 cell, centre (4, 4) px)
    raw = {"box_dfl": box, "cls": cls, "input_hw": (640, 640), "reg_max": 8}
    kw = dict(num_classes=1, conf_threshold=0.5, nms_iou=0.7, max_det=10)
    w0 = decode(raw, OutputLayout.YOLOV8_HEADLESS, **kw).boxes[0]
    w1 = decode(raw, OutputLayout.YOLOV8_HEADLESS, dfl_margin=1.0, **kw).boxes[0]
    assert (w0[2] - w0[0]) == pytest.approx(4 * 8, abs=1e-3)  # 2 + 2 strides
    assert (w1[2] - w1[0]) == pytest.approx(2 * 8, abs=1e-3)  # (2-1) + (2-1) strides
