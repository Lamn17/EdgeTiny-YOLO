"""COCO-style AP / AR with the repo's matching policy (detection/metrics.py).

Declared differences from pycocotools: no crowd handling beyond ``ignore`` boxes, 101-point
interpolated precision, max ``max_det`` detections per image, size bins by GT area in original
pixels. Numbers are therefore "COCO-style", not official COCO server metrics.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from detection.decode_nms import Detections
from detection.matching import match_predictions
from records import Box, Prediction

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def _ap_101(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tp = tp[order].astype(np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def evaluate(
    preds: list[Prediction],
    gts: dict[str, list[Box]],
    *,
    max_det: int = 100,
    area_range: tuple[float, float] | None = None,
    pr_conf: float | None = None,
) -> dict[str, object]:
    """AP50, AP50:95 and AR@max_det (mean over classes with GT). ``area_range`` selects GT by area;
    predictions matched to out-of-range GT are ignored, unmatched predictions count as FP.
    ``pr_conf`` adds "P" and "R": precision and recall at IoU 0.5 over the predictions with a
    confidence of at least ``pr_conf``, averaged over the classes with GT, where a class without
    such a prediction counts as a precision of zero."""
    by_img: dict[str, list[Prediction]] = defaultdict(list)
    for p in preds:
        by_img[p.image_id].append(p)
    # per threshold, per class: list of (tp, conf); n_gt per class
    tp_conf: dict[float, dict[int, list[tuple[int, float]]]] = {
        t: defaultdict(list) for t in IOU_THRESHOLDS
    }
    n_gt: dict[int, int] = defaultdict(int)
    for image_id, boxes in gts.items():
        in_range = np.array(
            [
                (not b.ignore) and (area_range is None or area_range[0] <= b.area < area_range[1])
                for b in boxes
            ],
            dtype=bool,
        )
        for b, ok in zip(boxes, in_range, strict=True):
            if ok:
                n_gt[b.class_id] += 1
        ps = sorted(by_img.get(image_id, []), key=lambda p: -p.confidence)[:max_det]
        if not ps:
            continue
        d = Detections(
            np.array([p.box_xyxy for p in ps]),
            np.array([p.confidence for p in ps]),
            np.array([p.class_id for p in ps]),
            frame="frame",
        )
        gb = np.array([b.xyxy for b in boxes]).reshape(-1, 4)
        gc = np.array([b.class_id for b in boxes], dtype=np.int64)
        # out-of-range GT behave like ignore regions for this evaluation
        gi = ~in_range
        for t in IOU_THRESHOLDS:
            m = match_predictions(d, gb, gc, gi, iou_threshold=float(t))
            for i, st in enumerate(m.pred_status):
                if st == "ignored":
                    continue
                if st == "tp" and gi[m.pred_to_gt[i]]:
                    continue
                tp_conf[t][int(d.class_ids[i])].append((int(st == "tp"), float(d.scores[i])))
    classes = sorted(c for c, n in n_gt.items() if n > 0)
    if not classes:
        return {"AP50": None, "AP50_95": None, "AR": None, "n_gt": 0, "n_classes": 0}
    ap = np.zeros((len(IOU_THRESHOLDS), len(classes)))
    ar = np.zeros_like(ap)
    for ti, t in enumerate(IOU_THRESHOLDS):
        for ci, c in enumerate(classes):
            arr = np.array(tp_conf[t].get(c, []), dtype=np.float64).reshape(-1, 2)
            ap[ti, ci] = _ap_101(arr[:, 0], arr[:, 1], n_gt[c])
            ar[ti, ci] = arr[:, 0].sum() / n_gt[c]
    out_pr: dict[str, float] = {}
    if pr_conf is not None:
        prec = np.zeros(len(classes))
        rec = np.zeros(len(classes))
        for ci, c in enumerate(classes):
            arr = np.array(tp_conf[IOU_THRESHOLDS[0]].get(c, []), dtype=np.float64).reshape(-1, 2)
            sel = arr[arr[:, 1] >= pr_conf] if len(arr) else arr
            tp_n = float(sel[:, 0].sum()) if len(sel) else 0.0
            prec[ci] = tp_n / len(sel) if len(sel) else 0.0
            rec[ci] = tp_n / n_gt[c]
        out_pr = {"P": float(np.mean(prec)), "R": float(np.mean(rec)), "pr_conf": float(pr_conf)}
    return {
        **out_pr,
        "AP50": float(np.mean(ap[0])),
        "AP50_95": float(np.mean(ap)),
        "AR": float(np.mean(ar)),
        "n_gt": int(sum(n_gt.values())),
        "n_classes": len(classes),
        # per-class breakdown (class_id -> AP50, AP50:95, n_gt); the means above are over these classes
        "per_class": {
            int(c): {
                "AP50": float(ap[0, ci]),
                "AP50_95": float(ap[:, ci].mean()),
                "n_gt": int(n_gt[c]),
            }
            for ci, c in enumerate(classes)
        },
    }
