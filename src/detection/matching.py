"""Per-image matching of predictions to ground truth with explicit duplicate and ignore policy.

Policy (declared, used identically everywhere, including offline oracle labels):
* predictions are processed in deterministic descending-confidence order;
* a prediction matches the unmatched, same-class, non-ignored GT with highest IoU >= threshold;
* a prediction overlapping an already matched GT (and no free GT) is a DUPLICATE -> false positive;
* an unmatched prediction whose IoU with an ``ignore`` GT region >= threshold is IGNORED (neither TP nor FP).

Dataset-level AP/AR computation is Sprint B scope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detection.decode_nms import Detections, pairwise_ios, pairwise_iou, stable_score_order


@dataclass
class MatchResult:
    pred_status: np.ndarray  # per prediction: "tp" | "fp" | "dup" | "ignored"
    pred_to_gt: np.ndarray  # matched gt index or -1
    gt_matched: np.ndarray  # bool per GT (ignored GT always False)

    @property
    def n_tp(self) -> int:
        return int((self.pred_status == "tp").sum())

    @property
    def n_fp(self) -> int:
        return int(np.isin(self.pred_status, ["fp", "dup"]).sum())


def match_predictions(
    pred: Detections,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    gt_ignore: np.ndarray | None = None,
    *,
    iou_threshold: float = 0.5,
    class_aware: bool = True,
) -> MatchResult:
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes, dtype=np.int64).reshape(-1)
    gt_ignore = (
        np.zeros(len(gt_boxes), dtype=bool)
        if gt_ignore is None
        else np.asarray(gt_ignore, dtype=bool)
    )
    n_p, n_g = len(pred), len(gt_boxes)
    status = np.full(n_p, "fp", dtype=object)
    pred_to_gt = np.full(n_p, -1, dtype=np.int64)
    matched = np.zeros(n_g, dtype=bool)
    if n_p == 0:
        return MatchResult(status.astype(str), pred_to_gt, matched)
    iou = pairwise_iou(pred.boxes, gt_boxes) if n_g else np.zeros((n_p, 0))
    # Ignore regions are large crowd boxes: use intersection-over-prediction-area style overlap.
    ios = pairwise_ios(pred.boxes, gt_boxes) if n_g else np.zeros((n_p, 0))
    for i in stable_score_order(pred.scores, pred.boxes):
        cand = (~gt_ignore) & (iou[i] >= iou_threshold)
        if class_aware:
            cand &= gt_classes == pred.class_ids[i]
        free = cand & ~matched
        if free.any():
            j = int(np.argmax(np.where(free, iou[i], -1.0)))
            matched[j] = True
            status[i], pred_to_gt[i] = "tp", j
        elif cand.any():
            status[i] = "dup"
        elif gt_ignore.any() and (ios[i][gt_ignore] >= iou_threshold).any():
            status[i] = "ignored"
    return MatchResult(status.astype(str), pred_to_gt, matched)


def small_mask(gt_boxes: np.ndarray, max_area_px: float) -> np.ndarray:
    b = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) < max_area_px


def recall_of_subset(
    result: MatchResult, subset: np.ndarray, gt_ignore: np.ndarray
) -> float | None:
    """Recall over ``subset`` of non-ignored GT. Returns None (not 0) when the subset is empty."""
    valid = np.asarray(subset, dtype=bool) & ~np.asarray(gt_ignore, dtype=bool)
    n = int(valid.sum())
    if n == 0:
        return None
    return float(result.gt_matched[valid].sum() / n)
