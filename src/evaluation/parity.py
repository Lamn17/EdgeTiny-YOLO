"""Detection parity between a reference run and a device run (same images, same class space).

Bit-identical output is not expected (INT8 quantization, resize differences). The report states
per-image greedy matches (same class, IoU >= threshold), IoU / confidence deltas and unmatched
detections on either side, so tolerances can be documented rather than assumed.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from detection.decode_nms import pairwise_iou
from records import Prediction


def _group(preds: list[Prediction], min_conf: float) -> dict[str, list[Prediction]]:
    g: dict[str, list[Prediction]] = defaultdict(list)
    for p in preds:
        if p.confidence >= min_conf:
            g[p.image_id].append(p)
    return g


def parity_report(
    reference: list[Prediction],
    candidate: list[Prediction],
    *,
    iou_threshold: float = 0.5,
    min_conf: float = 0.25,
) -> dict[str, object]:
    ref, cand = _group(reference, min_conf), _group(candidate, min_conf)
    images = sorted(set(ref) | set(cand))
    ious, dconf = [], []
    n_ref = n_cand = n_match = 0
    per_image = {}
    for im in images:
        r, c = ref.get(im, []), cand.get(im, [])
        n_ref += len(r)
        n_cand += len(c)
        used: set[int] = set()
        matched = 0
        if r and c:
            iou = pairwise_iou(np.array([p.box_xyxy for p in r]), np.array([p.box_xyxy for p in c]))
            for i in np.argsort([-p.confidence for p in r], kind="stable"):
                best, best_j = iou_threshold, -1
                for j in range(len(c)):
                    if j in used or c[j].class_id != r[i].class_id:
                        continue
                    if iou[i, j] >= best:
                        best, best_j = iou[i, j], j
                if best_j >= 0:
                    used.add(best_j)
                    matched += 1
                    ious.append(float(iou[i, best_j]))
                    dconf.append(float(c[best_j].confidence - r[i].confidence))
        n_match += matched
        per_image[im] = {"ref": len(r), "cand": len(c), "matched": matched}
    return {
        "iou_threshold": iou_threshold,
        "min_conf": min_conf,
        "n_images": len(images),
        "n_ref": n_ref,
        "n_cand": n_cand,
        "n_matched": n_match,
        "ref_recall_by_cand": n_match / n_ref if n_ref else None,
        "cand_precision_vs_ref": n_match / n_cand if n_cand else None,
        "matched_iou_mean": float(np.mean(ious)) if ious else None,
        "matched_iou_min": float(np.min(ious)) if ious else None,
        "conf_delta_mean": float(np.mean(dconf)) if dconf else None,
        "conf_delta_abs_max": float(np.max(np.abs(dconf))) if dconf else None,
        "per_image": per_image,
    }
