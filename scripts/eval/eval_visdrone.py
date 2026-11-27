#!/usr/bin/env python3
"""VisDrone evaluation against the frozen manifest GT (ignore regions honoured).

Reports AP50 / AP50:95 overall and for the declared small / tiny bins, recall of small / tiny GT
at the operating confidence threshold, and (with ``--reference``) parity against a reference run.

  python scripts/eval/eval_visdrone.py --config configs/eval_visdrone_ap.yaml --split val \
      --predictions results/predictions/vd_val_jetson.jsonl \
      --reference results/predictions/vd_val_reference.jsonl --output results/tables/x.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from configuration import load_dataset, load_experiment
from dataio.manifest import load_manifest, load_subset
from detection.decode_nms import Detections
from detection.matching import match_predictions, recall_of_subset, small_mask
from evaluation.coco_ap import evaluate
from evaluation.parity import parity_report
from record_io import read_jsonl
from records import Prediction


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="val", help="split or split:subset")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--max-det", type=int, default=500)
    ap.add_argument(
        "--all-images",
        action="store_true",
        help="score every image of the split; images without predictions count their GT as missed",
    )
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()

    exp = load_experiment(Path(a.config), strict_env=False)
    ds = load_dataset(exp.dataset_config, strict_env=False)
    src, _, sub = a.split.partition(":")
    recs = load_subset(ds.manifest_dir, src, sub) if sub else load_manifest(ds.manifest_dir, src)
    preds = read_jsonl(a.predictions, Prediction)
    ids = {p.image_id for p in preds}
    gts = {r.image_id: r.annotations for r in recs if a.all_images or r.image_id in ids}
    if not gts:
        raise SystemExit("no predictions match the manifest split")
    so = exp.small_objects
    out: dict[str, object] = {
        "predictions": str(a.predictions),
        "split": a.split,
        "n_images": len(gts),
        "all": evaluate(preds, gts, max_det=a.max_det),
        "small": evaluate(preds, gts, max_det=a.max_det, area_range=(0, so.small_max_area_px)),
    }
    if so.tiny_max_area_px is not None:
        out["tiny"] = evaluate(preds, gts, max_det=a.max_det, area_range=(0, so.tiny_max_area_px))

    by_img: dict[str, list[Prediction]] = defaultdict(list)
    for p in preds:
        if p.confidence >= exp.model.conf_threshold:
            by_img[p.image_id].append(p)
    hit = defaultdict(float)
    tot = defaultdict(float)
    for iid, boxes in gts.items():
        gb = np.array([b.xyxy for b in boxes]).reshape(-1, 4)
        gc = np.array([b.class_id for b in boxes], dtype=np.int64)
        gi = np.array([b.ignore for b in boxes], dtype=bool)
        ps = by_img.get(iid, [])
        d = Detections(
            np.array([p.box_xyxy for p in ps]).reshape(-1, 4),
            np.array([p.confidence for p in ps]),
            np.array([p.class_id for p in ps], dtype=np.int64),
            frame="frame",
        )
        m = match_predictions(d, gb, gc, gi, iou_threshold=so.match_iou)
        for name, thr in (("small", so.small_max_area_px), ("tiny", so.tiny_max_area_px)):
            if thr is None:
                continue
            sel = small_mask(gb, thr) & ~gi
            tot[name] += sel.sum()
            hit[name] += m.gt_matched[sel].sum()
        if recall_of_subset(m, np.ones(len(gb), bool), gi) is not None:
            tot["all"] += (~gi).sum()
            hit["all"] += m.gt_matched[~gi].sum()
    out["recall_at_operating_conf"] = {
        k: (hit[k] / tot[k] if tot[k] else None) for k in ("all", "small", "tiny")
    }
    out["operating_conf"] = exp.model.conf_threshold
    if a.reference:
        ref = read_jsonl(a.reference, Prediction)
        rep = parity_report(ref, preds, iou_threshold=0.5, min_conf=exp.model.conf_threshold)
        out["parity_vs_reference"] = {k: v for k, v in rep.items() if k != "per_image"}
    text = json.dumps(out, indent=2, default=float)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
