#!/usr/bin/env python3
"""Train a detector (Ultralytics) on a YOLO dataset built from the frozen manifests.

``--weights`` is a checkpoint (baselines: yolov8n.pt / yolo11n.pt / yolo26n.pt, COCO init) or a model
YAML (configs/*.yaml); with a YAML, ``--init`` copies the shape-matching layers of a checkpoint
(EdgeTiny-YOLO and the ablation variants use ``--init yolo11n.pt``). VisDrone: train = ``train_detector``
manifest, val = official val (best.pt selection). Run in a GPU env with Ultralytics, never the
project venv.

  python scripts/train/train_detector.py --data visdrone_detector_yolo/data.yaml \
      --weights configs/edgetiny_yolo.yaml --init yolo11n.pt --batch 16 --seed 0 \
      --project runs --name edgetiny_visdrone_s0
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True, help=".pt checkpoint or a model .yaml")
    ap.add_argument(
        "--init", help="with a .yaml: copy weights of shape-matching layers from this .pt (partial)"
    )
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plots", action="store_true", help="needs network for fonts on first use")
    ap.add_argument(
        "--blocks",
        action="store_true",
        help="register DySOD blocks (CCG, FBRT-YOLO) for YAMLs that use them",
    )
    ap.add_argument(
        "--rtdetr",
        action="store_true",
        help="RT-DETR (Ultralytics RTDETR class, e.g. --weights rtdetr-l.pt)",
    )
    a = ap.parse_args()

    from ultralytics import RTDETR, YOLO

    if a.blocks:
        from detection import fbrt_blocks as fbrt
        from detection.modules import register

        register()
        fbrt.register()
    if a.init in ("", "-"):
        a.init = None  # trained from scratch (FBRT-YOLO: no COCO checkpoint exists)
    model = (RTDETR if a.rtdetr else YOLO)(a.weights)
    if a.init:
        if not a.weights.endswith((".yaml", ".yml")):
            raise SystemExit("--init only applies when --weights is a model .yaml")
        model.load(a.init)  # transfers layers whose names and shapes match; logs the count
    model.train(
        data=a.data,
        imgsz=a.imgsz,
        epochs=a.epochs,
        batch=a.batch,
        # Unified recipe (owner 2026-11-12, as in LightUAV-YOLO / Light-YOLOv8n / MSAD-YOLO): explicit SGD.
        # 'auto' would ignore lr0/momentum and pick MuSGD (lr 0.01, momentum 0.9) in Ultralytics 8.4.
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=False,
        nbs=64,
        seed=a.seed,
        deterministic=True,
        workers=a.workers,
        device=0,
        project=a.project,
        name=a.name,
        exist_ok=False,
        plots=a.plots,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
