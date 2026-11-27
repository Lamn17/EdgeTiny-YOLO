#!/usr/bin/env python3
"""FP32 test predictions for Ultralytics models whose ONNX head the DySOD reference decoder does not read.

RT-DETR outputs 300 decoded queries (no anchors, no NMS), so it cannot go through the raw-head ONNX
path of eval_fair.sh. This writes the same Prediction JSONL schema directly from Ultralytics predict,
with the shared thresholds (conf 0.001, max 300 detections, input 640, letterbox). RT-DETR has no NMS,
so the NMS IoU is not applied; boxes are mapped back to original image pixels by Ultralytics.

  python scripts/eval/predict_ultralytics.py --weights runs/rtdetr640_vd_s0/weights/best.pt \
      --images <test images dir> --imgsz 640 --rtdetr --out eval/predictions/fp32_rtdetr640_vd_s0.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CONF, MAX_DET = 0.001, 300
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--rtdetr", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    from ultralytics import RTDETR, YOLO

    model = (RTDETR if a.rtdetr else YOLO)(a.weights)
    ims = sorted(p for p in a.images.iterdir() if p.suffix.lower() in IMG_EXT)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with a.out.open("w") as f:
        for i in range(0, len(ims), a.batch):
            chunk = [str(p) for p in ims[i : i + a.batch]]
            for p, r in zip(chunk, model.predict(chunk, imgsz=a.imgsz, conf=CONF, max_det=MAX_DET,
                                                  verbose=False, device=0), strict=True):  # fmt: skip
                b = r.boxes
                for xyxy, s, c in zip(
                    b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist(), strict=True
                ):
                    if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                        f.write(json.dumps({"image_id": Path(p).stem, "box_xyxy": xyxy, "class_id": int(c),
                                            "confidence": float(s), "source_action_id": "base",
                                            "device_backend": "torch-fp32", "synthetic": False}) + "\n")  # fmt: skip
                        n += 1
    print(f"{n} detections from {len(ims)} images -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
