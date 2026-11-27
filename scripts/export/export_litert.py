#!/usr/bin/env python3
"""Export YOLOv8 to LiteRT (TFLite) for the Qualcomm HTP route, with selectable graph cut and quantization.

Variants:
  --cut full      : standard head (decoded boxes normalized to [0,1] + sigmoid scores), 1 output
  --cut headless  : graph cut before DFL/box decode: outputs ``box_dfl`` (1,64,N) raw DFL logits and
                    ``cls`` (1,nc,N) sigmoid scores; DFL + decode run on the host in floating point
                    (detection/postprocess.py: decode_yolov8_headless)
  --quant int8 | w8a16 | fp32  (static calibration for int8 / w8a16, FP32 graph I/O kept)

Calibration uses the repo letterbox (pad 114, /255) on ``--calib-dir`` images; keep that set
disjoint from evaluation images. Run with the dedicated export venv (needs torch, ultralytics,
litert-torch, ai-edge-quantizer), never the project venv.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np


def build_model(weights: str, cut: str, hw: tuple[int, int] = (640, 640)):  # type: ignore[no-untyped-def]
    import torch
    from ultralytics import YOLO

    model = YOLO(weights).model.float().eval().fuse()
    head = model.model[-1]
    if cut == "headless":

        def forward(self, x):  # type: ignore[no-untyped-def]
            bs = x[0].shape[0]
            boxes = torch.cat(
                [self.cv2[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], -1
            )
            scores = torch.cat(
                [self.cv3[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], -1
            )
            return boxes, scores.sigmoid()

        head.forward = types.MethodType(forward, head)
    else:
        from ultralytics.utils.export.engine import _NormalizeCoords

        head.export, head.format = True, "litert"
        model = _NormalizeCoords(model, hw[0], hw[1], "detect", head.nc, None)
    return model, head


def calib_tensors(calib_dir: Path, n: int, hw: tuple[int, int]) -> list[np.ndarray]:
    from dataio.image_io import load_image
    from detection.letterbox import letterbox

    files = sorted(p for p in calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[
        :n
    ]
    if len(files) < n:
        raise SystemExit(f"only {len(files)} calibration images in {calib_dir}, need {n}")
    out = []
    for p in files:
        lb, _ = letterbox(load_image(p), hw)
        out.append(np.ascontiguousarray((lb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]))
    return out


def check_headless_matches_reference(weights: str, sample: np.ndarray) -> float:
    """Max |xyxy| difference between host DFL decode of the cut graph and Ultralytics' own decode."""
    import torch
    from ultralytics import YOLO

    from detection.decode_nms import decode_yolov8_headless

    ref = YOLO(weights).model.float().eval().fuse()
    with torch.no_grad():
        y = ref(torch.from_numpy(sample))[0][0].numpy()  # (4+nc, N) cx,cy,w,h in input px
        cut, _ = build_model(weights, "headless")
        box_dfl, cls = (t.numpy() for t in cut(torch.from_numpy(sample)))
    reg_max = int(YOLO(weights).model.model[-1].reg_max)
    d = decode_yolov8_headless(box_dfl, cls, sample.shape[2:4], conf_threshold=0.0, reg_max=reg_max)
    ref_xyxy = np.stack([y[0] - y[2] / 2, y[1] - y[3] / 2, y[0] + y[2] / 2, y[1] + y[3] / 2], 1)
    return float(np.abs(d.boxes - ref_xyxy).max())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cut", choices=("full", "headless"), default="headless")
    ap.add_argument("--quant", choices=("int8", "w8a16", "fp32"), default="int8")
    ap.add_argument("--calib-dir", type=Path)
    ap.add_argument("--n-calib", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, nargs=2, default=[640, 640], metavar=("H", "W"))
    a = ap.parse_args()

    import litert_torch
    import torch

    from record_io import sha256_file

    hw = (a.imgsz[0], a.imgsz[1])
    sample = np.zeros((1, 3, *hw), np.float32)
    calib: list[np.ndarray] = []
    if a.quant != "fp32":
        if a.calib_dir is None:
            raise SystemExit("--calib-dir is required for static quantization")
        calib = calib_tensors(a.calib_dir, a.n_calib, hw)
        sample = calib[0]
    if a.cut == "headless":
        err = check_headless_matches_reference(a.weights, sample)
        print(f"headless host-decode vs ultralytics FP32: max |xyxy| diff = {err:.2e} px")
        if err > 1e-2:
            raise SystemExit(
                "headless decode does not match the reference head; refusing to export"
            )

    model, head = build_model(a.weights, a.cut, hw)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        litert_torch.convert(model.eval(), (torch.from_numpy(sample),)).export(str(a.out))
    if a.quant != "fp32":
        from ai_edge_quantizer import qtyping, quantizer, recipe

        qt = quantizer.Quantizer(str(a.out))
        qt.load_quantization_recipe(
            recipe.static_wi8_ai8() if a.quant == "int8" else recipe.static_wi8_ai16()
        )
        for op in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):
            qt.update_quantization_recipe(
                regex=".*", operation_name=op, algorithm_key=recipe.AlgorithmName.NO_QUANTIZE
            )
        result = qt.calibrate({"serving_default": [{"args_0": x} for x in calib]})
        qt.quantize(calibration_result=result).export_model(str(a.out), overwrite=True)
    prov = {
        "weights": a.weights,
        "weights_sha256": sha256_file(Path(a.weights)),
        "cut": a.cut,
        "quant": a.quant,
        "n_calib": len(calib),
        "calib_dir": str(a.calib_dir) if a.calib_dir else None,
        "imgsz": list(hw),
        "num_classes": int(head.nc),
        "tflite_sha256": sha256_file(a.out),
    }
    a.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
