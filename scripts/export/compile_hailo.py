#!/usr/bin/env python3
"""Compile an Ultralytics YOLOv8 ONNX to a Hailo-8 HEF with the Dataflow Compiler (x86 host).

Mirrors the Hailo Model Zoo yolov8 recipe so the HEF matches the deployed base model's I/O
(UINT8 NHWC input, HAILO NMS BY CLASS output decoded by HailoRT on the host):
  * end nodes = the six box/class convs of the detect head (DFL decode is done by the NMS layer);
  * normalization([0,0,0], [255,255,255]) inside the graph;
  * nms_postprocess(meta_arch=yolov8, engine=cpu) with the given score / IoU thresholds.
Calibration uses the repo letterbox (pad 114) on ``--calib-dir`` images, kept disjoint from
evaluation images. Run inside the DFC environment, e.g. ``hailo_env``, never the project venv.

  python scripts/export/compile_hailo.py --onnx yolov8n_coco_320x320.onnx --imgsz 320 \
      --calib-dir coco_val2017 --out yolov8n_320.hef
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HEAD_CONV = re.compile(r"^/model\.(\d+)/(cv[23])\.(\d)/\2\.\3\.2/Conv$")


def head_end_nodes(onnx_path: Path) -> list[str]:
    """Last box / class conv of each detect-head level (YOLOv8: model.22, YOLO11/26: model.23;
    any number of levels, e.g. P2-P4 or P2-P5 variants)."""
    import onnx

    names = [n.name for n in onnx.load(str(onnx_path)).graph.node if _HEAD_CONV.match(n.name)]
    levels = {_HEAD_CONV.match(n).group(3) for n in names}  # type: ignore[union-attr]
    if len(names) < 4 or len(names) != 2 * len(levels):
        raise SystemExit(f"expected one box and one cls end conv per head level, found {names}")
    return sorted(names, key=lambda n: (_HEAD_CONV.match(n).group(3), n))  # type: ignore[union-attr]


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = np.asarray(
        Image.fromarray(img).resize((nw, nh), Image.BILINEAR)
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--num-classes", type=int, default=80)
    ap.add_argument("--score-th", type=float, default=0.25)
    ap.add_argument("--iou-th", type=float, default=0.7)
    ap.add_argument(
        "--max-proposals",
        type=int,
        default=100,
        help="NMS max_proposals_per_class (Model Zoo: 100)",
    )
    ap.add_argument("--hw-arch", default="hailo8")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from hailo_sdk_client import ClientRunner

    files = sorted(p for p in a.calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    files = files[: a.n_calib]
    if len(files) < a.n_calib:
        raise SystemExit(f"need {a.n_calib} calibration images in {a.calib_dir}")
    calib = np.stack(
        [letterbox(np.asarray(Image.open(p).convert("RGB")), a.imgsz) for p in files]
    ).astype(np.float32)

    runner = ClientRunner(hw_arch=a.hw_arch)
    name = a.out.stem
    runner.translate_onnx_model(
        str(a.onnx),
        name,
        end_node_names=head_end_nodes(a.onnx),
        net_input_shapes={"images": [1, 3, a.imgsz, a.imgsz]},
    )
    hn = runner.get_hn_dict()
    outs = {}
    for lname in hn["net_params"]["output_layers_order"]:
        shape = hn["layers"][lname]["output_shapes"][0]  # [-1, H, W, C]
        outs[lname] = (int(shape[1]), int(shape[3]))
    box_ch = {c for _, c in outs.values() if c != a.num_classes}
    if len(box_ch) != 1 or next(iter(box_ch)) % 4 or next(iter(box_ch)) <= 4:
        raise SystemExit(
            f"need one DFL box output width 4*reg_max with reg_max > 1, found {sorted(box_ch)} "
            "(e.g. YOLO26, reg_max=1, has no DFL): not supported by the yolov8 NMS post-process"
        )
    reg_max = next(iter(box_ch)) // 4
    decoders = []
    for hw in sorted({h for h, _ in outs.values()}, reverse=True):
        reg = [n for n, (h, c) in outs.items() if h == hw and c == 4 * reg_max]
        cls = [n for n, (h, c) in outs.items() if h == hw and c == a.num_classes]
        if len(reg) != 1 or len(cls) != 1:
            raise SystemExit(f"cannot pair head outputs at {hw}x{hw}: {outs}")
        decoders.append(
            {
                "name": f"bbox_decoder_{reg[0]}",
                "stride": a.imgsz // hw,
                "reg_layer": reg[0].split("/")[-1],
                "cls_layer": cls[0].split("/")[-1],
            }
        )
    nms_cfg = a.out.with_suffix(".nms.json")
    nms_cfg.parent.mkdir(parents=True, exist_ok=True)
    nms_cfg.write_text(
        json.dumps(
            {
                "nms_scores_th": a.score_th,
                "nms_iou_th": a.iou_th,
                "image_dims": [a.imgsz, a.imgsz],
                "max_proposals_per_class": a.max_proposals,
                "classes": a.num_classes,
                "regression_length": reg_max,
                "background_removal": False,
                "background_removal_index": 0,
                "bbox_decoders": decoders,
            },
            indent=2,
        )
    )
    sigmoid = "".join(f"change_output_activation({d['cls_layer']}, sigmoid)\n" for d in decoders)
    runner.load_model_script(
        "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
        + sigmoid
        + f'nms_postprocess("{nms_cfg.resolve()}", meta_arch=yolov8, engine=cpu)\n'
    )
    runner.optimize(calib)
    hef = runner.compile()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(hef)
    prov = {
        "onnx": str(a.onnx),
        "onnx_sha256": hashlib.sha256(a.onnx.read_bytes()).hexdigest(),
        "imgsz": a.imgsz,
        "hw_arch": a.hw_arch,
        "n_calib": len(files),
        "calib_dir": str(a.calib_dir),
        "reg_max": reg_max,
        "nms": {
            "score_th": a.score_th,
            "iou_th": a.iou_th,
            "max_proposals_per_class": a.max_proposals,
            "engine": "cpu",
        },  # fmt: skip
        "dfc_version": __import__("hailo_sdk_client").__version__,
        "hef_sha256": hashlib.sha256(hef).hexdigest(),
    }
    prov["nms_config"] = str(nms_cfg)
    a.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
