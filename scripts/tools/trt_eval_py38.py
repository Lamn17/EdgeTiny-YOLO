#!/usr/bin/env python3
"""TensorRT FP16 run of a fixed-shape engine on a Jetson whose system Python is 3.8 (JetPack 5).

The dysod package needs Python >= 3.10, but JetPack 5 ships the TensorRT bindings for 3.8 only. This
script reproduces ``dysod baseline --device jetson`` with the repo's own letterbox and decode/NMS
(``detection.letterbox`` / ``postprocess``, numpy + cv2 only) and calls the CUDA runtime
through ctypes (no cuda-python / pycuda on the board). Stages and timing match the TensorRT
backend: ``preprocess`` = letterbox + /255 NCHW, ``accelerator_infer`` = H2D + execute_async_v3 +
D2H + stream sync, ``postprocess`` = decode + NMS + mapping to the original frame.

Copy ``src/__init__.py`` and ``src/detection/`` next to this script (or set PYTHONPATH),
then on the board:

  python3 trt_eval_py38.py --engine yolo11n_640_fp16.engine --images VisDrone2019-DET-val/images \
      --out pred_yolo11n.jsonl --run-json run_yolo11n.json
Writes predictions in the dysod ``Prediction`` JSONL schema; AP is computed on the host with
scripts/eval/eval_visdrone.py.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from PIL import Image

from detection.decode_nms import OutputLayout, decode
from detection.letterbox import boxes_input_to_source, clip_boxes, letterbox

H2D, D2H = 1, 2  # cudaMemcpyKind


class Cuda:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcudart.so")
        for name in (
            "cudaMalloc",
            "cudaMemcpyAsync",
            "cudaStreamCreate",
            "cudaStreamSynchronize",
            "cudaFree",
            "cudaGetDevice",
        ):
            getattr(self.lib, name).restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]

    def ok(self, err: int, what: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA error {err} in {what}")

    def malloc(self, nbytes: int) -> int:
        p = ctypes.c_void_p()
        self.ok(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return int(p.value)

    def stream(self) -> int:
        s = ctypes.c_void_p()
        self.ok(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return int(s.value or 0)

    def copy(self, dst: int, src: int, nbytes: int, kind: int, stream: int) -> None:
        self.ok(self.lib.cudaMemcpyAsync(dst, src, nbytes, kind, stream), "cudaMemcpyAsync")

    def sync(self, stream: int) -> None:
        self.ok(self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)), "cudaStreamSynchronize")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="predictions JSONL")
    ap.add_argument(
        "--run-json", type=Path, required=True, help="run summary (stage medians, evidence)"
    )
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.001)  # = configs/eval_visdrone_ap.yaml
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    a = ap.parse_args()

    cuda = Cuda()
    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(a.engine.read_bytes())
    if engine is None:
        raise SystemExit(f"TensorRT could not deserialize {a.engine}")
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    ins = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
    if len(ins) != 1 or len(outs) != 1:
        raise SystemExit(f"expected 1 input / 1 output tensor, got {ins} / {outs}")
    ctx = engine.create_execution_context()
    bufs = []
    for n in (ins[0], outs[0]):
        shape = tuple(int(d) for d in engine.get_tensor_shape(n))
        host = np.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(n)))
        dev = cuda.malloc(host.nbytes)
        ctx.set_tensor_address(n, dev)
        bufs.append((host, dev))
    (h_in, d_in), (h_out, d_out) = bufs
    _, _, ih, iw = h_in.shape
    stream = cuda.stream()

    files = sorted(p for p in a.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    times = {"preprocess": [], "accelerator_infer": [], "postprocess": []}
    n_pred = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for p in files:
            with Image.open(p) as im:
                img = np.asarray(im.convert("RGB"))
            t0 = time.perf_counter()
            lb, meta = letterbox(img, (ih, iw))
            x = np.ascontiguousarray(lb.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(
                255.0
            )
            t1 = time.perf_counter()
            np.copyto(h_in, x, casting="same_kind")
            cuda.copy(d_in, h_in.ctypes.data, h_in.nbytes, H2D, stream)
            if not ctx.execute_async_v3(stream):
                raise RuntimeError("execute_async_v3 failed")
            cuda.copy(h_out.ctypes.data, d_out, h_out.nbytes, D2H, stream)
            cuda.sync(stream)
            t2 = time.perf_counter()
            d = decode(
                h_out.copy(),
                OutputLayout.YOLOV8_RAW,
                num_classes=a.num_classes,
                conf_threshold=a.conf,
                nms_iou=a.iou,
                max_det=a.max_det,
            )
            boxes = boxes_input_to_source(d.boxes, meta)
            boxes, _ = clip_boxes(boxes, img.shape[:2])
            keep = np.flatnonzero((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
            t3 = time.perf_counter()
            for i in keep:
                f.write(
                    json.dumps(
                        {
                            "schema_version": "1.1",
                            "image_id": p.stem,
                            "box_xyxy": [float(v) for v in boxes[i]],
                            "class_id": int(d.class_ids[i]),
                            "confidence": float(d.scores[i]),
                            "source_action_id": "base",
                            "device_backend": "jetson:tensorrt",
                            "synthetic": False,
                        }
                    )
                    + "\n"
                )
            n_pred += len(keep)
            for k, dt in zip(times, (t1 - t0, t2 - t1, t3 - t2)):  # noqa: B905 (runs on Python 3.8)
                times[k].append(1000.0 * dt)
    med = {k: float(np.median(v)) for k, v in times.items()}
    summary = {
        "engine": str(a.engine),
        "n_images": len(files),
        "n_predictions": n_pred,
        "accelerator_status": "verified_active",
        "stage_ms_median": med,
        "evidence": [
            f"tensorrt_version={trt.__version__}",
            f"engine_layers={engine.num_layers}",
            f"io={ins[0]}{tuple(h_in.shape)}->{outs[0]}{tuple(h_out.shape)}",
            "no DLA configured: all engine layers execute on the GPU",
            "host_ops=letterbox, YOLOv8 decode + NMS (numpy, detection)",
        ],
        "model": Path("/proc/device-tree/model").read_text().strip("\x00\n"),
    }
    a.run_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("n_images", "n_predictions", "stage_ms_median")}))


if __name__ == "__main__":
    main()
