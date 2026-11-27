"""Shared LiteRT (TFLite) model I/O for YOLOv8 exports: input handling and output-layout detection.

Supported exports (scripts/export/export_litert.py or Ultralytics ``format=litert``):
* 1 output (1, 4+nc, N): full head with boxes normalized to [0, 1] -> ``YOLOV8_RAW`` after rescaling.
* 2 outputs (1, 4*reg_max, N) + (1, nc, N): graph cut before box decode -> ``YOLOV8_HEADLESS``
  (reg_max 16: DFL logits, YOLOv8 / YOLO11; reg_max 8: DFL logits, narrow P2 head; reg_max 1: raw
  distances, YOLO26).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from backends.adapter import BackendError
from detection.decode_nms import OutputLayout

BOX_CHANNELS = (64, 32, 4)  # 4 sides x reg_max (16 or 8 with DFL, 1 without)


class LiteRTIO:
    def __init__(self, interpreter: Any, num_classes: int | None = None) -> None:
        self.it = interpreter
        ins = interpreter.get_input_details()
        outs = interpreter.get_output_details()
        if len(ins) != 1:
            raise BackendError(f"expected 1 input, got {len(ins)}")
        self.inp = ins[0]
        shape = [int(v) for v in self.inp["shape"]]
        if len(shape) != 4 or self.inp["dtype"] is not np.float32:
            raise BackendError(f"expected float32 4-D input, got {shape} {self.inp['dtype']}")
        self.nchw = shape[1] == 3
        self.input_hw = (shape[2], shape[3]) if self.nchw else (shape[1], shape[2])
        self.output_shapes = {o["name"]: [int(v) for v in o["shape"]] for o in outs}
        if len(outs) == 1:
            self.layout = OutputLayout.YOLOV8_RAW
            self.out_raw = outs[0]
        elif len(outs) == 2:
            chans = [int(o["shape"][-2]) for o in outs]
            box = [i for i, c in enumerate(chans) if c in BOX_CHANNELS and c != num_classes]
            if len(box) != 1:
                raise BackendError(f"cannot tell box/cls outputs apart from channels {chans}")
            self.layout = OutputLayout.YOLOV8_HEADLESS
            self.out_box = outs[box[0]]
            self.out_cls = outs[1 - box[0]]
            self.reg_max = chans[box[0]] // 4
            if num_classes is not None and int(self.out_cls["shape"][-2]) != num_classes:
                raise BackendError(
                    f"model has {self.out_cls['shape'][-2]} classes, config {num_classes}"
                )
        else:
            raise BackendError(f"unsupported number of outputs: {len(outs)}")

    def prepare_input(self, letterboxed: np.ndarray) -> np.ndarray:
        x = letterboxed.astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None] if self.nchw else x[None])

    def run(self, x: np.ndarray) -> object:
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        if self.layout is OutputLayout.YOLOV8_RAW:
            y = np.array(self.it.get_tensor(self.out_raw["index"]), dtype=np.float32)
            h, w = self.input_hw  # Ultralytics LiteRT exports emit boxes normalized to [0, 1]
            y[:, [0, 2], :] *= w
            y[:, [1, 3], :] *= h
            return y
        return {
            "box_dfl": np.array(self.it.get_tensor(self.out_box["index"]), dtype=np.float32),
            "cls": np.array(self.it.get_tensor(self.out_cls["index"]), dtype=np.float32),
            "input_hw": self.input_hw,
            "reg_max": self.reg_max,
        }
