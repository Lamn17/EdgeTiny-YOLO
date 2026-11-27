"""Run a fixed-shape compiled detector on a full frame and map results to original-frame coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backends.adapter import Backend
from configuration import ModelConfig
from detection.decode_nms import Detections, OutputLayout, decode
from detection.letterbox import LetterboxMeta, boxes_input_to_source, clip_boxes, letterbox
from profiling.stage_timer import StageTimer
from records import Prediction

BASE_ACTION_ID = "base"  # Prediction.source_action_id of full-frame inference


@dataclass
class DetectorRun:
    dets: Detections  # original-frame coordinates
    timer: StageTimer
    n_clipped: int = 0
    meta: dict[str, object] = field(default_factory=dict)


def run_detector(
    backend: Backend,
    image: np.ndarray,
    model_cfg: ModelConfig,
    conf_threshold: float | None = None,
) -> DetectorRun:
    """Letterbox -> accelerator -> decode/NMS -> original frame, timing each stage."""
    timer = StageTimer(sync=backend.synchronize)
    with timer.stage("preprocess"):
        lb, meta = letterbox(image, backend.input_hw)
        x = backend.prepare_input(lb)
    if backend.batch_size > 1:
        x = np.concatenate([x, np.zeros((backend.batch_size - 1, *x.shape[1:]), x.dtype)])
    with timer.stage("accelerator_infer", synchronize=True):
        raw = backend.infer(x)
    if backend.batch_size > 1:
        if backend.metadata().output_layout is not OutputLayout.YOLOV8_RAW:
            raise ValueError("batched artifacts are only supported for the yolov8_raw layout")
        raw = np.asarray(raw)[:1]
    with timer.stage("postprocess"):
        out, n_clipped, n_degen = _to_frame(
            raw, backend, model_cfg, meta, image.shape[:2], conf_threshold
        )
    return DetectorRun(
        out, timer, n_clipped, {"letterbox": meta.to_dict(), "n_degenerate_dropped": n_degen}
    )


def _to_frame(
    raw: object,
    backend: Backend,
    model_cfg: ModelConfig,
    meta: LetterboxMeta,
    image_hw: tuple[int, int],
    conf_threshold: float | None,
) -> tuple[Detections, int, int]:
    d = decode(
        raw,
        backend.metadata().output_layout,
        num_classes=model_cfg.num_classes,
        conf_threshold=model_cfg.conf_threshold if conf_threshold is None else conf_threshold,
        nms_iou=model_cfg.nms_iou,
        max_det=model_cfg.max_detections,
        multi_label=model_cfg.multi_label,
        max_per_class=model_cfg.max_per_class,
        dfl_margin=model_cfg.dfl_margin,
    )
    boxes = boxes_input_to_source(d.boxes, meta)
    n_clipped = 0
    if model_cfg.clip_boxes_to_image:
        boxes, n_clipped = clip_boxes(boxes, image_hw)
    keep = np.flatnonzero((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
    out = Detections(boxes[keep], d.scores[keep], d.class_ids[keep], frame="frame")
    return out, n_clipped, len(boxes) - len(keep)


def to_predictions(image_id: str, dets: Detections, device_backend: str) -> list[Prediction]:
    if dets.frame != "frame":
        raise ValueError("predictions must be in original-frame coordinates")
    return [
        Prediction(
            image_id=image_id,
            box_xyxy=tuple(float(v) for v in dets.boxes[i]),
            class_id=int(dets.class_ids[i]),
            confidence=float(dets.scores[i]),
            source_action_id=BASE_ACTION_ID,
            device_backend=device_backend,
            synthetic=False,
        )
        for i in range(len(dets))
    ]
