"""Decoding of backend outputs and deterministic NMS.

Backends differ in what their compiled graph emits (raw head vs. on-device NMS). Each backend
declares an :class:`OutputLayout`; there is no implicit guessing of the layout.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class OutputLayout(str, Enum):
    # Ultralytics YOLOv8 detect head: (1, 4 + num_classes, N), boxes as cx, cy, w, h in input px.
    YOLOV8_RAW = "yolov8_raw"
    # Already decoded + NMS'd: dict with boxes (N,4 xyxy input px), scores (N,), class_ids (N,).
    DECODED_XYXY = "decoded_xyxy"
    # Graph cut before box decode (quantization-friendly): dict with "box_dfl" (1, 4*reg_max, N)
    # raw DFL logits, "cls" (1, nc, N) sigmoid scores, "input_hw". DFL + decode run on the host in FP.
    YOLOV8_HEADLESS = "yolov8_headless"


@dataclass
class Detections:
    """Detections in some declared coordinate frame (see ``frame``)."""

    boxes: np.ndarray  # (N, 4) float64 xyxy
    scores: np.ndarray  # (N,) float64
    class_ids: np.ndarray  # (N,) int64
    frame: str = "input"
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float64).reshape(-1)
        self.class_ids = np.asarray(self.class_ids, dtype=np.int64).reshape(-1)
        if not (len(self.boxes) == len(self.scores) == len(self.class_ids)):
            raise ValueError("boxes/scores/class_ids length mismatch")

    def __len__(self) -> int:
        return len(self.scores)

    def select(self, idx: np.ndarray) -> Detections:
        return Detections(
            self.boxes[idx], self.scores[idx], self.class_ids[idx], self.frame, dict(self.meta)
        )

    @staticmethod
    def empty(frame: str = "input") -> Detections:
        return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64), frame)

    @staticmethod
    def concat(items: list[Detections], frame: str) -> Detections:
        if not items:
            return Detections.empty(frame)
        return Detections(
            np.concatenate([d.boxes for d in items]),
            np.concatenate([d.scores for d in items]),
            np.concatenate([d.class_ids for d in items]),
            frame,
        )


def box_area(b: np.ndarray) -> np.ndarray:
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def pairwise_intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    return wh[..., 0] * wh[..., 1]


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    inter = pairwise_intersection(a, b)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def pairwise_ios(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the smaller box area (SAHI-style)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    inter = pairwise_intersection(a, b)
    smaller = np.minimum(box_area(a)[:, None], box_area(b)[None, :])
    return np.where(smaller > 0, inter / np.maximum(smaller, 1e-12), 0.0)


def stable_score_order(scores: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Descending score order with deterministic tie-breaking (then x1, y1, x2, y2, index)."""
    idx = np.arange(len(scores))
    keys = (idx, boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0], -scores)
    return np.lexsort(keys)


def nms(
    dets: Detections,
    iou_threshold: float,
    *,
    class_agnostic: bool = False,
    metric: str = "iou",
    max_det: int | None = None,
) -> np.ndarray:
    """Greedy NMS. Returns kept indices in deterministic descending-score order."""
    if len(dets) == 0:
        return np.zeros(0, dtype=np.int64)
    sim_fn = pairwise_iou if metric == "iou" else pairwise_ios
    order = stable_score_order(dets.scores, dets.boxes)
    sim = sim_fn(dets.boxes, dets.boxes)
    suppressed = np.zeros(len(dets), dtype=bool)
    keep: list[int] = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        if max_det is not None and len(keep) >= max_det:
            break
        over = sim[i] > iou_threshold
        if not class_agnostic:
            over &= dets.class_ids == dets.class_ids[i]
        suppressed |= over
    return np.asarray(keep, dtype=np.int64)


def nms_per_class(
    dets: Detections, iou_threshold: float, *, max_per_class: int | None, max_det: int
) -> np.ndarray:
    """Class-wise NMS run per class (memory O(n_c^2), not O(n^2)), at most ``max_per_class`` kept
    per class, then the ``max_det`` best overall (the Hailo NMS output limits)."""
    parts = []
    for c in np.unique(dets.class_ids):
        idx = np.flatnonzero(dets.class_ids == c)
        parts.append(idx[nms(dets.select(idx), iou_threshold, max_det=max_per_class)])
    if not parts:
        return np.zeros(0, dtype=np.int64)
    keep = np.concatenate(parts)
    return keep[stable_score_order(dets.scores[keep], dets.boxes[keep])][:max_det]


def decode_yolov8_raw(
    output: np.ndarray, num_classes: int, conf_threshold: float, multi_label: bool = False
) -> Detections:
    """Decode an Ultralytics-style (1, 4+nc, N) head output. Boxes stay in model-input pixels.
    ``multi_label``: one detection per (anchor, class) above the threshold, as the Hailo
    yolov8 NMS post-process does; otherwise one per anchor (argmax class)."""
    out = np.asarray(output)
    if out.ndim == 3:
        if out.shape[0] != 1:
            raise ValueError(f"expected batch size 1 for decode, got {out.shape}")
        out = out[0]
    if out.shape[0] != 4 + num_classes:
        raise ValueError(f"expected first dim 4+{num_classes}, got shape {out.shape}")
    if multi_label:
        keep, class_ids = np.nonzero(conf_threshold <= out[4:].T)
        scores = out[4 + class_ids, keep].astype(np.float64)
    else:
        # cheap max over classes first, then argmax / float64 only for anchors above the threshold
        keep = np.flatnonzero(out[4:].max(axis=0) >= conf_threshold)
        cls_scores = out[4:, keep].T.astype(np.float64)
        class_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(class_ids)), class_ids]
    cxcywh = out[:4, keep].T.astype(np.float64)
    boxes = np.stack(
        [
            cxcywh[:, 0] - cxcywh[:, 2] / 2,
            cxcywh[:, 1] - cxcywh[:, 3] / 2,
            cxcywh[:, 0] + cxcywh[:, 2] / 2,
            cxcywh[:, 1] + cxcywh[:, 3] / 2,
        ],
        axis=1,
    )
    return Detections(boxes, scores, class_ids, frame="input")


def make_anchors(
    input_hw: tuple[int, int], strides: tuple[int, ...] = (8, 16, 32)
) -> tuple[np.ndarray, np.ndarray]:
    """Anchor centers (N, 2) in input pixels and per-anchor stride (N,), level-major, row-major."""
    pts, st = [], []
    for s in strides:
        h, w = input_hw[0] // s, input_hw[1] // s
        ys, xs = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
        pts.append(np.stack([xs.ravel(), ys.ravel()], axis=1) * s)
        st.append(np.full(h * w, s, dtype=np.float64))
    return np.concatenate(pts), np.concatenate(st)


# Detect-head level sets, tried in order when the caller gives no strides: P3-P5 (YOLOv8 / YOLO11 /
# YOLO26), P2-P4 and P2-P5 (small-object variants), P3-P4 (FBRT-YOLO). Anchor counts differ, so the
# match is unique.
_STRIDE_SETS = ((8, 16, 32), (4, 8, 16), (4, 8, 16, 32), (8, 16))


def infer_strides(input_hw: tuple[int, int], n_anchors: int) -> tuple[int, ...]:
    for strides in _STRIDE_SETS:
        if sum((input_hw[0] // s) * (input_hw[1] // s) for s in strides) == n_anchors:
            return strides
    raise ValueError(f"no known head stride set gives {n_anchors} anchors at {input_hw}")


@functools.lru_cache(maxsize=8)
def _anchors_cached(
    input_hw: tuple[int, int], strides: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    return make_anchors(input_hw, strides)


def decode_yolov8_headless(
    box_dfl: np.ndarray,
    cls: np.ndarray,
    input_hw: tuple[int, int],
    conf_threshold: float,
    reg_max: int = 16,
    strides: tuple[int, ...] | None = None,
    dfl_margin: float = 0.0,
) -> Detections:
    """Host-side box decode of a graph cut before the head's decode. ``dfl_margin``: margin-shifted DFL
    (detection.dfl_margin), subtracted from every ltrb distance in stride units. ``reg_max`` > 1: DFL logits
    (YOLOv8 / YOLO11); ``reg_max`` == 1: raw ltrb distances in stride units (YOLO26, no DFL).
    ``strides`` None: inferred from the anchor count (``infer_strides``).
    Thresholds on class score first, then decodes only surviving anchors."""
    b = np.asarray(box_dfl).reshape(4 * reg_max, -1)
    c = np.asarray(cls)
    c = c.reshape(c.shape[-2], c.shape[-1])
    if strides is None:
        strides = infer_strides((int(input_hw[0]), int(input_hw[1])), b.shape[1])
    anchors, st = _anchors_cached(tuple(input_hw), tuple(strides))
    if b.shape[1] != len(anchors) or c.shape[1] != len(anchors):
        raise ValueError(
            f"anchor count mismatch: box {b.shape} cls {c.shape} anchors {len(anchors)}"
        )
    keep = np.flatnonzero(c.max(axis=0) >= conf_threshold)  # cheap max first, then survivors only
    if len(keep) == 0:
        return Detections.empty("input")
    ck = c[:, keep].astype(np.float64)
    class_ids = ck.argmax(axis=0)
    scores = ck[class_ids, np.arange(len(keep))]
    if reg_max == 1:
        dist = b[:, keep].astype(np.float64)  # (4, k): left, top, right, bottom
    else:
        logits = b[:, keep].astype(np.float64).reshape(4, reg_max, len(keep))
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        dist = (p * np.arange(reg_max, dtype=np.float64)[None, :, None]).sum(axis=1)
    if dfl_margin:
        dist = dist - dfl_margin
    a, s = anchors[keep], st[keep]
    boxes = np.stack(
        [
            a[:, 0] - dist[0] * s,
            a[:, 1] - dist[1] * s,
            a[:, 0] + dist[2] * s,
            a[:, 1] + dist[3] * s,
        ],
        axis=1,
    )
    return Detections(boxes, scores, class_ids, frame="input")


def decode(
    raw: object,
    layout: OutputLayout,
    *,
    num_classes: int,
    conf_threshold: float,
    nms_iou: float,
    max_det: int,
    multi_label: bool = False,
    max_per_class: int | None = None,
    dfl_margin: float = 0.0,
) -> Detections:
    if layout is OutputLayout.YOLOV8_RAW:
        if not isinstance(raw, np.ndarray):
            raise TypeError("YOLOV8_RAW layout expects a numpy array")
        d = decode_yolov8_raw(raw, num_classes, conf_threshold, multi_label=multi_label)
        if multi_label or max_per_class is not None:
            return d.select(nms_per_class(d, nms_iou, max_per_class=max_per_class, max_det=max_det))
        return d.select(nms(d, nms_iou, max_det=max_det))
    if layout is OutputLayout.DECODED_XYXY:
        if not isinstance(raw, dict):
            raise TypeError("DECODED_XYXY layout expects a dict with boxes/scores/class_ids")
        d = Detections(raw["boxes"], raw["scores"], raw["class_ids"], frame="input")
        if d.class_ids.size and (d.class_ids.min() < 0 or d.class_ids.max() >= num_classes):
            raise ValueError("backend returned class ids outside the declared class mapping")
        d = d.select(np.flatnonzero(d.scores >= conf_threshold))
        return d.select(stable_score_order(d.scores, d.boxes)[:max_det])
    if layout is OutputLayout.YOLOV8_HEADLESS:
        if not isinstance(raw, dict):
            raise TypeError("YOLOV8_HEADLESS layout expects a dict with box_dfl/cls/input_hw")
        if np.asarray(raw["cls"]).shape[-2] != num_classes:
            raise ValueError("backend class count differs from the declared class mapping")
        d = decode_yolov8_headless(
            raw["box_dfl"],
            raw["cls"],
            raw["input_hw"],
            conf_threshold,
            reg_max=int(raw.get("reg_max", 16)),
            dfl_margin=dfl_margin,
        )
        return d.select(nms(d, nms_iou, max_det=max_det))
    raise ValueError(f"unsupported layout {layout}")
