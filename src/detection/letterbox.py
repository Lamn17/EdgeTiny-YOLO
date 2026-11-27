"""Letterbox resize, ROI cropping and exact inverse coordinate mapping.

Coordinate chain for a refinement on ROI ``r = (rx1, ry1, rx2, ry2)``::

    frame --crop(r)--> roi-local --letterbox(meta)--> model input
    model input --inverse_letterbox(meta)--> roi-local --+offset(rx1, ry1)--> frame
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAD_VALUE = 114


@dataclass(frozen=True)
class LetterboxMeta:
    src_hw: tuple[int, int]
    dst_hw: tuple[int, int]
    scale: float
    pad_left: int
    pad_top: int
    resized_hw: tuple[int, int]

    def to_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def letterbox_params(
    src_hw: tuple[int, int], dst_hw: tuple[int, int], *, allow_upscale: bool = True
) -> LetterboxMeta:
    sh, sw = src_hw
    dh, dw = dst_hw
    if min(sh, sw, dh, dw) <= 0:
        raise ValueError(f"invalid shapes src={src_hw} dst={dst_hw}")
    scale = min(dh / sh, dw / sw)
    if not allow_upscale:
        scale = min(scale, 1.0)
    rh, rw = max(1, round(sh * scale)), max(1, round(sw * scale))
    pad_top = (dh - rh) // 2
    pad_left = (dw - rw) // 2
    return LetterboxMeta(src_hw, dst_hw, scale, pad_left, pad_top, (rh, rw))


def letterbox(
    image: np.ndarray,
    dst_hw: tuple[int, int],
    *,
    allow_upscale: bool = True,
    pad_value: int = PAD_VALUE,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize HxWxC uint8 image keeping aspect ratio, pad to ``dst_hw`` (centered).

    Uses ``cv2.resize(INTER_LINEAR)`` like Ultralytics training/inference preprocessing. (G1
    accuracy runs before 2026-10-29 used PIL bilinear, which antialiases on downscaling.)
    """
    if image.ndim != 3 or image.dtype != np.uint8:
        raise ValueError("letterbox expects an HxWxC uint8 array")
    meta = letterbox_params(image.shape[:2], dst_hw, allow_upscale=allow_upscale)
    rh, rw = meta.resized_hw
    if (rh, rw) != image.shape[:2]:
        resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image
    out = np.full((dst_hw[0], dst_hw[1], image.shape[2]), pad_value, dtype=np.uint8)
    out[meta.pad_top : meta.pad_top + rh, meta.pad_left : meta.pad_left + rw] = resized
    return out, meta


def boxes_input_to_source(boxes: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Inverse letterbox: model-input XYXY -> source-image XYXY (no clipping)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - meta.pad_left) / meta.scale
    b[:, [1, 3]] = (b[:, [1, 3]] - meta.pad_top) / meta.scale
    return b


def boxes_source_to_input(boxes: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * meta.scale + meta.pad_left
    b[:, [1, 3]] = b[:, [1, 3]] * meta.scale + meta.pad_top
    return b


def clip_boxes(boxes: np.ndarray, hw: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Clip XYXY to image bounds. Returns (clipped, number_of_boxes_changed) so it is never silent."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    c = b.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(0, hw[1])
    c[:, [1, 3]] = c[:, [1, 3]].clip(0, hw[0])
    changed = int(np.any(np.abs(c - b) > 1e-9, axis=1).sum())
    return c, changed


def clip_roi(
    xyxy: tuple[float, float, float, float], hw: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Round an ROI outward to integer pixels and clip into the image; raises if empty."""
    h, w = hw
    x1 = int(max(0, np.floor(xyxy[0])))
    y1 = int(max(0, np.floor(xyxy[1])))
    x2 = int(min(w, np.ceil(xyxy[2])))
    y2 = int(min(h, np.ceil(xyxy[3])))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"ROI {xyxy} is empty after clipping to image {hw}")
    return x1, y1, x2, y2


def crop(image: np.ndarray, roi_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = roi_xyxy
    h, w = image.shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"ROI {roi_xyxy} is outside image of shape {(h, w)}; clip it first")
    return image[y1:y2, x1:x2]


def roi_boxes_to_frame(boxes: np.ndarray, roi_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] += roi_xyxy[0]
    b[:, [1, 3]] += roi_xyxy[1]
    return b
