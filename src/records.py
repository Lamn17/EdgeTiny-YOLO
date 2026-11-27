"""Core typed, validated and versioned data contracts (spec section 4).

Rules enforced here:
* Box coordinates are XYXY pixels in the *original* image frame.
* Missing measurements are ``None``, never ``0``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1.1"
_SUPPORTED_MAJOR = SCHEMA_VERSION.split(".")[0]

Split = Literal["train", "val", "test"]
XYXY = tuple[float, float, float, float]


def _check_xyxy(v: tuple[float, ...]) -> tuple[float, ...]:
    if len(v) != 4:
        raise ValueError("box must have 4 values (x1, y1, x2, y2)")
    if not all(math.isfinite(c) for c in v):
        raise ValueError(f"box has non-finite coordinates: {v}")
    x1, y1, x2, y2 = v
    if x2 < x1 or y2 < y1:
        raise ValueError(f"box must satisfy x2>=x1 and y2>=y1, got {v}")
    return v


class _Record(BaseModel):
    """Base for all persisted records: strict fields + schema version check."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    schema_version: str = SCHEMA_VERSION

    @field_validator("schema_version")
    @classmethod
    def _check_version(cls, v: str) -> str:
        if v.split(".")[0] != _SUPPORTED_MAJOR:
            raise ValueError(
                f"unsupported schema major version {v!r}; expected {_SUPPORTED_MAJOR}.x"
            )
        return v


class Box(BaseModel):
    """Ground-truth annotation box (original image pixels)."""

    model_config = ConfigDict(extra="forbid")

    xyxy: XYXY
    class_id: int = Field(ge=0)
    instance_id: str | None = None
    ignore: bool = False

    @field_validator("xyxy")
    @classmethod
    def _valid_box(cls, v: XYXY) -> XYXY:
        _check_xyxy(v)
        return v

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return (x2 - x1) * (y2 - y1)


class ImageRecord(_Record):
    image_id: str = Field(min_length=1)
    path: Path
    original_hw: tuple[int, int]
    split: Split
    annotations: list[Box] = Field(default_factory=list)
    # Sequence / camera identifier used for leakage-resistant grouping.
    group_id: str | None = None
    sha256: str | None = None

    @field_validator("original_hw")
    @classmethod
    def _positive_hw(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError(f"original_hw must be positive, got {v}")
        return v


class Prediction(_Record):
    """A detection in ORIGINAL image coordinates. No silent clipping or class remapping."""

    image_id: str
    box_xyxy: XYXY
    class_id: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    source_action_id: str
    device_backend: str
    synthetic: bool = False

    @field_validator("box_xyxy")
    @classmethod
    def _valid_box(cls, v: XYXY) -> XYXY:
        _check_xyxy(v)
        return v


# Timed stages of one inference call (profiling/timer.py); unmeasured stages stay None.
PIPELINE_STAGES = (
    "decode",
    "preprocess",
    "host_to_device",
    "accelerator_infer",
    "sync",
    "postprocess",
)
