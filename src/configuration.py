"""Configuration models, YAML loading with ${ENV} expansion, and config hashing.

All configs use ``extra="forbid"`` so typos fail loudly instead of silently using defaults.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from record_io import sha256_json

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

DeviceName = Literal["jetson", "hailo", "qualcomm", "reference"]
BackendName = Literal["tensorrt", "hailort", "qnn", "onnxruntime-cpu"]

# Which backend each device is allowed to use. A device NEVER silently maps to another backend.
DEVICE_BACKEND: dict[str, str] = {
    "jetson": "tensorrt",
    "hailo": "hailort",
    "qualcomm": "qnn",
    "reference": "onnxruntime-cpu",
}


class ConfigError(ValueError):
    pass


def expand_env(value: Any, *, strict: bool = True) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` recursively. Unset vars without default raise."""
    if isinstance(value, dict):
        return {k: expand_env(v, strict=strict) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v, strict=strict) for v in value]
    if not isinstance(value, str):
        return value

    def repl(m: re.Match[str]) -> str:
        name, default = m.group(1), m.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        if strict:
            raise ConfigError(f"environment variable ${{{name}}} is not set (and has no default)")
        return m.group(0)

    return _ENV_RE.sub(repl, value)


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Cfg):
    name: str = "yolov8n"
    num_classes: int = Field(ge=1)
    class_names: list[str]
    base_input_hw: tuple[int, int] = (640, 640)
    conf_threshold: float = Field(default=0.25, ge=0, le=1)
    nms_iou: float = Field(default=0.7, gt=0, le=1)
    max_detections: int = Field(default=300, ge=1)
    # Hailo-matched FP32 reference: per-(anchor, class) detections and a per-class output cap
    # (raw-head layout only; device NMS outputs are taken as returned).
    multi_label: bool = False
    max_per_class: int | None = Field(default=None, ge=1)
    clip_boxes_to_image: bool = True  # explicit + counted, never silent
    # margin-shifted DFL (detection.dfl_margin): subtracted from every decoded ltrb distance on the
    # host for headless artifacts; must equal the trained model's dfl_margin (0 for standard YOLO heads)
    dfl_margin: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _names(self) -> ModelConfig:
        if len(self.class_names) != self.num_classes:
            raise ValueError("class_names length must equal num_classes")
        return self


class SmallObjectConfig(_Cfg):
    # Declared per dataset. COCO "small" = area < 32^2 in original pixels.
    small_max_area_px: float = Field(default=32 * 32, gt=0)
    tiny_max_area_px: float | None = Field(default=16 * 16, gt=0)
    match_iou: float = Field(default=0.5, gt=0, le=1)


class ExperimentConfig(_Cfg):
    name: str
    seed: int = 0
    dataset_config: Path
    results_dir: Path = Path("results")
    model: ModelConfig
    small_objects: SmallObjectConfig = SmallObjectConfig()


class DatasetConfig(_Cfg):
    name: str
    format: Literal["visdrone"]
    root: Path
    manifest_dir: Path
    splits: dict[Literal["train", "val", "test"], str]
    # VisDrone category 0 ("ignored regions") -> ignore flag; category 11 ("others") policy:
    ignore_category_ids: list[int] = Field(default_factory=lambda: [0])
    drop_category_ids: list[int] = Field(default_factory=list)
    category_id_offset: int = 1  # VisDrone 1..10 -> class_id 0..9
    group_id_regex: str | None = None  # how to derive sequence/camera id from file stem
    license_checked_by_owner: bool = False
    # Official benchmark splits cannot be changed; "report" records cross-split groups instead of
    # failing (VisDrone train/val share scene ids). Our own sub-splits always use "error".
    cross_split_groups: Literal["error", "report"] = "error"


class DeviceConfig(_Cfg):
    device: DeviceName
    backend: BackendName
    description: str = ""
    # model_variant -> compiled artifact path (base_640: the model at the experiment input size)
    artifacts: dict[str, Path] = Field(default_factory=dict)
    expected_sdk_version: str | None = None
    power_mode: str | None = None
    precision: Literal["fp32", "fp16", "int8", "mixed", "unknown"] = "unknown"
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _device_backend_pair(self) -> DeviceConfig:
        if DEVICE_BACKEND[self.device] != self.backend:
            raise ValueError(
                f"device {self.device!r} must use backend {DEVICE_BACKEND[self.device]!r}, "
                f"got {self.backend!r} (silent backend substitution is not allowed)"
            )
        return self


def load_yaml(path: Path, *, strict_env: bool = True) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top-level YAML must be a mapping")
    return expand_env(raw, strict=strict_env)


def _resolve(base: Path, p: Path) -> Path:
    return p if p.is_absolute() else (base / p)


def load_experiment(path: Path, *, strict_env: bool = True) -> ExperimentConfig:
    cfg = ExperimentConfig.model_validate(load_yaml(path, strict_env=strict_env))
    cfg.dataset_config = _resolve(path.parent, cfg.dataset_config)
    return cfg


def load_dataset(path: Path, *, strict_env: bool = True) -> DatasetConfig:
    return DatasetConfig.model_validate(load_yaml(path, strict_env=strict_env))


def load_device(path: Path, *, strict_env: bool = True) -> DeviceConfig:
    return DeviceConfig.model_validate(load_yaml(path, strict_env=strict_env))


def config_hash(cfg: BaseModel) -> str:
    return sha256_json(cfg.model_dump(mode="json"))
