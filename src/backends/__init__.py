"""Backend registry. A device maps to exactly one backend; there is no fallback chain."""

from __future__ import annotations

from backends.adapter import (
    AcceleratorStatus,
    ArtifactMissingError,
    Backend,
    BackendError,
    BackendMetadata,
    BackendProbe,
    BackendUnavailableError,
    NotValidatedError,
)
from backends.hailort import HailoBackend
from backends.onnxruntime_cpu import ReferenceONNXBackend
from backends.qnn_htp import QNNBackend
from backends.tensorrt_engine import TensorRTBackend

BACKENDS: dict[str, type[Backend]] = {
    "jetson": TensorRTBackend,
    "hailo": HailoBackend,
    "qualcomm": QNNBackend,
    "reference": ReferenceONNXBackend,
}


def backend_class(device: str) -> type[Backend]:
    try:
        return BACKENDS[device]
    except KeyError:
        raise ValueError(f"unknown device {device!r}; choose from {sorted(BACKENDS)}") from None


__all__ = [
    "BACKENDS",
    "AcceleratorStatus",
    "ArtifactMissingError",
    "Backend",
    "BackendError",
    "BackendMetadata",
    "BackendProbe",
    "BackendUnavailableError",
    "HailoBackend",
    "NotValidatedError",
    "QNNBackend",
    "ReferenceONNXBackend",
    "TensorRTBackend",
    "backend_class",
]
