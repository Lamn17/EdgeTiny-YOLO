"""CPU reference backend (ONNX Runtime, CPUExecutionProvider only) for algorithm debugging.

This is NOT an accelerator. Its accelerator status is ``NOT_APPLICABLE`` and its predictions are
tagged ``reference-onnxruntime-cpu`` so they can never be mistaken for device results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backends.adapter import (
    AcceleratorStatus,
    ArtifactMissingError,
    Backend,
    BackendMetadata,
    BackendProbe,
    BackendUnavailableError,
)
from detection.decode_nms import OutputLayout


class ReferenceONNXBackend(Backend):
    name = "onnxruntime-cpu"
    artifact_suffixes = (".onnx",)

    def __init__(self, class_mapping: dict[int, str] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise BackendUnavailableError(
                "reference backend needs onnxruntime: pip install 'dysod[reference]'"
            ) from e
        self._ort = ort
        self._sess = None
        self._path: Path | None = None
        self._sha: str | None = None
        self._variant: str | None = None
        self._class_mapping = class_mapping or {}

    @classmethod
    def probe(cls) -> BackendProbe:
        try:
            import onnxruntime as ort

            return BackendProbe(
                backend=cls.name,
                sdk_found=True,
                sdk_version=str(ort.__version__),
                device_found=True,
                details={
                    "providers": ",".join(ort.get_available_providers()),
                    "role": "CPU reference",
                },
            )
        except ImportError:
            return BackendProbe(
                backend=cls.name, sdk_found=False, blockers=["onnxruntime not installed"]
            )

    def load_artifact(self, path: Path, model_variant: str) -> None:
        self._sha = self._check_artifact(path)
        self._sess = self._ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._path, self._variant = path, model_variant

    def _session(self) -> Any:
        if self._sess is None:
            raise ArtifactMissingError("call load_artifact() before infer()")
        return self._sess

    @property
    def input_hw(self) -> tuple[int, int]:
        shape = self._session().get_inputs()[0].shape
        if len(shape) != 4 or not all(isinstance(d, int) for d in shape[2:]):
            raise ValueError(f"reference artifact must have a fixed NCHW input, got {shape}")
        return int(shape[2]), int(shape[3])

    def infer(self, input_tensor: np.ndarray) -> object:
        sess = self._session()
        name = sess.get_inputs()[0].name
        return sess.run(None, {name: input_tensor})[0]

    def metadata(self) -> BackendMetadata:
        sess = self._session()
        return BackendMetadata(
            backend=self.name,
            device="reference",
            sdk_version=str(self._ort.__version__),
            artifact_path=str(self._path),
            artifact_sha256=self._sha,
            model_variant=self._variant,
            quantization="fp32",
            input_shapes={
                i.name: [d if isinstance(d, int) else -1 for d in i.shape]
                for i in sess.get_inputs()
            },
            output_shapes={
                o.name: [d if isinstance(d, int) else -1 for d in o.shape]
                for o in sess.get_outputs()
            },
            output_layout=OutputLayout.YOLOV8_RAW,
            class_mapping=self._class_mapping,
            accelerator_status=AcceleratorStatus.NOT_APPLICABLE,
            accelerator_evidence=[f"providers={sess.get_providers()}"],
        )

    def is_accelerator_active(self) -> AcceleratorStatus:
        return AcceleratorStatus.NOT_APPLICABLE
