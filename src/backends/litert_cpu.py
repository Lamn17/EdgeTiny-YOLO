"""LiteRT on the host CPU (XNNPACK) - DIAGNOSTIC ONLY, used to separate export/quantization error
from accelerator execution error. Not mapped to any device; never an accelerator result."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backends.adapter import (
    AcceleratorStatus,
    ArtifactMissingError,
    Backend,
    BackendMetadata,
    BackendProbe,
    BackendUnavailableError,
)
from backends.litert_layout import LiteRTIO


class LiteRTCPUBackend(Backend):
    name = "litert-cpu-diagnostic"
    artifact_suffixes = (".tflite",)

    def __init__(self, num_threads: int = 8) -> None:
        try:
            import ai_edge_litert  # noqa: F401
        except ImportError as e:
            raise BackendUnavailableError("pip install ai-edge-litert") from e
        self._threads = num_threads
        self._io: LiteRTIO | None = None
        self._path: Path | None = None
        self._sha: str | None = None
        self._variant: str | None = None

    @classmethod
    def probe(cls) -> BackendProbe:
        return BackendProbe(
            backend=cls.name, sdk_found=True, device_found=True, details={"role": "diagnostic CPU"}
        )

    def load_artifact(self, path: Path, model_variant: str) -> None:
        from ai_edge_litert.interpreter import Interpreter

        self._sha = self._check_artifact(path)
        it = Interpreter(str(path), num_threads=self._threads)
        it.allocate_tensors()
        self._io, self._path, self._variant = LiteRTIO(it), path, model_variant

    def _loaded(self) -> LiteRTIO:
        if self._io is None:
            raise ArtifactMissingError("call load_artifact() first")
        return self._io

    @property
    def input_hw(self) -> tuple[int, int]:
        return self._loaded().input_hw

    def prepare_input(self, letterboxed: np.ndarray) -> np.ndarray:
        return self._loaded().prepare_input(letterboxed)

    def infer(self, input_tensor: np.ndarray) -> object:
        return self._loaded().run(input_tensor)

    def metadata(self) -> BackendMetadata:
        io = self._loaded()
        return BackendMetadata(
            backend=self.name, device="cpu-diagnostic", sdk_version=None,
            artifact_path=str(self._path), artifact_sha256=self._sha, model_variant=self._variant,
            quantization="see artifact provenance", output_layout=io.layout,
            output_shapes=io.output_shapes, accelerator_status=AcceleratorStatus.NOT_APPLICABLE,
        )  # fmt: skip

    def is_accelerator_active(self) -> AcceleratorStatus:
        return AcceleratorStatus.NOT_APPLICABLE
