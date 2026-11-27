"""Backend adapter contract and truthful capability reporting.

Every adapter must:
* expose ``load_artifact / infer / metadata / is_accelerator_active / synchronize / close``;
* report accelerator execution only from backend-native evidence (logs/counters), never from FPS;
* raise :class:`BackendUnavailableError` with an actionable message when its SDK/device is missing,
  and NEVER fall back to a CPU reference backend.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from detection.decode_nms import OutputLayout
from record_io import sha256_file


class BackendError(RuntimeError):
    pass


class BackendUnavailableError(BackendError):
    """SDK, runtime or device is not available. Message must say how to fix it."""


class ArtifactMissingError(BackendError):
    pass


class NotValidatedError(BackendError):
    """Code path exists but has not been validated on hardware (gated sprint)."""


class AcceleratorStatus(str, Enum):
    VERIFIED_ACTIVE = "verified_active"  # backend-native evidence collected this session
    NOT_VERIFIED = "not_verified"  # may run, but no native evidence yet -> NOT a success claim
    INACTIVE = "inactive"
    NOT_APPLICABLE = "not_applicable"  # CPU reference / synthetic backends


class BackendProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    sdk_found: bool
    sdk_version: str | None = None
    device_found: bool = False
    details: dict[str, str] = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.sdk_found and self.device_found and not self.blockers


class BackendMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    device: str
    sdk_version: str | None
    artifact_path: str | None
    artifact_sha256: str | None
    model_variant: str | None
    quantization: str
    input_shapes: dict[str, list[int]] = Field(default_factory=dict)
    output_shapes: dict[str, list[int]] = Field(default_factory=dict)
    output_layout: OutputLayout
    class_mapping: dict[int, str] = Field(default_factory=dict)
    accelerator_status: AcceleratorStatus
    accelerator_evidence: list[str] = Field(default_factory=list)
    is_synthetic: bool = False
    host: str = Field(
        default_factory=lambda: f"{platform.system()} {platform.release()} {platform.machine()}"
    )


class Backend(ABC):
    """One loaded, fixed-shape compiled artifact on one backend."""

    name: str = "abstract"
    artifact_suffixes: tuple[str, ...] = ()

    @classmethod
    @abstractmethod
    def probe(cls) -> BackendProbe:
        """Side-effect-free capability check (imports, device nodes, CLI tools)."""

    @abstractmethod
    def load_artifact(self, path: Path, model_variant: str) -> None: ...

    @property
    @abstractmethod
    def input_hw(self) -> tuple[int, int]:
        """Fixed (H, W) of the loaded artifact's input."""

    @property
    def batch_size(self) -> int:
        """Fixed batch of the compiled artifact (1 unless it was built batched)."""
        return 1

    def prepare_input(self, letterboxed: np.ndarray) -> np.ndarray:
        """HxWx3 uint8 letterboxed image -> backend input tensor (default: 1x3xHxW float32 [0,1])."""
        x = letterboxed.astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    @abstractmethod
    def infer(self, input_tensor: np.ndarray) -> object:
        """Run one fixed-shape input. Returns raw output in ``metadata().output_layout``."""

    @abstractmethod
    def metadata(self) -> BackendMetadata: ...

    @abstractmethod
    def is_accelerator_active(self) -> AcceleratorStatus: ...

    def synchronize(self) -> None:  # noqa: B027 - default no-op for synchronous runtimes
        """Block until queued device work completes (no-op for synchronous runtimes)."""

    def close(self) -> None:  # noqa: B027
        pass

    # helpers -------------------------------------------------------------------------------
    def _check_artifact(self, path: Path) -> str:
        if not path.is_file():
            raise ArtifactMissingError(
                f"[{self.name}] compiled artifact not found: {path}. "
                f"Build/compile it for this device first (see docs/hardware_setup.md)."
            )
        if self.artifact_suffixes and path.suffix not in self.artifact_suffixes:
            raise ArtifactMissingError(
                f"[{self.name}] artifact {path.name} has suffix {path.suffix!r}; expected one of "
                f"{self.artifact_suffixes}"
            )
        return sha256_file(path)


def run_cmd(args: list[str], timeout: float = 10.0) -> str | None:
    """Run a read-only diagnostic command; return stdout or None if unavailable/failing."""
    if shutil.which(args[0]) is None:
        return None
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (r.stdout + r.stderr).strip() if r.returncode == 0 else None


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
