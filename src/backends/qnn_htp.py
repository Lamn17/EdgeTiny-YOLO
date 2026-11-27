"""RUBIK Pi 3 (Qualcomm QCS6490) / Hexagon HTP adapter via the QNN TFLite delegate.

Validated route (2026-10-12): QAIRT 2.46 Ubuntu packages on the board provide
``libQnnTFLiteDelegate.so``; an INT8 TFLite model (Ultralytics export) is executed with
``backend_type=htp``. Proof of HTP execution is the delegate's own partition report
("N nodes delegated out of M nodes with P partitions"), captured from its log. Partial
delegation (CPU ops remaining) is reported as NOT verified - never as accelerator success.

QNN context binaries (``.bin``) are not supported yet: converting ONNX -> QNN needs the QAIRT
host SDK (qnn-onnx-converter), which is not installed on the board.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from backends.adapter import (
    AcceleratorStatus,
    ArtifactMissingError,
    Backend,
    BackendError,
    BackendMetadata,
    BackendProbe,
    BackendUnavailableError,
    NotValidatedError,
    read_text,
    run_cmd,
)
from backends.litert_layout import LiteRTIO
from detection.decode_nms import OutputLayout

_SDK_ENV_VARS = ("QNN_SDK_ROOT", "QAIRT_SDK_ROOT", "SNPE_ROOT")
_DSP_NODES = ("/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure", "/dev/adsprpc-smd")
_DELEGATE_LIB = "libQnnTFLiteDelegate.so"
_PARTITION_RE = re.compile(r"(\d+) nodes delegated out of (\d+) nodes with (\d+) partitions")


@contextlib.contextmanager
def _capture_stderr_fd() -> Iterator[list[str]]:
    """Capture native (C/C++) stderr output, where the delegate writes its log."""
    out: list[str] = []
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        saved = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        try:
            yield out
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            out.append(tmp.read().decode(errors="replace"))


def parse_partition_report(log: str) -> tuple[int, int, int] | None:
    m = _PARTITION_RE.search(log)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


class QNNBackend(Backend):
    name = "qnn"
    artifact_suffixes = (".tflite", ".bin")

    def __init__(self, delegate_options: dict[str, str] | None = None) -> None:
        probe = self.probe()
        if not probe.ready:
            raise BackendUnavailableError(
                "QNN/HTP backend unavailable: "
                + "; ".join(probe.blockers)
                + ". Install the Qualcomm AI Runtime (qairt-libs) supported by your RUBIK Pi 3 BSP "
                "and 'pip install ai-edge-litert'. No CPU fallback will be used."
            )
        self._probe = probe
        self._opts = {"backend_type": "htp", "log_level": "3", **(delegate_options or {})}
        self._path: Path | None = None
        self._sha: str | None = None
        self._variant: str | None = None
        self._io: LiteRTIO | None = None
        self._partition: tuple[int, int, int] | None = None
        self._log_lines: list[str] = []
        self._n_infer = 0

    @classmethod
    def probe(cls) -> BackendProbe:
        details: dict[str, str] = {}
        blockers: list[str] = []
        sdk_root = next((os.environ[v] for v in _SDK_ENV_VARS if os.environ.get(v)), None)
        htp_lib = None
        if sdk_root:
            details["sdk_root"] = sdk_root
            hits = sorted(Path(sdk_root).glob("lib/*/libQnnHtp.so"))
            htp_lib = str(hits[0]) if hits else None
        for cand in ("/usr/lib/libQnnHtp.so", "/usr/lib/aarch64-linux-gnu/libQnnHtp.so"):
            if htp_lib is None and Path(cand).exists():
                htp_lib = cand
        if htp_lib:
            details["libQnnHtp"] = htp_lib
        else:
            blockers.append("libQnnHtp.so not found (set QNN_SDK_ROOT or install QNN runtime)")
        if Path("/usr/lib", _DELEGATE_LIB).exists():
            details["tflite_delegate"] = f"/usr/lib/{_DELEGATE_LIB}"
        try:
            import ai_edge_litert  # noqa: F401

            details["litert"] = "ai_edge_litert importable"
        except ImportError:
            blockers.append(
                "python module 'ai_edge_litert' not importable (pip install ai-edge-litert)"
            )
        nodes = [n for n in _DSP_NODES if Path(n).exists()]
        if nodes:
            details["dsp_nodes"] = ",".join(nodes)
        else:
            blockers.append(f"no Hexagon fastrpc device node among {_DSP_NODES}")
        model = read_text("/proc/device-tree/model")
        if model:
            details["device_model"] = model.strip("\x00")
        # Version comes from the installed package (e.g. Ubuntu 'qairt-libs'); never guessed.
        sdk_version = run_cmd(["dpkg-query", "-W", "-f=${Version}", "qairt-libs"])
        if sdk_version:
            details["qairt_libs_pkg"] = sdk_version
        if Path("/usr/lib/libQnnHtpV68Stub.so").exists():
            details["htp_v68_stub"] = "present"
        return BackendProbe(
            backend=cls.name,
            sdk_found=htp_lib is not None,
            sdk_version=sdk_version or None,
            device_found=bool(nodes),
            details=details,
            blockers=blockers,
        )

    def load_artifact(self, path: Path, model_variant: str) -> None:
        self.close()
        self._sha = self._check_artifact(path)
        if path.suffix == ".bin":
            raise NotValidatedError(
                "QNN context binaries need the QAIRT host converter; use .tflite"
            )
        from ai_edge_litert.interpreter import Interpreter, load_delegate

        self._path, self._variant = path, model_variant
        with _capture_stderr_fd() as log:
            try:
                d = load_delegate(_DELEGATE_LIB, self._opts)
                it = Interpreter(str(path), experimental_delegates=[d])
                it.allocate_tensors()
            except Exception as e:  # delegate failure must not degrade to CPU
                raise BackendError(f"QNN delegate failed to load on HTP: {e}") from e
        text = log[0] if log else ""
        self._log_lines = [ln for ln in text.splitlines() if "Qnn Delegate" in ln][:40]
        self._partition = parse_partition_report(text)
        self._io = LiteRTIO(it)

    @property
    def input_hw(self) -> tuple[int, int]:
        return self._loaded().input_hw

    def _loaded(self) -> LiteRTIO:
        if self._io is None:
            raise ArtifactMissingError("call load_artifact() first")
        return self._io

    def prepare_input(self, letterboxed: np.ndarray) -> np.ndarray:
        return self._loaded().prepare_input(letterboxed)

    def infer(self, input_tensor: np.ndarray) -> object:
        out = self._loaded().run(input_tensor)
        self._n_infer += 1
        return out

    def metadata(self) -> BackendMetadata:
        part = self._partition
        report = (
            f"{part[0]}/{part[1]} nodes on HTP, {part[2]} partition(s)" if part else "NOT FOUND"
        )
        evidence = [
            f"qairt_libs_pkg={self._probe.details.get('qairt_libs_pkg')}",
            f"delegate={_DELEGATE_LIB} options={self._opts}",
            f"partition_report={report}",
            *self._log_lines[:12],
            f"successful_device_inferences={self._n_infer}",
        ]
        return BackendMetadata(
            backend=self.name,
            device="qualcomm",
            sdk_version=self._probe.sdk_version,
            artifact_path=str(self._path) if self._path else None,
            artifact_sha256=self._sha,
            model_variant=self._variant,
            quantization="static-quantized TFLite (see artifact provenance), HTP V68",
            input_shapes={"input": [1, 3, *self._io.input_hw]} if self._io else {},
            output_shapes=self._io.output_shapes if self._io else {},
            output_layout=self._io.layout if self._io else OutputLayout.YOLOV8_RAW,
            accelerator_status=self.is_accelerator_active(),
            accelerator_evidence=evidence,
        )

    def is_accelerator_active(self) -> AcceleratorStatus:
        p = self._partition
        if self._io is not None and self._n_infer > 0 and p is not None and p[0] == p[1]:
            return AcceleratorStatus.VERIFIED_ACTIVE
        return AcceleratorStatus.NOT_VERIFIED

    def close(self) -> None:
        self._io = None
