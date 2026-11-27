"""NVIDIA Jetson Orin Nano / TensorRT adapter (fixed-shape engine, one input, one output).

Engines are built on the board (``trtexec --onnx ... --saveEngine``) from the same reference ONNX
as the other devices. Device memory and the CUDA stream come from ``cuda-python`` (cudart).
``infer`` includes H2D copy, ``execute_async_v3`` and D2H copy, synchronized on the stream.
Evidence of GPU execution: engine deserialized on the reported CUDA device, layer count from the
engine inspector, and successful ``execute_async_v3`` calls (no DLA, so every layer is on the GPU).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backends.adapter import (
    AcceleratorStatus,
    ArtifactMissingError,
    Backend,
    BackendError,
    BackendMetadata,
    BackendProbe,
    BackendUnavailableError,
    read_text,
    run_cmd,
)
from detection.decode_nms import OutputLayout


def _check(res: Any) -> Any:
    """cuda-python returns (err, *values); raise on any CUDA error."""
    err, *vals = res if isinstance(res, tuple) else (res,)
    if int(err) != 0:
        raise BackendError(f"CUDA error {err}")
    return vals[0] if len(vals) == 1 else tuple(vals)


class TensorRTBackend(Backend):
    name = "tensorrt"
    artifact_suffixes = (".engine", ".plan")

    def __init__(self) -> None:
        probe = self.probe()
        if not probe.ready:
            raise BackendUnavailableError(
                "TensorRT backend unavailable: "
                + "; ".join(probe.blockers)
                + ". Run on a Jetson with JetPack installed (python3 -c 'import tensorrt') and "
                "'pip install cuda-python' matching the CUDA version. No CPU fallback will be used."
            )
        self._probe = probe
        self._path: Path | None = None
        self._sha: str | None = None
        self._variant: str | None = None
        self._engine: Any = None
        self._ctx: Any = None
        self._stream: Any = None
        self._in: tuple[str, np.ndarray, int] | None = None  # name, host buffer, device ptr
        self._out: tuple[str, np.ndarray, int] | None = None
        self._evidence: list[str] = []
        self._n_infer = 0

    @classmethod
    def probe(cls) -> BackendProbe:
        details: dict[str, str] = {}
        blockers: list[str] = []
        version = None
        try:
            import tensorrt

            version = str(tensorrt.__version__)
        except ImportError:
            blockers.append("python module 'tensorrt' not importable")
        try:
            from cuda import cudart  # noqa: F401

            details["cuda_python"] = "cudart importable"
        except ImportError:
            blockers.append("python module 'cuda' (cuda-python) not importable")
        tegra = read_text("/etc/nv_tegra_release")
        if tegra:
            details["nv_tegra_release"] = tegra.splitlines()[0]
        model = read_text("/proc/device-tree/model")
        if model:
            details["device_model"] = model.strip("\x00")
        nvp = run_cmd(["nvpmodel", "-q"])
        if nvp:
            details["nvpmodel"] = nvp.replace("\n", " | ")
        device_found = tegra is not None
        if not device_found:
            blockers.append("not a Jetson (no /etc/nv_tegra_release)")
        return BackendProbe(
            backend=cls.name,
            sdk_found=version is not None,
            sdk_version=version,
            device_found=device_found,
            details=details,
            blockers=blockers,
        )

    def load_artifact(self, path: Path, model_variant: str) -> None:
        import tensorrt as trt
        from cuda import cudart

        self.close()
        self._sha = self._check_artifact(path)
        self._path, self._variant = path, model_variant
        logger = trt.Logger(trt.Logger.WARNING)
        engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            raise BackendError(f"TensorRT could not deserialize {path} (built with another TRT?)")
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        ins = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(ins) != 1 or len(outs) != 1:
            raise BackendError(f"expected 1 input / 1 output tensor, got {ins} / {outs}")
        ctx = engine.create_execution_context()
        bufs = []
        for n in (ins[0], outs[0]):
            shape = tuple(int(d) for d in engine.get_tensor_shape(n))
            if any(d < 0 for d in shape):
                raise BackendError(f"dynamic shape {shape} for {n}; build a fixed-shape engine")
            host = np.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(n)))
            dev = _check(cudart.cudaMalloc(host.nbytes))
            ctx.set_tensor_address(n, int(dev))
            bufs.append((n, host, int(dev)))
        self._in, self._out = bufs[0], bufs[1]
        in_shape = self._in[1].shape
        if len(in_shape) != 4 or in_shape[1] != 3:
            raise BackendError(f"expected NCHW (B, 3, H, W) input, got {in_shape}")
        self._engine, self._ctx = engine, ctx
        self._stream = _check(cudart.cudaStreamCreate())
        dev_id = _check(cudart.cudaGetDevice())
        props = _check(cudart.cudaGetDeviceProperties(dev_id))
        n_layers = engine.num_layers
        self._evidence = [
            f"tensorrt_version={self._probe.sdk_version}",
            f"cuda_device={props.name.decode(errors='replace').strip(chr(0))} (id {dev_id})",
            f"engine_layers={n_layers} io={self._in[0]}{in_shape}->{self._out[0]}{self._out[1].shape}",
            "no DLA configured: all engine layers execute on the GPU",
            "host_ops=letterbox, YOLOv8 decode + NMS (numpy)",
        ]

    @property
    def input_hw(self) -> tuple[int, int]:
        if self._in is None:
            raise ArtifactMissingError("call load_artifact() first")
        _, _, h, w = self._in[1].shape
        return int(h), int(w)

    @property
    def batch_size(self) -> int:
        if self._in is None:
            raise ArtifactMissingError("call load_artifact() first")
        return int(self._in[1].shape[0])

    def infer(self, input_tensor: np.ndarray) -> object:
        from cuda import cudart

        if self._in is None or self._out is None:
            raise ArtifactMissingError("call load_artifact() first")
        _, h_in, d_in = self._in
        _, h_out, d_out = self._out
        np.copyto(h_in, input_tensor, casting="same_kind")
        h2d = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        d2h = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        _check(cudart.cudaMemcpyAsync(d_in, h_in.ctypes.data, h_in.nbytes, h2d, self._stream))
        if not self._ctx.execute_async_v3(int(self._stream)):
            raise BackendError("TensorRT execute_async_v3 failed")
        _check(cudart.cudaMemcpyAsync(h_out.ctypes.data, d_out, h_out.nbytes, d2h, self._stream))
        _check(cudart.cudaStreamSynchronize(self._stream))
        self._n_infer += 1
        return h_out.astype(np.float32, copy=True)

    def synchronize(self) -> None:
        if self._stream is not None:
            from cuda import cudart

            _check(cudart.cudaStreamSynchronize(self._stream))

    def metadata(self) -> BackendMetadata:
        return BackendMetadata(
            backend=self.name,
            device="jetson",
            sdk_version=self._probe.sdk_version,
            artifact_path=str(self._path) if self._path else None,
            artifact_sha256=self._sha,
            model_variant=self._variant,
            quantization="TensorRT engine (precision: see device config / build log)",
            input_shapes={self._in[0]: list(self._in[1].shape)} if self._in else {},
            output_shapes={self._out[0]: list(self._out[1].shape)} if self._out else {},
            output_layout=OutputLayout.YOLOV8_RAW,
            accelerator_status=self.is_accelerator_active(),
            accelerator_evidence=[*self._evidence, f"successful_device_inferences={self._n_infer}"],
        )

    def is_accelerator_active(self) -> AcceleratorStatus:
        if self._ctx is not None and self._n_infer > 0:
            return AcceleratorStatus.VERIFIED_ACTIVE
        return AcceleratorStatus.NOT_VERIFIED

    def close(self) -> None:
        if self._in is None and self._stream is None:
            return
        from cuda import cudart

        for b in (self._in, self._out):
            if b is not None:
                cudart.cudaFree(b[2])
        if self._stream is not None:
            cudart.cudaStreamDestroy(self._stream)
        self._in = self._out = None
        self._stream = self._ctx = self._engine = None
