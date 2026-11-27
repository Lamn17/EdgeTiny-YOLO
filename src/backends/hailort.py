"""Raspberry Pi 5 + Hailo-8 / HailoRT adapter.

Validated against: Hailo-8 (HAILO8) on a Raspberry Pi 5, HailoRT 4.23.0, Hailo Model Zoo
``yolov8n.hef`` (single context, UINT8 NHWC input, ``HAILO NMS BY CLASS`` output).

Placement: the compiled network runs on the Hailo chip. The ``YOLOV8-Post-Process`` op listed in
the HEF (box decode + per-class NMS) runs on the HOST CPU inside HailoRT; it is reported as a host
op and its time is included in the ``accelerator_infer`` stage (it cannot be separated through the
blocking InferVStreams API).

All backends in one process share ONE VDevice with the HailoRT model scheduler (round robin): a
Hailo-8 cannot be opened twice, and several HEFs (base 640 + ROI 320) must coexist. Switching
between network groups is done by the scheduler and its cost is part of the measured latency.
"""

from __future__ import annotations

import contextlib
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
    run_cmd,
)
from detection.decode_nms import OutputLayout


class _SharedVDevice:
    """Reference-counted process-wide VDevice with the model scheduler enabled."""

    vdevice: Any = None
    refs = 0

    @classmethod
    def acquire(cls) -> Any:
        if cls.vdevice is None:
            from hailo_platform import HailoSchedulingAlgorithm, VDevice

            params = VDevice.create_params()
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            cls.vdevice = VDevice(params)
        cls.refs += 1
        return cls.vdevice

    @classmethod
    def release(cls) -> None:
        cls.refs -= 1
        if cls.refs <= 0 and cls.vdevice is not None:
            cls.vdevice.release()
            cls.vdevice, cls.refs = None, 0


def nms_by_class_to_decoded(
    per_class: list[Any], input_hw: tuple[int, int]
) -> dict[str, np.ndarray]:
    """HailoRT ``NMS BY CLASS`` FLOAT32 output (one frame) -> DECODED_XYXY dict in input pixels.

    Each class entry is an (n, 5) array of normalized ``[y_min, x_min, y_max, x_max, score]``.
    """
    h, w = input_hw
    boxes, scores, classes = [], [], []
    for cls_id, arr in enumerate(per_class):
        a = np.asarray(arr, dtype=np.float64).reshape(-1, 5)
        if len(a) == 0:
            continue
        boxes.append(np.stack([a[:, 1] * w, a[:, 0] * h, a[:, 3] * w, a[:, 2] * h], axis=1))
        scores.append(a[:, 4])
        classes.append(np.full(len(a), cls_id, dtype=np.int64))
    if not boxes:
        return {
            "boxes": np.zeros((0, 4)),
            "scores": np.zeros(0),
            "class_ids": np.zeros(0, np.int64),
        }
    return {
        "boxes": np.concatenate(boxes),
        "scores": np.concatenate(scores),
        "class_ids": np.concatenate(classes),
    }


_BOX_CHANNELS = (64, 32, 4)  # 4 sides x reg_max (16, 8; 1 = YOLO26 raw distances)


def headless_levels(
    outs: list[tuple[str, tuple[int, ...], str]],
) -> tuple[list[tuple[str, str]], int]:
    """Pair the outputs of a headless HEF (graph cut at the head's last box / class convs) per level.

    ``outs``: (name, (H, W, C), format order) per output vstream. Returns [(box, cls), ...] from the
    finest level (stride 8) to the coarsest, and reg_max. Box outputs have 4*reg_max channels."""
    if any("NMS" in fmt.upper() for _, _, fmt in outs) or len(outs) < 4 or len(outs) % 2:
        raise BackendError(f"not a headless detect-head HEF: {[(n, s) for n, s, _ in outs]}")
    by_h: dict[int, list[tuple[str, int]]] = {}
    for name, shape, _ in outs:
        if len(shape) != 3:
            raise BackendError(f"expected (H, W, C) output, got {name} {shape}")
        by_h.setdefault(shape[0], []).append((name, shape[2]))
    levels, reg = [], set()
    for h in sorted(by_h, reverse=True):
        pair = by_h[h]
        box = [p for p in pair if p[1] in _BOX_CHANNELS]
        cls = [p for p in pair if p[1] not in _BOX_CHANNELS]
        if len(pair) != 2 or len(box) != 1 or len(cls) != 1:
            raise BackendError(f"cannot pair box / cls outputs at H={h}: {pair}")
        levels.append((box[0][0], cls[0][0]))
        reg.add(box[0][1] // 4)
    if len(reg) != 1:
        raise BackendError(f"inconsistent box widths across levels: {sorted(reg)}")
    return levels, reg.pop()


def headless_to_raw(
    res: dict[str, Any], levels: list[tuple[str, str]], reg_max: int, input_hw: tuple[int, int]
) -> dict[str, Any]:
    """Per-level NHWC outputs (FLOAT32, class scores already sigmoid on chip) -> YOLOV8_HEADLESS dict.

    Anchors are ordered level by level, row-major inside a level (Ultralytics make_anchors)."""
    box = [np.asarray(res[b])[0].reshape(-1, 4 * reg_max).T for b, _ in levels]
    cls = [np.asarray(res[c])[0] for _, c in levels]
    cls = [c.reshape(-1, c.shape[-1]).T for c in cls]
    return {
        "box_dfl": np.concatenate(box, axis=1)[None],
        "cls": np.concatenate(cls, axis=1)[None],
        "input_hw": input_hw,
        "reg_max": reg_max,
    }


class HailoBackend(Backend):
    name = "hailort"
    artifact_suffixes = (".hef",)

    def __init__(self) -> None:
        probe = self.probe()
        if not probe.ready:
            raise BackendUnavailableError(
                "HailoRT backend unavailable: "
                + "; ".join(probe.blockers)
                + ". Install the HailoRT runtime + PCIe driver for the Raspberry Pi AI Kit "
                "(see Raspberry Pi AI Kit docs) and verify with 'hailortcli fw-control identify'. "
                "No CPU fallback will be used."
            )
        self._probe = probe
        self._path: Path | None = None
        self._sha: str | None = None
        self._variant: str | None = None
        self._stack: contextlib.ExitStack | None = None
        self._pipe: Any = None
        self._vdevice: Any = None
        self._in_name = ""
        self._out_name = ""
        # headless HEF (no on-chip NMS): per level (box output, cls output), strides ascending
        self._levels: list[tuple[str, str]] = []
        self._reg_max = 0
        self._input_hw: tuple[int, int] | None = None
        self._hef_info: dict[str, str] = {}
        self._evidence: list[str] = []
        self._n_infer = 0

    @classmethod
    def probe(cls) -> BackendProbe:
        details: dict[str, str] = {}
        blockers: list[str] = []
        version = None
        try:
            import hailo_platform

            version = str(getattr(hailo_platform, "__version__", "unknown"))
        except ImportError:
            blockers.append("python module 'hailo_platform' (HailoRT) not importable")
        cli = run_cmd(["hailortcli", "--version"])
        if cli:
            details["hailortcli_version"] = cli
        ident = run_cmd(["hailortcli", "fw-control", "identify"])
        if ident:
            details["fw_identify"] = ident.replace("\x00", "").replace("\n", " | ")
        device_found = Path("/dev/hailo0").exists()
        if not device_found:
            blockers.append("no Hailo PCIe device node (/dev/hailo0)")
        return BackendProbe(
            backend=cls.name,
            sdk_found=version is not None,
            sdk_version=version,
            device_found=device_found,
            details=details,
            blockers=blockers,
        )

    def load_artifact(self, path: Path, model_variant: str) -> None:
        from hailo_platform import (
            HEF,
            ConfigureParams,
            FormatType,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
        )

        self.close()
        self._sha = self._check_artifact(path)
        self._path, self._variant = path, model_variant
        hef = HEF(str(path))
        in_infos, out_infos = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
        if len(in_infos) != 1:
            raise BackendError(f"expected 1 input vstream, got {len(in_infos)}")
        shape = tuple(int(d) for d in in_infos[0].shape)
        if len(shape) != 3 or shape[2] != 3:
            raise BackendError(f"expected NHWC (H, W, 3) input, got {shape}")
        self._input_hw = (shape[0], shape[1])
        self._in_name = in_infos[0].name
        out_fmt = str(out_infos[0].format.order)
        self._levels, self._reg_max = [], 0
        if len(out_infos) == 1 and "NMS" in out_fmt.upper():
            self._out_name = out_infos[0].name
        else:
            self._levels, self._reg_max = headless_levels(
                [(o.name, tuple(int(d) for d in o.shape), str(o.format.order)) for o in out_infos]
            )
            self._out_name = ",".join(n for lv in self._levels for n in lv)
            out_fmt = f"headless ({len(self._levels)} levels, reg_max {self._reg_max}, host decode)"

        stack = contextlib.ExitStack()
        self._vdevice = _SharedVDevice.acquire()
        stack.callback(_SharedVDevice.release)
        try:
            cfg = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
            ng = self._vdevice.configure(hef, cfg)[0]
            in_p = InputVStreamParams.make(ng, format_type=FormatType.UINT8)
            out_p = OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
            # the model scheduler activates network groups itself (no explicit ng.activate)
            self._pipe = stack.enter_context(InferVStreams(ng, in_p, out_p))
        except Exception:
            stack.close()
            raise
        self._stack = stack
        phys = [str(d) for d in self._vdevice.get_physical_devices_ids()]
        self._hef_info = {
            "network_group": str(hef.get_network_group_names()),
            "input": f"{self._in_name} UINT8 NHWC{shape}",
            "output": f"{self._out_name} {out_fmt}",
        }
        self._evidence = [
            f"hailort_version={self._probe.sdk_version}",
            f"fw_identify={self._probe.details.get('fw_identify', 'n/a')}",
            f"network_group_configured_on={phys} (model scheduler: round robin)",
            f"hef_vstreams={self._hef_info}",
            "host_ops=YOLOV8-Post-Process (decode+NMS) runs on host CPU inside HailoRT"
            if not self._levels
            else "host_ops=DFL/box decode + NMS run on the host CPU (dysod postprocess)",
        ]

    @property
    def input_hw(self) -> tuple[int, int]:
        if self._input_hw is None:
            raise ArtifactMissingError("call load_artifact() first")
        return self._input_hw

    def prepare_input(self, letterboxed: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(letterboxed[None], dtype=np.uint8)  # (1, H, W, 3) UINT8

    def infer(self, input_tensor: np.ndarray) -> object:
        if self._pipe is None:
            raise ArtifactMissingError("call load_artifact() first")
        res = self._pipe.infer({self._in_name: input_tensor})
        self._n_infer += 1
        if self._levels:
            return headless_to_raw(res, self._levels, self._reg_max, self.input_hw)
        return nms_by_class_to_decoded(res[self._out_name][0], self.input_hw)

    def chip_temperature_c(self) -> float | None:
        if self._vdevice is None:
            return None
        try:
            dev = self._vdevice.get_physical_devices()[0]
            return float(dev.control.get_chip_temperature().ts0_temperature)
        except Exception:
            return None

    def metadata(self) -> BackendMetadata:
        return BackendMetadata(
            backend=self.name,
            device="hailo",
            sdk_version=self._probe.sdk_version,
            artifact_path=str(self._path) if self._path else None,
            artifact_sha256=self._sha,
            model_variant=self._variant,
            quantization="int8 (Hailo compiled HEF)",
            input_shapes={self._in_name: [1, *self.input_hw, 3]} if self._input_hw else {},
            output_layout=OutputLayout.YOLOV8_HEADLESS
            if self._levels
            else OutputLayout.DECODED_XYXY,
            accelerator_status=self.is_accelerator_active(),
            accelerator_evidence=[*self._evidence, f"successful_device_inferences={self._n_infer}"],
        )

    def is_accelerator_active(self) -> AcceleratorStatus:
        # HEF graphs have no CPU fallback: a configured+activated network group that returned
        # results is native evidence. Host-side ops are listed in the evidence.
        if self._pipe is not None and self._n_infer > 0:
            return AcceleratorStatus.VERIFIED_ACTIVE
        return AcceleratorStatus.NOT_VERIFIED

    def close(self) -> None:
        if self._stack is not None:
            self._stack.close()
        self._stack, self._pipe, self._vdevice = None, None, None
