"""Baseline inference runner, backend factory and run manifests."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backends import Backend, backend_class
from configuration import DeviceConfig, ExperimentConfig, config_hash
from dataio.image_io import IMAGE_SUFFIXES, load_image
from detection.frame_inference import run_detector, to_predictions
from records import Prediction


def open_backend(dev: DeviceConfig, variant: str, num_classes: int) -> Backend:
    """Instantiate the device's ONLY backend and load a compiled artifact (no fallback)."""
    if variant not in dev.artifacts:
        raise KeyError(f"device config has no artifact for variant {variant!r}")
    cls = backend_class(dev.device)
    be: Backend = cls()
    be.load_artifact(dev.artifacts[variant], variant)
    return be


def list_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no images in {path}")
    return files


def run_baseline(
    backend: Backend, images: list[Path], exp: ExperimentConfig, device_backend: str
) -> tuple[list[Prediction], dict[str, dict[str, float | None]]]:
    preds: list[Prediction] = []
    stage_times: dict[str, dict[str, float | None]] = {}
    for p in images:
        img = load_image(p)
        r = run_detector(backend, img, exp.model)
        preds += to_predictions(p.stem, r.dets, device_backend)
        stage_times[p.stem] = r.timer.measured()
    return preds, stage_times


def _git_commit() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def write_run_manifest(
    path: Path,
    *,
    run_id: str,
    command: str,
    exp: ExperimentConfig,
    dev: DeviceConfig,
    backend: Backend,
    probe_details: dict[str, str],
    extra: dict[str, object] | None = None,
) -> None:
    md = backend.metadata()
    manifest = {
        "run_id": run_id,
        "command": command,
        "utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "experiment_config_hash": config_hash(exp),
        "device_config_hash": config_hash(dev),
        "device": dev.device,
        "host": f"{platform.platform()} py{platform.python_version()}",
        "backend_metadata": md.model_dump(mode="json"),
        "probe_details": probe_details,
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str))


def summarize_stage_times(
    stage_times: dict[str, dict[str, float | None]],
) -> dict[str, float | None]:
    keys = {k for v in stage_times.values() for k in v}
    out: dict[str, float | None] = {}
    for k in sorted(keys):
        vals = [v[k] for v in stage_times.values() if v.get(k) is not None]
        out[k] = float(np.median(vals)) if vals else None  # type: ignore[arg-type]
    return out
