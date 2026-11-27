"""``dysod`` command line interface.

Exit codes:
  0 OK | 1 invalid config/usage | 2 hardware/SDK unavailable | 3 artifact missing
  4 backend not validated | 5 protocol violation
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # installed distribution name stays "dysod"
    __version__ = importlib.metadata.version("dysod")
except importlib.metadata.PackageNotFoundError:  # running from a source checkout
    __version__ = "0.1.0"


EXIT_OK, EXIT_CONFIG, EXIT_HW, EXIT_ARTIFACT, EXIT_NOT_VALIDATED, EXIT_PROTOCOL = 0, 1, 2, 3, 4, 5
DEVICES = ("jetson", "hailo", "qualcomm", "reference")


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _err(msg: str, code: int) -> int:
    print(f"ERROR: {msg}", file=sys.stderr)
    return code


# ----------------------------------------------------------------------------------- env-check
def _os_info() -> dict[str, str]:
    from backends.adapter import read_text

    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "dysod": __version__,
    }
    osr = read_text("/etc/os-release")
    if osr:
        for line in osr.splitlines():
            if line.startswith("PRETTY_NAME="):
                info["os_release"] = line.split("=", 1)[1].strip('"')
    model = read_text("/proc/device-tree/model")
    if model:
        info["board_model"] = model.strip("\x00")
    return info


def cmd_env_check(a: argparse.Namespace) -> int:
    from backends import backend_class
    from configuration import ConfigError, load_device
    from record_io import sha256_file

    try:
        dev = load_device(Path(a.config))
    except (ConfigError, ValueError) as e:
        return _err(f"invalid device config {a.config}: {e}", EXIT_CONFIG)
    if dev.device != a.device:
        return _err(f"--device {a.device} does not match config device {dev.device!r}", EXIT_CONFIG)
    report: dict[str, Any] = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": dev.device,
        "backend": dev.backend,
        "host": _os_info(),
        "config": {
            "path": str(a.config),
            "expected_sdk_version": dev.expected_sdk_version,
            "power_mode": dev.power_mode,
            "precision": dev.precision,
        },
    }
    if a.dry_run:
        report["dry_run"] = True
        report["would_check"] = [
            "SDK import / CLI tools",
            "device nodes",
            "firmware identity",
            f"artifacts: {sorted(dev.artifacts)}",
        ]
        _print(report)
        return EXIT_OK
    probe = backend_class(dev.device).probe()
    report["probe"] = probe.model_dump()
    arts = {}
    for variant, p in sorted(dev.artifacts.items()):
        arts[variant] = {
            "path": str(p),
            "exists": p.is_file(),
            "sha256": sha256_file(p) if p.is_file() else None,
        }
    report["artifacts"] = arts
    report["accelerator_proof"] = (
        "not_applicable (CPU reference, NOT an accelerator)"
        if dev.device == "reference"
        else "not_collected: accelerator execution is verified per run by `dysod baseline`"
    )
    code = EXIT_OK
    if not probe.ready:
        code = EXIT_HW
    elif not arts or not all(v["exists"] for v in arts.values()):
        code = EXIT_ARTIFACT
    report["status"] = {
        EXIT_OK: "ready",
        EXIT_HW: "hardware_or_sdk_unavailable",
        EXIT_ARTIFACT: "artifact_missing",
    }[code]
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(report, indent=2, default=str))
    _print(report)
    if code == EXIT_HW:
        print("BLOCKERS: " + "; ".join(probe.blockers), file=sys.stderr)
    return code


def cmd_manifest(a: argparse.Namespace) -> int:
    from configuration import load_dataset
    from dataio.manifest import ProtocolViolation, build_manifests

    try:
        cfg = load_dataset(Path(a.config))
    except ValueError as e:
        return _err(str(e), EXIT_CONFIG)
    if a.dry_run:
        _print(
            {
                "dry_run": True,
                "dataset": cfg.name,
                "root": str(cfg.root),
                "manifest_dir": str(cfg.manifest_dir),
            }
        )
        return EXIT_OK
    try:
        summary = build_manifests(cfg)
    except FileNotFoundError as e:
        return _err(str(e), EXIT_CONFIG)
    except ProtocolViolation as e:
        return _err(str(e), EXIT_PROTOCOL)
    _print(summary)
    return EXIT_OK


def cmd_test_protocol(a: argparse.Namespace) -> int:
    from configuration import load_dataset, load_experiment
    from dataio.manifest import SPLITS, ProtocolViolation, check_split_integrity, load_manifest

    try:
        exp = load_experiment(Path(a.config))
        ds = load_dataset(exp.dataset_config)
    except ValueError as e:
        return _err(str(e), EXIT_CONFIG)
    if a.dry_run:
        _print({"dry_run": True, "experiment": exp.name, "dataset": ds.name})
        return EXIT_OK
    try:
        recs: dict[str, Any] = {
            s: load_manifest(ds.manifest_dir, s) for s in SPLITS if s in ds.splits
        }
    except ProtocolViolation as e:
        return _err(str(e), EXIT_PROTOCOL)
    problems = check_split_integrity(
        recs,
        require_groups=ds.group_id_regex is not None,
        allow_group_overlap=ds.cross_split_groups == "report",
    )
    missing = [s for s in SPLITS if s not in recs]
    if missing:
        problems.append(f"missing splits: {missing}")
    warnings = [] if ds.license_checked_by_owner else ["dataset license not confirmed by owner"]
    _print(
        {
            "experiment": exp.name,
            "dataset": ds.name,
            "n_images": {k: len(v) for k, v in recs.items()},
            "violations": problems,
            "warnings": warnings,
        }
    )
    return EXIT_PROTOCOL if problems else EXIT_OK


def cmd_split_train(a: argparse.Namespace) -> int:
    from configuration import load_dataset
    from dataio.manifest import ProtocolViolation, load_manifest, split_by_groups, write_subsets

    try:
        ds = load_dataset(Path(a.config))
        fr = {k: float(v) for k, v in (kv.split(":") for kv in a.fractions.split(","))}
        recs = load_manifest(ds.manifest_dir, a.split)
        subsets = split_by_groups(recs, fr, a.seed)
    except (ValueError, ProtocolViolation) as e:
        return _err(str(e), EXIT_PROTOCOL if isinstance(e, ProtocolViolation) else EXIT_CONFIG)
    if a.dry_run:
        _print({"dry_run": True, **{k: len(v) for k, v in subsets.items()}})
        return EXIT_OK
    try:
        summary = write_subsets(ds.manifest_dir, a.split, subsets, a.seed)
    except ProtocolViolation as e:
        return _err(str(e), EXIT_PROTOCOL)
    subs: dict[str, dict[str, Any]] = summary["subsets"]  # type: ignore[assignment]
    _print({k: {kk: vv for kk, vv in v.items() if kk != "groups"} for k, v in subs.items()})
    return EXIT_OK


# ------------------------------------------------------------------------ device inference
def _open_device(a: argparse.Namespace) -> tuple[Any, Any, Any, Any] | int:
    """Load experiment + device config and open the device's only backend (no CPU fallback)."""
    from backends import ArtifactMissingError, BackendUnavailableError, NotValidatedError
    from backends import backend_class as bc
    from configuration import load_device, load_experiment
    from evaluation.baseline_runner import open_backend

    try:
        exp = load_experiment(Path(a.config))
        dev = load_device(Path(a.device_config))
    except (ValueError, FileNotFoundError) as e:
        return _err(str(e), EXIT_CONFIG)
    if dev.device != a.device:
        return _err(f"--device {a.device} does not match device config {dev.device!r}", EXIT_CONFIG)
    probe = bc(dev.device).probe()
    if not probe.ready:
        return _err(
            f"device {a.device!r} unavailable: {'; '.join(probe.blockers)}. "
            "Refusing to substitute the CPU reference backend.",
            EXIT_HW,
        )
    if a.dry_run:
        _print(
            {"dry_run": True, "device": dev.device, "artifact": str(dev.artifacts.get(a.variant))}
        )
        return EXIT_OK
    try:
        be = open_backend(dev, a.variant, exp.model.num_classes)
    except (ArtifactMissingError, KeyError) as e:
        return _err(str(e), EXIT_ARTIFACT)
    except BackendUnavailableError as e:
        return _err(str(e), EXIT_HW)
    except NotValidatedError as e:
        return _err(
            f"{e} (device inference not implemented/validated for this backend yet)",
            EXIT_NOT_VALIDATED,
        )
    return exp, dev, be, probe


def _run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def cmd_baseline(a: argparse.Namespace) -> int:
    from evaluation.baseline_runner import (
        list_images,
        run_baseline,
        summarize_stage_times,
        write_run_manifest,
    )
    from record_io import write_jsonl

    opened = _open_device(a)
    if isinstance(opened, int):
        return opened
    exp, dev, be, probe = opened
    try:
        images = list_images(Path(a.images))
        preds, stages = run_baseline(be, images, exp, device_backend=f"{dev.device}:{dev.backend}")
        run_id = a.run_id or _run_id(f"baseline_{dev.device}")
        out = Path(a.results_dir or exp.results_dir)
        write_jsonl(out / "predictions" / f"{run_id}.jsonl", preds)
        md = be.metadata()
        write_run_manifest(
            out / "runs" / f"{run_id}.json",
            run_id=run_id,
            command="baseline",
            exp=exp,
            dev=dev,
            backend=be,
            probe_details=probe.details,
            extra={
                "images": [p.name for p in images],
                "stage_ms_median": summarize_stage_times(stages),
            },
        )
    finally:
        be.close()
    _print(
        {
            "run_id": run_id,
            "n_images": len(images),
            "n_predictions": len(preds),
            "accelerator_status": md.accelerator_status.value,
            "stage_ms_median": summarize_stage_times(stages),
        }
    )
    return EXIT_OK


def cmd_eval_yolo(a: argparse.Namespace) -> int:
    from dataio.annotations import load_yolo_labels
    from dataio.image_io import image_hw
    from evaluation.baseline_runner import list_images
    from evaluation.coco_ap import evaluate
    from record_io import read_jsonl
    from records import Prediction

    imgs = list_images(Path(a.images))
    gts = {p.stem: load_yolo_labels(Path(a.labels) / f"{p.stem}.txt", image_hw(p)) for p in imgs}
    preds = [p for p in read_jsonl(Path(a.predictions), Prediction) if p.image_id in gts]
    rep: dict[str, Any] = {
        "predictions": a.predictions,
        "n_images": len(gts),
        "protocol": "COCO-style (repo matching policy, 101-pt), not pycocotools",
    }
    rep["all"] = evaluate(preds, gts)
    rep["small"] = evaluate(preds, gts, area_range=(0, 32**2))
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(rep, indent=2))
    _print(rep)
    return EXIT_OK


# ------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dysod", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", action="version", version=f"dysod {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Any, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--dry-run", action="store_true", help="validate inputs, do not execute")
        sp.set_defaults(fn=fn)
        return sp

    sp = add(
        "env-check",
        cmd_env_check,
        "report SDK/runtime, device, artifacts, accelerator proof status",
    )
    sp.add_argument("--device", required=True, choices=DEVICES)
    sp.add_argument("--config", required=True, help="device config")
    sp.add_argument("--output", help="also write the JSON report here")

    sp = add("manifest", cmd_manifest, "build immutable split manifests with SHA256")
    sp.add_argument("--config", required=True, help="dataset config")

    sp = add("test-protocol", cmd_test_protocol, "verify manifests, checksums and split leakage")
    sp.add_argument("--config", required=True, help="experiment config")

    sp = add(
        "split-train",
        cmd_split_train,
        "group-disjoint sub-split of a split (e.g. train -> detector)",
    )
    sp.add_argument("--config", required=True, help="dataset config")
    sp.add_argument("--split", default="train", choices=("train", "val", "test"))
    sp.add_argument("--fractions", default="detector:0.7,policy:0.3")
    sp.add_argument("--seed", type=int, default=0)

    sp = add(
        "baseline", cmd_baseline, "full-frame inference on a device -> predictions + stage timings"
    )
    sp.add_argument("--device", required=True, choices=DEVICES)
    sp.add_argument("--config", required=True, help="experiment config")
    sp.add_argument("--device-config", required=True)
    sp.add_argument("--variant", default="base_640")
    sp.add_argument("--images", required=True, help="image file or directory")
    sp.add_argument("--run-id")
    sp.add_argument("--results-dir")

    sp = add(
        "eval-yolo", cmd_eval_yolo, "COCO-style AP/AR of a prediction file vs YOLO-format labels"
    )
    sp.add_argument("--predictions", required=True)
    sp.add_argument("--images", required=True)
    sp.add_argument("--labels", required=True)
    sp.add_argument("--output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
