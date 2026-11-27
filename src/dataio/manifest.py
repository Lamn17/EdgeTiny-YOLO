"""Immutable split manifests with SHA256 checksums and leakage checks."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from configuration import DatasetConfig
from dataio.image_io import scan_visdrone_split
from record_io import read_jsonl, sha256_file, sha256_json, write_jsonl
from records import ImageRecord, Split

SPLITS: tuple[Split, ...] = ("train", "val", "test")


class ProtocolViolation(ValueError):
    pass


def group_overlaps(records: dict[str, list[ImageRecord]]) -> dict[str, list[str]]:
    """group_id -> sorted list of splits, for groups present in more than one split."""
    gs: dict[str, set[str]] = defaultdict(set)
    for split, recs in records.items():
        for r in recs:
            if r.group_id is not None:
                gs[r.group_id].add(split)
    return {g: sorted(s) for g, s in sorted(gs.items()) if len(s) > 1}


def check_split_integrity(
    records: dict[str, list[ImageRecord]],
    *,
    require_groups: bool,
    allow_group_overlap: bool = False,
) -> list[str]:
    """Return a list of violations (empty = OK): duplicate ids, split mislabels, group leakage."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    group_splits: dict[str, set[str]] = defaultdict(set)
    for split, recs in records.items():
        if not recs:
            problems.append(f"split {split!r} is empty")
        for r in recs:
            if r.split != split:
                problems.append(f"{r.image_id}: record split {r.split!r} listed under {split!r}")
            if r.image_id in seen:
                problems.append(f"{r.image_id}: appears in both {seen[r.image_id]!r} and {split!r}")
            seen[r.image_id] = split
            if r.group_id is None:
                if require_groups:
                    problems.append(
                        f"{r.image_id}: missing group_id (sequence/camera) for grouping"
                    )
            else:
                group_splits[r.group_id].add(split)
    for g, ss in sorted(group_splits.items()):
        if len(ss) > 1 and not allow_group_overlap:
            problems.append(f"group {g!r} leaks across splits {sorted(ss)}")
    return problems


def build_manifests(cfg: DatasetConfig, out_dir: Path | None = None) -> dict[str, object]:
    out_dir = out_dir or cfg.manifest_dir
    records: dict[str, list[ImageRecord]] = {}
    for split in SPLITS:
        if split not in cfg.splits:
            continue
        recs = scan_visdrone_split(cfg, split)
        for r in recs:
            r.sha256 = sha256_file(r.path)
        records[split] = recs
    problems = check_split_integrity(
        records,
        require_groups=cfg.group_id_regex is not None,
        allow_group_overlap=cfg.cross_split_groups == "report",
    )
    if problems:
        raise ProtocolViolation("split integrity check failed:\n  " + "\n  ".join(problems))
    summary: dict[str, object] = {
        "dataset": cfg.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "license_checked_by_owner": cfg.license_checked_by_owner,
        "splits": {},
        "cross_split_groups_policy": cfg.cross_split_groups,
        "cross_split_groups": group_overlaps(records),
    }
    for name, recs in records.items():
        path = out_dir / f"{name}.jsonl"
        if path.exists():
            raise ProtocolViolation(f"manifest {path} already exists; manifests are immutable")
        write_jsonl(path, recs)
        summary["splits"][name] = {  # type: ignore[index]
            "file": path.name,
            "n_images": len(recs),
            "n_boxes": sum(len(r.annotations) for r in recs),
            "sha256": sha256_file(path),
        }
    summary["manifest_checksum"] = sha256_json(summary["splits"])
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_manifest(manifest_dir: Path, split: Split, *, verify: bool = True) -> list[ImageRecord]:
    summary_path = manifest_dir / "manifest_summary.json"
    path = manifest_dir / f"{split}.jsonl"
    if not path.is_file() or not summary_path.is_file():
        raise ProtocolViolation(f"missing manifest for split {split!r} in {manifest_dir}")
    if verify:
        summary = json.loads(summary_path.read_text())
        expected = summary["splits"][split]["sha256"]
        if sha256_file(path) != expected:
            raise ProtocolViolation(f"manifest {path} checksum mismatch: file was modified")
    recs = read_jsonl(path, ImageRecord)
    if any(r.split != split for r in recs):
        raise ProtocolViolation(f"manifest {path} contains records from another split")
    return recs


def split_by_groups(
    records: list[ImageRecord], fractions: dict[str, float], seed: int
) -> dict[str, list[ImageRecord]]:
    """Partition records into group-disjoint subsets with image counts close to ``fractions``.

    Groups are shuffled with ``seed`` then assigned greedily to the subset with the largest
    remaining deficit, so no group (scene/sequence) is shared between subsets.
    """
    import random

    if abs(sum(fractions.values()) - 1.0) > 1e-6 or any(f <= 0 for f in fractions.values()):
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions}")
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        if r.group_id is None:
            raise ProtocolViolation(f"{r.image_id}: group_id required for group-disjoint split")
        groups[r.group_id].append(r)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))  # big groups first (stable w.r.t. shuffle)
    total = len(records)
    out: dict[str, list[ImageRecord]] = {k: [] for k in fractions}
    for g in order:
        name = max(fractions, key=lambda k: fractions[k] * total - len(out[k]))
        out[name].extend(groups[g])
    for k in out:
        out[k].sort(key=lambda r: r.image_id)
    return out


def write_subsets(
    manifest_dir: Path, split: Split, subsets: dict[str, list[ImageRecord]], seed: int
) -> dict[str, object]:
    summary: dict[str, object] = {"source_split": split, "seed": seed, "subsets": {}}
    gsets = {k: {r.group_id for r in v} for k, v in subsets.items()}
    names = sorted(gsets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if gsets[a] & gsets[b]:
                raise ProtocolViolation(f"subsets {a} and {b} share groups")
    for name, recs in subsets.items():
        path = manifest_dir / f"{split}_{name}.jsonl"
        if path.exists():
            raise ProtocolViolation(
                f"subset manifest {path} already exists; manifests are immutable"
            )
        write_jsonl(path, recs)
        summary["subsets"][name] = {  # type: ignore[index]
            "file": path.name,
            "n_images": len(recs),
            "n_groups": len(gsets[name]),
            "groups": sorted(g for g in gsets[name] if g is not None),
            "sha256": sha256_file(path),
        }
    (manifest_dir / f"{split}_subsets_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_subset(manifest_dir: Path, split: Split, name: str) -> list[ImageRecord]:
    summary = json.loads((manifest_dir / f"{split}_subsets_summary.json").read_text())
    path = manifest_dir / f"{split}_{name}.jsonl"
    if sha256_file(path) != summary["subsets"][name]["sha256"]:
        raise ProtocolViolation(f"subset manifest {path} checksum mismatch")
    return read_jsonl(path, ImageRecord)
