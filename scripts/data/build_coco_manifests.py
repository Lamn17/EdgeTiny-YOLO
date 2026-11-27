#!/usr/bin/env python3
"""Frozen manifests (ImageRecord JSONL + SHA256 summary) for a COCO-format dataset.

Writes two manifest directories:
* ``<out>/<name>-official``: the dataset's own train / val split, unchanged (for comparability;
  cross-split groups are recorded, not fixed).
* ``<out>/<name>``: a group-disjoint re-split of all labelled images into train / val / test
  (``--fractions``, ``--seed``) with ``check_split_integrity`` enforcing no group leakage.

Category ``--ignore-category`` boxes become ignore regions; other categories are remapped to
0..K-1 in id order. Groups (sequence / burst) come from ``--grouping``:
* ``seadronessee``: video file name; stills: drone + folder + 50-frame block of the image number.

  python scripts/data/build_coco_manifests.py --name seadronessee-odv2 --grouping seadronessee \
      --images-root /mnt/e/dysod_data/seadronessee_odv2/images \
      --ann train=/mnt/e/.../instances_train.json --ann val=/mnt/e/.../instances_val.json \
      --ignore-category 0 --out data/manifests
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from dataio.manifest import (
    ProtocolViolation,
    check_split_integrity,
    group_overlaps,
    split_by_groups,
)
from record_io import sha256_file, sha256_json, write_jsonl
from records import Box, ImageRecord


def group_seadronessee(im: dict) -> str:  # type: ignore[type-arg]
    src = im.get("source") or {}
    if src.get("video"):
        return f"video:{src['video']}"
    num = int((re.findall(r"\d+", str(src.get("image_name", ""))) or ["0"])[-1])
    return f"still:{src.get('drone')}:{src.get('folder_name')}:{num // 50}"


GROUPING = {"seadronessee": group_seadronessee}


def load_split(
    ann: Path, images_root: Path, split_dir: str, ignore_cat: int | None, grouping: str
) -> tuple[list[ImageRecord], list[str]]:
    d = json.loads(ann.read_text())
    cats = sorted(c["id"] for c in d["categories"] if c["id"] != ignore_cat)
    remap = {c: i for i, c in enumerate(cats)}
    names = {c["id"]: c["name"] for c in d["categories"]}
    by_img: dict[int, list[dict]] = {}  # type: ignore[type-arg]
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    recs = []
    for im in d["images"]:
        boxes = []
        for k, a in enumerate(by_img.get(im["id"], [])):
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            ign = a["category_id"] == ignore_cat or bool(a.get("iscrowd"))
            boxes.append(
                Box(
                    xyxy=(float(x), float(y), float(x + w), float(y + h)),
                    class_id=0 if ign else remap[a["category_id"]],
                    instance_id=f"{im['file_name']}#{k}",
                    ignore=ign,
                )
            )
        path = images_root / split_dir / im["file_name"]
        if not path.is_file():
            raise ProtocolViolation(f"missing image {path}")
        recs.append(
            ImageRecord(
                image_id=f"{split_dir}/{Path(im['file_name']).stem}",
                path=path,
                original_hw=(int(im["height"]), int(im["width"])),
                split="train",  # placeholder, set by the writer
                annotations=boxes,
                group_id=GROUPING[grouping](im),
                sha256=sha256_file(path),
            )
        )
    return recs, [names[c] for c in cats]


def write(out_dir: Path, name: str, records: dict[str, list[ImageRecord]], extra: dict) -> dict:  # type: ignore[type-arg]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "dataset": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
        "splits": {},
        "cross_split_groups": group_overlaps(records),
    }
    for split, recs in records.items():
        path = out_dir / f"{split}.jsonl"
        if path.exists():
            raise ProtocolViolation(f"manifest {path} already exists; manifests are immutable")
        recs = [r.model_copy(update={"split": split}) for r in recs]
        write_jsonl(path, recs)
        summary["splits"][split] = {  # type: ignore[index]
            "file": path.name,
            "n_images": len(recs),
            "n_boxes": sum(len(r.annotations) for r in recs),
            "n_groups": len({r.group_id for r in recs}),
            "sha256": sha256_file(path),
        }
    summary["manifest_checksum"] = sha256_json(summary["splits"])
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--name", required=True)
    ap.add_argument("--grouping", required=True, choices=sorted(GROUPING))
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--ann", action="append", required=True, help="split=path/to/coco.json")
    ap.add_argument("--ignore-category", type=int)
    ap.add_argument("--fractions", default="train:0.7,val:0.1,test:0.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    official: dict[str, list[ImageRecord]] = {}
    classes: list[str] | None = None
    for spec in a.ann:
        split, path = spec.split("=", 1)
        recs, cls = load_split(Path(path), a.images_root, split, a.ignore_category, a.grouping)
        if classes is not None and cls != classes:
            raise ProtocolViolation(f"class lists differ between splits: {classes} vs {cls}")
        classes, official[split] = cls, recs
    extra = {"classes": classes, "grouping": a.grouping, "ignore_category": a.ignore_category}
    s_off = write(
        a.out / f"{a.name}-official",
        a.name + "-official",
        official,
        {**extra, "cross_split_groups_policy": "report (official split, NOT group-disjoint)"},
    )
    fr = {k: float(v) for k, v in (x.split(":") for x in a.fractions.split(","))}
    parts = split_by_groups([r for rs in official.values() for r in rs], fr, a.seed)
    parts = {k: [r.model_copy(update={"split": k}) for r in v] for k, v in parts.items()}
    problems = check_split_integrity(parts, require_groups=True)
    if problems:
        raise ProtocolViolation("re-split integrity check failed:\n  " + "\n  ".join(problems))
    s_new = write(
        a.out / a.name,
        a.name,
        parts,
        {
            **extra,
            "cross_split_groups_policy": "error (group-disjoint re-split)",
            "fractions": fr,
            "seed": a.seed,
        },  # fmt: skip
    )
    print(json.dumps({"official": s_off["splits"], "resplit": s_new["splits"],
                      "official_cross_split_groups": len(s_off["cross_split_groups"])}, indent=2))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
