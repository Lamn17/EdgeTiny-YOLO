#!/usr/bin/env python3
"""Frozen manifests for SODA-A (Cheng et al., TPAMI 2023) on its official train / val / test split.

Each image has one JSON with oriented ``poly`` boxes; they are converted to the enclosing
horizontal box (TorchGeo's horizontal option). Category ``ignore`` becomes an ignore region; the
nine real classes keep ids 0..8. Images are independent scenes (no sequence ids), so the official
split is kept and each image is its own group.

  python scripts/data/build_soda_manifests.py --root /mnt/e/dysod_data/soda_a --out data/manifests
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_coco_manifests import write  # noqa: E402

from dataio.manifest import ProtocolViolation  # noqa: E402
from record_io import sha256_file  # noqa: E402
from records import Box, ImageRecord  # noqa: E402

IGNORE_NAME = "ignore"


def load(root: Path, split: str) -> tuple[list[ImageRecord], list[str]]:
    recs, classes = [], None
    for f in sorted((root / "Annotations" / split).glob("*.json")):
        j = json.loads(f.read_text())
        cats = {c["id"]: c["name"] for c in j["categories"]}
        names = [cats[i] for i in sorted(cats) if cats[i] != IGNORE_NAME]
        if classes is None:
            classes = names
        elif names != classes:
            raise ProtocolViolation(f"{f}: category list differs")
        remap = {i: k for k, i in enumerate(i for i in sorted(cats) if cats[i] != IGNORE_NAME)}
        im = j["images"]
        h, w = int(im["height"]), int(im["width"])
        boxes = []
        for k, a in enumerate(j["annotations"]):
            xs, ys = a["poly"][0::2], a["poly"][1::2]
            x1, y1 = max(0.0, min(xs)), max(0.0, min(ys))
            x2, y2 = min(float(w), max(xs)), min(float(h), max(ys))
            if x2 <= x1 or y2 <= y1:
                continue
            ign = cats[a["category_id"]] == IGNORE_NAME
            boxes.append(
                Box(
                    xyxy=(x1, y1, x2, y2),
                    class_id=0 if ign else remap[a["category_id"]],
                    instance_id=f"{im['file_name']}#{k}",
                    ignore=ign,
                )
            )
        path = root / "Images" / im["file_name"]
        if not path.is_file():
            raise ProtocolViolation(f"missing image {path}")
        recs.append(
            ImageRecord(
                image_id=Path(im["file_name"]).stem,
                path=path,
                original_hw=(h, w),
                split=split,  # type: ignore[arg-type]
                annotations=boxes,
                group_id=Path(im["file_name"]).stem,
                sha256=sha256_file(path),
            )
        )
    return recs, classes or []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    records, classes = {}, None
    for split in ("train", "val", "test"):
        records[split], cls = load(a.root, split)
        if classes is not None and cls != classes:
            raise ProtocolViolation("class lists differ between splits")
        classes = cls
    s = write(
        a.out / "soda-a",
        "soda-a",
        records,
        {
            "classes": classes,
            "box_type": "horizontal box enclosing the oriented polygon, clipped to the image",
            "ignore_category": IGNORE_NAME,
            "cross_split_groups_policy": "error (official split; one group per image)",
        },
    )
    if s["cross_split_groups"]:
        raise ProtocolViolation("an image id appears in two official splits")
    print(json.dumps({"classes": classes, "splits": s["splits"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
