#!/usr/bin/env python3
"""Tile a frozen manifest split into an Ultralytics YOLO dataset (large-image datasets).

Tiles of ``--tile`` px with ``--overlap`` px overlap cover each image (last tile aligned to the
border). A box is assigned to a tile when its centre lies inside it and is clipped to the tile;
clipped boxes keeping < ``--min-visible`` of their area are dropped. Ignore boxes are dropped
(Ultralytics has no ignore regions). Tiles are written as JPEG; ``tiles.jsonl`` maps every tile
back to its source image and offset so tile-level predictions can be merged later. With
``--manifest-out`` a frozen tile-level manifest (one record per tile, ignore boxes kept and clipped by
the same rule) is written for the DySOD evaluator, so tile AP uses the same code as VisDrone.
Stdlib + Pillow only (runs in any training env).

  python scripts/data/make_tiled_yolo.py --manifest-dir data/manifests/soda-a --splits train val test \
      --tile 800 --overlap 200 --old-root /mnt/e/dysod_data --new-root /data --out /data/soda_a_tiles
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = tile - overlap
    out = list(range(0, length - tile + 1, step))
    if out[-1] + tile < length:
        out.append(length - tile)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest-dir", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--class-names", required=True, help="comma list in class-id order")
    ap.add_argument("--tile", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--min-visible", type=float, default=0.5)
    ap.add_argument("--old-root", default="")
    ap.add_argument("--new-root", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--empty-keep",
        default="",
        help="split:fraction of tiles without objects to keep, e.g. train:0.1 (others keep all)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest-out", type=Path, help="write a tile-level DySOD manifest here")
    a = ap.parse_args()

    names = a.class_names.split(",")
    keep_empty = {k: float(v) for k, v in (x.split(":") for x in a.empty_keep.split(",") if x)}
    rng = random.Random(a.seed)
    summary: dict[str, dict[str, int]] = {}
    man_splits: dict[str, dict[str, object]] = {}
    if a.manifest_out:
        a.manifest_out.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        man = (a.manifest_out / f"{split}.jsonl").open("w") if a.manifest_out else None
        idir, ldir = a.out / "images" / split, a.out / "labels" / split
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        n_img = n_tile = n_box = n_drop = n_empty_skipped = 0
        with (a.out / f"tiles_{split}.jsonl").open("w") as index:
            for line in (a.manifest_dir / f"{split}.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                src = rec["path"].replace(a.old_root, a.new_root, 1) if a.old_root else rec["path"]
                im = Image.open(src).convert("RGB")
                w, h = im.size
                if (h, w) != tuple(rec["original_hw"]):
                    raise SystemExit(f"{src}: size {(h, w)} != manifest {rec['original_hw']}")
                for y0 in starts(h, a.tile, a.overlap):
                    for x0 in starts(w, a.tile, a.overlap):
                        tw, th = min(a.tile, w - x0), min(a.tile, h - y0)
                        rows, tile_boxes = [], []
                        for b in rec["annotations"]:
                            x1, y1, x2, y2 = b["xyxy"]
                            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                            if not (x0 <= cx < x0 + tw and y0 <= cy < y0 + th):
                                continue
                            cx1, cy1 = max(x1, x0) - x0, max(y1, y0) - y0
                            cx2, cy2 = min(x2, x0 + tw) - x0, min(y2, y0 + th) - y0
                            if (cx2 - cx1) * (cy2 - cy1) < a.min_visible * (x2 - x1) * (y2 - y1):
                                n_drop += not b["ignore"]
                                continue
                            tile_boxes.append({**b, "xyxy": [cx1, cy1, cx2, cy2]})
                            if b["ignore"]:
                                continue
                            if not 0 <= b["class_id"] < len(names):
                                raise SystemExit(f"class {b['class_id']} out of range")
                            rows.append(
                                f"{b['class_id']} {(cx1 + cx2) / 2 / tw:.6f} {(cy1 + cy2) / 2 / th:.6f} "
                                f"{(cx2 - cx1) / tw:.6f} {(cy2 - cy1) / th:.6f}"
                            )
                        if not rows and rng.random() >= keep_empty.get(split, 1.0):
                            n_empty_skipped += 1
                            continue
                        stem = f"{rec['image_id'].replace('/', '_')}__{x0}_{y0}"
                        im.crop((x0, y0, x0 + tw, y0 + th)).save(idir / f"{stem}.jpg", quality=95)
                        (ldir / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                        index.write(json.dumps({"tile": stem, "image_id": rec["image_id"],
                                                "x0": x0, "y0": y0, "w": tw, "h": th}) + "\n")  # fmt: skip
                        if man:
                            man.write(json.dumps({
                                "schema_version": rec.get("schema_version", "1.1"), "image_id": stem,
                                "path": str((idir / f"{stem}.jpg").resolve()), "original_hw": [th, tw],
                                "split": split, "annotations": tile_boxes,
                                "group_id": rec.get("group_id")}) + "\n")  # fmt: skip
                        n_tile, n_box = n_tile + 1, n_box + len(rows)
                n_img += 1
        if man:
            man.close()
            f = a.manifest_out / f"{split}.jsonl"
            man_splits[split] = {"file": f.name, "n_images": n_tile, "n_boxes": n_box,
                                 "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}  # fmt: skip
        summary[split] = {
            "images": n_img,
            "tiles": n_tile,
            "boxes": n_box,
            "dropped_clipped": n_drop,
            "empty_tiles_skipped": n_empty_skipped,
        }
    lines = [f"path: {a.out.resolve()}"] + [f"{s}: images/{s}" for s in a.splits]
    lines += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (a.out / "data.yaml").write_text("\n".join(lines) + "\n")
    meta = {"tile": a.tile, "overlap": a.overlap, "min_visible": a.min_visible,
            "empty_keep": keep_empty, "seed": a.seed}  # fmt: skip
    (a.out / "summary.json").write_text(json.dumps({**meta, **summary}, indent=2))
    if a.manifest_out:
        src_summary = json.loads((a.manifest_dir / "manifest_summary.json").read_text())
        (a.manifest_out / "manifest_summary.json").write_text(json.dumps({
            "dataset": f"{src_summary.get('dataset', a.manifest_dir.name)}-tiles{a.tile}",
            "source_manifest_dir": str(a.manifest_dir), "classes": names, **meta,
            "cross_split_groups_policy": src_summary.get("cross_split_groups_policy"),
            "splits": man_splits}, indent=2))  # fmt: skip
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
