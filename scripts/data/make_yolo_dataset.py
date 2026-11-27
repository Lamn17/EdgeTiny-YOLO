#!/usr/bin/env python3
"""Build an Ultralytics YOLO dataset from frozen DySOD manifests (detector training only).

Images are symlinked (not copied) and verified against the manifest SHA256, so the training set is
exactly the frozen split. Labels come from the manifest annotations: ``ignore`` boxes (VisDrone
category 0 / score 0) are dropped because Ultralytics has no ignore-region support; category 11
was already dropped when the manifest was built. Stdlib only (runs in any training env).

  python scripts/data/make_yolo_dataset.py --manifest-dir data/manifests/visdrone2019-det \
      --splits train:train_detector val:val --old-root /mnt/e/VisDrone --new-root /data/VisDrone \
      --class-names pedestrian,people,... --out /data/visdrone_detector_yolo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest-dir", type=Path, required=True)
    ap.add_argument(
        "--splits",
        nargs="+",
        required=True,
        help="yolo_split:manifest_name, e.g. train:train_detector",
    )
    ap.add_argument("--old-root", required=True, help="path prefix stored in the manifest")
    ap.add_argument("--new-root", required=True, help="where the same images live on this machine")
    ap.add_argument("--class-names", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    names = a.class_names.split(",")
    summary: dict[str, dict[str, int]] = {}
    for spec in a.splits:
        ysplit, mname = spec.split(":")
        img_dir, lbl_dir = a.out / "images" / ysplit, a.out / "labels" / ysplit
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n_img = n_box = n_ignored = 0
        for line in (a.manifest_dir / f"{mname}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            src = Path(rec["path"].replace(a.old_root, a.new_root, 1))
            if rec.get("sha256") and sha256(src) != rec["sha256"]:
                print(f"SHA256 mismatch: {src}", file=sys.stderr)
                return 5
            h, w = rec["original_hw"]
            rows = []
            for b in rec["annotations"]:
                if b["ignore"]:
                    n_ignored += 1
                    continue
                if not 0 <= b["class_id"] < len(names):
                    print(
                        f"class {b['class_id']} out of range in {rec['image_id']}", file=sys.stderr
                    )
                    return 5
                x1, y1, x2, y2 = b["xyxy"]
                if x2 <= x1 or y2 <= y1:
                    continue
                rows.append(
                    f"{b['class_id']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                    f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                )
            dst = img_dir / src.name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(src, dst)
            (lbl_dir / f"{src.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            n_img, n_box = n_img + 1, n_box + len(rows)
        summary[ysplit] = {"images": n_img, "boxes": n_box, "ignored_dropped": n_ignored}
    yaml_lines = [f"path: {a.out.resolve()}"] + [
        f"{s.split(':')[0]}: images/{s.split(':')[0]}" for s in a.splits
    ]
    yaml_lines += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (a.out / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
    (a.out / "summary.json").write_text(json.dumps({"splits": a.splits, **summary}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
