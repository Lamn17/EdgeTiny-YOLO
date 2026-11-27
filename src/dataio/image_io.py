"""Image loading and dataset scanning."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from configuration import DatasetConfig
from dataio.annotations import load_visdrone_file
from records import ImageRecord, Split

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def load_image(path: Path) -> np.ndarray:
    """Decode to HxWx3 uint8 RGB. Decode time is reported separately from the pipeline."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def image_hw(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        w, h = im.size
    return h, w


def group_id_for(stem: str, regex: str | None) -> str | None:
    if regex is None:
        return None
    m = re.match(regex, stem)
    if not m:
        raise ValueError(f"group_id_regex {regex!r} does not match image stem {stem!r}")
    return m.group(1) if m.groups() else m.group(0)


def scan_visdrone_split(cfg: DatasetConfig, split: Split) -> list[ImageRecord]:
    """``<root>/<splits[split]>/{images,annotations}`` as in the official VisDrone release."""
    base = cfg.root / cfg.splits[split]
    img_dir, ann_dir = base / "images", base / "annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"expected {img_dir} and {ann_dir} for split {split!r}")
    records = []
    for p in sorted(q for q in img_dir.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES):
        ann = ann_dir / f"{p.stem}.txt"
        if not ann.is_file():
            raise FileNotFoundError(f"missing annotation file for {p.name}: {ann}")
        records.append(
            ImageRecord(
                image_id=p.stem,
                path=p,
                original_hw=image_hw(p),
                split=split,
                annotations=load_visdrone_file(ann, cfg),
                group_id=group_id_for(p.stem, cfg.group_id_regex),
            )
        )
    return records
