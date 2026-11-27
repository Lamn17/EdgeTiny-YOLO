"""Annotation parsers. Output boxes are XYXY in original image pixels.

VisDrone2019-DET line format::

    bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion

In DET ground truth ``score == 0`` marks a box to be ignored in evaluation, and category 0 is an
"ignored region". Category 11 ("others") handling is a dataset-config decision (drop or keep).
"""

from __future__ import annotations

from pathlib import Path

from configuration import DatasetConfig
from records import Box


class AnnotationError(ValueError):
    pass


def parse_visdrone_line(line: str, cfg: DatasetConfig, instance_id: str) -> Box | None:
    parts = [p.strip() for p in line.strip().rstrip(",").split(",")]
    if len(parts) < 6:
        raise AnnotationError(f"expected >= 6 fields, got {len(parts)}: {line!r}")
    try:
        left, top, bw, bh = (float(v) for v in parts[:4])
        score, cat = int(parts[4]), int(parts[5])
    except ValueError as e:
        raise AnnotationError(f"non-numeric field in {line!r}") from e
    if bw < 0 or bh < 0:
        raise AnnotationError(f"negative box size in {line!r}")
    if cat in cfg.drop_category_ids:
        return None
    ignore = cat in cfg.ignore_category_ids or score == 0
    class_id = max(
        0, cat - cfg.category_id_offset
    )  # ignored regions (cat 0) keep class 0 + ignore flag
    return Box(
        xyxy=(left, top, left + bw, top + bh),
        class_id=class_id,
        instance_id=instance_id,
        ignore=ignore,
    )


def load_visdrone_file(path: Path, cfg: DatasetConfig) -> list[Box]:
    boxes: list[Box] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            b = parse_visdrone_line(line, cfg, instance_id=f"{path.stem}#{i}")
        except AnnotationError as e:
            raise AnnotationError(f"{path}:{i + 1}: {e}") from e
        if b is not None:
            boxes.append(b)
    return boxes


def write_visdrone_file(path: Path, boxes: list[Box], category_id_offset: int = 1) -> None:
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy
        cat = 0 if b.ignore else b.class_id + category_id_offset
        score = 0 if b.ignore else 1
        lines.append(f"{x1:g},{y1:g},{x2 - x1:g},{y2 - y1:g},{score},{cat},0,0")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def load_yolo_labels(path: Path, image_hw: tuple[int, int]) -> list[Box]:
    """YOLO txt (class cx cy w h, normalized) -> XYXY pixel boxes. Missing file = no objects."""
    if not path.is_file():
        return []
    h, w = image_hw
    boxes = []
    for i, line in enumerate(path.read_text().splitlines()):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise AnnotationError(f"{path}:{i + 1}: expected 5 fields, got {len(parts)}")
        c, cx, cy, bw, bh = int(parts[0]), *(float(v) for v in parts[1:])
        boxes.append(
            Box(
                xyxy=((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h),
                class_id=c,
                instance_id=f"{path.stem}#{i}",
            )
        )
    return boxes
