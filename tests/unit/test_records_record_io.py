from pathlib import Path

import pytest
from pydantic import ValidationError

from record_io import read_jsonl, read_parquet, write_jsonl, write_parquet
from records import Box, ImageRecord, Prediction


def samples():
    rec = ImageRecord(
        image_id="a",
        path=Path("a.png"),
        original_hw=(10, 20),
        split="train",
        annotations=[Box(xyxy=(0, 0, 1, 1), class_id=0, ignore=True)],
        group_id="g",
    )
    pred = Prediction(
        image_id="a",
        box_xyxy=(0, 0, 1, 2),
        class_id=1,
        confidence=0.5,
        source_action_id="base",
        device_backend="hailo:hailort",
    )
    return [rec, pred]


@pytest.mark.parametrize("idx", range(2))
def test_jsonl_roundtrip(tmp_path, idx):
    obj = samples()[idx]
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [obj, obj])
    back = read_jsonl(p, type(obj))
    assert back == [obj, obj]


@pytest.mark.parametrize("idx", range(2))
def test_parquet_roundtrip(tmp_path, idx):
    pytest.importorskip("pyarrow")
    obj = samples()[idx]
    p = tmp_path / "x.parquet"
    write_parquet(p, [obj])
    assert read_parquet(p, type(obj)) == [obj]


def test_invalid_boxes_rejected():
    with pytest.raises(ValidationError):
        Box(xyxy=(10, 0, 5, 5), class_id=0)
    with pytest.raises(ValidationError):
        Prediction(
            image_id="a",
            box_xyxy=(0, 0, float("nan"), 1),
            class_id=0,
            confidence=0.5,
            source_action_id="b",
            device_backend="x",
        )
    with pytest.raises(ValidationError):
        Prediction(
            image_id="a",
            box_xyxy=(0, 0, 1, 1),
            class_id=0,
            confidence=1.5,
            source_action_id="b",
            device_backend="x",
        )


def test_extra_fields_and_bad_version_rejected():
    kw = dict(
        image_id="a",
        box_xyxy=(0, 0, 1, 1),
        class_id=0,
        confidence=0.5,
        source_action_id="b",
        device_backend="x",
    )
    with pytest.raises(ValidationError):
        Prediction(**kw, surprise=1)
    with pytest.raises(ValidationError):
        Prediction(**kw, schema_version="2.0")
