"""Headless Hailo HEF outputs: level pairing and NHWC -> YOLOV8_HEADLESS layout (no HailoRT needed)."""

import numpy as np
import pytest

from backends.adapter import BackendError
from backends.hailort import headless_levels, headless_to_raw


def _outs(reg_max=8, nc=10):
    return [(f"b{h}", (h, h, 4 * reg_max), "NHWC") for h in (20, 80, 40)] + [
        (f"c{h}", (h, h, nc), "NHWC") for h in (40, 20, 80)
    ]


def test_levels_paired_fine_to_coarse():
    lv, r = headless_levels(_outs())
    assert lv == [("b80", "c80"), ("b40", "c40"), ("b20", "c20")] and r == 8


def test_nms_hef_rejected():
    with pytest.raises(BackendError):
        headless_levels([("nms", (10, 5, 100), "HAILO_NMS_BY_CLASS")])


def test_layout_matches_row_major_anchor_order():
    lv, r = headless_levels(_outs(reg_max=1))
    rng = np.random.default_rng(0)
    res = {}
    for h in (80, 40, 20):
        res[f"b{h}"] = rng.random((1, h, h, 4), dtype=np.float32)
        res[f"c{h}"] = rng.random((1, h, h, 10), dtype=np.float32)
    raw = headless_to_raw(res, lv, r, (640, 640))
    assert raw["box_dfl"].shape == (1, 4, 8400) and raw["cls"].shape == (1, 10, 8400)
    # anchor 81 = level P3, row 1, column 1 (row-major)
    assert np.allclose(raw["box_dfl"][0, :, 81], res["b80"][0, 1, 1])
    assert np.allclose(raw["cls"][0, :, 6400], res["c40"][0, 0, 0])
