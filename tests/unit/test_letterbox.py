import numpy as np
import pytest

from detection.letterbox import (
    boxes_input_to_source,
    boxes_source_to_input,
    clip_boxes,
    clip_roi,
    crop,
    letterbox,
    letterbox_params,
    roi_boxes_to_frame,
)


@pytest.mark.parametrize("src", [(960, 1280), (1080, 1920), (640, 640), (300, 200), (1500, 2000)])
def test_letterbox_inverse_roundtrip(src):
    meta = letterbox_params(src, (640, 640))
    rng = np.random.default_rng(0)
    x1 = rng.uniform(0, src[1] - 10, 50)
    y1 = rng.uniform(0, src[0] - 10, 50)
    boxes = np.stack([x1, y1, x1 + 5, y1 + 7], axis=1)
    back = boxes_input_to_source(boxes_source_to_input(boxes, meta), meta)
    np.testing.assert_allclose(back, boxes, atol=1e-9)


def test_letterbox_shape_and_padding_centered():
    img = np.zeros((960, 1280, 3), dtype=np.uint8)
    out, meta = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3)
    assert meta.scale == 0.5 and meta.resized_hw == (480, 640)
    assert meta.pad_top == 80 and meta.pad_left == 0
    assert (out[:80] == 114).all() and (out[80:560] == 0).all()


def test_letterbox_known_point_maps_back():
    img = np.zeros((960, 1280, 3), dtype=np.uint8)
    _, meta = letterbox(img, (640, 640))
    # input point (320, 320) is the image center (640, 480)
    b = boxes_input_to_source(np.array([[320, 320, 320, 320]]), meta)
    np.testing.assert_allclose(b[0], [640, 480, 640, 480])


def test_no_upscale_option():
    meta = letterbox_params((100, 200), (640, 640), allow_upscale=False)
    assert meta.scale == 1.0 and meta.resized_hw == (100, 200)


def test_clip_boxes_reports_count():
    boxes = np.array([[-5, 0, 10, 10], [0, 0, 5, 5], [90, 90, 120, 100]])
    c, n = clip_boxes(boxes, (100, 100))
    assert n == 2
    assert c[0, 0] == 0 and c[2, 2] == 100


def test_clip_roi_and_crop_offset_mapping():
    img = np.arange(100 * 200 * 3, dtype=np.uint32).reshape(100, 200, 3).astype(np.uint8)
    roi = clip_roi((150.4, -10, 260, 60.2), (100, 200))
    assert roi == (150, 0, 200, 61)
    patch = crop(img, roi)
    assert patch.shape[:2] == (61, 50)
    local = np.array([[1, 2, 11, 12]])
    np.testing.assert_allclose(roi_boxes_to_frame(local, roi), [[151, 2, 161, 12]])


def test_clip_roi_empty_raises():
    with pytest.raises(ValueError):
        clip_roi((300, 300, 400, 400), (100, 100))


def test_crop_outside_raises():
    with pytest.raises(ValueError):
        crop(np.zeros((10, 10, 3), np.uint8), (5, 5, 20, 20))


def test_roi_full_chain_inverse():
    """frame -> crop -> letterbox -> input coords -> back to frame."""
    roi = (300, 200, 940, 840)
    meta = letterbox_params((roi[3] - roi[1], roi[2] - roi[0]), (320, 320))
    frame_box = np.array([[350.0, 260.0, 362.0, 270.0]])
    local = frame_box - np.array([roi[0], roi[1], roi[0], roi[1]])
    inp = boxes_source_to_input(local, meta)
    back = roi_boxes_to_frame(boxes_input_to_source(inp, meta), roi)
    np.testing.assert_allclose(back, frame_box, atol=1e-9)
