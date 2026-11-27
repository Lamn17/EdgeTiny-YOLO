"""Margin-shifted DFL: inactive by default, decodes boxes that exclude the anchor centre, unclamped targets."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from detection import dfl_margin  # noqa: E402
from detection import modules as blocks  # noqa: E402

blocks.register()


def _model(cfg):
    from ultralytics import YOLO

    return YOLO(cfg).model.eval()


def test_default_models_unchanged():
    m = _model("configs/ablations/ccg.yaml")
    assert getattr(m.model[-1], "dfl_margin", 0.0) == 0.0


def test_margin_set_from_yaml_and_decode_shift():
    m = _model("configs/ablations/ccg_dfl_margin.yaml")
    h = m.model[-1]
    assert h.dfl_margin == 1.0
    d = torch.zeros(1, 4, 3)  # DFL expectation 0 for every side
    anchors = torch.tensor([[[10.0], [10.0]]]).expand(1, 2, 3)
    out = h.decode_bboxes(d, anchors, xywh=False)[
        0, :, 0
    ]  # margin: ltrb = -1 -> width/height -2 (box excludes centre)
    # Ultralytics 8.4.66 returns xyxy [11, 11, 9, 9]; later versions may return xywh [10, 10, -2, -2]
    xyxy_ok = torch.allclose(out, torch.tensor([11.0, 11.0, 9.0, 9.0]))
    xywh_ok = torch.allclose(out, torch.tensor([10.0, 10.0, -2.0, -2.0]))
    assert xyxy_ok or xywh_ok


def test_targets_outside_box_not_clamped():
    from ultralytics.utils.tal import bbox2dist

    anchor = torch.tensor([[5.5, 5.5]])
    box = torch.tensor([[6.0, 6.0, 6.6, 6.6]])  # tiny box right-below the anchor centre
    raw = bbox2dist(anchor, box)
    assert (raw < 0).any()  # ltrb >= 0 cannot represent it
    assert dfl_margin.clamped_fraction(anchor, box, 0.0, 8) == 1.0
    assert dfl_margin.clamped_fraction(anchor, box, 1.0, 8) == 0.0
