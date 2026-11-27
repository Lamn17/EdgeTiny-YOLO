"""DPD-Rep: exact fold into the 3x3 s2 conv (even and odd sizes), zero start, deployed graph identical to v1."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from detection.modules import DPDRep, register  # noqa: E402

register()


@pytest.mark.parametrize("hw", [(40, 40), (23, 22)])
def test_reparam_exact(hw):
    m = DPDRep(16, 32).eval()
    m.detail.weight.data.normal_(0, 0.2)
    m.bn.running_var.uniform_(0.5, 2)
    m.bn.running_mean.normal_(0, 0.1)
    x = torch.randn(2, 16, *hw)
    y0 = m(x)
    m.reparam()
    assert m.detail is None
    assert torch.allclose(y0, m(x), atol=1e-5)


def test_starts_as_plain_conv():
    m = DPDRep(16, 32).eval()
    x = torch.randn(1, 16, 40, 40)
    assert torch.allclose(m(x), m.act(m.bn(m.conv(x))))


def test_fused_model_graph_equals_v1():
    from ultralytics import YOLO

    v1 = YOLO("configs/ablations/ccg.yaml").model.eval().fuse()
    rep = YOLO("configs/edgetiny_yolo.yaml").model.eval()
    for m in rep.modules():
        if isinstance(m, DPDRep):
            m.detail.weight.data.normal_(0, 0.1)
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        y0 = rep(x)[0]
        rep.fuse()
        y1 = rep(x)[0]
    assert torch.allclose(y0, y1, atol=1e-2, rtol=1e-3)

    def n(mod):
        return sorted(
            (type(c).__name__, tuple(c.weight.shape))
            for c in mod.modules()
            if isinstance(c, torch.nn.Conv2d)
        )

    assert n(v1) == n(rep)  # same convolutions, same kernel shapes -> same NPU graph
