"""CCG (Convex Context Gate): channel-preserving, convex context field, bounded gate, ablation variants."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from detection.modules import CCG  # noqa: E402


@pytest.mark.parametrize("scales", ["hwrg", "hwg", "g"])
@pytest.mark.parametrize("hw", [(22, 22), (20, 20), (23, 22), (13, 22), (1, 1)])
def test_shape_preserved(scales, hw):
    m = CCG(256, scales=scales).eval()
    x = torch.randn(2, 256, *hw)
    assert m(x).shape == x.shape


def test_context_field_is_convex():
    m = CCG(64).eval()
    seen = {}
    m.p.register_forward_hook(lambda mod, inp, out: seen.setdefault("ctx", inp[0]))
    y_seen = {}
    m.cv1.register_forward_hook(lambda mod, inp, out: y_seen.setdefault("y", out))
    m(torch.randn(3, 64, 22, 22) * 5)
    ctx, y = seen["ctx"], y_seen["y"]
    assert ctx.shape == y.shape
    lo = y.amin(dim=(2, 3), keepdim=True) - 1e-5
    hi = y.amax(dim=(2, 3), keepdim=True) + 1e-5
    assert bool(((ctx >= lo) & (ctx <= hi)).all())  # per channel, ctx in [min y, max y]
