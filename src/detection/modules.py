"""NPU-friendly context block for RRDet layer 10 (stride 32, after SPPF), replacing YOLO11's C2PSA.

DCG (Dilated Context Gate) uses only operators that the Hailo DFC, Qualcomm QNN/HTP and TensorRT map
natively in INT8/FP16: 1x1 and depthwise 3x3 convolutions (dilations 1, 2, 3), global average pooling,
sigmoid, multiply and add. It has no softmax or matrix product, unlike C2PSA's self-attention.

    x -> Conv1x1(c -> c*e) -> sum_d DWConv3x3_d -> [x sigmoid(Conv1x1(GAP(.)))] -> Conv1x1(-> c) -> + x

Channels in == channels out, so Ultralytics' YAML parser needs no channel rule: call ``register()``
before building a model from a YAML that names ``DCG`` (e.g. ``[-1, 1, DCG, [256]]``). Checkpoints
pickle the class path, so loading them also needs this module importable. Needs torch + ultralytics.
"""

from __future__ import annotations

import torch
from torch import nn
from ultralytics.nn.modules import C3k2, Conv


class DCG(nn.Module):
    """Dilated Context Gate: residual multi-dilation depthwise context with a channel gate."""

    def __init__(
        self, c: int, e: float = 0.5, dilations: tuple[int, ...] = (1, 2, 3), gate: bool = True
    ) -> None:
        super().__init__()
        h = int(c * e)
        self.cv1 = Conv(c, h, 1)
        self.dw = nn.ModuleList(Conv(h, h, 3, g=h, d=d) for d in dilations)
        self.gate = (
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(h, h, 1), nn.Sigmoid())
            if gate
            else None
        )
        self.cv2 = Conv(h, c, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        y = sum(m(y) for m in self.dw)
        if self.gate is not None:
            y = y * self.gate(y)
        return x + self.cv2(y)


class FoldGate(nn.Module):
    """Gate of the FoldGate module (Fold-and-Gate), applied to the P3 neck node.

    The input is the Concat of [P3 features..., D], where D (the last ``cd`` channels) is the stride-4
    backbone feature folded to stride 8 by a 2x2 stride-2 conv (space-to-depth + 1x1). A one-channel
    spatial map G = hard-sigmoid(1x1 conv(D)) marks where tiny-object detail is, and the P3 part is
    rescaled as P3 * (1 + G); D passes through unchanged. Channels in == channels out. The gate starts
    closed (weight 0, bias -3 -> G = 0), so training starts from the ungated fusion. Ops: slice, 1x1 conv,
    hard-sigmoid, mul, add, concat — all INT8-native on Hailo, QNN/HTP and TensorRT.
    """

    def __init__(self, cd: int) -> None:
        super().__init__()
        self.cd = cd
        self.g = nn.Conv2d(cd, 1, 1)
        self.act = nn.Hardsigmoid()
        nn.init.zeros_(self.g.weight)
        assert self.g.bias is not None
        nn.init.constant_(self.g.bias, -3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f, d = x[:, : -self.cd], x[:, -self.cd :]
        return torch.cat((f * (1 + self.act(self.g(d))), d), 1)


TDFGate = FoldGate  # former working name (TDF clashes with TDF-YOLOv8)


class CCG(nn.Module):
    """Convex Context Gate (CCG) for RRDet layer 10 (stride 32), replacing the Conv 1x1 left by C2PSA.

    Builds one multi-scale context field as a CONVEX average of four pooled views of y (row means, column
    means, a 2x2 regional grid, the global mean), all broadcast to H x W, then gates y with one shared
    projection and a hard-sigmoid:

        y = Conv1x1(c -> c*e)(x)
        C = (mean_W y + mean_H y + up(avgpool_2x2grid y) + mean_HW y) / 4         # convex: C in [min y, max y]
        out = x + Conv1x1(c*e -> c, no act)(y * hardsigmoid(Conv1x1(C)))

    Differences from prior art: Strip Pooling (row + column, no global or regional term, sigmoid), Coordinate
    Attention (two separate multiplicative per-axis gates), SE/GCNet (global only), the DPU attention
    approximation of arXiv 2607.13106 (q*k product). Every tensor is an average of y or a gate in [0, 1],
    so INT8 ranges are set by y alone; ops: ReduceMean, AvgPool, Resize-nearest, Add, Conv 1x1,
    HardSigmoid, Mul. ``scales`` picks the pooled views (ablations).
    """

    def __init__(self, c: int, e: float = 0.5, scales: str = "hwrg") -> None:
        super().__init__()
        h = int(c * e)
        self.scales = scales
        self.cv1 = Conv(c, h, 1)
        self.p = nn.Conv2d(h, h, 1)
        self.act = nn.Hardsigmoid()
        self.cv2 = Conv(h, c, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        H, W = y.shape[2:]
        terms = []  # broadcasting H x 1 + 1 x W (+ H x W) gives the H x W field
        if "h" in self.scales:
            terms.append(y.mean(3, keepdim=True))
        if "w" in self.scales:
            terms.append(y.mean(2, keepdim=True))
        if (
            "r" in self.scales
        ):  # 2x2 regional grid; any H, W (rect val batches give odd sizes, e.g. 23 x 22)
            terms.append(
                nn.functional.interpolate(
                    nn.functional.adaptive_avg_pool2d(y, 2), size=(int(H), int(W)), mode="nearest"
                )
            )
        if "g" in self.scales:
            terms.append(y.mean((2, 3), keepdim=True))
        ctx = terms[0]
        for t in terms[1:]:
            ctx = ctx + t
        ctx = ctx * (1.0 / len(terms))
        return x + self.cv2(y * self.act(self.p(ctx)))


class DPD(nn.Module):
    """Detail-Preserving Downsampling (RRDet v2), replaces the stride-2 Conv 3x3 of the backbone.

    Two half-width paths at stride 2:
      D = Conv 2x2 s2 (== space-to-depth + 1x1: every input pixel reaches the output, no 3/4 subsampling)
      C = Conv 3x3 s2 (the original context path)
    The context path selects which detail to keep through a bounded per-channel spatial gate:
      out = Conv1x1( concat[ D * hardsigmoid(Conv1x1(C)), C ] )
    Same FLOPs as the Conv 3x3 s2 it replaces when c2 = 2 * c1 (6.5 c1 c2 + 1.25 c2^2 = 9 c1 c2 MACs per pixel).
    INT8-native ops only (conv, hard-sigmoid, mul, concat); the gate is bounded in [0, 1] and starts open.
    """

    def __init__(self, c1: int, c2: int) -> None:
        super().__init__()
        h = c2 // 2
        self.detail = Conv(c1, h, 2, 2, 0)
        self.ctx = Conv(c1, h, 3, 2)
        self.gate = nn.Conv2d(h, h, 1)
        self.act = nn.Hardsigmoid()
        self.fuse = Conv(2 * h, c2, 1)
        nn.init.zeros_(self.gate.weight)
        assert self.gate.bias is not None
        nn.init.constant_(self.gate.bias, 3.0)  # gate = 1 at init: detail passes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, c = self.detail(x), self.ctx(x)
        return self.fuse(torch.cat((d * self.act(self.gate(c)), c), 1))


class DCB(nn.Module):
    """Detail-Context Block (RRDet v2), replaces the backbone C3k2.

    y = Conv1x1(c1 -> c2), split in halves:
      D (detail)  = Conv1x1( DWConv3x3(y_a) )
      C (context) = Conv1x1( SiLU(BN( DWConv kxk(y_b) + DWConv3x3(y_b) )) )   # re-parameterised to one DW kxk
    Bounded cross gating (hard-sigmoid, in [0, 1]):
      out = y + Conv1x1( concat[ D * g_D(C), C * (1 + g_C(D)) ] )
    g_D lets context suppress background detail (starts open), g_C lets detail mark tiny-object locations on the
    context map (starts closed, so the block starts as a plain two-path residual). The large-kernel branch follows
    the QARepVGG rule for INT8: no BN inside the branches, one BN after their sum; ``reparam()`` folds the 3x3
    into the kxk kernel so the deployed graph has a single depthwise conv.
    """

    def __init__(self, c1: int, c2: int, k: int = 7) -> None:
        super().__init__()
        h = c2 // 2
        self.h, self.k = h, k
        self.cv1 = Conv(c1, c2, 1)
        self.dd = Conv(h, h, 3, g=h)
        self.dp = Conv(h, h, 1)
        self.ck = nn.Conv2d(h, h, k, 1, k // 2, groups=h, bias=False)
        self.c3: nn.Conv2d | None = nn.Conv2d(h, h, 3, 1, 1, groups=h, bias=False)
        self.cbn = nn.BatchNorm2d(h)
        self.cact = nn.SiLU()
        self.cp = Conv(h, h, 1)
        self.gd = nn.Conv2d(h, h, 1)
        self.gc = nn.Conv2d(h, h, 1)
        self.act = nn.Hardsigmoid()
        self.cv2 = Conv(2 * h, c2, 1, act=False)
        nn.init.zeros_(self.gd.weight)
        assert self.gd.bias is not None
        nn.init.constant_(self.gd.bias, 3.0)
        nn.init.zeros_(self.gc.weight)
        assert self.gc.bias is not None
        nn.init.constant_(self.gc.bias, -3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        a, b = y.split((self.h, self.h), 1)
        d = self.dp(self.dd(a))
        cb = self.ck(b) if self.c3 is None else self.ck(b) + self.c3(b)
        c = self.cp(self.cact(self.cbn(cb)))
        return y + self.cv2(
            torch.cat((d * self.act(self.gd(c)), c * (1 + self.act(self.gc(d)))), 1)
        )

    @torch.no_grad()
    def reparam(self) -> None:
        """Fold the 3x3 depthwise branch into the kxk kernel (exact)."""
        if self.c3 is None:
            return
        p = (self.k - 3) // 2
        self.ck.weight += nn.functional.pad(self.c3.weight, (p, p, p, p))
        self.c3 = None


class DPD3(Conv):
    """Detail-Preserving Downsampling, v3 (add-on form): the original Conv 3x3 s2 + a zero-initialised detail path.

    out = SiLU(BN(Conv3x3 s2 x))                                          # main path, same parameter names as
        + BN0( Conv1x1( Conv2x2 s2 (x) * hardsigmoid(Conv1x1(main)) ) )    # Ultralytics Conv -> COCO weights load
    Conv 2x2 s2 == space-to-depth + 1x1: all input pixels reach the output (the 3x3 s2 keeps 1 in 4 positions
    centred). The context (main) output gates which detail is added (bounded in [0, 1]); the last BN starts at
    gamma = 0, so at initialisation the block equals the pretrained Conv exactly.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, *args, **kwargs) -> None:
        super().__init__(c1, c2, k, s)
        h = c2 // 2
        self.detail = Conv(c1, h, 2, 2, 0)
        self.gate = nn.Conv2d(c2, h, 1)
        self.gact = nn.Hardsigmoid()
        self.proj = Conv(h, c2, 1, act=False)
        nn.init.zeros_(self.proj.bn.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn(self.conv(x)))
        return y + self.proj(self.detail(x) * self.gact(self.gate(y)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.conv(x))
        return y + self.proj(self.detail(x) * self.gact(self.gate(y)))


class DPDRep(Conv):
    """Detail-Preserving Downsampling, re-parameterised (DPD-Rep): train-time only, zero deploy cost.

    Training: out = SiLU( BN( Conv3x3 s2 (x) + Conv2x2 s2 (x) ) )    # one BN after the sum (QARepVGG rule, INT8-safe)
    The 2x2 s2 branch (== space-to-depth + 1x1, every input pixel reaches the output) is linear and aligned with
    taps [1:3, 1:3] of the 3x3 s2 p1 kernel (output i reads rows 2i-1..2i+1 vs 2i..2i+1), so ``reparam()`` adds it
    into the 3x3 kernel exactly: the deployed graph is the plain Conv 3x3 s2 of YOLO11n / RRDet v1. Parameter
    names of the main path match Ultralytics' Conv (COCO weights load); the branch starts at zero.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, *args, **kwargs) -> None:
        super().__init__(c1, c2, k, s)
        self.detail: nn.Conv2d | None = nn.Conv2d(c1, c2, 2, 2, 0, bias=False)
        assert self.detail is not None
        nn.init.zeros_(self.detail.weight)

    def _branches(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.detail is None:
            return y
        h, w = x.shape[-2:]
        xd = nn.functional.pad(
            x, (0, int(w) % 2, 0, int(h) % 2)
        )  # odd sizes: 3x3 p1 covers the extra row/col
        return y + self.detail(xd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self._branches(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self._branches(x))

    @torch.no_grad()
    def reparam(self) -> None:
        if self.detail is None:
            return
        self.conv.weight[:, :, 1:3, 1:3] += self.detail.weight
        self.detail = None


class DCB3(C3k2):
    """Detail-Context Block, v3 (add-on form): the original C3k2 + a zero-initialised large-kernel context path.

    y   = C3k2(x)                                                          # dense 3x3 bottlenecks, COCO weights
    ctx = SiLU(BN( DWConv kxk(y) + DWConv 3x3(y) ))                        # re-parameterised to one DW kxk
    out = y + BN0( Conv1x1( ctx * hardsigmoid(Conv1x1(y)) ) )              # local detail gates where context helps
    Branch BN placement follows QARepVGG (no BN inside the branches, one after their sum) for INT8; the last BN
    starts at gamma = 0, so at initialisation the block equals the pretrained C3k2 exactly.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        *args,
        k: int = 7,
        **kwargs,
    ):
        super().__init__(c1, c2, n, c3k, e, *args, **kwargs)
        self.k = k
        self.ck = nn.Conv2d(c2, c2, k, 1, k // 2, groups=c2, bias=False)
        self.c3: nn.Conv2d | None = nn.Conv2d(c2, c2, 3, 1, 1, groups=c2, bias=False)
        self.cbn = nn.BatchNorm2d(c2)
        self.cact = nn.SiLU()
        self.gate = nn.Conv2d(c2, c2, 1)
        self.gact = nn.Hardsigmoid()
        self.proj = Conv(c2, c2, 1, act=False)
        nn.init.zeros_(self.proj.bn.weight)

    def _addon(self, y: torch.Tensor) -> torch.Tensor:
        cb = self.ck(y) if self.c3 is None else self.ck(y) + self.c3(y)
        return y + self.proj(self.cact(self.cbn(cb)) * self.gact(self.gate(y)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._addon(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        # Ultralytics' exporter replaces C2f.forward with forward_split for ONNX (and every C2f subclass with it):
        # keep the add-on path in that graph too.
        return self._addon(super().forward_split(x))

    @torch.no_grad()
    def reparam(self) -> None:
        if self.c3 is None:
            return
        p = (self.k - 3) // 2
        self.ck.weight += nn.functional.pad(self.c3.weight, (p, p, p, p))
        self.c3 = None


def _patch_parse_model() -> None:
    """Let Ultralytics' YAML parser treat DPD / DCB like its base modules (c1 = input channels, c2 = args[0])."""
    import inspect
    import textwrap

    import ultralytics.nn.tasks as tasks

    if getattr(tasks.parse_model, "_dysod", False):
        return
    src = textwrap.dedent(inspect.getsource(tasks.parse_model))
    key = "            A2C2f,\n        }\n    )"
    if key not in src:
        raise RuntimeError("unexpected Ultralytics parse_model source: cannot register DPD/DCB")
    src = src.replace(
        key,
        "            A2C2f,\n            DPD,\n            DCB,\n            DPD3,\n            DCB3,\n            DPDRep,\n        }\n    )",
        1,
    )
    rkey = "            if m in repeat_modules:"
    if rkey not in src:
        raise RuntimeError(
            "unexpected Ultralytics parse_model source: cannot register DCB3 repeats"
        )
    src = src.replace(rkey, "            if m in repeat_modules or m is DCB3:", 1)
    ns: dict = {}
    exec(compile(src, tasks.__file__, "exec"), tasks.__dict__, ns)  # noqa: S102 (patched library source)
    ns["parse_model"]._dysod = True
    tasks.parse_model = ns["parse_model"]
    fuse0 = tasks.BaseModel.fuse

    def fuse(self, *a, **k):
        for m in self.modules():
            if isinstance(m, (DCB, DCB3, DPDRep)):
                m.reparam()
        return fuse0(self, *a, **k)

    tasks.BaseModel.fuse = fuse  # type: ignore[method-assign]


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) as a residual drop-in reference for layer 10 (ablation)."""

    def __init__(self, c: int, r: int = 32) -> None:
        super().__init__()
        m = max(8, c // r)
        self.cv = nn.Sequential(nn.Conv2d(c, m, 1), nn.BatchNorm2d(m), nn.Hardswish())
        self.ch = nn.Conv2d(m, c, 1)
        self.cw = nn.Conv2d(m, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2:]
        t = self.cv(
            torch.cat((x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)), 2)
        )
        th, tw = torch.split(t, [int(H), int(W)], 2)
        return x * torch.sigmoid(self.ch(th)) * torch.sigmoid(self.cw(tw.transpose(2, 3)))


class CtxGate(nn.Module):
    """Bounded tri-axis context gate for RRDet layer 10 (stride 32), replacing the Conv 1x1 left by C2PSA.

    Restores the global/scene context of C2PSA's self-attention with bounded-range, INT8-native ops only
    (means, 1x1 convs, add, hard-sigmoid, mul), no softmax or matmul:

        y = Conv1x1(c -> c*e)(x)
        a = hardsigmoid(Conv1x1(mean_W y) + Conv1x1(mean_H y) + Conv1x1(mean_HW y))   # H x 1, 1 x W, 1 x 1
        out = x + Conv1x1(c*e -> c, no act)(y * a)

    The three descriptors are fused additively before ONE gate (broadcast to H x W), so the gate is bounded
    in [0, 1] and every activation stays in the range of y. ``axes=False`` keeps only the global term
    (ablation). Working name; channels in == channels out.
    """

    def __init__(self, c: int, e: float = 0.5, axes: bool = True) -> None:
        super().__init__()
        h = int(c * e)
        self.cv1 = Conv(c, h, 1)
        self.fg = nn.Conv2d(h, h, 1)
        self.fh = nn.Conv2d(h, h, 1, bias=False) if axes else None
        self.fw = nn.Conv2d(h, h, 1, bias=False) if axes else None
        self.act = nn.Hardsigmoid()
        self.cv2 = Conv(h, c, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        z = self.fg(y.mean((2, 3), keepdim=True))
        if self.fh is not None and self.fw is not None:
            z = z + self.fh(y.mean(3, keepdim=True)) + self.fw(y.mean(2, keepdim=True))
        return x + self.cv2(y * self.act(z))


def register() -> None:
    """Expose the blocks to Ultralytics' YAML parser (it resolves module names in ``tasks`` globals)."""
    import ultralytics.nn.tasks as tasks

    tasks.DCG = DCG  # type: ignore[attr-defined]
    tasks.FoldGate = FoldGate  # type: ignore[attr-defined]
    tasks.CtxGate = CtxGate  # type: ignore[attr-defined]
    tasks.CCG = CCG  # type: ignore[attr-defined]
    tasks.CoordAtt = CoordAtt  # type: ignore[attr-defined]
    tasks.DPD = DPD  # type: ignore[attr-defined]
    tasks.DCB = DCB  # type: ignore[attr-defined]
    tasks.DPD3 = DPD3  # type: ignore[attr-defined]
    tasks.DCB3 = DCB3  # type: ignore[attr-defined]
    tasks.DPDRep = DPDRep  # type: ignore[attr-defined]
    _patch_parse_model()
    from detection import dfl_margin

    dfl_margin.register()  # margin-shifted DFL; inactive unless a YAML sets dfl_margin
