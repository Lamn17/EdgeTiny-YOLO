"""FBRT-YOLO building blocks, re-implemented for the fair-comparison baseline (training only).

FBRT-YOLO: Xiao, Xu, Xin, Li, "FBRT-YOLO: Faster and Better for Real-Time Aerial Image Detection",
AAAI 2025 (arXiv 2504.20670). Re-implemented from the paper and the authors' public reference code
(github.com/galaxy-oss/FCM, Ultralytics 8.0.137 fork; the repository carries no license, so this file
is our own implementation of the published design, used only to train the baseline and cited as such).

FCM (Feature Complementary Mapping) splits the channels, sends one part through two 3x3 convs and a 1x1
expansion (semantic path) and the other through a 1x1 expansion (spatial path), and lets each path gate
the other: a 1-channel spatial map from the spatial path multiplies the semantic path, a channel map
(DW 3x3 + GAP + sigmoid) from the semantic path multiplies the spatial path; the sum is the output.
FCM_3 / FCM_2 keep 3/4 of the channels on the semantic path (shallow stages), FCM_1 / FCM 1/4 (deep
stages); FCM adds a final 1x1. Pzconv (MKP) chains DW 3x3, 1x1, DW 5x5, 1x1, DW 7x7 with a residual.
The authors' Down block (grouped 3x3 s2 + 1x1) is written in the YAML as two standard Conv layers.

All blocks preserve the channel count, so Ultralytics' parser needs no channel rule: the YAML gives
the absolute width and ``register()`` must run before the model is built or a checkpoint is loaded.
"""

from __future__ import annotations

import torch
from torch import nn
from ultralytics.nn.modules import Conv


class _Channel(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.pool(self.dw(x)))


class _Spatial(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c, 1, 1)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.bn(self.conv(x)))


class _FCMBase(nn.Module):
    def __init__(self, c: int, semantic_frac: float, out_conv: bool) -> None:
        super().__init__()
        self.a = int(c * semantic_frac)  # semantic-path channels
        self.b = c - self.a
        self.sem = nn.Sequential(
            Conv(self.a, self.a, 3), Conv(self.a, self.a, 3), Conv(self.a, c, 1)
        )
        self.spa = Conv(self.b, c, 1)
        self.spatial = _Spatial(c)
        self.channel = _Channel(c)
        self.out = Conv(c, c, 1) if out_conv else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.a, self.b], dim=1)
        s, p = self.sem(x1), self.spa(x2)
        return self.out(self.spatial(p) * s + self.channel(s) * p)


class FCM_3(_FCMBase):  # noqa: N801 (authors' names)
    def __init__(self, c: int) -> None:
        super().__init__(c, 0.75, False)


class FCM_2(_FCMBase):  # noqa: N801
    def __init__(self, c: int) -> None:
        super().__init__(c, 0.75, False)


class FCM_1(_FCMBase):  # noqa: N801
    def __init__(self, c: int) -> None:
        super().__init__(c, 0.25, False)


class FCM(_FCMBase):
    def __init__(self, c: int) -> None:
        super().__init__(c, 0.25, True)


class Pzconv(nn.Module):
    """MKP: multi-kernel (3, 5, 7) depthwise perception with 1x1 mixing and a residual."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c), Conv(c, c, 1),
            nn.Conv2d(c, c, 5, 1, 2, groups=c), Conv(c, c, 1),
            nn.Conv2d(c, c, 7, 1, 3, groups=c),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.m(x)


def register() -> None:
    import ultralytics.nn.tasks as tasks

    for k, v in {
        "FCM_3": FCM_3,
        "FCM_2": FCM_2,
        "FCM_1": FCM_1,
        "FCM": FCM,
        "Pzconv": Pzconv,
    }.items():
        setattr(tasks, k, v)
