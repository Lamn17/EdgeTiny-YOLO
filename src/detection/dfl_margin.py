"""Margin-shifted DFL ("signed DFL") for Ultralytics detectors trained with STAL.

Ultralytics >= 8.4 assigns tiny ground truths (sides < stride[0]) with STAL: the box is widened to stride[1]
for candidate selection, so a positive anchor centre may lie OUTSIDE the true box. The DFL head, however,
predicts each ltrb distance as the expectation over bins 0..reg_max-1 (always >= 0), and ``bbox2dist`` clamps
the regression target to [0, reg_max - 1 - 0.01]: the target of such an anchor is wrong and the predicted box
must contain the anchor centre. On VisDrone (640, train), 86 % of the candidates of < 8 px objects lie outside
the box and 47 % of those objects have only clamped targets.

Margin m (stride units) shifts the bin support to [-m, reg_max - 1 - m]:
  decode: d = E[bins] - m          target: clamp(d_true + m, 0, reg_max - 1 - 0.01)
With m = 1, every STAL candidate gets an exact target (VisDrone p100 needed margin 0.955) and no object leaves
the P5 range with reg_max 8. The deployed graph is unchanged up to one constant subtraction in the box decode
(done on the host for headless NPU deployment).

Enable per model with a top-level YAML key ``dfl_margin: 1.0``; ``register()`` (idempotent) patches
DetectionModel (copies the key onto the Detect head, so it is pickled with checkpoints), Detect.decode_bboxes,
v8DetectionLoss (decode) and BboxLoss (targets). Models without the key behave exactly as before (m = 0).
"""

from __future__ import annotations

import torch

_PATCHED = False


def register() -> None:
    global _PATCHED
    if _PATCHED:
        return
    from ultralytics.nn import tasks
    from ultralytics.nn.modules import head as head_mod
    from ultralytics.utils import loss as loss_mod
    from ultralytics.utils.tal import bbox2dist, dist2bbox

    # 1) DetectionModel: copy yaml['dfl_margin'] onto the detection head
    init0 = tasks.DetectionModel.__init__

    def init(self, *a, **k):
        init0(self, *a, **k)
        m = float((getattr(self, "yaml", None) or {}).get("dfl_margin", 0.0))
        if m:
            self.model[-1].dfl_margin = m

    tasks.DetectionModel.__init__ = init  # type: ignore[method-assign]

    # 2) Detect.decode_bboxes: subtract the margin from the DFL expectation (inference / export / val)
    dec0 = head_mod.Detect.decode_bboxes

    def decode_bboxes(self, bboxes, anchors, xywh=True):
        m = getattr(self, "dfl_margin", 0.0)
        return dec0(self, bboxes - m if m else bboxes, anchors, xywh)

    head_mod.Detect.decode_bboxes = decode_bboxes  # type: ignore[method-assign]

    # 3) v8DetectionLoss: decode with the margin; hand the margin to BboxLoss
    linit0 = loss_mod.v8DetectionLoss.__init__

    def linit(self, model, *a, **k):
        linit0(self, model, *a, **k)
        h = model.model[-1] if hasattr(model, "model") else model
        self.dfl_margin = float(getattr(h, "dfl_margin", 0.0))
        self.bbox_loss.dfl_margin = self.dfl_margin

    loss_mod.v8DetectionLoss.__init__ = linit  # type: ignore[method-assign]
    bdec0 = loss_mod.v8DetectionLoss.bbox_decode

    def bbox_decode(self, anchor_points, pred_dist):
        m = getattr(self, "dfl_margin", 0.0)
        if not m or not self.use_dfl:
            return bdec0(self, anchor_points, pred_dist)
        b, a, c = pred_dist.shape
        d = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype)) - m
        return dist2bbox(d, anchor_points, xywh=False)

    loss_mod.v8DetectionLoss.bbox_decode = bbox_decode  # type: ignore[method-assign]

    # 4) BboxLoss: shifted, unclamped-below DFL targets
    bfwd0 = loss_mod.BboxLoss.forward

    def bfwd(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
             fg_mask, imgsz, stride):  # fmt: skip
        m = getattr(self, "dfl_margin", 0.0)
        if not m or not self.dfl_loss:
            return bfwd0(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                         target_scores_sum, fg_mask, imgsz, stride)  # fmt: skip
        from ultralytics.utils.metrics import bbox_iou

        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
        rm = self.dfl_loss.reg_max
        target_ltrb = (bbox2dist(anchor_points, target_bboxes) + m).clamp_(0, rm - 1 - 0.01)
        loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, rm), target_ltrb[fg_mask]) * weight
        return loss_iou, loss_dfl.sum() / target_scores_sum

    loss_mod.BboxLoss.forward = bfwd  # type: ignore[method-assign]
    _PATCHED = True


def clamped_fraction(
    anchor_points: torch.Tensor, boxes: torch.Tensor, margin: float, reg_max: int
) -> float:
    """Fraction of ltrb targets that the DFL clamp alters (diagnostic; grid units)."""
    from ultralytics.utils.tal import bbox2dist

    d = bbox2dist(anchor_points, boxes) + margin
    return float(((d < 0) | (d > reg_max - 1 - 0.01)).any(-1).float().mean())
