#!/usr/bin/env python3
"""Train / predict the non-YOLO baselines (torchvision) on the same YOLO datasets as the Ultralytics runs.

Fair-comparison rules (owner 2026-11-11): same splits, input 640, 100 epochs, batch 16, COCO-pretrained
init, seeds 0/1/2, best checkpoint chosen on the same val split by AP50:95 (DySOD evaluator), and the same
inference thresholds as the YOLO runs (conf 0.001, NMS IoU 0.7, max 300). Optimizer, schedule shape and
augmentation follow each model's torchvision reference recipe. The COCO anchor layouts cannot reach
objects below ~16 px at 640, so both models get a small-object anchor adaptation (owner 2026-11-11,
reported in the paper): SSDLite default boxes 2-50 % of the side, Faster R-CNN FPN over strides 8-32 with
8-128 px anchors (details in ``build_model``):

* ``ssdlite``: SSDLite320-MobileNetV3-Large head re-sized to a fixed 640x640 input; RandomIoUCrop + flip.
* ``frcnn``: Faster R-CNN MobileNetV3-Large-FPN (COCO weights), min/max size 640; horizontal flip.
* ``retinanet`` / ``fcos``: RetinaNet / FCOS ResNet-50-FPN (COCO weights), min/max size 640, horizontal
  flip; RetinaNet anchors 8-128 px (FCOS unchanged).

Optimisation is the SAME for every model (owner 2026-11-12), identical to the Ultralytics runs: SGD
(Nesterov) lr0 0.01, momentum 0.937, weight decay 5e-4, nominal batch 64 by accumulation, 3-epoch warmup,
linear decay to 0.01 x lr0, gradient clipping 10 (see ``recipe``). Augmentation stays framework-specific.
Run in an env with torch/torchvision and the DySOD package (``src`` importable).

  python scripts/train/train_torchvision.py train --model ssdlite --data visdrone_full_yolo/data.yaml \
      --seed 0 --out runs/ssdlite640_vd_s0
  python scripts/train/train_torchvision.py predict --model ssdlite --data visdrone_full_yolo/data.yaml \
      --weights runs/ssdlite640_vd_s0/best.pt --split test --out eval/predictions/fp32_ssdlite640_vd_s0.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
CONF, NMS_IOU, MAX_DET = 0.001, 0.7, 300


def read_split(data_yaml: Path, split: str) -> tuple[list[Path], list[str]]:
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg.get("path", data_yaml.parent))
    entry = root / cfg[split]
    if entry.suffix == ".txt":
        ims = [Path(p) for p in entry.read_text().split()]
    else:
        ims = sorted(p for p in entry.iterdir() if p.suffix.lower() in IMG_EXT)
    names = cfg["names"]
    return ims, [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def read_labels(img: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    lab = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
    rows = [r.split() for r in lab.read_text().splitlines() if r.strip()] if lab.exists() else []
    a = np.array(rows, dtype=np.float32).reshape(-1, 5)
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return boxes, a[:, 0].astype(np.int64)


class YoloDetDataset(torch.utils.data.Dataset):
    """YOLO-format images/labels as torchvision detection targets (labels shifted by +1: 0 = background)."""

    def __init__(self, ims: list[Path], transforms=None) -> None:
        # transforms = (for images with boxes, for images without): RandomIoUCrop needs at least one box
        self.ims, self.transforms = ims, transforms

    def __len__(self) -> int:
        return len(self.ims)

    def __getitem__(self, i: int):
        from torchvision import tv_tensors
        from torchvision.transforms.v2 import functional as F

        im = Image.open(self.ims[i]).convert("RGB")
        w, h = im.size
        boxes, cls = read_labels(self.ims[i], w, h)
        target = {
            "boxes": tv_tensors.BoundingBoxes(
                torch.from_numpy(boxes), format="XYXY", canvas_size=(h, w)
            ),
            "labels": torch.from_numpy(cls + 1),
        }
        img = tv_tensors.Image(F.pil_to_tensor(im))
        if self.transforms is not None:
            img, target = self.transforms[0 if len(cls) else 1](img, target)
        return F.to_dtype(img, torch.float32, scale=True), target


def train_transforms(model: str):
    from torchvision.transforms import v2 as T

    flip = [T.RandomHorizontalFlip(0.5), T.SanitizeBoundingBoxes()]
    crop = [T.RandomIoUCrop()] if model == "ssdlite" else []
    return T.Compose(crop + flip), T.Compose(flip)


def build_model(
    name: str, num_classes: int, imgsz: int, pretrained: bool = True
) -> torch.nn.Module:
    from torchvision.models import detection as D

    if name == "ssdlite":
        from torchvision.models.detection import _utils as det_utils
        from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
        from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
        from torchvision.models.detection.transform import GeneralizedRCNNTransform

        m = D.ssdlite320_mobilenet_v3_large(
            weights=D.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1 if pretrained else None,
            weights_backbone=None,  # same (reduced-tail) backbone as the COCO checkpoint, also when predicting
            score_thresh=CONF, nms_thresh=NMS_IOU, detections_per_img=MAX_DET,
        )  # fmt: skip
        m.transform = GeneralizedRCNNTransform(
            imgsz, imgsz, m.transform.image_mean, m.transform.image_std,
            size_divisible=1, fixed_size=(imgsz, imgsz),
        )  # fmt: skip
        # Small-object adaptation: default boxes from 2 % to 50 % of the image side (COCO default
        # 20-95 %, i.e. >= 128 px at 640, which no VisDrone/SeaDronesSee object reaches); 6 boxes per
        # location as before, so the COCO regression head keeps its shapes.
        m.anchor_generator = DefaultBoxGenerator([[2, 3]] * 6, min_ratio=0.02, max_ratio=0.5)
        in_ch = det_utils.retrieve_out_channels(m.backbone, (imgsz, imgsz))
        norm = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
        m.head.classification_head = SSDLiteClassificationHead(
            in_ch, m.anchor_generator.num_anchors_per_location(), num_classes + 1, norm
        )
        m.topk_candidates = MAX_DET
        return m
    if name == "frcnn":
        from torchvision.models import mobilenet_v3_large
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        from torchvision.models.detection.backbone_utils import _mobilenet_extractor
        from torchvision.ops.misc import FrozenBatchNorm2d

        # The COCO model's FPN reads only the two stride-32 stages (stage indices 4, 5) with 32-512 px
        # anchors, so objects below ~16 px at 640 input are out of reach. Small-object adaptation: FPN over
        # stages 2-5 (strides 8, 16, 32, 32) and anchors 8-128 px (same 5 sizes x 3 ratios per location,
        # so the RPN head keeps the COCO shapes). Trainable backbone stages as in the reference (3).
        body = mobilenet_v3_large(norm_layer=FrozenBatchNorm2d)
        bb = _mobilenet_extractor(body, True, 3, returned_layers=[2, 3, 4, 5])
        anchors = AnchorGenerator(((8, 16, 32, 64, 128),) * 5, ((0.5, 1.0, 2.0),) * 5)
        m = D.FasterRCNN(
            bb, num_classes + 1, rpn_anchor_generator=anchors, min_size=imgsz, max_size=imgsz,
            box_score_thresh=CONF, box_nms_thresh=NMS_IOU, box_detections_per_img=MAX_DET,
        )  # fmt: skip
        if (
            pretrained
        ):  # COCO weights for every layer with a counterpart; FPN blocks of stages 4, 5 shift by 2
            coco = D.fasterrcnn_mobilenet_v3_large_fpn(
                weights=D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
            ).state_dict()
            own = m.state_dict()
            for k, v in coco.items():
                for blk in ("inner_blocks.", "layer_blocks."):
                    if f"fpn.{blk}" in k:
                        i = int(k.split(f"fpn.{blk}")[1].split(".")[0])
                        k = k.replace(f"fpn.{blk}{i}.", f"fpn.{blk}{i + 2}.")
                if k in own and own[k].shape == v.shape:
                    own[k] = v
            m.load_state_dict(own)
        return m
    if name in ("retinanet", "fcos"):
        # One-stage non-YOLO references (owner 2026-11-12). torchvision ships COCO weights only with a
        # ResNet-50-FPN backbone for these two, so both use it (heavier than the nano models; reported as
        # such). RetinaNet: COCO anchors 32-512 px on P3-P7 -> small-object adaptation 8-128 px (same 3
        # scales x 3 ratios per location, so the COCO heads keep their shapes). FCOS is anchor-free; its
        # default per-level sizes are already 8-128 px, so it is unchanged. Class heads are re-initialised.
        common = dict(
            min_size=imgsz, max_size=imgsz, score_thresh=CONF, nms_thresh=NMS_IOU,
            detections_per_img=MAX_DET, topk_candidates=1000,
        )  # fmt: skip
        if name == "retinanet":
            from torchvision.models.detection.anchor_utils import AnchorGenerator
            from torchvision.models.detection.retinanet import RetinaNetClassificationHead

            m = D.retinanet_resnet50_fpn(
                weights=D.RetinaNet_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
                weights_backbone=None, **common,
            )  # fmt: skip
            m.anchor_generator = AnchorGenerator(
                tuple(
                    (x, int(x * 2 ** (1 / 3)), int(x * 2 ** (2 / 3))) for x in (8, 16, 32, 64, 128)
                ),
                ((0.5, 1.0, 2.0),) * 5,
            )
            m.head.classification_head = RetinaNetClassificationHead(
                256, m.anchor_generator.num_anchors_per_location()[0], num_classes + 1
            )
            return m
        from torchvision.models.detection.fcos import FCOSClassificationHead

        m = D.fcos_resnet50_fpn(
            weights=D.FCOS_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
            weights_backbone=None, **common,
        )  # fmt: skip
        m.head.classification_head = FCOSClassificationHead(
            256, m.anchor_generator.num_anchors_per_location()[0], num_classes + 1
        )
        return m
    raise SystemExit(f"unknown model {name}")


# Unified optimisation recipe (owner 2026-11-12): identical to the Ultralytics runs (optimizer="SGD", lr0 0.01,
# lrf 0.01, momentum 0.937, weight_decay 5e-4, warmup 3 epochs, nbs 64) and to the reference UAV papers.
# Re-implemented here the way Ultralytics' trainer applies it: Nesterov SGD with three parameter groups
# (biases and norm weights without decay), weight decay scaled by batch * accumulate / nbs, gradient
# accumulation to the nominal batch 64, warmup of lr (biases from 0.1) and momentum (0.8 -> 0.937) over
# max(3 epochs, 100 iterations), linear decay to lrf * lr0, gradient clipping at norm 10. Accumulated losses
# are averaged, i.e. the step equals one SGD step on a batch of 64.
LR0, LRF, MOMENTUM, WEIGHT_DECAY, WARMUP_EPOCHS, NBS = 0.01, 0.01, 0.937, 5e-4, 3.0, 64
WARMUP_MOMENTUM, WARMUP_BIAS_LR, CLIP = 0.8, 0.1, 10.0


def recipe(model: torch.nn.Module, epochs: int, batch: int):
    g_bias, g_weight, g_norm = [], [], []
    norm_types = tuple(
        v for k, v in torch.nn.__dict__.items() if "Norm" in k and isinstance(v, type)
    )
    for mod in model.modules():
        for pn, p in mod.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            if pn == "bias":
                g_bias.append(p)
            elif isinstance(mod, norm_types):
                g_norm.append(p)
            else:
                g_weight.append(p)
    accumulate = max(round(NBS / batch), 1)
    opt = torch.optim.SGD(g_bias, lr=LR0, momentum=MOMENTUM, nesterov=True)  # group 0: biases
    opt.add_param_group(
        {"params": g_weight, "weight_decay": WEIGHT_DECAY * batch * accumulate / NBS}
    )
    opt.add_param_group({"params": g_norm, "weight_decay": 0.0})
    lf = lambda x: (1 - x / epochs) * (1.0 - LRF) + LRF  # noqa: E731 (Ultralytics linear schedule)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)
    return opt, sched, lf, accumulate


def collate(batch):
    return tuple(zip(*batch, strict=True))


@torch.no_grad()
def predict(model, ims: list[Path], device, batch: int = 16) -> list[dict]:
    from torchvision.transforms.v2 import functional as F

    model.eval()
    out = []
    for i in range(0, len(ims), batch):
        chunk = ims[i : i + batch]
        x = [
            F.to_dtype(F.pil_to_tensor(Image.open(p).convert("RGB")), torch.float32, scale=True).to(
                device
            )
            for p in chunk
        ]
        for p, d in zip(chunk, model(x), strict=True):
            for b, s, c in zip(
                d["boxes"].tolist(), d["scores"].tolist(), d["labels"].tolist(), strict=True
            ):
                # label 0 = background: SSD / Faster R-CNN never emit it, but the sigmoid heads of
                # RetinaNet / FCOS can score it above conf 0.001 -> skip
                if c >= 1 and b[2] > b[0] and b[3] > b[1]:
                    out.append(
                        {"image_id": p.stem, "box_xyxy": b, "class_id": c - 1, "confidence": s}
                    )
    return out


def val_ap(dets: list[dict], ims: list[Path]) -> float:
    from evaluation.coco_ap import evaluate
    from records import Box, Prediction

    gts = {}
    for p in ims:
        w, h = Image.open(p).size
        boxes, cls = read_labels(p, w, h)
        gts[p.stem] = [
            Box(xyxy=tuple(b), class_id=int(c))
            for b, c in zip(boxes.tolist(), cls.tolist(), strict=True)
        ]
    preds = [Prediction(**d, source_action_id="base", device_backend="torch-fp32") for d in dets]
    return float(evaluate(preds, gts, max_det=MAX_DET)["AP50_95"] or 0.0)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (global seed for torchvision transforms)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cmd_train(a) -> int:
    seed_all(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    tr, names = read_split(a.data, "train")
    va, _ = read_split(a.data, "val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.fraction < 1:
        tr, va = tr[: max(2, int(len(tr) * a.fraction))], va[: max(2, int(len(va) * a.fraction))]
    g = torch.Generator().manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(
        YoloDetDataset(tr, train_transforms(a.model)), batch_size=a.batch, shuffle=True,
        num_workers=a.workers, collate_fn=collate, generator=g, drop_last=True, persistent_workers=a.workers > 0,
    )  # fmt: skip
    model = build_model(a.model, len(names), a.imgsz).to(device)
    opt, sched, lf, accumulate = recipe(model, a.epochs, a.batch)
    nb = len(dl)
    nw = max(round(WARMUP_EPOCHS * nb), 100)  # warmup iterations, as in Ultralytics
    params = [p for g in opt.param_groups for p in g["params"]]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best, log = 0, -1.0, a.out / "results.csv"
    last = a.out / "last.pt"
    if last.exists():  # resume an interrupted run
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        torch.set_rng_state(ck["rng"].cpu())  # map_location moved it to the GPU
    else:
        log.write_text("epoch,lr,loss,val_ap50_95,seconds\n")
        (a.out / "args.json").write_text(
            json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2)
        )
    last_step = -1
    opt.zero_grad(set_to_none=True)
    for ep in range(start, a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for it, (x, y) in enumerate(dl):
            ni = it + nb * ep
            if ni <= nw:  # warmup: lr (biases from WARMUP_BIAS_LR), momentum, accumulation ramp
                accumulate = max(1, round(float(np.interp(ni, [0, nw], [1, NBS / a.batch]))))
                for j, gr in enumerate(opt.param_groups):
                    gr["lr"] = float(np.interp(ni, [0, nw], [WARMUP_BIAS_LR if j == 0 else 0.0,
                                                            gr["initial_lr"] * lf(ep)]))  # fmt: skip
                    gr["momentum"] = float(np.interp(ni, [0, nw], [WARMUP_MOMENTUM, MOMENTUM]))
            x = [i.to(device, non_blocking=True) for i in x]
            y = [{k: v.to(device) for k, v in t.items()} for t in y]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = sum(model(x, y).values())
            if not math.isfinite(loss.item()):
                raise SystemExit(f"non-finite loss at epoch {ep} iter {it}")
            scaler.scale(loss / accumulate).backward()
            if ni - last_step >= accumulate:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, max_norm=CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                last_step = ni
            tot += loss.item()
        sched.step()
        ap = val_ap(predict(model, va, device), va)
        lr = opt.param_groups[0]["lr"]
        with log.open("a") as f:
            f.write(f"{ep + 1},{lr:.6g},{tot / len(dl):.5f},{ap:.5f},{time.time() - t0:.1f}\n")
        print(
            f"epoch {ep + 1}/{a.epochs} loss {tot / len(dl):.4f} val AP50:95 {ap:.4f}", flush=True
        )
        if ap > best:
            best = ap
            torch.save(
                {"model": model.state_dict(), "epoch": ep, "val_ap50_95": ap, "names": names},
                a.out / "best.pt",
            )
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "rng": torch.get_rng_state()}, last)  # fmt: skip
    return 0


def cmd_predict(a) -> int:
    ims, names = read_split(a.data, a.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.model, len(names), a.imgsz, pretrained=False).to(device)
    model.load_state_dict(torch.load(a.weights, map_location=device, weights_only=False)["model"])
    dets = predict(model, ims, device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for d in dets:
            f.write(
                json.dumps(
                    {
                        **d,
                        "source_action_id": "base",
                        "device_backend": "torch-fp32",
                        "synthetic": False,
                    }
                )
                + "\n"
            )
    print(f"{len(ims)} images, {len(dets)} predictions -> {a.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("train", "predict"):
        p = sub.add_parser(c)
        p.add_argument("--model", choices=["ssdlite", "frcnn", "retinanet", "fcos"], required=True)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--imgsz", type=int, default=640)
        p.add_argument("--out", type=Path, required=True)
    t = sub.choices["train"]
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--fraction", type=float, default=1.0, help="smoke tests only")
    p = sub.choices["predict"]
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split", default="test")
    a = ap.parse_args()
    return cmd_train(a) if a.cmd == "train" else cmd_predict(a)


if __name__ == "__main__":
    sys.exit(main())
