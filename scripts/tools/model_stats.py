"""Parameters and GFLOPs of every compared model at 640x640 with ten classes (Table of baselines).

Ultralytics models are counted after Conv+BN fusion, in the deployed form (the same convention as
``model.info()`` in Ultralytics: GFLOPs = 2 x MACs). torchvision models are counted as built for
training (``scripts/train/train_torchvision.py``); FLOPs come from ``torch.utils.flop_counter`` on one
640x640 image through backbone + FPN + heads (RPN/NMS excluded).

Run with the project venv:  .venv/bin/python scripts/tools/model_stats.py
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "train"))
NC, SZ = 10, 640


def ultra(yaml: str, blocks: bool = False):
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops

    if blocks:
        from detection import fbrt_blocks as fbrt
        from detection.modules import register

        register()
        fbrt.register()
    m = DetectionModel(yaml, nc=NC, verbose=False).eval()
    for (
        mod
    ) in m.modules():  # fold structural re-parameterisation branches, if the block provides it
        if hasattr(mod, "switch_to_deploy"):
            mod.switch_to_deploy()
    m.fuse(verbose=False)
    return sum(p.numel() for p in m.parameters()) / 1e6, get_flops(m, SZ)


def tv(name: str):
    from torch.utils.flop_counter import FlopCounterMode
    from train_torchvision import build_model

    m = build_model(name, NC, SZ, pretrained=False).eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    x = [torch.zeros(3, SZ, SZ)]
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x)
    return params, fc.get_total_flops() / 1e9


def main():
    import ultralytics

    cfg = Path(ultralytics.__file__).parent / "cfg" / "models"
    jobs = {
        "YOLO11n": lambda: ultra(str(cfg / "11" / "yolo11n.yaml")),
        "YOLO12n": lambda: ultra(str(cfg / "12" / "yolo12n.yaml")),
        "YOLO26n": lambda: ultra(str(cfg / "26" / "yolo26n.yaml")),
        "FBRT-YOLO-N": lambda: ultra(str(ROOT / "configs/baselines/fbrt_yolo_n.yaml"), True),
        "EdgeTiny-YOLO": lambda: ultra(str(ROOT / "configs/edgetiny_yolo.yaml"), True),
        "SSDLite": lambda: tv("ssdlite"),
        "Faster R-CNN": lambda: tv("frcnn"),
        "RetinaNet": lambda: tv("retinanet"),
        "FCOS": lambda: tv("fcos"),
    }
    out = {}
    for k, f in jobs.items():
        try:
            p, g = f()
            out[k] = {"params_M": round(p, 2), "gflops": round(g, 1)}
        except Exception as e:  # keep going, report the failure
            out[k] = {"error": f"{type(e).__name__}: {e}"[:200]}
        print(k, out[k], flush=True)
    (ROOT / "paper" / "figs" / "model_stats.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
