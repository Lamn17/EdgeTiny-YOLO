# EdgeTiny-YOLO: Tiny-Object Detection on Edge Accelerators

<p align="center"><b>Research implementation of EdgeTiny-YOLO for UAV tiny-object detection<br>and evaluation on Hailo-8, Qualcomm HTP, and Jetson Xavier NX</b></p>

<p align="center">
  <a href="https://github.com/Lamn17/EdgeTiny-YOLO"><img alt="GitHub" src="https://img.shields.io/badge/code-EdgeTiny--YOLO-181717?logo=github"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Base model" src="https://img.shields.io/badge/base-YOLO11n-00A67E">
</p>

EdgeTiny-YOLO adapts YOLO11n for detecting tiny objects in UAV images. This repository provides model and device configurations, data preparation, training and export scripts, the `dysod` evaluation package, and tests. The intended datasets are VisDrone2019-DET, SODA-A, and SeaDronesSee ODv2. Accelerator routes target Hailo-8 INT8, Qualcomm HTP INT8, and Jetson Xavier NX TensorRT FP16.

## Highlights

- **CCG:** a convex context gate in place of the final backbone attention block.
- **DPD-Rep:** detail downsampling branches used during training and folded before export.
- **Margin-shifted DFL:** a training-time adjustment with an 8-bin regression head.
- **Device-aware evaluation:** the CLI records backend identity and rejects missing hardware.
- **Frozen splits:** manifests record split information and file hashes.

## Repository Layout

```text
EdgeTiny-YOLO/
├── configs/              model, dataset, evaluation, ablation, and device YAMLs
├── envs/                 environment setup and Python requirements
├── scripts/
│   ├── data/             manifests and YOLO dataset preparation
│   ├── train/            Ultralytics and torchvision training
│   ├── export/           Hailo and LiteRT export
│   ├── eval/             AP evaluation and prediction utilities
│   └── tools/            model statistics and board utilities
├── src/                  installed dysod CLI and Python modules
├── tests/                unit and hardware-gated tests
├── pyproject.toml
└── README.md
```

## Installation

Use Python 3.10 or newer. Create a virtual environment for host evaluation:

```bash
git clone https://github.com/Lamn17/EdgeTiny-YOLO.git
cd EdgeTiny-YOLO
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
dysod --help
```

Training, LiteRT export, Hailo compilation, and board runtime use separate environments; see [envs/README.md](envs/README.md). Dataset images, weights, compiled models, and vendor SDKs are not included.

## Dataset Preparation

For VisDrone, the configuration expects `VisDrone_original/VisDrone2019-DET-{train,val,test-dev}` below `DYSOD_DATA_ROOT`. Change [configs/datasets/visdrone.yaml](configs/datasets/visdrone.yaml) if your layout differs.

```bash
export DYSOD_DATA_ROOT=/path/to/datasets
dysod manifest --config configs/datasets/visdrone.yaml
dysod split-train --config configs/datasets/visdrone.yaml --split train
python scripts/data/make_yolo_dataset.py \
  --manifest-dir data/manifests/visdrone2019-det \
  --splits train:train_detector val:val \
  --old-root "$DYSOD_DATA_ROOT" --new-root "$DYSOD_DATA_ROOT" \
  --class-names pedestrian,people,bicycle,car,van,truck,tricycle,awning-tricycle,bus,motor \
  --out /path/to/visdrone_detector_yolo
```

The builder checks hashes and symlinks the images. SODA-A and SeaDronesSee have separate preparation scripts under `scripts/data/`.

## Quick Start

Train in the GPU environment. `--blocks` registers the custom modules required by the model YAML:

```bash
python scripts/train/train_detector.py \
  --data /path/to/visdrone_detector_yolo/data.yaml \
  --weights configs/edgetiny_yolo.yaml --init yolo11n.pt --blocks \
  --batch 16 --seed 0 --project runs --name edgetiny_visdrone_s0
```

Export ONNX in the same environment:

```bash
yolo export model=runs/edgetiny_visdrone_s0/weights/best.pt \
  format=onnx imgsz=640 opset=11 simplify=True
```

| Target | Format | Tool |
| --- | --- | --- |
| Raspberry Pi 5 + Hailo-8 | INT8 HEF | `scripts/export/compile_hailo.py` in Hailo DFC 3.34 |
| RUBIK Pi 3 + Qualcomm HTP | INT8 LiteRT | `scripts/export/export_litert.py` in the LiteRT export environment |
| Jetson Xavier NX | TensorRT FP16 | `trtexec` on the Jetson |

For example, compile a Hailo model on an x86 host with DFC installed:

```bash
python scripts/export/compile_hailo.py \
  --onnx best.onnx --imgsz 640 --calib-dir /path/to/calibration_images \
  --n-calib 64 --num-classes 10 --score-th 0.001 --iou-th 0.7 \
  --out edgetiny_yolo_640.hef
```

Keep calibration images separate from evaluation images. Set `base_640` in the matching file under `configs/edge_devices/` to the compiled artifact. Run on the target board:

```bash
dysod env-check --device hailo --config configs/edge_devices/hailo8.yaml
dysod baseline --device hailo --config configs/eval_visdrone_ap.yaml \
  --device-config configs/edge_devices/hailo8.yaml \
  --images "$DYSOD_DATA_ROOT/VisDrone_original/VisDrone2019-DET-test-dev/images" \
  --run-id edgetiny_hailo
python scripts/eval/eval_visdrone.py \
  --config configs/eval_visdrone_ap.yaml --split test \
  --predictions results/predictions/edgetiny_hailo.jsonl \
  --output results/ap_edgetiny_hailo.json
```

## Configuration Guide

- `configs/edgetiny_yolo.yaml` defines CCG, DPD-Rep, and DFL settings.
- `configs/ablations/` contains component variants; `configs/baselines/` contains the custom baseline YAML. Stock YOLO baselines come from Ultralytics.
- `configs/datasets/` specifies dataset paths and manifest rules.
- `configs/eval_visdrone_ap.yaml` defines AP evaluation. For an FP32 reference matched to Hailo's multi-label NMS, use `configs/eval_visdrone_ap_hailo_nms.yaml`.
- `configs/edge_devices/` records the backend, precision, artifact, and expected SDK for each device.

See [configs/README.md](configs/README.md) for the full configuration map.

## Outputs and Reproducibility

Default paths are `data/manifests/` for frozen manifests, `artifacts/` for compiled models, and `results/` for predictions and AP reports. Override them with `DYSOD_MANIFEST_ROOT`, `DYSOD_ARTIFACT_ROOT`, and `DYSOD_RESULTS_DIR`. Generated data and artifacts are ignored by Git.

Device commands return exit code 2 when required hardware or SDK support is unavailable. Other exit codes are 0 (success), 1 (configuration or usage), 3 (missing artifact), 4 (backend not validated), and 5 (protocol violation).

```bash
pytest -m "not hardware" -ra
```

Hardware tests require the corresponding board and SDK. Reproducing measurements also requires the specified datasets, checkpoints, calibration images, and physical devices.

## Troubleshooting

**Unknown custom block during training:** pass `--blocks` and install the package in the training environment.

**Dataset path cannot be resolved:** set `DYSOD_DATA_ROOT` and check the dataset YAML against the actual directory.

**Device or SDK unavailable:** run `dysod env-check` on the target board and check its device YAML.

**Compiled artifact missing:** update the device configuration to point at the generated model.

## Acknowledgements

This work uses Ultralytics YOLO11n as its base model and builds on the VisDrone, SODA-A, and SeaDronesSee datasets and their respective accelerator toolchains.
