# Environments

Use separate virtual environments for host evaluation, GPU training, LiteRT export, and vendor SDKs. The project requires Python 3.10 or newer.

## Host evaluation and tests

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -m "not hardware" -ra
```

On a board running only the CLI, use `pip install -e .`; add `.[reference]` for ONNX CPU reference, `.[parquet]` for Parquet, or `.[remote]` for the SSH helper. Install the vendor runtime separately.

## GPU training

Install the PyTorch and torchvision builds appropriate to your CUDA driver, then:

```bash
python -m venv .venv-train
source .venv-train/bin/activate
python -m pip install torch torchvision
python -m pip install -e . -r envs/train.txt
```

`train.txt` records the Ultralytics version observed in the development environment. The custom blocks use Ultralytics internals, so check compatibility before upgrading.

## LiteRT export

Use a separate venv and the appropriate PyTorch build:

```bash
python -m venv .venv-export
source .venv-export/bin/activate
python -m pip install torch torchvision
python -m pip install -e . -r envs/export.txt
```

`export.txt` records the LiteRT and quantizer versions observed in the development environment. Validate export with the intended checkpoint and calibration images.

## Hailo compilation and board runtimes

Hailo compilation requires Dataflow Compiler 3.34 on an x86 host. Activate its vendor-provided environment (often `hailo_env`) and install this project plus `onnx`, `numpy`, and `Pillow` there. HailoRT on Raspberry Pi, Qualcomm HTP runtime on RUBIK Pi, and TensorRT on Jetson must be installed from vendor distributions. They are hardware and OS specific and are not portable pip requirements.

Check a prepared target with `dysod env-check --device DEVICE --config CONFIG`.
