from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from configuration import ExperimentConfig, ModelConfig

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def fixture_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Tiny VisDrone-layout dataset: <split>/{images,annotations}, 2 sequences per split."""
    root = tmp_path_factory.mktemp("fixture")
    rng = np.random.default_rng(0)
    for split, n in (("train", 6), ("val", 4), ("test", 4)):
        img_dir, ann_dir = root / split / "images", root / split / "annotations"
        img_dir.mkdir(parents=True)
        ann_dir.mkdir(parents=True)
        for i in range(n):
            stem = f"{split}{i % 2:02d}_{i:05d}"
            Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(
                img_dir / f"{stem}.png"
            )
            # VisDrone line: x,y,w,h,score,category,truncation,occlusion (category 0 = ignored region)
            (ann_dir / f"{stem}.txt").write_text(
                "4,4,10,8,1,1,0,0\n30,20,6,6,1,4,0,0\n0,0,5,5,0,0,0,0\n"
            )
    return root


@pytest.fixture
def model_cfg() -> ModelConfig:
    return ModelConfig(num_classes=3, class_names=["a", "b", "c"])


@pytest.fixture
def exp_cfg(model_cfg: ModelConfig) -> ExperimentConfig:
    return ExperimentConfig(name="t", dataset_config=Path("x.yaml"), model=model_cfg)
