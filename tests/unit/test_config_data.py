from pathlib import Path

import pytest
from pydantic import ValidationError

from configuration import (
    ConfigError,
    DatasetConfig,
    DeviceConfig,
    expand_env,
    load_device,
    load_experiment,
)
from dataio.annotations import AnnotationError, parse_visdrone_line
from dataio.manifest import (
    ProtocolViolation,
    build_manifests,
    check_split_integrity,
    load_manifest,
)
from records import ImageRecord

REPO = Path(__file__).resolve().parents[2]


def ds_cfg(**kw):
    base = dict(
        name="v", format="visdrone", root=Path("."), manifest_dir=Path("."), splits={"train": "t"}
    )
    return DatasetConfig(**{**base, **kw})


def test_env_expansion(monkeypatch):
    monkeypatch.setenv("FOO", "/data")
    assert expand_env({"a": ["${FOO}/x", "${BAR:-dflt}"]}) == {"a": ["/data/x", "dflt"]}
    monkeypatch.delenv("BAR", raising=False)
    with pytest.raises(ConfigError):
        expand_env("${BAR}")


@pytest.mark.parametrize(
    ("name", "device"),
    [
        ("jetson_tensorrt", "jetson"),
        ("hailo8", "hailo"),
        ("qualcomm_htp", "qualcomm"),
        ("cpu_onnx_reference", "reference"),
    ],
)
def test_shipped_device_configs_validate(name, device):
    cfg = load_device(REPO / "configs" / "edge_devices" / f"{name}.yaml")
    assert cfg.device == device and "base_640" in cfg.artifacts


@pytest.mark.parametrize("name", ["eval_visdrone_ap", "eval_visdrone_ap_hailo_nms"])
def test_shipped_experiment_configs_validate(monkeypatch, name):
    monkeypatch.setenv("DYSOD_DATA_ROOT", "/nonexistent")
    exp = load_experiment(REPO / "configs" / f"{name}.yaml")
    assert exp.model.num_classes == len(exp.model.class_names) == 10
    assert exp.dataset_config.name == "visdrone.yaml"
    assert exp.model.multi_label == (name == "eval_visdrone_ap_hailo_nms")


def test_device_backend_substitution_rejected():
    with pytest.raises(ValidationError, match="silent backend substitution"):
        DeviceConfig(device="hailo", backend="onnxruntime-cpu")


def test_config_typo_rejected():
    with pytest.raises(ValidationError):
        DeviceConfig(device="jetson", backend="tensorrt", artifactz={})


def test_visdrone_parser():
    cfg = ds_cfg(drop_category_ids=[11])
    b = parse_visdrone_line("684,8,273,116,1,4,0,0", cfg, "i")
    assert b.xyxy == (684, 8, 957, 124) and b.class_id == 3 and not b.ignore
    assert parse_visdrone_line("1,1,5,5,0,0,0,0", cfg, "i").ignore  # ignored region
    assert parse_visdrone_line("1,1,5,5,0,3,0,0", cfg, "i").ignore  # score 0 -> ignore
    assert parse_visdrone_line("1,1,5,5,1,11,0,0", cfg, "i") is None  # dropped "others"
    with pytest.raises(AnnotationError):
        parse_visdrone_line("1,1,5", cfg, "i")
    with pytest.raises(AnnotationError):
        parse_visdrone_line("1,1,-5,5,1,1,0,0", cfg, "i")


def _rec(i, split, group):
    return ImageRecord(
        image_id=i, path=Path(f"{i}.png"), original_hw=(1, 1), split=split, group_id=group
    )


def test_split_integrity_detects_leakage():
    ok = {"train": [_rec("a", "train", "g1")], "val": [_rec("b", "val", "g2")]}
    assert check_split_integrity(ok, require_groups=True) == []
    leak = {"train": [_rec("a", "train", "g1")], "val": [_rec("b", "val", "g1")]}
    assert any("leaks" in p for p in check_split_integrity(leak, require_groups=True))
    dup = {"train": [_rec("a", "train", "g1")], "val": [_rec("a", "val", "g2")]}
    assert any("both" in p for p in check_split_integrity(dup, require_groups=True))
    assert any("empty" in p for p in check_split_integrity({"train": []}, require_groups=False))


def test_manifest_build_verify_and_immutability(fixture_root, tmp_path):
    cfg = DatasetConfig(
        name="fixture",
        format="visdrone",
        root=fixture_root,
        manifest_dir=tmp_path,
        splits={"train": "train", "val": "val", "test": "test"},
        group_id_regex=r"^([a-z]+[0-9]+)_",
    )
    summary = build_manifests(cfg)
    assert summary["splits"]["train"]["n_images"] == 6
    recs = load_manifest(tmp_path, "val")
    assert all(r.sha256 and r.group_id for r in recs)
    with pytest.raises(ProtocolViolation, match="immutable"):
        build_manifests(cfg)
    (tmp_path / "val.jsonl").write_text((tmp_path / "val.jsonl").read_text() + "\n")
    with pytest.raises(ProtocolViolation, match="checksum"):
        load_manifest(tmp_path, "val")


def test_split_by_groups_disjoint_and_balanced():
    from dataio.manifest import split_by_groups

    recs = [_rec(f"i{g}_{k}", "train", f"g{g}") for g in range(20) for k in range(g % 5 + 1)]
    out = split_by_groups(recs, {"detector": 0.7, "policy": 0.3}, seed=0)
    gd = {r.group_id for r in out["detector"]}
    gp = {r.group_id for r in out["policy"]}
    assert not gd & gp and len(out["detector"]) + len(out["policy"]) == len(recs)
    assert abs(len(out["detector"]) / len(recs) - 0.7) < 0.1
    assert out == split_by_groups(recs, {"detector": 0.7, "policy": 0.3}, seed=0)


def test_group_overlap_report_mode():
    leak = {"train": [_rec("a", "train", "g1")], "val": [_rec("b", "val", "g1")]}
    assert check_split_integrity(leak, require_groups=True, allow_group_overlap=True) == []
