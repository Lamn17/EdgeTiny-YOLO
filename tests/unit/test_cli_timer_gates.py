import time

import pytest

from cli import EXIT_CONFIG, EXIT_HW, main
from profiling.stage_timer import StageTimer
from tests.conftest import REPO


def test_timer_unmeasured_is_none_and_accumulates():
    synced = []
    t = StageTimer(sync=lambda: synced.append(1))
    with t.stage("preprocess"):
        time.sleep(0.001)
    with t.stage("accelerator_infer", synchronize=True):
        pass
    with t.stage("preprocess"):
        pass
    m = t.measured()
    assert m["preprocess"] >= 1.0 and m["decode"] is None and synced == [1]
    with pytest.raises(KeyError), t.stage("bogus"):
        pass


@pytest.mark.parametrize(
    ("device", "cfg_name"),
    [("jetson", "jetson_tensorrt"), ("hailo", "hailo8"), ("qualcomm", "qualcomm_htp")],
)
def test_env_check_nonzero_without_hardware(device, cfg_name, capsys):
    from backends import backend_class

    if backend_class(device).probe().ready:
        pytest.skip("device present")
    assert (
        main(
            [
                "env-check",
                "--device",
                device,
                "--config",
                str(REPO / "configs" / "edge_devices" / f"{cfg_name}.yaml"),
            ]
        )
        == EXIT_HW
    )


def test_env_check_dry_run_ok_and_mismatch_rejected():
    cfg = str(REPO / "configs" / "edge_devices" / "hailo8.yaml")
    assert main(["env-check", "--device", "hailo", "--config", cfg, "--dry-run"]) == 0
    assert main(["env-check", "--device", "jetson", "--config", cfg]) == EXIT_CONFIG


def test_device_command_refuses_cpu_substitution():
    from backends import backend_class

    if backend_class("hailo").probe().ready:
        pytest.skip("device present")
    cfg = str(REPO / "configs" / "eval_visdrone_ap.yaml")
    dev = str(REPO / "configs" / "edge_devices" / "hailo8.yaml")
    args = ["--device", "hailo", "--config", cfg, "--device-config", dev, "--images", "x.jpg"]
    assert main(["baseline", *args]) == EXIT_HW
