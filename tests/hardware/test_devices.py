"""Manual hardware tests. They are SKIPPED (never passed) when equipment is unavailable.

Run on a device with:  DYSOD_HARDWARE=1 pytest -m hardware tests/hardware
"""

import os

import pytest

from backends import backend_class

pytestmark = pytest.mark.hardware


def _require(device: str):
    if os.environ.get("DYSOD_HARDWARE") != "1":
        pytest.skip("hardware tests disabled (set DYSOD_HARDWARE=1 on the target device)")
    probe = backend_class(device).probe()
    if not probe.ready:
        pytest.skip(f"{device} unavailable: {'; '.join(probe.blockers)}")
    return probe


@pytest.mark.parametrize("device", ["jetson", "hailo", "qualcomm"])
def test_device_detected(device):
    probe = _require(device)
    assert probe.sdk_found and probe.device_found


@pytest.mark.parametrize("device", ["jetson", "hailo", "qualcomm"])
def test_accelerator_execution_proof(device):
    _require(device)
    pytest.skip("Sprint B: backend-native accelerator evidence collection not implemented yet")


@pytest.mark.parametrize("device", ["jetson", "hailo", "qualcomm"])
def test_repeated_profiling_with_thermal_logging(device):
    _require(device)
    pytest.skip(
        "Sprint B: on-device profiling (20+ runs, temperature/clock logging) not implemented yet"
    )
