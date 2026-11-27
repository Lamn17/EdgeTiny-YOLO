import numpy as np
import pytest

from backends import (
    AcceleratorStatus,
    BackendUnavailableError,
    HailoBackend,
    QNNBackend,
    TensorRTBackend,
    backend_class,
)

HW_BACKENDS = [TensorRTBackend, HailoBackend, QNNBackend]


@pytest.mark.parametrize("cls", HW_BACKENDS)
def test_hw_backend_truthful_when_sdk_missing(cls):
    probe = cls.probe()
    if probe.ready:
        pytest.skip(f"{cls.name} SDK + device present; truthful-error path not testable here")
    assert probe.blockers, "a non-ready probe must list blockers"
    with pytest.raises(BackendUnavailableError) as e:
        cls()
    msg = str(e.value)
    assert "No CPU fallback" in msg


def test_registry_has_no_fallback_chain():
    assert backend_class("hailo") is HailoBackend
    assert backend_class("jetson") is TensorRTBackend
    assert backend_class("qualcomm") is QNNBackend
    with pytest.raises(ValueError):
        backend_class("cpu")


def test_reference_backend_with_tiny_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    from backends.onnxruntime_cpu import ReferenceONNXBackend
    from detection.decode_nms import OutputLayout

    # graph: out = ReduceMean(x over HW) broadcast into a constant-shaped (1, 7, 1) "head"
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 7, 1])
    const = helper.make_node(
        "Constant",
        [],
        ["c"],
        value=helper.make_tensor("c", TensorProto.FLOAT, [1, 7, 1], [16, 16, 8, 8, 0.9, 0.0, 0.0]),
    )
    mean = helper.make_node("ReduceMean", ["images"], ["m"], keepdims=1)
    flat = helper.make_node("Reshape", ["m", "shape"], ["mf"])
    shape = helper.make_node(
        "Constant", [], ["shape"], value=helper.make_tensor("s", TensorProto.INT64, [3], [1, 1, 1])
    )
    mul = helper.make_node("Mul", ["mf", "zero"], ["mz"])
    zero = helper.make_node(
        "Constant", [], ["zero"], value=helper.make_tensor("z", TensorProto.FLOAT, [], [0.0])
    )
    add = helper.make_node("Add", ["c", "mz"], ["output0"])
    g = helper.make_graph([const, mean, shape, flat, zero, mul, add], "tiny", [x], [y])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # keep loadable by older onnxruntime releases
    p = tmp_path / "tiny.onnx"
    onnx.save(model, p)

    be = ReferenceONNXBackend()
    be.load_artifact(p, "tiny")
    assert be.input_hw == (32, 32)
    out = be.infer(be.prepare_input(np.zeros((32, 32, 3), np.uint8)))
    assert out.shape == (1, 7, 1)
    md = be.metadata()
    assert md.accelerator_status is AcceleratorStatus.NOT_APPLICABLE
    assert (
        md.output_layout is OutputLayout.YOLOV8_RAW
        and "CPUExecutionProvider" in md.accelerator_evidence[0]
    )


def test_qnn_partition_report_parsing():
    from backends.qnn_htp import parse_partition_report

    log = "INFO: [Qnn Delegate] TfLiteQnnDelegate delegate: 289 nodes delegated out of 289 nodes with 1 partitions.\n"
    assert parse_partition_report(log) == (289, 289, 1)
    assert parse_partition_report("nothing here") is None


def test_hailo_nms_by_class_decoding():
    from backends.hailort import nms_by_class_to_decoded

    per_class = [np.zeros((0, 5)), np.array([[0.1, 0.2, 0.5, 0.6, 0.9]])]
    out = nms_by_class_to_decoded(per_class, (640, 320))
    np.testing.assert_allclose(out["boxes"], [[0.2 * 320, 0.1 * 640, 0.6 * 320, 0.5 * 640]])
    assert list(out["class_ids"]) == [1] and out["scores"][0] == 0.9
