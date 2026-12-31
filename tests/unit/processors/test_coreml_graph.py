"""The CoreML graph rewrite must not change what a model computes."""

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from app.processors.utils import coreml_graph
from app.processors.utils.coreml_graph import optimize_for_coreml


def _model(nodes, inputs, initializers=(), outputs=("y",), opset=13):
    graph = helper.make_graph(
        nodes,
        "test",
        [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
            for n, shape in inputs.items()
        ],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in outputs],
        [
            numpy_helper.from_array(np.asarray(v), n)
            for n, v in dict(initializers).items()
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8
    )


def _run(model, feed):
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, feed)


def _ops(model):
    return {node.op_type for node in model.graph.node}


def _image(*shape):
    return np.random.default_rng(0).standard_normal(shape).astype(np.float32)


def _check(model, feed, removed):
    expected = _run(model, feed)
    rewritten = optimize_for_coreml(
        onnx.ModelProto.FromString(model.SerializeToString())
    )
    assert removed not in _ops(rewritten)
    for a, b in zip(expected, _run(rewritten, feed), strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    return rewritten


@pytest.mark.parametrize("mode", ["reflect", "constant"])
@pytest.mark.parametrize(
    "pads",
    [
        [0, 0, 3, 3, 0, 0, 3, 3],
        [0, 0, 1, 2, 0, 0, 0, 3],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0] * 8,
    ],
)
def test_pad(mode, pads):
    inputs = ["x", "pads"] + (["value"] if mode == "constant" else [])
    model = _model(
        [helper.make_node("Pad", inputs, ["y"], mode=mode)],
        {"x": [1, 2, 6, 5]},
        {"pads": np.array(pads, dtype=np.int64), "value": np.float32(0.5)},
    )
    _check(model, {"x": _image(1, 2, 6, 5)}, "Pad")


def test_unsupported_pad_mode_is_left_alone():
    model = _model(
        [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
        {"x": [1, 1, 4, 4]},
        {"pads": np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)},
    )
    assert "Pad" in _ops(optimize_for_coreml(model))


def test_batch_norm():
    params = {
        "scale": np.array([1.5, 0.5], np.float32),
        "bias": np.array([0.1, -2.0], np.float32),
        "mean": np.array([3.0, -1.0], np.float32),
        "var": np.array([4.0, 0.25], np.float32),
    }
    model = _model(
        [helper.make_node("BatchNormalization", ["x", *params], ["y"], epsilon=1e-3)],
        {"x": [1, 2, 4, 4]},
        params,
    )
    _check(model, {"x": _image(1, 2, 4, 4)}, "BatchNormalization")


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_flatten(axis):
    model = _model(
        [helper.make_node("Flatten", ["x"], ["y"], axis=axis)], {"x": [2, 3, 4, 5]}
    )
    _check(model, {"x": _image(2, 3, 4, 5)}, "Flatten")


@pytest.mark.parametrize("axis,index", [(1, 0), (1, 2), (1, -1), (-1, 3)])
def test_gather_single_index(axis, index):
    model = _model(
        [helper.make_node("Gather", ["x", "i"], ["y"], axis=axis)],
        {"x": [2, 3, 4]},
        {"i": np.array(index, dtype=np.int64)},
    )
    _check(model, {"x": _image(2, 3, 4)}, "Gather")


@pytest.mark.parametrize("opset", [11, 13, 17])
def test_reduce_l2(opset):
    model = _model(
        [helper.make_node("ReduceL2", ["x"], ["y"], axes=[1], keepdims=1)],
        {"x": [2, 3, 4]},
        opset=opset,
    )
    _check(model, {"x": _image(2, 3, 4)}, "ReduceL2")


@pytest.mark.parametrize("trans_b", [0, 1])
@pytest.mark.parametrize("bias", [True, False])
def test_gemm(trans_b, bias):
    weight = _image(5, 4) if trans_b else _image(4, 5)
    model = _model(
        [helper.make_node("Gemm", ["x", "w", *["b"] * bias], ["y"], transB=trans_b)],
        {"x": [2, 4]},
        {"w": weight, **({"b": _image(5)} if bias else {})},
    )
    _check(model, {"x": _image(2, 4)}, "Gemm")


def test_bias_of_a_product_is_not_joined_to_it():
    model = _model(
        [
            helper.make_node("MatMul", ["x", "w"], ["p"]),
            helper.make_node("Add", ["b", "p"], ["y"]),
        ],
        {"x": [2, 3, 4]},
        {"w": _image(4, 5), "b": _image(5)},
    )
    _check(model, {"x": _image(2, 3, 4)}, "Add")


def test_values_that_coreml_would_call_the_same_are_renamed():
    """RestoreFormerPlusPlus stopped working at the second launch because of them."""
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["/a/b"]),
            helper.make_node("Neg", ["/a/b"], ["_a_b"]),
            helper.make_node("Add", ["/a/b", "_a_b"], ["y"]),
        ],
        {"x": [1, 4]},
    )
    rewritten = _check(model, {"x": _image(1, 4)}, "Gemm")
    names = [o.replace("/", "_") for n in rewritten.graph.node for o in n.output]
    assert len(set(names)) == len(names)


def test_gemm_with_a_scale_is_kept():
    model = _model(
        [helper.make_node("Gemm", ["x", "w"], ["y"], alpha=2.0)],
        {"x": [2, 4]},
        {"w": _image(4, 5)},
    )
    assert "Gemm" in _ops(optimize_for_coreml(model))


def test_dynamic_shape_arithmetic_is_folded_away():
    """The exporter pattern that made CoreML reject the detectors."""
    model = _model(
        [
            helper.make_node("Shape", ["x"], ["shape"]),
            helper.make_node("Gather", ["shape", "zero"], ["batch"], axis=0),
            helper.make_node("Unsqueeze", ["batch", "axes"], ["batch1"]),
            helper.make_node("Concat", ["batch1", "rest"], ["target"], axis=0),
            helper.make_node("Reshape", ["x", "target"], ["y"]),
        ],
        {"x": ["N", 3, "H", "W"]},
        {
            "zero": np.array(0, np.int64),
            "axes": np.array([0], np.int64),
            "rest": np.array([-1], np.int64),
        },
    )
    x = _image(1, 3, 8, 8)
    rewritten = optimize_for_coreml(model, spatial_size=8)
    assert _ops(rewritten) == {"Reshape"}
    np.testing.assert_array_equal(_run(rewritten, {"x": x})[0], x.reshape(1, -1))


def test_weights_listed_as_inputs_become_constants():
    model = _model(
        [helper.make_node("Mul", ["x", "w"], ["y"])],
        {"x": [1, 4], "w": [1, 4]},
        {"w": np.full((1, 4), 2, np.float32)},
    )
    rewritten = optimize_for_coreml(model)
    assert [i.name for i in rewritten.graph.input] == ["x"]


@pytest.mark.parametrize("sizes", [[2, 4], None])
def test_split_before_opset_13(sizes):
    attrs = {"split": sizes} if sizes else {}
    node = helper.make_node("Split", ["x"], ["y", "z"], axis=1, **attrs)
    model = _model([node], {"x": [1, 6, 4, 4]}, outputs=("y", "z"), opset=11)
    _check(model, {"x": _image(1, 6, 4, 4)}, "Split")


def test_convolution_without_pads_gets_explicit_ones():
    node = helper.make_node("Conv", ["x", "w"], ["y"], strides=[2, 2])
    model = _model([node], {"x": [1, 3, 8, 8]}, {"w": _image(4, 3, 3, 3)})
    rewritten = _check(model, {"x": _image(1, 3, 8, 8)}, "Pad")
    (conv,) = (n for n in rewritten.graph.node if n.op_type == "Conv")
    pads = {a.name: list(a.ints) for a in conv.attribute}["pads"]
    assert pads == [0, 0, 0, 0]


def test_prepare_model_widens_listed_models(tmp_path):
    node = helper.make_node("Cast", ["x"], ["half"], to=TensorProto.FLOAT16)
    mul = helper.make_node("Mul", ["half", "w"], ["scaled"])
    back = helper.make_node("Cast", ["scaled"], ["y"], to=TensorProto.FLOAT)
    weights = {"w": np.full((1, 4), 0.5, np.float16)}
    source = tmp_path / "m.onnx"
    onnx.save(_model([node, mul, back], {"x": [1, 4]}, weights), str(source))
    for name, dtype in (
        ("CodeFormer", TensorProto.FLOAT),
        ("RestoreFormerPlusPlus", TensorProto.FLOAT16),
    ):
        path = coreml_graph.prepare_model(name, str(source), str(tmp_path / name))
        assert path != str(source)
        types = {w.data_type for w in onnx.load(path).graph.initializer}
        assert types == {dtype}


def test_compute_units(monkeypatch):
    monkeypatch.delenv("VISOMASTER_COREML_UNITS", raising=False)
    monkeypatch.setattr(
        coreml_graph.platform_support, "has_neural_engine", lambda: True
    )
    assert coreml_graph.compute_units("Inswapper128") == "CPUAndGPU"
    assert coreml_graph.compute_units("RealEsrganx2Plus") == "CPUAndNeuralEngine"
    monkeypatch.setenv("VISOMASTER_COREML_UNITS", "ALL")
    assert coreml_graph.compute_units("Inswapper128") == "ALL"


def test_widen_to_fp32():
    nodes = [
        helper.make_node("Cast", ["x"], ["half"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["half", "w"], ["scaled"]),
        helper.make_node("Cast", ["scaled"], ["y"], to=TensorProto.FLOAT),
    ]
    model = _model(nodes, {"x": [1, 4]}, {"w": np.full((1, 4), 0.5, np.float16)})
    widened = coreml_graph.widen_to_fp32(model)
    assert widened.graph.initializer[0].data_type == TensorProto.FLOAT
    x = _image(1, 4)
    np.testing.assert_array_equal(_run(widened, {"x": x})[0], x * 0.5)


def test_prepare_model_caches_and_notices_a_changed_file(tmp_path):
    source, cache = tmp_path / "net.onnx", str(tmp_path / "cache")
    node = helper.make_node("Flatten", ["x"], ["y"])
    onnx.save(_model([node], {"x": [1, 2, 3]}), str(source))

    first = coreml_graph.prepare_model("Net", str(source), cache)
    assert first != str(source)
    assert coreml_graph.prepare_model("Net", str(source), cache) == first

    onnx.save(_model([node], {"x": [1, 2, 3, 4]}), str(source))
    second = coreml_graph.prepare_model("Net", str(source), cache)
    assert second != first
    assert [p.name for p in (tmp_path / "cache" / "graphs").iterdir()] == [
        second.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    ]
    keys = {p.key: p.value for p in onnx.load(second).metadata_props}
    assert keys["COREML_CACHE_KEY"].isalnum()
    assert len(keys["COREML_CACHE_KEY"]) <= 64


def test_prepare_model_falls_back_to_the_original(tmp_path):
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    cache = tmp_path / "cache"
    path = coreml_graph.prepare_model("Broken", str(broken), str(cache))
    assert path == str(broken)
    if (cache / "graphs").is_dir():
        assert list((cache / "graphs").glob("*.tmp")) == []


def test_modnet_has_static_spatial_size():
    assert coreml_graph.STATIC_SPATIAL_SIZE["MODNet"] == 512


def test_prepare_model_skips_external_data_models(tmp_path):
    source = tmp_path / "unet.onnx"
    onnx.save(
        _model([helper.make_node("Flatten", ["x"], ["y"])], {"x": [1, 2, 3]}),
        str(source),
    )
    (tmp_path / "unet.onnx.data").write_bytes(b"external-weights")
    cache = tmp_path / "cache"
    assert coreml_graph.prepare_model("OSDFaceUNet", str(source), str(cache)) == str(
        source
    )
    assert not (cache / "graphs").exists()


def test_prepare_model_signature_distinguishes_model_names(tmp_path):
    source = tmp_path / "shared.onnx"
    onnx.save(
        _model([helper.make_node("Flatten", ["x"], ["y"])], {"x": [1, 2, 3]}),
        str(source),
    )
    cache = str(tmp_path / "cache")
    first = coreml_graph.prepare_model("ModelA", str(source), cache)
    second = coreml_graph.prepare_model("ModelB", str(source), cache)
    assert first != second
