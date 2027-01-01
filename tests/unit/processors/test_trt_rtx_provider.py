"""TensorRT-RTX provider: availability, provider lists and session options."""

import os
import shutil
from types import SimpleNamespace

import pytest

from app.processors.utils import platform_support, trt_rtx


@pytest.fixture
def nvidia_machine(monkeypatch):
    monkeypatch.setattr(platform_support, "has_cuda", lambda: True)
    monkeypatch.setattr(platform_support, "has_tensorrt", lambda: True)
    monkeypatch.setattr(platform_support, "has_coreml", lambda: False)
    monkeypatch.setattr(platform_support, "supports_trt_bf16", lambda gpu_id=0: True)
    monkeypatch.setattr(trt_rtx, "can_use", lambda gpu_id: True)


def test_default_only_when_installed(monkeypatch, nvidia_machine):
    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    offered = platform_support.available_execution_providers()
    assert offered[:3] == ["TensorRT-RTX", "TensorRT", "TensorRT-Engine"]
    assert platform_support.default_execution_provider() == "TensorRT-RTX"
    assert platform_support.default_torch_device() == "cuda:0"

    monkeypatch.setattr(trt_rtx, "is_installed", lambda: False)
    assert "TensorRT-RTX" not in platform_support.available_execution_providers()
    assert platform_support.default_execution_provider() == "TensorRT"


def test_not_offered_on_the_rtx_20_series(monkeypatch, nvidia_machine):
    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    monkeypatch.setattr(platform_support, "supports_trt_bf16", lambda gpu_id=0: False)
    assert "TensorRT-RTX" not in platform_support.available_execution_providers()
    assert platform_support.default_execution_provider() == "TensorRT"


def test_plugin_is_not_loaded_on_the_rtx_20_series(monkeypatch, nvidia_machine):
    loaded = []
    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    monkeypatch.setattr(trt_rtx, "can_use", loaded.append)
    monkeypatch.setattr(platform_support, "supports_trt_bf16", lambda gpu_id=0: False)
    platform_support.available_execution_providers()
    assert not loaded


@pytest.mark.parametrize("broken", ["_register", "_gpu_device"])
def test_not_offered_when_the_plugin_does_not_work(monkeypatch, capsys, broken):
    def fail(*args):
        raise RuntimeError("driver too old")

    monkeypatch.setattr(platform_support, "has_cuda", lambda: True)
    monkeypatch.setattr(platform_support, "has_tensorrt", lambda: True)
    monkeypatch.setattr(platform_support, "has_coreml", lambda: False)
    monkeypatch.setattr(platform_support, "supports_trt_bf16", lambda gpu_id=0: True)
    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    monkeypatch.setattr(trt_rtx, "_register", lambda: None)
    monkeypatch.setattr(trt_rtx, "_gpu_device", lambda gpu_id: object())
    monkeypatch.setattr(trt_rtx, broken, fail)
    trt_rtx.can_use.cache_clear()
    try:
        for _ in range(2):
            offered = platform_support.available_execution_providers()
            assert offered == ["TensorRT", "TensorRT-Engine", "CUDA", "CPU"]
    finally:
        trt_rtx.can_use.cache_clear()
    assert capsys.readouterr().out.count("driver too old") == 1  # Said once


def test_offered_for_the_gpu_that_visomaster_uses(monkeypatch, nvidia_machine):
    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    monkeypatch.setattr(
        platform_support, "supports_trt_bf16", lambda gpu_id=0: gpu_id == 1
    )
    assert "TensorRT-RTX" not in platform_support.available_execution_providers(0)
    assert "TensorRT-RTX" in platform_support.available_execution_providers(1)
    assert platform_support.default_execution_provider(0) == "TensorRT"
    assert platform_support.default_execution_provider(1) == "TensorRT-RTX"
    assert platform_support.default_torch_device(1) == "cuda:1"


@pytest.mark.parametrize("gpu_id, used", [(0, "TensorRT"), (1, "TensorRT-RTX")])
def test_unknown_saved_provider_becomes_the_default_of_the_gpu(
    monkeypatch, nvidia_machine, gpu_id, used
):
    from unittest.mock import MagicMock

    from app.ui.widgets.actions import control_actions

    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    monkeypatch.setattr(platform_support, "supports_trt_bf16", lambda gpu=0: gpu == 1)
    monkeypatch.setattr(control_actions, "clear_gpu_memory", lambda window: None)
    monkeypatch.setattr(control_actions, "cancel_restorer_update", lambda window: None)
    window = MagicMock(gpu_id=gpu_id, control={"ProvidersPrioritySelection": "CoreML"})
    window._batch_update_in_progress = False
    control_actions.change_execution_provider(window)
    window.function_worker.switch_providers_priority.assert_called_once_with(used)
    assert window.control["ProvidersPrioritySelection"] == used


def test_models_processor_starts_with_the_tensorrt_providers(
    monkeypatch, nvidia_machine
):
    from app.processors.models_processor import ModelsProcessor

    monkeypatch.setattr(trt_rtx, "is_installed", lambda: True)
    processor = SimpleNamespace(gpu_id=0, trt_ep_options={}, cuda_ep_options={})
    names = [
        provider[0] if isinstance(provider, tuple) else provider
        for provider in ModelsProcessor._default_providers(processor)
    ]
    assert names == [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_not_installed_when_onnxruntime_cannot_load_plugins(monkeypatch):
    import onnxruntime

    monkeypatch.setattr(trt_rtx.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(
        onnxruntime, "register_execution_provider_library", None, raising=False
    )
    assert trt_rtx.is_installed()
    monkeypatch.delattr(onnxruntime, "register_execution_provider_library")
    assert not trt_rtx.is_installed()


@pytest.mark.parametrize("installed", [False, True])
def test_refusal_tells_a_missing_plugin_from_an_old_gpu(monkeypatch, installed):
    from app.processors import models_processor

    monkeypatch.setattr(models_processor, "TENSORRT_AVAILABLE", True)
    monkeypatch.setattr(models_processor, "trt", object())
    monkeypatch.setattr(trt_rtx, "is_installed", lambda: installed)
    monkeypatch.setattr(platform_support, "supports_trt_bf16", lambda gpu_id=0: False)
    processor = models_processor.ModelsProcessor.__new__(
        models_processor.ModelsProcessor
    )
    processor.gpu_id = 1
    with pytest.raises(
        RuntimeError, match="GPU 1 cannot" if installed else "not installed"
    ):
        processor.update_provider_configuration("TensorRT-RTX")


def _device(**metadata):
    return SimpleNamespace(device=SimpleNamespace(metadata=metadata))


@pytest.mark.parametrize("key", ["LUID", "pci_bus_id"])
def test_device_is_found_by_identity_not_by_position(key):
    """GPU 0 is an old card that the plugin leaves out; the others are swapped."""
    gpus = [{"LUID": None, "pci_bus_id": None, key: name} for name in "abc"]
    devices = [_device(**{key: "c"}), _device(**{key: "b"})]
    assert trt_rtx._match_device(devices, gpus, 1) is devices[1]
    assert trt_rtx._match_device(devices, gpus, 2) is devices[0]
    for gpu_id in (0, 3, -1):
        with pytest.raises(RuntimeError, match=f"GPU {gpu_id}"):
            trt_rtx._match_device(devices, gpus, gpu_id)


def test_device_is_refused_when_the_match_is_not_certain():
    unknown = {"LUID": None, "pci_bus_id": "a"}
    with pytest.raises(RuntimeError):  # nothing in common
        trt_rtx._match_device([_device(), _device()], [unknown, unknown], 0)
    twins = [{"LUID": "a", "pci_bus_id": None}] * 2  # linked cards share a LUID
    with pytest.raises(RuntimeError):
        trt_rtx._match_device([_device(LUID="a")], twins, 0)
    with pytest.raises(RuntimeError):  # no device at all
        trt_rtx._match_device([], [unknown], 0)


def test_single_gpu_needs_no_identity():
    device = _device()
    assert trt_rtx._match_device([device], [{"LUID": None}], 0) is device
    with pytest.raises(RuntimeError):
        trt_rtx._match_device([device], [{"LUID": None}], 1)


def test_constants_are_folded_on_the_gpu_of_the_model(monkeypatch):
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper

    from app.processors.utils import trt_rtx_repairs

    asked = []

    def session(source, options, providers):
        asked.extend(providers)
        shutil.copy(source, options.optimized_model_filepath)

    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    value = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    model = helper.make_model(helper.make_graph([], "g", [value], [value]))
    assert isinstance(trt_rtx_repairs._fold_constants(model, 1), onnx.ModelProto)
    assert asked == [("CUDAExecutionProvider", {"device_id": 1})]


def test_runs_torch_on_the_gpu():
    assert platform_support.torch_device_for_provider("TensorRT-RTX", 1) == (
        "cuda:1",
        "cuda",
    )


def test_rtx_profile_options_translates_and_filters_static_inputs(tmp_path):
    """Static v0.0.3 spatial inputs are stripped; dynamic K/V profiles map to nv_profile_*."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info(
        "x_noisy_plus_lq_latent", TensorProto.FLOAT, [1, 16, 64, 64]
    )
    k = helper.make_tensor_value_info(
        "input_blocks_4_1_attention_k_ext", TensorProto.FLOAT, [1, 10, 32, "kv_len_32"]
    )
    y = helper.make_tensor_value_info("unet_output", TensorProto.FLOAT, [1, 8, 64, 64])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x_noisy_plus_lq_latent"], ["unet_output"])],
        "unet_profile_test",
        [x, k],
        [y],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 9
    path = tmp_path / "unet.onnx"
    onnx.save(model, str(path))

    translated = trt_rtx._rtx_profile_options(
        str(path),
        {
            "trt_profile_min_shapes": "x_noisy_plus_lq_latent:1x16x64x64,input_blocks_4_1_attention_k_ext:1x10x32x1",
            "trt_profile_opt_shapes": "x_noisy_plus_lq_latent:1x16x64x64,input_blocks_4_1_attention_k_ext:1x10x32x1024",
            "trt_profile_max_shapes": "x_noisy_plus_lq_latent:1x16x64x64,input_blocks_4_1_attention_k_ext:1x10x32x16384",
        },
    )
    assert translated == {
        "nv_profile_min_shapes": "input_blocks_4_1_attention_k_ext:1x10x32x1",
        "nv_profile_opt_shapes": "input_blocks_4_1_attention_k_ext:1x10x32x1024",
        "nv_profile_max_shapes": "input_blocks_4_1_attention_k_ext:1x10x32x16384",
    }


def _fake_onnxruntime(monkeypatch, active_providers):
    import onnxruntime

    created = {}

    class Options:
        def __init__(self):
            self.devices, self.providers, self.fixed = [], [], {}

        def add_free_dimension_override_by_name(self, name, size):
            self.fixed[name] = size

        def add_provider_for_devices(self, devices, options):
            self.devices.append((devices, options))

        def add_provider(self, name, options):
            self.providers.append((name, options))

    class Session:
        def get_providers(self):
            return active_providers

        def get_outputs(self):
            return []

    def session(path, sess_options=None):
        created.update(path=path, options=sess_options)
        return Session()

    monkeypatch.setattr(trt_rtx, "_register", lambda: None)
    monkeypatch.setattr(trt_rtx, "_gpu_device", lambda gpu_id: f"gpu{gpu_id}")
    monkeypatch.setattr(onnxruntime, "SessionOptions", Options)
    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    return created


def test_session_uses_rtx_first_then_cuda_on_the_same_stream(monkeypatch, tmp_path):
    created = _fake_onnxruntime(monkeypatch, [trt_rtx.EP_NAME, "CUDAExecutionProvider"])
    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path))
    configured = []
    monkeypatch.setattr(trt_rtx, "_file_in_precision", lambda name, path, *_: path)
    trt_rtx.create_session(
        "a/b", "m.onnx", 0, configured.append, {"device_id": 0}, stream_handle="42"
    )
    options = created["options"]
    assert configured == [options]
    assert options.devices == [
        (
            ["gpu0"],
            {
                "nv_runtime_cache_path": str(tmp_path / "a_b"),
                "enable_cuda_graph": "0",
                "nv_persistent_context_memory": "1",
                "user_compute_stream": "42",
            },
        )
    ]
    assert options.providers == [
        ("CUDAExecutionProvider", {"device_id": "0", "user_compute_stream": "42"})
    ]
    assert (tmp_path / "a_b").is_dir()


def test_outputs_are_never_left_to_the_memory_shared_by_the_sessions(monkeypatch):
    import gc
    import weakref

    import numpy as np
    import onnxruntime
    import torch
    from onnx import TensorProto, helper

    size = [1, 4]
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["fixed"]),
            helper.make_node("Identity", ["x"], ["dynamic"]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, size)],
        [
            helper.make_tensor_value_info("fixed", TensorProto.FLOAT, size),
            helper.make_tensor_value_info("dynamic", TensorProto.FLOAT, ["n", 4]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    session = trt_rtx._own_output_memory(
        onnxruntime.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        ),
        0,
    )
    session.disable_fallback()

    # No GPU here: the Torch memory is on the CPU and the bindings are only recorded.
    empty, bound, buffers = torch.empty, [], []

    def cpu_empty(shape, dtype, device):
        assert device == "cuda:0"
        buffers.append(empty(shape, dtype=dtype))
        return buffers[-1]

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(
        onnxruntime.IOBinding, "bind_output", lambda self, *args: bound.append(args)
    )
    binding = session.io_binding()
    binding.bind_output("fixed", "cuda", 0)
    assert bound == [("fixed", "cuda", 0, np.float32, (1, 4), buffers[0].data_ptr())]
    buffers[0].copy_(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert binding.copy_outputs_to_cpu()[0].tolist() == [[1.0, 2.0, 3.0, 4.0]]

    # A cleared binding forgets its memory, and starts again.
    binding.clear_binding_outputs()
    assert binding._buffers == {}

    # Memory chosen by the caller is left alone.
    session.io_binding().bind_output("fixed", "cuda", 0, np.float32, [1, 4], 123)
    assert bound[-1] == ("fixed", "cuda", 0, np.float32, [1, 4], 123)

    # Unloading the model frees it at once, without waiting for the collector.
    gc.disable()
    try:
        alive = weakref.ref(session)
        del binding, session
        assert alive() is None
    finally:
        gc.enable()


def test_session_refused_when_rtx_took_nothing(monkeypatch, tmp_path):
    _fake_onnxruntime(monkeypatch, ["CUDAExecutionProvider"])
    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(trt_rtx, "_file_in_precision", lambda name, path, *_: path)
    with pytest.raises(RuntimeError, match="did not take any part"):
        trt_rtx.create_session("m", "m.onnx", 0, lambda options: None, {})


def test_rtx_models_exist():
    from app.processors.models_data import models_list, trt_rtx_models

    names = {model["model_name"] for model in models_list}
    assert set(trt_rtx_models) <= names
    assert set(trt_rtx_models.values()) <= {"fp16", "fp32"}
    # Also kept for the models that are left on TensorRT for now
    assert set(trt_rtx.FIXED_SIZES) <= names
    assert {name for name, _ in trt_rtx.REPAIRS} <= names


def test_fixed_sizes_and_half_precision_copy(monkeypatch, tmp_path):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    created = _fake_onnxruntime(monkeypatch, [trt_rtx.EP_NAME])
    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(trt_rtx, "FIXED_SIZES", {"m": {"height": 512}})
    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["height"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["height"])],
        [numpy_helper.from_array(np.ones(1, np.float32), "w")],
    )
    source = tmp_path / "m.onnx"
    onnx.save(helper.make_model(graph), source)

    for _ in range(2):  # the second load reuses the copy
        trt_rtx.create_session(
            "m", str(source), 0, lambda options: None, {}, precision="fp16"
        )
    assert created["options"].fixed == {"height": 512}
    assert created["path"] != str(source)
    assert len(list((tmp_path / "cache" / "m").iterdir())) == 1
    copy = onnx.load(created["path"])
    assert copy.graph.initializer[0].data_type == TensorProto.FLOAT16
    assert copy.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT


@pytest.mark.parametrize("in_constant_node", [False, True])
def test_file_stored_in_half_precision_computes_in_the_asked_precision(
    tmp_path, in_constant_node
):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["h"], to=TensorProto.FLOAT16),
            helper.make_node("Mul", ["h", "w"], ["m"]),
            helper.make_node("Cast", ["m"], ["y"], to=TensorProto.FLOAT),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        [numpy_helper.from_array(np.array([0.1], np.float16), "w")],
    )
    if in_constant_node:
        weight = graph.initializer.pop()
        graph.node.insert(0, helper.make_node("Constant", [], ["w"], value=weight))
    source = str(tmp_path / "m.onnx")

    def weight_type(path):
        graph = onnx.load(path).graph
        constants = [n.attribute[0].t for n in graph.node if n.op_type == "Constant"]
        (weight,) = (*graph.initializer, *constants)
        return weight.data_type

    onnx.save(helper.make_model(graph), source)

    path = trt_rtx._file_in_precision("m", source, str(tmp_path), "fp32")
    full = onnx.load(path)
    assert weight_type(path) == TensorProto.FLOAT
    assert {n.attribute[0].i for n in full.graph.node if n.op_type == "Cast"} == {
        TensorProto.FLOAT
    }
    path = trt_rtx._file_in_precision("m", source, str(tmp_path), "fp16")
    assert weight_type(path) == TensorProto.FLOAT16


def test_gpen_copy_survives_values_beyond_fp16(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    # x / norm(x) as in GPEN: the squares do not fit in FP16
    names = ["Mul", "Pow", "ReduceSum", "Add", "Sqrt", "Div", "Mul_1", "Conv"]
    ops = {
        "Mul": (["x", "scale"], "m"),
        "Pow": (["m", "two"], "p"),
        "ReduceSum": (["p"], "s"),
        "Add": (["s", "eps"], "a"),
        "Sqrt": (["a"], "r"),
        "Div": (["one", "r"], "d"),
        "Mul_1": (["m", "d"], "n"),
        "Conv": (["n", "w"], "y"),
    }
    constants = {
        "scale": np.array([2000], np.float32),
        "two": np.array(2, np.float32),
        "eps": np.array(1e-8, np.float32),
        "one": np.array(1, np.float32),
        "w": np.ones((1, 2, 1, 1), np.float32),
    }
    shape = [1, 2, 4, 4]

    def info(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    graph = helper.make_graph(
        [
            helper.make_node(n.split("_")[0], ops[n][0], [ops[n][1]], name=n)
            for n in names
        ],
        "g",
        [info("x", shape), info("w", [1, 2, 1, 1])],  # weight listed as an input
        [info("y", [1, 1, 4, 4])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    source = str(tmp_path / "gpen.onnx")
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    onnx.save(model, source)

    repaired = trt_rtx_repairs.style_fp16(source)
    assert [i.name for i in repaired.graph.input] == ["x"]
    weights = {i.name: i.data_type for i in repaired.graph.initializer}
    assert weights["w"] == TensorProto.FLOAT16

    def run(file):
        session = onnxruntime.InferenceSession(file, providers=["CPUExecutionProvider"])
        picture = np.linspace(-3, 3, 32, dtype=np.float32).reshape(shape)
        return session.run(None, {"x": picture})[0]

    np.testing.assert_allclose(
        run(repaired.SerializeToString()), run(source), atol=2e-3
    )


def test_gpen_copy_keeps_the_layers_merged_by_the_model_optimizer():
    """They have no name any more in an optimised file, and overflow in FP16."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    def info(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["x", "w"], ["a"]),
            helper.make_node("LeakyRelu", ["a"], ["b"], name="/generator/style/1/Relu"),
            helper.make_node("Gemm", ["b", "w"], ["c"]),
            helper.make_node("LeakyRelu", ["c"], ["d"], name="/generator/conv1/Relu"),
            helper.make_node(
                "Mul", ["d", "n"], ["e"], name="/generator/conv1/noise/Mul"
            ),
            helper.make_node("Add", ["e", "bias"], ["f"]),
            helper.make_node("Add", ["f", "noise"], ["y"]),  # GFPGAN
        ],
        "g",
        [info("x")],
        [info("y")],
        [
            numpy_helper.from_array(np.ones(shape, np.float32), name)
            for name, shape in {"bias": (1, 8, 1, 1), "noise": (1, 1, 4, 4)}.items()
        ],
    )
    kept = trt_rtx_repairs._fp32_nodes(graph)
    assert [node.name in kept for node in graph.node] == [
        True,
        True,
        False,
        False,
        True,
        False,
        True,
    ]
    assert len({node.name for node in graph.node}) == 7


def test_vqfr_copy_chooses_its_codes_in_fp32(tmp_path):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    def weight(name, *shape):
        return numpy_helper.from_array(np.ones(shape, np.float32), name)

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "encoder"], ["scores"]),
            helper.make_node("ArgMax", ["scores"], ["code"], axis=1, keepdims=0),
            helper.make_node("Gather", ["catalogue", "code"], ["detail"]),
            helper.make_node("MatMul", ["detail", "decoder"], ["y"]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        [weight("encoder", 4, 8), weight("catalogue", 8, 4), weight("decoder", 4, 2)],
    )
    path = tmp_path / "vqfr.onnx"
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, path)

    copy = trt_rtx_repairs.vqfr(str(path))
    types = {i.name: i.data_type for i in copy.graph.initializer}
    assert types["encoder"] == TensorProto.FLOAT
    assert types["decoder"] == TensorProto.FLOAT16


def test_codeformer_fidelity_input_becomes_a_list_of_one():
    import numpy as np
    import onnxruntime
    from onnx import TensorProto, helper

    from app.processors.utils import trt_rtx_repairs

    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "w"], ["y"])],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, []),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    trt_rtx_repairs._as_list_of_one(graph, "w")
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )

    assert session.get_inputs()[1].shape == [1]
    x = np.ones((2, 3), np.float32)
    y = session.run(None, {"x": x, "w": np.array([0.5], np.float32)})[0]
    np.testing.assert_array_equal(y, x / 2)


def test_file_already_in_half_precision_is_used_directly(tmp_path):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["h"], name="graph_input_cast0", to=10),
            helper.make_node("Mul", ["h", "w"], ["m"], name="mul"),
            helper.make_node("Cast", ["m"], ["y"], name="graph_output_cast0", to=1),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])],
        [numpy_helper.from_array(np.ones(3, np.float16), "w")],
    )
    source = str(tmp_path / "half.onnx")
    onnx.save(helper.make_model(graph), source)

    folder = tmp_path / "cache"
    folder.mkdir()
    useless = trt_rtx._copy_path(source, str(folder), "fp16")
    shutil.copy(source, useless)  # made by the first version
    kept = {f"{trt_rtx.EP_NAME}_1_0_0", "fp32_1_2.onnx", "fp16_repaired_1_2.onnx"}
    for name in kept:
        (folder / name).touch()

    assert trt_rtx._file_in_precision("m", source, str(folder), "fp16") == source
    assert set(os.listdir(folder)) == kept


@pytest.mark.parametrize("limit", [0, 1_900_000_000])
def test_half_precision_keeps_cumsum_in_fp32_and_handles_large_files(
    tmp_path, monkeypatch, limit
):
    """DDColor has a CumSum, which has no FP16 version; OSDFace's UNet is over 2 GB."""
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["a"]),
            helper.make_node("CumSum", ["a", "axis"], ["b"]),
            helper.make_node("MatMul", ["b", "w"], ["y"]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        [
            numpy_helper.from_array(np.eye(4, dtype=np.float32), "w"),
            numpy_helper.from_array(np.array(1, dtype=np.int64), "axis"),
        ],
    )
    source = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
        ),
        source,
    )
    monkeypatch.setattr(trt_rtx, "SERIALIZE_LIMIT", limit)

    half = trt_rtx._half_precision(str(source))

    assert {i.data_type for i in half.graph.initializer if i.name.startswith("w")} == {
        TensorProto.FLOAT16
    }
    session = onnxruntime.InferenceSession(
        half.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    x = np.ones((2, 4), dtype=np.float32)
    np.testing.assert_allclose(session.run(None, {"x": x})[0], np.cumsum(x, axis=1))


def test_every_precision_is_fixed_with_the_rtx_provider(tmp_path):
    from app.helpers.trt_precision_preferences import TrtPrecisionPreferences
    from app.processors.models_data import trt_rtx_models
    from app.processors.models_processor import ModelsProcessor

    prefs = TrtPrecisionPreferences(str(tmp_path / "preferences.json"))
    prefs.set_precisions_batch({"Occluder": "fp32", "FaceParser": "fp32"})
    processor = ModelsProcessor.__new__(ModelsProcessor)
    processor.precision_preferences = prefs
    processor.provider_name = "TensorRT"
    assert processor.get_model_precision("Occluder") == "fp32"
    assert processor.get_model_precision("FaceParser") == "fp32"

    processor.provider_name = trt_rtx.PROVIDER_NAME
    assert processor.get_model_precision("Occluder") == trt_rtx_models["Occluder"]
    # Left on TensorRT: its default precision, not the user's
    assert "FaceParser" not in trt_rtx_models
    assert processor.get_model_precision("FaceParser") == "fp16"


def test_build_is_needed_until_the_engine_file_is_written(monkeypatch, tmp_path):
    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path))
    assert trt_rtx.needs_build("Model")
    (tmp_path / "Model").mkdir()
    (tmp_path / "Model" / "fp16_1_2.onnx").touch()  # left by an interrupted build
    assert trt_rtx.needs_build("Model")
    (tmp_path / "Model" / f"{trt_rtx.EP_NAME}_1_0_0").touch()
    assert not trt_rtx.needs_build("Model")


def test_cache_is_not_ready_after_an_interrupted_build(monkeypatch, tmp_path):
    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path))
    (tmp_path / "Model").mkdir()
    assert not trt_rtx.has_cache("Model")
    (tmp_path / "Model" / "fp16_1_2.onnx").touch()
    (tmp_path / "Model" / "fp16_1_2.onnx.12.34.tmp").touch()
    assert not trt_rtx.has_cache("Model")
    (tmp_path / "Model" / f"{trt_rtx.EP_NAME}_1_0_0").touch()
    assert trt_rtx.has_cache("Model")


def test_copy_is_made_again_only_for_a_new_version_or_model(monkeypatch, tmp_path):
    from onnx import helper

    source, folder = tmp_path / "m.onnx", tmp_path / "cache"
    source.write_bytes(b"model")
    os.utime(source, (100, 100))
    folder.mkdir()
    # The name used by the first version: its copies stay valid.
    first = folder / "fp16_5_100.onnx"
    first.touch()
    others = {"fp16_repaired_5_100.onnx", "fp32_5_100.onnx", "fp16_notes.onnx", "x"}
    for name in others:
        (folder / name).touch()
    made = []

    def prepare(path):
        made.append(path)
        return helper.make_model(helper.make_graph([], "g", [], []))

    def copy():
        path = trt_rtx._prepared_copy(str(source), str(folder), "fp16", prepare)
        assert set(os.listdir(folder)) == others | {os.path.basename(path)}
        return os.path.basename(path)

    assert copy() == first.name and made == []
    monkeypatch.setitem(trt_rtx.COPY_VERSIONS, "fp16", 2)
    assert copy() == copy() == "fp16_v2_5_100.onnx" and len(made) == 1
    os.utime(source, (200, 200))
    assert copy() == "fp16_v2_5_200.onnx" and len(made) == 2


def test_failed_copy_leaves_nothing_behind(monkeypatch, tmp_path):
    import threading

    import onnx

    source, folder = tmp_path / "m.onnx", tmp_path / "cache"
    source.write_bytes(b"model")
    folder.mkdir()
    partials = []

    def save(model, path):
        partials.append(path)
        with open(path, "wb"):
            raise ValueError("over 2 GB")

    monkeypatch.setattr(onnx, "save", save)

    def attempt():
        with pytest.raises(ValueError):
            trt_rtx._prepared_copy(str(source), str(folder), "fp16", lambda path: None)

    attempt()
    thread = threading.Thread(target=attempt)
    thread.start()
    thread.join()
    assert len(set(partials)) == 2
    assert os.listdir(folder) == []


def test_clearing_the_cache_keeps_the_files_in_use(monkeypatch, tmp_path):
    root = tmp_path / "cache"
    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(root))
    assert trt_rtx.delete_caches() == (0, 0)
    engine = f"{trt_rtx.EP_NAME}_1_0_0"
    for path in (
        f"A/{engine}",
        "A/fp16_1_2.onnx",
        "A/x.tmp",
        f"B/{engine}",
        "B/me.txt",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).touch()
    (root / "top.onnx").touch()
    remove = os.remove

    def locked(path):
        if path.endswith("fp16_1_2.onnx"):
            raise PermissionError
        remove(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "remove", locked)
        assert trt_rtx.delete_caches() == (3, 1)
    assert trt_rtx.delete_caches() == (1, 0)
    assert not (root / "A").exists()
    assert (root / "B" / "me.txt").exists() and (root / "top.onnx").exists()


def test_clearing_the_cache_unloads_the_rtx_models_first(monkeypatch):
    import threading
    from contextlib import nullcontext

    from app.processors.models_processor import ModelsProcessor

    events = []
    monkeypatch.setattr(
        trt_rtx, "delete_caches", lambda: events.append("delete") or (2, 0)
    )
    processor = SimpleNamespace(
        model_lock=threading.RLock(),
        provider_name="TensorRT-RTX",
        models={"XSeg": object(), "MODNet": None, "RetinaFace": object()},
        _rtx_builds=["XSeg"],
        _models_loading=set(),
        _force_unload_scope=nullcontext,
        unload_model=lambda name, force_immediate: events.append(name),
    )
    assert ModelsProcessor.delete_rtx_caches(processor) is None
    processor._rtx_builds = []
    processor._models_loading = {"MODNet"}
    assert ModelsProcessor.delete_rtx_caches(processor) is None
    assert events == []
    processor._models_loading = {"RetinaFace"}
    assert ModelsProcessor.delete_rtx_caches(processor) == (2, 0)
    assert events == ["XSeg", "delete"]


def _processor_with_recorded_window(monkeypatch, tmp_path):
    import threading

    from app.processors.models_processor import ModelsProcessor

    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path))
    seen = []

    def record(kind):
        return SimpleNamespace(emit=lambda *text: seen.append((kind, *text)))

    processor = SimpleNamespace(
        _rtx_builds=[],
        _rtx_builds_lock=threading.Lock(),
        _batch_build_callbacks=None,
        rtx_dialog_show=record("show"),
        rtx_dialog_stage=record("stage"),
        rtx_dialog_hide=record("hide"),
    )

    def window(name):
        return ModelsProcessor._rtx_build_window(processor, name)

    return processor, window, seen


def test_build_window_stays_open_until_the_last_rtx_model(monkeypatch, tmp_path):
    _, window, seen = _processor_with_recorded_window(monkeypatch, tmp_path)
    with window("A") as on_stage:
        on_stage("step")
        with window("B"):
            pass
        assert ("hide",) not in seen
    assert [event for event in seen if event[0] != "stage"] == [
        ("show", "A"),
        ("show", "A\nB"),
        ("show", "A"),
        ("hide",),
    ]


def test_build_window_closes_when_the_model_fails(monkeypatch, tmp_path):
    _, window, seen = _processor_with_recorded_window(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError):
        with window("A"):
            raise RuntimeError
    assert seen == [("show", "A"), ("hide",)]


def test_no_build_window_with_a_cache_or_from_the_model_manager(monkeypatch, tmp_path):
    processor, window, seen = _processor_with_recorded_window(monkeypatch, tmp_path)
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / f"{trt_rtx.EP_NAME}_1_0_0").touch()
    with window("A") as on_stage:
        on_stage("step")
    stages = []
    processor._batch_build_callbacks = {"on_stage": stages.append}
    with window("B") as on_stage:
        on_stage("step")
    assert seen == [] and stages == ["step"]


def test_second_rtx_build_keeps_the_elapsed_time_and_the_log(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from app.processors.models_processor import ModelsProcessor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    processor = SimpleNamespace(main_window=None, _rtx_build_dialog=None)
    ModelsProcessor._on_rtx_dialog_show(processor, "A")
    dialog = processor._rtx_build_dialog
    try:
        ModelsProcessor._on_rtx_dialog_stage(processor, "step of A")
        dialog._started_monotonic = 123.0
        assert ModelsProcessor._build_dialog_visible(processor)

        ModelsProcessor._on_rtx_dialog_show(processor, "A\nB")
        assert dialog._started_monotonic == 123.0
        assert dialog.log_view.toPlainText() == "step of A"
        assert dialog.stage_label.text() == "step of A"
        assert dialog.model_label.text().endswith("A\nB")

        ModelsProcessor._on_rtx_dialog_hide(processor)
        assert not ModelsProcessor._build_dialog_visible(processor)
        ModelsProcessor._on_rtx_dialog_show(processor, "C")
        assert dialog._started_monotonic != 123.0
        assert dialog.log_view.toPlainText() == ""
    finally:
        dialog.finish()
        dialog.deleteLater()
        app.processEvents()


def test_motion_extractor_does_not_keep_the_weights_twice(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    rng = np.random.default_rng(0)
    weights = {
        name: rng.random(shape, np.float32)
        for name, shape in {"w0": (3, 4), "b0": 4, "w1": (4, 3), "b1": 3}.items()
    }
    size = [1, 2, 2, 3]
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w0"], ["a"], name="/pwconv1/MatMul"),
            helper.make_node("Add", ["b0", "a"], ["b"]),
            helper.make_node("MatMul", ["b", "w1"], ["c"], name="/pwconv2/MatMul"),
            helper.make_node("Add", ["b1", "c"], ["y"]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, size)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, size)],
        [numpy_helper.from_array(value, name) for name, value in weights.items()],
    )
    source = str(tmp_path / "m.onnx")
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, source)

    copy = trt_rtx_repairs.motion_extractor(source)
    assert {i.name for i in copy.graph.initializer} == {
        "b0",
        "b1",
        "linear_0_weight",
        "linear_1_weight",
    }

    def run(file):
        session = onnxruntime.InferenceSession(file, providers=["CPUExecutionProvider"])
        return session.run(None, {"x": np.ones(size, np.float32)})[0]

    np.testing.assert_allclose(run(copy.SerializeToString()), run(source), rtol=1e-5)


def _recast_like_model(side, small_mask=False):
    """The part of the PerformRecast warping that gets round sizes, on small volumes."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    random = np.random.default_rng(2)
    shapes = {
        "first": (64, 250, 3, 3, 3),
        "last": (282, 282, 3, 3, 3),
        "mask": (50, 282, 3, 3, 3) if small_mask else (50, 282, 7, 7, 7),
        "occlusion": (1, 282 * 16, 7, 7),
    }
    weights = [
        numpy_helper.from_array(value.astype(np.float32) * 0.01, name)
        for layer, shape in shapes.items()
        for name, value in (
            (f"{layer}_weight", random.normal(size=shape)),
            (f"{layer}_bias", random.normal(size=shape[0])),
        )
    ]
    weights.append(
        numpy_helper.from_array(np.int64([1, -1, side, side]), "flat_shape")
    )

    def layer(name, source, result):
        size = shapes[name][-1]
        return helper.make_node(
            "Conv",
            [source, f"{name}_weight", f"{name}_bias"],
            [result],
            name,
            pads=[size // 2] * 2 * (len(shapes[name]) - 2),
        )

    volume = [16, side, side]
    outputs = {
        "encoded": [1, 64, *volume],
        "motion": [1, 50, *volume],
        "seen": [1, 1, side, side],
    }
    graph = helper.make_graph(
        [
            layer("first", "x", "encoded"),
            helper.make_node("Concat", ["decoded", "x"], ["joined"], "join", axis=1),
            layer("last", "joined", "wide"),
            helper.make_node("Relu", ["wide"], ["active"], "active"),
            layer("mask", "active", "scores"),
            helper.make_node("Softmax", ["scores"], ["motion"], "share", axis=1),
            helper.make_node("Reshape", ["active", "flat_shape"], ["flat"], "flat"),
            layer("occlusion", "flat", "seen"),
        ],
        "g",
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, size, *volume])
            for name, size in (("x", 250), ("decoded", 32))
        ],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in outputs.items()
        ],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def test_recast_with_round_sizes_gives_the_same_motion():
    import numpy as np
    import onnx
    import onnxruntime

    from app.processors.utils import trt_rtx_repairs

    side = 6
    before = _recast_like_model(side)
    after = onnx.ModelProto.FromString(before.SerializeToString())
    trt_rtx_repairs._round_channels(after.graph, side)
    onnx.checker.check_model(after)
    sizes = {tuple(i.dims[:2]) for i in after.graph.initializer if len(i.dims) > 3}
    assert {(64, 256), (288, 288), (64, 288), (1, 288 * 16)} <= sizes
    assert not any(282 in size or 50 in size for size in sizes)

    random = np.random.default_rng(3)
    volume = (16, side, side)
    inputs = {
        name: random.normal(size=(1, size, *volume)).astype(np.float32)
        for name, size in (("x", 250), ("decoded", 32))
    }

    def run(model):
        session = onnxruntime.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return session.run(None, inputs)

    for old, new in zip(run(before), run(after)):
        assert old.shape == new.shape
        np.testing.assert_allclose(new, old, rtol=1e-4, atol=1e-5)


def test_unexpected_recast_file_keeps_its_original_form(monkeypatch, tmp_path, capsys):
    import onnx

    from app.processors.utils import trt_rtx_repairs

    path = str(tmp_path / "warping.onnx")
    source = _recast_like_model(6, small_mask=True)
    onnx.save(source, path)
    monkeypatch.setattr(trt_rtx_repairs, "_fold_constants", lambda model, gpu_id: model)
    copy = trt_rtx_repairs.recast_warping(path)
    assert "PerformRecast keeps its original form" in capsys.readouterr().out
    assert trt_rtx_repairs.mostly_fp16(copy)
    kept = {i.name: tuple(i.dims) for i in copy.graph.initializer}
    assert all(kept[i.name] == tuple(i.dims) for i in source.graph.initializer)


def _tensor_types(model):
    """Precision of what each node gives."""
    import onnx

    model = onnx.shape_inference.infer_shapes(model)
    values = [*model.graph.value_info, *model.graph.output]
    types = {value.name: value.type.tensor_type.elem_type for value in values}
    return {node.name: types[node.output[0]] for node in model.graph.node}


def _save_model(path, nodes, inputs, outputs, weights):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        nodes,
        "g",
        *(
            [
                helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                for name, shape in values.items()
            ]
            for values in (inputs, outputs)
        ),
        [numpy_helper.from_array(value, name) for name, value in weights.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def _results(model, inputs):
    import onnxruntime

    session = onnxruntime.InferenceSession(
        model if isinstance(model, str) else model.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    return session.run(None, inputs)


def test_recast_motion_copy_keeps_its_normalisation_in_fp32(tmp_path):
    import numpy as np
    from onnx import TensorProto, helper

    from app.processors.utils import trt_rtx_repairs

    path = str(tmp_path / "motion.onnx")
    random = np.random.default_rng(4)
    _save_model(
        path,
        [
            helper.make_node("Conv", ["x", "filter"], ["wide"], "conv"),
            helper.make_node("ReduceL2", ["wide"], ["size"], "size", axes=[2, 3]),
            helper.make_node("Div", ["wide", "size"], ["unit"], "unit"),
            helper.make_node("Flatten", ["unit"], ["flat"], "flat"),
            helper.make_node("Gemm", ["flat", "weights"], ["exp"], "gemm"),
        ],
        {"x": [1, 3, 32, 32]},
        {"exp": [1, 5]},
        {
            "filter": random.normal(size=(4, 3, 1, 1)).astype(np.float32),
            "weights": random.normal(size=(4 * 32 * 32, 5)).astype(np.float32),
        },
    )
    copy = trt_rtx_repairs.recast_motion(path)
    types = _tensor_types(copy)
    assert {types["conv"], types["gemm"]} == {TensorProto.FLOAT16}
    assert {types["size"], types["unit"]} == {TensorProto.FLOAT}

    # The sum of the squares is far beyond the largest FP16 number.
    inputs = {"x": 40 * random.normal(size=(1, 3, 32, 32)).astype(np.float32)}
    (expected,), (result,) = _results(path, inputs), _results(copy, inputs)
    np.testing.assert_allclose(result, expected, atol=5e-3 * np.abs(expected).max())


def test_tufa_copy_keeps_the_attention_of_the_decoder_in_fp32(tmp_path):
    import numpy as np
    from onnx import TensorProto, helper

    from app.processors.utils import trt_rtx_repairs

    def attention(part, source, result):
        name = f"/{part}/attn"
        return [
            helper.make_node(
                "MatMul", [source, f"{part}_q"], [f"{name}_a"], f"{name}/before"
            ),
            helper.make_node("Softmax", [f"{name}_a"], [f"{name}_b"], f"{name}/share"),
            helper.make_node(
                "MatMul", [f"{name}_b", f"{part}_v"], [result], f"{name}/after"
            ),
        ]

    path = str(tmp_path / "tufa.onnx")
    random = np.random.default_rng(5)
    parts = ("Encoder", "Decoder")

    def save(first, second):
        _save_model(
            path,
            [*attention(first, "image", "middle"), *attention(second, "middle", "y")],
            {"image": [1, 6, 8]},
            {"y": [1, 6, 8]},
            {
                f"{part}_{kind}": random.normal(size=(8, 8)).astype(np.float32)
                for part in {first, second}
                for kind in "qv"
            },
        )

    save(*parts)
    copy = trt_rtx_repairs.tufa_landmarks(path)
    types = _tensor_types(copy)
    for part, expected in zip(parts, (TensorProto.FLOAT16, TensorProto.FLOAT)):
        for step in ("before", "share", "after"):
            assert types[f"/{part}/attn/{step}"] == expected, (part, step)
    inputs = {"image": random.normal(size=(1, 6, 8)).astype(np.float32)}
    np.testing.assert_allclose(
        _results(copy, inputs)[0], _results(path, inputs)[0], atol=1e-2
    )

    save("Encoder", "Other")
    with pytest.raises(RuntimeError, match="Unexpected TUFA file"):
        trt_rtx_repairs.tufa_landmarks(path)


def test_performrecast_models_registered_for_trt_rtx_and_repairs():
    from app.processors.models_data import (
        tensorrt_rewritten_models,
        trt_rtx_models,
    )
    from app.processors.utils import trt_rtx_repairs

    expected = {
        "PerformRecastAppearanceFeatureExtractor": "fp16",
        "PerformRecastMotionExtractor": "fp16",
        "PerformRecastSpadeGenerator": "fp16",
        "PerformRecastWarpingModule": "fp16",
    }
    for name, precision in expected.items():
        assert trt_rtx_models[name] == precision
        assert name in trt_rtx.GROUPED_MODELS
        assert trt_rtx.FIXED_SIZES[name] == {"batch": 1}
        assert (name, precision) in trt_rtx_repairs.REPAIRS
        assert name in tensorrt_rewritten_models
    assert ("PerformRecastMotionExtractor", "fp32") in trt_rtx_repairs.REPAIRS
    for tufa_name in ("FaceLandmarkTUFA98", "FaceLandmarkTUFA314"):
        assert trt_rtx_models[tufa_name] == "fp16"
        assert tufa_name in trt_rtx.GROUPED_MODELS
        assert (tufa_name, "fp16") in trt_rtx_repairs.REPAIRS


def test_performrecast_repairs_fold_spade_replace_einsum_and_are_idempotent(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    def _run(model_or_path, feeds):
        src = (
            model_or_path
            if isinstance(model_or_path, str)
            else model_or_path.SerializeToString()
        )
        sess = onnxruntime.InferenceSession(src, providers=["CPUExecutionProvider"])
        return sess.run(None, feeds)[0]

    # 1. SPADE repair: folds constant spectral norm, fixes dim-2 'batch' -> 512,
    # drops no-op Resize, deduplicates identical nearest Resizes, and is idempotent.
    w_orig = np.ones((4, 4, 3, 3), dtype=np.float32) * 0.25
    sigma = np.array([2.0], dtype=np.float32)
    sizes_same = np.array([1, 4, 8, 8], dtype=np.int64)
    sizes_up = np.array([1, 4, 16, 16], dtype=np.int64)
    spade_graph = helper.make_graph(
        [
            helper.make_node("Div", ["w_orig", "sigma"], ["w_norm"]),
            helper.make_node(
                "Resize",
                ["feature", "", "", "sizes_same"],
                ["seg_noop"],
                mode="nearest",
            ),
            helper.make_node(
                "Conv", ["seg_noop", "w_norm"], ["conv_out"], pads=[1, 1, 1, 1]
            ),
            helper.make_node(
                "Resize", ["conv_out", "", "", "sizes_up"], ["up_a"], mode="nearest"
            ),
            helper.make_node(
                "Resize", ["conv_out", "", "", "sizes_up"], ["up_b"], mode="nearest"
            ),
            helper.make_node("Add", ["up_a", "up_b"], ["out"]),
        ],
        "spade_mini",
        [
            helper.make_tensor_value_info(
                "feature", TensorProto.FLOAT, ["batch", 4, 8, 8]
            )
        ],
        [
            helper.make_tensor_value_info(
                "out", TensorProto.FLOAT, ["batch", 4, "batch", 16]
            )
        ],
        [
            numpy_helper.from_array(w_orig, "w_orig"),
            numpy_helper.from_array(sigma, "sigma"),
            numpy_helper.from_array(sizes_same, "sizes_same"),
            numpy_helper.from_array(sizes_up, "sizes_up"),
        ],
    )
    spade_src = str(tmp_path / "spade.onnx")
    m_spade = helper.make_model(
        spade_graph, opset_imports=[helper.make_opsetid("", 20)]
    )
    onnx.save(m_spade, spade_src)

    spade_fp32 = trt_rtx_repairs.performrecast_spade_fp32(spade_src)
    spade_fp16 = trt_rtx_repairs.performrecast_spade_fp16(spade_src)
    onnx.checker.check_model(spade_fp32)
    onnx.checker.check_model(spade_fp16)
    assert sum(n.op_type == "Resize" for n in spade_fp32.graph.node) == 1
    assert sum(n.op_type == "Div" for n in spade_fp32.graph.node) == 0
    assert [
        d.dim_value for d in spade_fp32.graph.output[0].type.tensor_type.shape.dim
    ] == [
        1,
        4,
        16,
        16,
    ]
    x_s = np.random.default_rng(0).random((1, 4, 8, 8), dtype=np.float32)
    ref_s = _run(spade_src, {"feature": x_s})
    np.testing.assert_allclose(_run(spade_fp32, {"feature": x_s}), ref_s, atol=1e-5)
    np.testing.assert_allclose(_run(spade_fp16, {"feature": x_s}), ref_s, atol=1e-2)
    # Idempotency (running again on clean v2-like graph succeeds identically)
    spade_v2 = str(tmp_path / "spade_v2.onnx")
    onnx.save(spade_fp32, spade_v2)
    spade_again = trt_rtx_repairs.performrecast_spade_fp32(spade_v2)
    np.testing.assert_allclose(_run(spade_again, {"feature": x_s}), ref_s, atol=1e-5)

    # 2. Appearance repair: replaces Einsum('blc->bcl') with Transpose([0, 2, 1])
    app_graph = helper.make_graph(
        [helper.make_node("Einsum", ["x"], ["y"], equation="blc->bcl")],
        "app_mini",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 6, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4, 6])],
    )
    app_src = str(tmp_path / "app.onnx")
    onnx.save(
        helper.make_model(app_graph, opset_imports=[helper.make_opsetid("", 20)]),
        app_src,
    )
    app_fp32 = trt_rtx_repairs.performrecast_appearance_fp32(app_src)
    app_fp16 = trt_rtx_repairs.performrecast_appearance_fp16(app_src)
    assert [n.op_type for n in app_fp32.graph.node] == ["Transpose"]
    x_a = np.random.default_rng(1).random((1, 6, 4), dtype=np.float32)
    np.testing.assert_allclose(
        _run(app_fp32, {"x": x_a}), _run(app_src, {"x": x_a}), atol=1e-6
    )
    np.testing.assert_allclose(
        _run(app_fp16, {"x": x_a}), _run(app_src, {"x": x_a}), atol=1e-2
    )

    # 3. Motion repair: idempotent when model already uses 1x1 Conv2d (onnx-v2)
    conv_w = np.ones((4, 4, 1, 1), dtype=np.float32) * 0.5
    m_v2_graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[1, 1])],
        "motion_v2",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])],
        [numpy_helper.from_array(conv_w, "w")],
    )
    m_v2_src = str(tmp_path / "motion_v2.onnx")
    onnx.save(
        helper.make_model(m_v2_graph, opset_imports=[helper.make_opsetid("", 20)]),
        m_v2_src,
    )
    m_v2_rep = trt_rtx_repairs.performrecast_motion_fp32(m_v2_src)
    onnx.checker.check_model(m_v2_rep)
    x_m = np.ones((1, 4, 4, 4), dtype=np.float32)
    np.testing.assert_allclose(
        _run(m_v2_rep, {"x": x_m}), _run(m_v2_src, {"x": x_m}), atol=1e-6
    )

    # 4. Warping FP16 repair: keeps Softmax/Exp in FP32 while converting Conv to FP16
    w_conv = np.ones((2, 2, 3, 3), dtype=np.float32) * 0.1
    w_graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["h"], pads=[1, 1, 1, 1]),
            helper.make_node("Softmax", ["h"], ["s"], axis=1),
            helper.make_node("Exp", ["s"], ["y"]),
        ],
        "warp_mini",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 2, 4, 4])],
        [numpy_helper.from_array(w_conv, "w")],
    )
    w_src = str(tmp_path / "warp.onnx")
    onnx.save(
        helper.make_model(w_graph, opset_imports=[helper.make_opsetid("", 20)]), w_src
    )
    w_fp16 = trt_rtx_repairs.performrecast_warping_fp16(w_src)
    onnx.checker.check_model(w_fp16)
    assert any(i.data_type == TensorProto.FLOAT16 for i in w_fp16.graph.initializer)
    x_w = np.random.default_rng(2).random((1, 2, 4, 4), dtype=np.float32)
    np.testing.assert_allclose(
        _run(w_fp16, {"x": x_w}), _run(w_src, {"x": x_w}), atol=1e-2
    )


@pytest.mark.parametrize("enlarge", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_rewritten_gpen_layer_gives_the_same_picture(enlarge, normalized):
    """The style multiplies the picture instead of the weights."""
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    if enlarge and not normalized:
        pytest.skip("not in GPEN")
    random = np.random.default_rng(1)
    inside, outside, side = 6, 4, 3
    constants = {
        "kernel": random.normal(size=(1, outside, inside, side, side)),
        "style_shape": np.array([1, 1, inside, 1, 1], np.int64),
        "two": np.array(2.0),
        "eps": np.array(1e-8),
        "one": np.array(1.0),
        "norm_shape": np.array([1, outside, 1, 1, 1], np.int64),
        "weight_shape": np.array(
            [1, outside, inside, side, side]
            if enlarge
            else [outside, inside, side, side],
            np.int64,
        ),
        "flat_shape": np.array([inside, outside, side, side], np.int64),
    }
    steps = [
        ("Reshape", ["style", "style_shape"], "style_5d", {}),
        ("Mul", ["kernel", "style_5d"], "styled", {}),
    ]
    if normalized:
        steps += [
            ("Pow", ["styled", "two"], "squares", {}),
            ("ReduceSum", ["squares"], "sum", {"axes": [2, 3, 4], "keepdims": 0}),
            ("Add", ["sum", "eps"], "safe", {}),
            ("Sqrt", ["safe"], "size", {}),
            ("Div", ["one", "size"], "factor", {}),
            ("Reshape", ["factor", "norm_shape"], "factor_5d", {}),
            ("Mul", ["styled", "factor_5d"], "ready", {}),
        ]
    last = "ready" if normalized else "styled"
    if enlarge:
        steps += [
            ("Reshape", [last, "weight_shape"], "weights_5d", {}),
            ("Transpose", ["weights_5d"], "turned", {"perm": [0, 2, 1, 3, 4]}),
            ("Reshape", ["turned", "flat_shape"], "weights", {}),
            ("ConvTranspose", ["picture", "weights"], "y", {"strides": [2, 2]}),
        ]
    else:
        steps += [
            ("Reshape", [last, "weight_shape"], "weights", {}),
            ("Conv", ["picture", "weights"], "y", {"pads": [1, 1, 1, 1]}),
        ]
    size = 17 if enlarge else 8

    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        [helper.make_node(op, i, [o], name=o, **a) for op, i, o, a in steps],
        "g",
        [info("picture", [1, inside, 8, 8]), info("style", [1, inside])],
        [info("y", [1, outside, size, size])],
        [
            numpy_helper.from_array(
                v if v.dtype == np.int64 else v.astype(np.float32), n
            )
            for n, v in constants.items()
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    pictures = {
        "picture": random.normal(size=(1, inside, 8, 8)).astype(np.float32),
        "style": random.normal(size=(1, inside)).astype(np.float32) * 300,
    }

    def run(file):
        session = onnxruntime.InferenceSession(
            file.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return session.run(None, pictures)[0]

    expected = run(model)
    rewritten, precise = trt_rtx_repairs._efficient_gpen(model)
    onnx.checker.check_model(rewritten)
    (convolution,) = [
        n for n in rewritten.graph.node if n.op_type in ("Conv", "ConvTranspose")
    ]
    assert convolution.input[1] in {i.name for i in rewritten.graph.initializer}
    assert convolution.name not in precise
    np.testing.assert_allclose(run(rewritten), expected, rtol=1e-3, atol=1e-4)
    pictures["style"][:] = 0
    assert not run(rewritten).any()


@pytest.mark.parametrize("grouped_before", [False, True])
@pytest.mark.parametrize("grouped_after", [False, True])
def test_gpen_blur_is_rewritten_in_both_forms(grouped_before, grouped_after):
    """onnxruntime does not always group the changes of order around a blur."""
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    from app.processors.utils import trt_rtx_repairs

    channels, side = 3, 8
    line = np.array([1, 3, 3, 1], np.float32)
    constants = {
        "kernel": (np.outer(line, line) / 64)[None, None],
        "split": np.array([-1, side, 1, side, 1, channels], np.int64),
        "split_first": np.array([1, 1, channels, side, 1, side], np.int64),
        "joined": np.array([-1, side, side, channels], np.int64),
        "start": np.array([0], np.int64),
        "end": np.array([side + 3], np.int64),
        "one": np.array([1], np.int64),
        "two": np.array([2], np.int64),
        "single": np.array([-1, 1, side + 3, side + 3], np.int64),
        "shape": np.array([1, channels, side, side], np.int64),
    }
    if grouped_before:
        steps = [
            ("Reshape", ["picture", "split_first"], "a", {}),
            ("Transpose", ["a"], "b", {"perm": [0, 3, 4, 5, 1, 2]}),
        ]
    else:
        steps = [
            ("Transpose", ["picture"], "a", {"perm": [0, 2, 3, 1]}),
            ("Reshape", ["a", "split"], "b", {}),
        ]
    steps += [
        ("Pad", ["b"], "c", {"pads": [0] * 12}),
        ("Reshape", ["c", "joined"], "d", {}),
        ("Pad", ["d"], "e", {"pads": [0, 2, 2, 0, 0, 1, 1, 0]}),
        ("Slice", ["e", "start", "end", "one", "one"], "f", {}),
        ("Slice", ["f", "start", "end", "two", "one"], "g", {}),
    ]
    if grouped_after:
        steps.append(("Transpose", ["g"], "h", {"perm": [3, 0, 1, 2]}))
    else:
        steps += [
            ("Transpose", ["g"], "g2", {"perm": [0, 3, 1, 2]}),
            ("Reshape", ["g2", "single"], "h", {}),
        ]
    steps += [
        ("Conv", ["h", "kernel"], "i", {}),
        ("Reshape", ["i", "shape"], "y", {}),
    ]
    sizes = [1, channels, side, side]
    graph = helper.make_graph(
        [helper.make_node(op, i, [o], name=o, **a) for op, i, o, a in steps],
        "blur",
        [helper.make_tensor_value_info("picture", TensorProto.FLOAT, sizes)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, sizes)],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])
    model.ir_version = 8
    picture = np.random.default_rng(1).normal(size=sizes).astype(np.float32)

    def run(tested):
        session = onnxruntime.InferenceSession(
            tested.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return session.run(None, {"picture": picture})[0]

    expected = run(model)
    copy = onnx.ModelProto.FromString(model.SerializeToString())
    rewritten, _ = trt_rtx_repairs._efficient_gpen(copy)
    assert [node.op_type for node in rewritten.graph.node] == ["Conv"]
    assert np.allclose(run(rewritten), expected, atol=1e-5)


def test_a_changed_file_is_reported(tmp_path, capsys):
    """When a rewritten model file differs from its official hash, warn the user."""
    from app.helpers.integrity_checker import get_file_hash

    file = tmp_path / "model.onnx"
    file.write_bytes(b"official")
    official = get_file_hash(str(file))
    ask = trt_rtx.warn_if_not_official
    assert not ask("GPENBFR1024", "fp16", str(file), official)
    file.write_bytes(b"changed file")
    assert ask("GPENBFR1024", "fp16", str(file), official)
    assert "Check / Update Models" in capsys.readouterr().out
    assert not ask("Inswapper128", "fp16", str(file), official)  # never rewritten


def test_plain_cuda_gets_the_rewritten_gpen_only(monkeypatch, tmp_path, capsys):
    from app.processors.utils import trt_rtx

    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(trt_rtx, "_file_in_precision", lambda *a: "rewritten.onnx")
    card = [(7, 0)]
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda _gpu: card[0])
    assert trt_rtx.file_for_cuda("GPENBFR1024", "gpen.onnx") == "rewritten.onnx"
    assert trt_rtx.file_for_cuda("GFPGANv1.4", "gfpgan.onnx") == "gfpgan.onnx"
    asked = []
    monkeypatch.setattr(trt_rtx, "warn_if_not_official", lambda *a: asked.append(a))
    trt_rtx.file_for_cuda("GPENBFR1024", "gpen.onnx", 0, "hash")
    assert asked == [("GPENBFR1024", "fp16", "gpen.onnx", "hash")]
    card[0] = (6, 1)  # GTX 1080: FP16 is 32 times slower than FP32 there
    assert trt_rtx.file_for_cuda("GPENBFR1024", "gpen.onnx") == "gpen.onnx"
    card[0] = (8, 9)

    def full_disk(*args):
        raise OSError("no space left")

    monkeypatch.setattr(trt_rtx, "_file_in_precision", full_disk)
    assert trt_rtx.file_for_cuda("GPENBFR1024", "gpen.onnx") == "gpen.onnx"
    assert "keeps its original file" in capsys.readouterr().out


def test_clean_performrecast_v2_skips_redundant_rewrites(tmp_path):
    """Clean onnx-v2 PerformRecast files bypass legacy v1 repairs and motion copy."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from app.processors.utils import trt_rtx_repairs

    x = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 256, 256])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 256, 256])
    vi = helper.make_tensor_value_info("mid", TensorProto.FLOAT, [1, 3, 256, 256])
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["image"], ["mid"]),
            helper.make_node("Identity", ["mid"], ["out"]),
        ],
        "clean_v2",
        [x],
        [y],
        value_info=[vi],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 9
    v2_path = tmp_path / "motion_extractor.onnx"
    onnx.save(model, str(v2_path))

    assert trt_rtx_repairs.is_clean_performrecast_v2(model) is True
    # _file_in_precision should use clean onnx-v2 motion extractor directly (no cache copy)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    chosen = trt_rtx._file_in_precision(
        "PerformRecastMotionExtractor", str(v2_path), str(cache_dir), "fp32", 0
    )
    assert chosen == str(v2_path)
    assert list(cache_dir.iterdir()) == []

    # A dynamic batch dim disqualifies the model from the v2 fast-path
    model.graph.input[0].type.tensor_type.shape.dim[0].ClearField("dim_value")
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    assert trt_rtx_repairs.is_clean_performrecast_v2(model) is False
