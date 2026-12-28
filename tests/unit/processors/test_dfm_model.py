"""DFM models: the formats that exist, the mixing of the AMP models, and the mask."""

import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from app.helpers.miscellaneous import DFMModelManager  # noqa: E402
from app.processors.utils import dfm_model, trt_rtx  # noqa: E402
from app.processors.utils.dfm_model import DFMModel  # noqa: E402
from app.processors.workers.frame_worker_pipeline import (  # noqa: E402
    PipelineProcessor,
)
from tests.unit.processors.test_trt_context_memory_sharing import (  # noqa: E402
    _bare_trt_mp,
)

CHANNELS = 8


def make_model(
    path,
    size=32,
    suffix=":0",
    dtype=TensorProto.FLOAT,
    order=("out_face_mask", "out_celeb_face", "out_celeb_face_mask"),
    amp=False,
    morph_first=False,
    pytorch=False,
):
    """A file with the inputs and outputs of a DFM model.

    The face is the picture x 0.5 and the masks are 0.25 and 0.75. An AMP one is the
    average of ``CHANNELS`` channels, 0 or 1 according to the morph value. PyTorch
    counts them with INT64 and writes the constants as nodes.
    """
    face, morph = f"in_face{suffix}", f"morph_value{suffix}"
    out = {name: f"{name}{suffix}" for name in order}
    np_type = helper.tensor_dtype_to_np_dtype(dtype)

    def constant(name, value, kind=np.int64):
        return numpy_helper.from_array(np.array(value, dtype=kind), name)

    weights = [
        constant("half", 0.5, np_type),
        constant("zero", 0.0, np_type),
        constant("m1", 0.25, np_type),
        constant("m2", 0.75, np_type),
        constant("channel", [3]),
    ]
    node = helper.make_node
    nodes = [
        node("ReduceMean", [face], ["grey"], axes=[3], keepdims=1),
        node("Mul", ["grey", "zero"], ["nothing"]),
        node("Add", ["nothing", "m1"], [f"out_face_mask{suffix}"]),
        node("Add", ["nothing", "m2"], [out["out_celeb_face_mask"]]),
    ]
    inputs = [helper.make_tensor_value_info(face, dtype, ["n", size, size, 3])]
    if amp:
        # As tf2onnx writes: src[:, :n] and dst[:, n:], glued along the channels
        weights += [
            constant("count_f", float(CHANNELS), np_type),
            constant("count", CHANNELS, np.int32),
            constant("ones", np.ones((1, CHANNELS, 1, 1)), np_type),
            constant("zeros", np.zeros((1, CHANNELS, 1, 1)), np_type),
            constant("i0", [0]),
            constant("i1", [1]),
            constant("all", [2**31 - 1]),
        ]
        nodes += [
            node("Squeeze", [morph], ["morph"]),
            node("Mul", ["count_f", "morph"], ["n_f"]),
            node(
                "Cast",
                ["n_f"],
                ["n"],
                to=TensorProto.INT64 if pytorch else TensorProto.INT32,
            ),
            node("Cast", ["n"], ["n_64"], to=TensorProto.INT64),
            node("Unsqueeze", ["n_64", "i0"], ["cut"]),
            node("Slice", ["ones", "i0", "cut", "i1"], ["src"]),
            node("Slice", ["zeros", "cut", "all", "i1"], ["dst"]),
            node("Concat", ["src", "dst"], ["code"], axis=1),
            node("ReduceMean", ["code"], ["level"], axes=[1], keepdims=1),
            node("Mul", [face, "zero"], ["black"]),
            node("Add", ["black", "level"], [out["out_celeb_face"]]),
        ]
        inputs.append(helper.make_tensor_value_info(morph, dtype, [1]))
        if morph_first:
            inputs.reverse()
    else:
        nodes.append(node("Mul", [face, "half"], [out["out_celeb_face"]]))
    if pytorch:
        nodes = [node("Constant", [], [w.name], value=w) for w in weights] + nodes
        weights = []
    channels = {"out_celeb_face": 3}
    outputs = [
        helper.make_tensor_value_info(
            out[name], dtype, ["n", size, size, channels.get(name, 1)]
        )
        for name in order
    ]
    graph = helper.make_graph(nodes, "dfm", inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return str(path)


def convert(path, morph=1.0, **kwargs):
    model = DFMModel(path, ["CPUExecutionProvider"], "cpu", **kwargs)
    picture = torch.full((3, 32, 32), 200, dtype=torch.uint8)
    return model, [t.float().mean().item() for t in model.convert(picture, morph)]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"suffix": ""},
        {"dtype": TensorProto.FLOAT16},
        {"order": ("out_celeb_face", "out_celeb_face_mask", "out_face_mask")},
    ],
)
def test_formats(tmp_path, options):
    _model, (face, celeb_mask, face_mask) = convert(
        make_model(tmp_path / "a.dfm", **options)
    )
    assert (face, celeb_mask, face_mask) == pytest.approx((100, 191, 63), abs=1)


@pytest.mark.parametrize("use_rtx", [False, True])
@pytest.mark.parametrize("dtype", [TensorProto.FLOAT, TensorProto.FLOAT16])
def test_a_model_with_its_weights_in_other_files(tmp_path, monkeypatch, dtype, use_rtx):
    # PyTorch writes so the models of more than 2 GB: one file for each weight
    folder = tmp_path / "Someone"
    folder.mkdir()
    path = make_model(folder / "a.dfm", dtype=dtype)
    model = onnx.load(path)
    onnx.save(
        model,
        path,
        save_as_external_data=True,
        size_threshold=0,
        all_tensors_to_one_file=False,
    )
    assert len(list(folder.iterdir())) > 1
    monkeypatch.chdir(tmp_path)
    create = MagicMock(side_effect=OSError)
    monkeypatch.setattr(trt_rtx, "create_session", create)

    _model, values = convert(path, use_rtx=use_rtx)
    assert values == pytest.approx((100, 191, 63), abs=1)
    assert create.called == (use_rtx and dtype == TensorProto.FLOAT)


def test_a_model_without_the_mask_of_the_target_face(tmp_path):
    order = ("out_celeb_face", "out_celeb_face_mask")
    _model, (face, *masks) = convert(make_model(tmp_path / "a.dfm", order=order))
    assert (face, *masks) == pytest.approx((100, 191, 191), abs=1)


@pytest.mark.parametrize("name, size", [("Someone 64.dfm", 256), ("A 320.dfm", 320)])
def test_a_size_that_the_file_does_not_tell(tmp_path, name, size):
    model, (face, *_masks) = convert(make_model(tmp_path / name, size="s"))
    assert model.get_input_res() == (size, size)
    assert face == pytest.approx(100, abs=1)


def test_another_kind_of_file_is_refused(tmp_path):
    path = tmp_path / "other.onnx"
    value = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in "ab"]
    node = helper.make_node("Identity", ["a"], ["b"])
    model = helper.make_model(helper.make_graph([node], "g", value[:1], value[1:]))
    model.ir_version = 8
    onnx.save(model, str(path))
    with pytest.raises(ValueError, match="not a DFM model: other.onnx"):
        DFMModel(str(path), ["CPUExecutionProvider"], "cpu")


@pytest.mark.parametrize(
    "options", [{}, {"suffix": "", "morph_first": True}, {"pytorch": True}]
)
def test_amp_mixing_has_fixed_sizes_and_gives_the_same_result(tmp_path, options):
    path = make_model(tmp_path / "amp.dfm", amp=True, **options)
    content, changed = dfm_model._load_model_file(path, one_picture=False)
    assert changed
    kinds = {node.op_type for node in onnx.load_from_string(content).graph.node}
    assert "Where" in kinds and not kinds & {"Slice", "Concat"}
    values = (0.01, 0.25, 0.5, 0.8, 1.0)
    fixed = [convert(path, morph)[1] for morph in values]
    with patch.object(dfm_model, "_fix_amp_mixing", return_value=False):
        original = [convert(path, morph)[1] for morph in values]
    assert fixed == original
    assert [round(face / 255 * CHANNELS) for face, *_ in fixed] == [0, 2, 4, 6, 8]


def make_model_with_settings(path, metadata=None, extra=()):
    """The face is 0.1 x morph + 0.2 x sharpen + 0.3 x style, whatever the picture."""
    model = onnx.load(make_model(path))
    graph = model.graph
    names = ["morph_value", "latent_sharpen", "style_guidance", *extra]
    graph.node.remove(next(n for n in graph.node if "out_celeb_face:0" in n.output))
    total = "nothing"
    for number, name in enumerate(names, 1):
        value = helper.make_tensor_value_info(f"{name}:0", TensorProto.FLOAT, ["n"])
        graph.input.append(value)
        weight = numpy_helper.from_array(np.float32(number / 10), f"w{number}")
        graph.initializer.append(weight)
        graph.node.append(
            helper.make_node("Mul", [f"{name}:0", f"w{number}"], [f"part{number}"])
        )
        result = "out_celeb_face:0" if name == names[-1] else f"sum{number}"
        graph.node.append(
            helper.make_node("Add", [total, f"part{number}"], [result])
        )
        total = result
    next(o for o in graph.output if o.name == "out_celeb_face:0").type.CopyFrom(
        next(o for o in graph.output if o.name == "out_face_mask:0").type
    )
    helper.set_model_props(model, metadata or {})
    onnx.save(model, str(path))
    return str(path)


def test_the_settings_of_recent_models(tmp_path):
    up_to_200 = {"morph_max": "2.0", "morph_convention": "fraction_of_morph_max"}
    picture = torch.zeros((3, 32, 32), dtype=torch.uint8)

    def face(path, morph, settings=None):
        model = DFMModel(path, ["CPUExecutionProvider"], "cpu")
        out = model.convert(picture, morph, settings=settings)[0]
        return out.float().mean().item() / 255

    fraction = make_model_with_settings(tmp_path / "a.dfm", up_to_200)
    assert face(fraction, 1.0) == pytest.approx(0.05 + 0.3, abs=0.01)
    assert face(fraction, 2.0) == pytest.approx(0.1 + 0.3, abs=0.01)
    more = {"latent_sharpen": 0.5, "style_guidance": 1.0, "projection_sharpen": 1}
    assert face(fraction, 2.0, more) == pytest.approx(0.1 + 0.1 + 0.6, abs=0.01)

    # The author wrote the values in the file: the settings are added to them
    model = onnx.load(fraction)
    for name, value in (("latent_sharpen:0", 0.5), ("style_guidance:0", 1.5)):
        written = numpy_helper.from_array(np.array([value], np.float32), name)
        model.graph.initializer.append(written)
    author = str(tmp_path / "d.dfm")
    onnx.save(model, author)
    assert face(author, 1.0) == pytest.approx(0.05 + 0.1 + 0.45, abs=0.01)
    less = {"latent_sharpen": -1.0, "style_guidance": 0.5}
    assert face(author, 1.0, less) == pytest.approx(0.05 + 0.6, abs=0.01)
    # TensorRT would keep for good the value of an initializer
    content, changed = dfm_model._load_model_file(author, one_picture=True)
    graph = onnx.load_from_string(content).graph
    left = {value.name for value in graph.initializer}
    assert changed and not left & {"latent_sharpen:0", "style_guidance:0"}

    plain = make_model_with_settings(tmp_path / "b.dfm", {"morph_max": "?"})
    assert face(plain, 2.0) == face(plain, 1.0) == pytest.approx(0.4, abs=0.01)

    unknown = make_model_with_settings(tmp_path / "c.dfm", extra=["something"])
    with pytest.raises(ValueError, match="not a DFM model"):
        face(unknown, 1.0)


@pytest.mark.parametrize("amp", [False, True])
def test_a_model_exported_in_fp16_computes_in_fp32_for_tensorrt_rtx(tmp_path, amp):
    path = make_model(tmp_path / "a.dfm", dtype=TensorProto.FLOAT16, amp=amp)
    content, changed = dfm_model._load_model_file(path, one_picture=True)
    graph = onnx.load_from_string(content).graph
    kinds = {v.type.tensor_type.elem_type for v in (*graph.input, *graph.output)}
    assert kinds == {TensorProto.FLOAT} and changed == amp
    with patch.object(dfm_model, "_load_model_file", return_value=(content, amp)):
        fixed = convert(path, 0.5)[1]
    assert fixed == pytest.approx(convert(path, 0.5)[1], abs=1)


def test_a_changed_model_does_not_take_the_engine_of_the_original(tmp_path):
    options = {"trt_engine_cache_prefix": "a"}
    providers = [("TensorrtExecutionProvider", options), "CPUExecutionProvider"]
    for amp, prefix in ((False, "a"), (True, "a_fixed")):
        path = make_model(tmp_path / "a.dfm", amp=amp)
        real = DFMModel(path, ["CPUExecutionProvider"], "cpu")._sess
        with patch.object(
            dfm_model.onnxruntime, "InferenceSession", return_value=real
        ) as opened:
            DFMModel(path, providers, "cpu")
        used = opened.call_args.kwargs["providers"][0][1]
        assert used["trt_engine_cache_prefix"] == prefix


@pytest.mark.parametrize("works", [True, False])
def test_tensorrt_rtx(tmp_path, works, capsys):
    path = make_model(tmp_path / "Some One.dfm", dtype=TensorProto.FLOAT, amp=True)
    real = DFMModel(path, ["CPUExecutionProvider"], "cpu")._sess
    providers = [("TensorrtExecutionProvider", {}), "CPUExecutionProvider"]
    with patch.object(
        trt_rtx,
        "create_session",
        return_value=real,
        side_effect=None if works else RuntimeError("no RTX card"),
    ) as opened:
        model = DFMModel(path, providers, "cpu", use_rtx=True)
    name, content = opened.call_args.args[:2]
    assert name == "dfm_Some One"
    graph = onnx.load_from_string(content).graph
    assert [v.type.tensor_type.shape.dim[0].dim_value for v in graph.input] == [1, 1]
    # Without TensorRT RTX, CUDA: never the engine that takes minutes to build
    assert model.providers == ["CPUExecutionProvider"]
    assert (model._sess is real) is works
    assert ("no RTX card" in capsys.readouterr().out) is not works


@pytest.mark.parametrize("use_mask", [True, False])
def test_the_background_of_the_model_is_not_pasted(use_mask):
    worker = SimpleNamespace(
        models_processor=SimpleNamespace(dfm_inference_lock=threading.Lock()),
        t512=lambda picture: picture,
        GHOSTFACE_MODELS=frozenset(),
    )
    pipeline = PipelineProcessor.__new__(PipelineProcessor)
    pipeline.worker = cast(Any, worker)
    masks = [torch.zeros((64, 64, 1), dtype=torch.uint8) for _ in range(2)]
    masks[0][8:56, 8:56] = 255
    masks[1][:, 16:] = 255
    model = SimpleNamespace(
        get_input_res=lambda: (64, 64),
        convert=lambda *_a, **_k: (
            torch.full((64, 64, 3), 200, dtype=torch.uint8),
            *masks,
        ),
    )
    original = torch.full((3, 128, 128), 50, dtype=torch.uint8)
    swap, _previous = pipeline.get_swapped_and_prev_face(
        torch.zeros((128, 128, 3)),
        original.permute(1, 2, 0) / 255.0,
        original,
        [],
        1,
        4,
        "DeepFaceLive (DFM)",
        model,
        {
            "PreSwapSharpnessDecimalSlider": 1.0,
            "DFMAmpMorphSlider": 100,
            "DFMRCTColorToggle": False,
            "DFMMaskToggle": use_mask,
        },
    )
    if not use_mask:
        assert swap.shape == (3, 64, 64) and swap.min() == 200
        return
    assert swap.shape == (3, 128, 128)
    assert swap[:, 64, 64].tolist() == pytest.approx([200] * 3, abs=0.5)
    for outside in (swap[:, 0], swap[:, 127], swap[:, :, 24], swap[:, 64, 16]):
        assert outside.sub(50).abs().max() < 0.5


def test_a_failure_is_shown_once_and_not_tried_at_each_frame():
    processor = _bare_trt_mp()
    window = processor.main_window
    window.control = {"MaxDFMModelsSlider": 1}
    window.display_messagebox_signal = MagicMock()
    window.dfm_model_manager = SimpleNamespace(get_models_data=lambda: {"a.dfm": "a"})
    with patch(
        "app.processors.models_processor.DFMModel", side_effect=ValueError("broken")
    ) as opened:
        for _ in range(3):
            assert processor.load_dfm_model("a.dfm") is None
        assert opened.call_count == 1
        window.display_messagebox_signal.emit.assert_called_once()
        assert "broken" in window.display_messagebox_signal.emit.call_args.args[1]
        processor.delete_models_dfm()  # Clear VRAM
        processor.load_dfm_model("a.dfm")
        assert opened.call_count == 2


def test_upper_case_file_names_are_listed(tmp_path):
    for name in ("a.DFM", "b.onnx", "c.txt"):
        (tmp_path / name).touch()
    assert sorted(DFMModelManager(str(tmp_path)).get_selection_values()) == [
        "a.DFM",
        "b.onnx",
    ]


def test_a_model_in_a_folder_is_listed_like_the_others(tmp_path):
    for name in ("a.dfm", "Someone/b.dfm", "Someone/weight", "Other/a.dfm"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    models = DFMModelManager(str(tmp_path)).get_models_data()
    assert list(models) == ["a.dfm", "Other/a.dfm", "b.dfm"]
    assert models["b.dfm"] == str(tmp_path / "Someone" / "b.dfm")


def test_sliders_only_show_for_the_models_that_have_them(tmp_path):
    from types import SimpleNamespace

    from app.ui.widgets.actions import common_actions
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    make_model_with_settings(str(tmp_path / "recent.dfm"))
    make_model(str(tmp_path / "usual.dfm"))
    (tmp_path / "broken.dfm").write_bytes(b"\x08\x01broken")
    manager = DFMModelManager(str(tmp_path))
    group = next(g for g in SWAPPER_LAYOUT_DATA.values() if "DFMStyleSlider" in g)
    chosen = {"SwapModelSelection": "DeepFaceLive (DFM)"}
    window = SimpleNamespace(
        dfm_model_manager=manager,
        parameter_widgets={
            name: SimpleNamespace(currentText=lambda n=name: chosen[n])
            for name in ("SwapModelSelection", "DFMModelSelection")
        },
    )
    sliders = ["DFMAmpMorphSlider", "DFMStyleSlider", "DFMLatentSharpenSlider"]

    def shown(model):
        chosen["DFMModelSelection"] = model
        look = common_actions._is_widget_layout_visible
        return [look(window, group, name) for name in sliders]

    assert shown("recent.dfm") == [True, True, True]
    assert shown("usual.dfm") == [False, False, False]
    assert shown("broken.dfm") == [True, True, True]  # Unknown: hide nothing
    for name in sliders:  # A change of model checks them again
        assert common_actions._widget_depends_on(group, name, "DFMModelSelection")
    chosen["SwapModelSelection"] = "Inswapper128"
    assert shown("recent.dfm") == [False, False, False]
