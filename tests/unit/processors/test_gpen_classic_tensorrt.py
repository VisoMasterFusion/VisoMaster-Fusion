"""The faster GPEN with classic TensorRT: prepared once, former engines not reused."""

import os

import onnx
import pytest
from onnx import TensorProto, helper

from app.helpers.trt_engine_versioning import stamp_ctx_metadata
from app.processors import models_processor as module
from app.processors.models_processor import ModelsProcessor


class _Signal:
    def emit(self, *args):
        pass


def _model():
    value = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in "ab"]
    node = helper.make_node("Identity", ["a"], ["b"])
    return helper.make_model(helper.make_graph([node], "g", value[:1], value[1:]))


@pytest.fixture
def processor():
    made = ModelsProcessor.__new__(ModelsProcessor)
    made.show_build_dialog = made.hide_build_dialog = _Signal()
    return made


@pytest.fixture
def source(tmp_path):
    path = str(tmp_path / "GPEN-BFR-1024.onnx")
    onnx.save(_model(), path)
    return path


def test_gpen_is_rewritten_once(processor, source, monkeypatch):
    calls = []
    monkeypatch.setattr(
        module, "gpen_fp32", lambda path: calls.append(path) or _model()
    )
    prepared = processor._ensure_trt_ready_onnx("GPENBFR1024", source)
    assert prepared.endswith("GPEN-BFR-1024.trtshape.onnx") and os.path.isfile(prepared)
    assert processor._ensure_trt_ready_onnx("GPENBFR1024", source) == prepared
    assert calls == [source]


def test_an_unknown_gpen_file_is_used_as_it_is(processor, source, monkeypatch):
    def unknown(path):
        raise RuntimeError("Unexpected GPEN file")

    monkeypatch.setattr(module, "gpen_fp32", unknown)
    assert processor._ensure_trt_ready_onnx("GPENBFR1024", source) == source
    assert os.listdir(os.path.dirname(source)) == ["GPEN-BFR-1024.onnx"]


def test_an_engine_of_the_former_gpen_is_not_reused(processor, source, tmp_path):
    prepared = str(tmp_path / "GPEN-BFR-1024.trtshape.onnx")
    ctx = str(tmp_path / "GPENBFR1024_ctx.onnx")
    onnx.save(_model(), prepared)
    onnx.save(_model(), ctx)
    former = processor._built_from_former_file

    os.utime(ctx, (2000, 2000))
    os.utime(prepared, (1000, 1000))
    assert not former("GPENBFR1024", prepared, ctx)  # built after the new file

    os.utime(prepared, (3000, 3000))
    assert former("GPENBFR1024", prepared, ctx)
    assert not former("GPENBFR1024", source, ctx)  # the file could not be rewritten
    assert not former("AlphaFace", prepared, ctx)  # same file name, not rewritten

    stamp_ctx_metadata(ctx, {"vmf_rewritten": "1"})  # then copied: the date changes
    os.utime(ctx, (2000, 2000))
    assert not former("GPENBFR1024", prepared, ctx)
