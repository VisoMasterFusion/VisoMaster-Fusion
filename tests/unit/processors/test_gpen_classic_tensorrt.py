"""The faster GPEN with classic TensorRT: prepared once, former engines not reused."""

import os
from types import SimpleNamespace
from typing import Any, cast

import onnx
import pytest
from onnx import TensorProto, helper

from app.helpers.trt_engine_versioning import stamp_ctx_metadata
from app.processors import models_processor as module
from app.processors.models_processor import ModelsProcessor
from app.processors.workers.function_worker import FunctionWorker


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


@pytest.mark.parametrize("engine_date", [1000, 3000])
def test_an_engine_of_the_former_gpen_is_not_reused(
    processor, source, tmp_path, engine_date
):
    prepared = str(tmp_path / "GPEN-BFR-1024.trtshape.onnx")
    ctx = str(tmp_path / "GPENBFR1024_ctx.onnx")
    onnx.save(_model(), prepared)
    onnx.save(_model(), ctx)
    former = processor._built_from_former_file

    os.utime(prepared, (2000, 2000))
    os.utime(ctx, (engine_date, engine_date))
    assert former("GPENBFR1024", prepared, ctx)
    # The engine manager asks before the new file is made
    assert former("GPENBFR1024", source, ctx)
    assert not former("AlphaFace", prepared, ctx)  # same file name, not rewritten

    stamp_ctx_metadata(ctx, {"vmf_rewritten": "1"})
    assert not former("GPENBFR1024", prepared, ctx)
    assert not former("GPENBFR1024", source, ctx)
    # Built from the original because it could not be rewritten: good until it can
    stamp_ctx_metadata(ctx, {"vmf_rewritten": "0"})
    assert not former("GPENBFR1024", source, ctx)
    assert former("GPENBFR1024", prepared, ctx)


def test_gfpgan_shares_the_card_only_with_a_stream_of_its_own():
    gfpgan, other = object(), object()
    worker = FunctionWorker.__new__(FunctionWorker)
    worker.mp = cast(Any, SimpleNamespace(models={"GFPGANv1.4": gfpgan}))
    assert not worker._runs_alone(gfpgan, None, "stream")
    assert worker._runs_alone(gfpgan, None, None)
    assert not worker._runs_alone(other, None, None)
    assert worker._runs_alone(other, "options", "stream")
