import gc
import os
import subprocess
import sys
import weakref
from types import SimpleNamespace

import pytest

from app.processors.utils import coreml, coreml_graph, platform_support


@pytest.fixture
def neural_engine(monkeypatch):
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: True)


class _Session:
    def __init__(self, size=512):
        self.shape = [1, 3, size, size]

    def get_inputs(self):
        return [SimpleNamespace(shape=self.shape)]


def _session(size):
    return _Session(size)


@pytest.mark.parametrize("model", ["GPENBFR1024", "OSDFaceUNet", "FaceBlendShapes"])
def test_needs_a_neural_engine(monkeypatch, model):
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: False)
    assert not coreml.handles(model)
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: True)
    assert coreml.handles(model)


def test_other_models_stay_with_coreml_graph(neural_engine):
    for model in ("Inswapper128", "RetinaFace", "GFPGANv1.4", "XSeg", "", "my_dfm"):
        assert not coreml.handles(model)
    for model in coreml_graph.COMPUTE_UNITS:
        assert not coreml.handles(model)


def test_the_neural_engine_is_only_asked_for_where_there_is_one(monkeypatch):
    monkeypatch.delenv("VISOMASTER_COREML_UNITS", raising=False)
    for present, units in ((True, "CPUAndNeuralEngine"), (False, "CPUAndGPU")):
        monkeypatch.setattr(platform_support, "has_neural_engine", lambda p=present: p)
        assert coreml_graph.compute_units("RealEsrganx2Plus") == units
        assert coreml_graph.compute_units("Inswapper128") == "CPUAndGPU"


def test_detector_keeps_its_session_when_the_size_is_right(neural_engine):
    session = _session(512)
    for size in ((512, 512), (640, 512), (1024, 1024)):
        assert coreml.for_input_size(None, "RetinaFace", session, size) is session


def test_detector_keeps_its_session_without_a_neural_engine(monkeypatch):
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: False)
    session = _session(512)
    assert coreml.for_input_size(None, "RetinaFace", session, (640, 640)) is session


def test_a_size_that_fails_does_not_keep_the_session(neural_engine, monkeypatch):
    calls = []

    def fails(*args):
        calls.append(args)
        raise RuntimeError("full disk")

    monkeypatch.setattr(coreml, "_create_session", fails)
    processor = SimpleNamespace(
        providers=[],
        models_data={"RetinaFace": {"local_path": "model.onnx"}},
        _configure_session_options=lambda options, providers: None,
    )
    session = _session(512)
    for _ in range(2):
        size = (640, 640)
        assert coreml.for_input_size(processor, "RetinaFace", session, size) is session
    assert len(calls) == 1  # not tried again for each frame
    gone = weakref.ref(session)
    calls.clear()
    del session
    gc.collect()
    assert gone() is None


def test_external_weights_leave_with_the_session(neural_engine, monkeypatch, tmp_path):
    from app.processors.utils import trt_rtx

    class Weights(list):
        pass

    given = []

    def use_weights(*args):
        weights = Weights()
        given.append(weakref.ref(weights))
        return weights

    monkeypatch.setattr(coreml, "CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(trt_rtx, "_prepared_copy", lambda *args: "copy.onnx")
    monkeypatch.setattr(coreml, "_use_weights_of", use_weights)
    monkeypatch.setattr(coreml, "_create_session", lambda *args: _Session())
    options = SimpleNamespace(add_free_dimension_override_by_name=lambda *args: None)
    session = coreml.open_model("OSDFaceUNet", "unet.onnx", options, [])
    gc.collect()
    assert given[0]() is not None
    del session
    gc.collect()
    assert given[0]() is None


def test_weights_are_kept_once(tmp_path):
    package = tmp_path / "0_static_mlprogram" / "model"
    places = [
        package / "compiled_model.mlmodelc" / "weights" / "weight.bin",
        package / "Data" / "com.microsoft.OnnxRuntime" / "weights" / "weight.bin",
        package / "tmp" / "weight.bin",
    ]
    for place, content in zip(places, (b"same", b"same", b"other"), strict=True):
        place.parent.mkdir(parents=True)
        place.write_bytes(content)
    for _ in range(2):
        coreml.share_weights(str(tmp_path))
    assert os.path.samefile(places[0], places[1])
    assert places[2].read_bytes() == b"other"


def test_import_is_light():
    code = (
        "import sys; from app.processors.utils import coreml, coreml_rewrites; "
        "assert not {'onnx', 'onnxruntime', 'coremltools'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
