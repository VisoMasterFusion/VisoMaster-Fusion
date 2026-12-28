"""A cancelled TensorRT build must not start again by itself."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.processors.models_processor import BuildCancelledError
from app.ui.widgets.actions import common_actions
from tests.unit.processors.test_trt_context_memory_sharing import _bare_trt_mp


@pytest.fixture
def processor(tmp_path):
    (tmp_path / "engines").mkdir()
    made = _bare_trt_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(tmp_path)},
        models={"RetinaFace": None},
        models_path={"RetinaFace": "model_assets/det_10g.onnx"},
    )
    made._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: -1.0, record=lambda *_a: None
    )
    made._ensure_trt_ready_onnx = lambda _n, path: path
    made._check_tensorrt_cache_state = MagicMock(return_value=None)
    made._resolve_valid_tensorrt_cache = MagicMock(return_value=(None, None, None))
    for name in ("show", "hide", "stage", "log"):
        setattr(made, f"build_dialog_{name}", SimpleNamespace(emit=lambda *_a: None))
    made._run_build_probe = MagicMock(side_effect=BuildCancelledError("cancelled"))
    with patch(
        "app.processors.models_processor.QtCore.QCoreApplication.instance",
        return_value=None,
    ):
        yield made


def test_a_cancelled_build_waits_for_the_user(processor, capsys):
    for _ in range(3):
        assert processor.load_model("RetinaFace") is None
    assert processor._run_build_probe.call_count == 1
    assert not processor._trt_build_gate.locked()
    said = capsys.readouterr()
    assert "fatal" not in said.out and "Traceback" not in said.err
    assert said.out.count("RetinaFace is not loaded: its build was cancelled") == 1

    processor.forget_cancelled_builds()
    processor.load_model("RetinaFace")
    assert processor._run_build_probe.call_count == 2


def test_the_manager_can_still_build_it(processor):
    processor.load_model("RetinaFace")
    processor._batch_build_callbacks = {}
    processor.load_model("RetinaFace")
    assert processor._run_build_probe.call_count == 2
    processor._batch_build_callbacks = None
    processor.forget_cancelled_builds()
    processor.load_model("RetinaFace")  # Cancelling in the manager refused nothing
    assert processor._run_build_probe.call_count == 3


@pytest.mark.parametrize(
    "old, new, asked",
    [
        ("Yolov11 VR180", "Yolov12 VR180", True),
        (False, True, True),
        ("RetinaFace", "RetinaFace", False),
        (True, False, False),
        (50, 60, False),
    ],
)
def test_a_new_choice_allows_the_build_again(old, new, asked):
    window = SimpleNamespace(models_processor=MagicMock())
    common_actions._allow_cancelled_builds(window, old, new)
    assert window.models_processor.forget_cancelled_builds.called is asked
