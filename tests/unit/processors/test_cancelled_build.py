"""A cancelled TensorRT build must not start again by itself."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.processors.models_processor import BuildCancelledError
from app.ui.widgets.actions import (
    common_actions,
    job_manager_actions,
    video_control_actions,
)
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


def test_cancelling_in_the_manager_refuses_nothing(processor):
    with processor.batch_build_session():
        processor.load_model("RetinaFace")
    assert processor._run_build_probe.call_count == 1
    processor.load_model("RetinaFace")
    assert processor._run_build_probe.call_count == 2


def test_a_model_built_in_the_manager_is_used_afterwards(processor):
    assert processor.load_model("RetinaFace") is None
    processor._check_tensorrt_cache_state.return_value = "epcontext"  # Built
    with (
        patch("app.processors.models_processor.onnxruntime.InferenceSession") as made,
        processor.batch_build_session(),
    ):
        assert processor.load_model("RetinaFace") is made.return_value
    processor.unload_model("RetinaFace", force_immediate=True)
    assert not processor._is_build_refused("RetinaFace")


@pytest.mark.parametrize(
    "provider, model, refused",
    [
        ("TensorRT", "Inswapper128", True),
        ("CUDA", "Inswapper128", False),
        ("CPU", "Inswapper128", False),
        ("TensorRT-RTX", "Inswapper128", False),
        ("TensorRT-RTX", "RetinaFace", True),  # Still on the classic TensorRT
    ],
)
def test_only_the_provider_that_builds_refuses(processor, provider, model, refused):
    processor._cancelled_builds = {model}
    processor.provider_name = provider
    assert processor._is_build_refused(model) is refused


def test_a_refused_part_does_not_load_the_others(processor):
    processor._cancelled_builds = {"OSDFaceUNet"}
    processor.models["OSDFaceUNet"] = None
    with patch.object(processor, "_inspect_tensorrt_cache_for_precision") as inspect:
        assert processor.load_model("OSDFace") is None
        # A frame asks for the parts one by one
        for part in ("OSDFacePromptEncoder", "OSDFaceVAEEncoder"):
            processor.models[part] = None
            assert processor.load_model(part) is None
    assert not inspect.called and not processor._run_build_probe.called
    assert not processor._is_build_refused("RetinaFace")
    processor.provider_name = "CUDA"  # Builds nothing
    assert not processor._is_build_refused("OSDFacePromptEncoder")


def test_clear_vram_allows_the_build_again(processor):
    processor.load_model("RetinaFace")
    processor.delete_models()
    assert not processor._is_build_refused("RetinaFace")


@pytest.mark.parametrize(
    "name, old, new, asked",
    [
        ("DetectorModelSelection", "RetinaFace", "Yunet", True),
        ("FaceRestorerType2Selection", "GFPGAN-v1.4", "GPEN-512", True),
        ("SwapperResSelection", "128", "256", True),
        ("FaceRestorerEnable2Toggle", False, True, True),
        ("LandmarkDetectToggle", False, True, True),
        ("SemanticOcclusionGateToggle", False, True, True),
        ("DetectorModelSelection", "RetinaFace", "RetinaFace", False),
        ("FaceRestorerEnableToggle", True, False, False),
        ("FaceRestorerBlendSlider", 50, 60, False),
        ("OutputMediaFolder", "a", "b", False),
        ("AutoColorTransferTypeSelection", "RCT", "Test", False),
        ("VideoPlaybackLoopToggle", False, True, False),
    ],
)
def test_a_new_choice_allows_the_build_again(name, old, new, asked):
    window = SimpleNamespace(models_processor=MagicMock())
    common_actions._allow_cancelled_builds(window, name, old, new)
    assert window.models_processor.forget_cancelled_builds.called is asked


def _window(processing=False, frame=0):
    video = MagicMock(
        processing=processing,
        file_type="video",
        current_frame_number=frame,
        max_frame_number=100,
        recording=False,
        is_processing_segments=False,
    )
    window = MagicMock(video_processor=video, job_marker_pairs=[], markers={})
    window.control = {"OutputMediaFolder": "somewhere"}
    return window, window.models_processor.forget_cancelled_builds


def test_only_a_real_start_allows_the_build_again():
    window, forget = _window(processing=True)
    video_control_actions.play_video(window, True)  # Stops the one that plays
    video_control_actions.play_video(window, False)
    assert not forget.called
    window, forget = _window()
    video_control_actions.play_video(window, True)
    assert forget.called

    start = MagicMock()
    window, forget = _window()
    video_control_actions._start_recording_with_recovery(window, start)
    assert forget.called and start.called


@pytest.mark.parametrize("name", ["swap", "edit"])
@pytest.mark.parametrize("on", [True, False])
def test_turning_the_swap_off_asks_for_nothing(name, on):
    window, forget = _window()
    button = window.swapfacesButton if name == "swap" else window.editFacesButton
    button.isChecked.return_value = on
    getattr(video_control_actions, f"process_{name}_faces")(window)
    assert forget.called is on


def test_a_queue_of_jobs_allows_the_build_again():
    window, forget = _window()
    window.job_processor = None
    with patch.object(
        job_manager_actions.common_widget_actions,
        "forget_cancelled_builds",
        side_effect=InterruptedError,  # Before anything is loaded
    ):
        with pytest.raises(InterruptedError):
            job_manager_actions.start_job_processor(window, ["a"])
