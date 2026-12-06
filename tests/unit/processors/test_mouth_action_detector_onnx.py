from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.processors.mouth_action_detector import MouthActionDetector

_MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "model_assets"
    / "mouth_action_detector"
    / "model.onnx"
)
_REQUIRES_WEIGHTS = pytest.mark.skipif(
    not _MODEL_PATH.exists(),
    reason=f"mouth_action_detector weights not present at {_MODEL_PATH}",
)


def teardown_function() -> None:
    MouthActionDetector.unload()


@_REQUIRES_WEIGHTS
def test_mouth_action_detector_loads_onnx_model(monkeypatch) -> None:
    monkeypatch.setenv("VISOMASTER_MOUTH_ACTION_PROVIDER", "CPU")
    detector = MouthActionDetector.get()

    assert detector.available, detector.load_error
    assert detector._input_name == "image_tensor:0"
    assert detector._boxes_name == "detected_boxes:0"
    assert detector._scores_name == "detected_scores:0"
    assert detector._classes_name == "detected_classes:0"


@_REQUIRES_WEIGHTS
def test_mouth_action_detector_score_returns_probability(monkeypatch) -> None:
    monkeypatch.setenv("VISOMASTER_MOUTH_ACTION_PROVIDER", "CPU")
    detector = MouthActionDetector.get()
    frame: np.ndarray = np.zeros((3, 320, 320), dtype=np.uint8)

    score = detector.score(frame)

    assert 0.0 <= score <= 1.0


@_REQUIRES_WEIGHTS
def test_mouth_action_detector_unload_clears_singleton(monkeypatch) -> None:
    monkeypatch.setenv("VISOMASTER_MOUTH_ACTION_PROVIDER", "CPU")
    first = MouthActionDetector.get()
    assert first.available

    MouthActionDetector.unload()

    second = MouthActionDetector.get()
    assert second is not first
    assert second.available


def test_mouth_action_detector_cuda_provider_and_arena_shrink(monkeypatch) -> None:
    import os
    from unittest.mock import MagicMock, patch

    with (
        patch(
            "onnxruntime.get_available_providers",
            return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
        ),
        patch.dict(os.environ, {"VISOMASTER_MOUTH_ACTION_PROVIDER": "cuda"}),
    ):
        provs = MouthActionDetector._providers()
    assert provs[0] == (
        "CUDAExecutionProvider",
        {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"},
    )

    det = MouthActionDetector()
    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    fake_sess.run.return_value = (
        np.array([[0.8]], dtype=np.float32),
        np.array([[1]], dtype=np.int64),
    )
    det._session = fake_sess
    det._input_name = "input"
    det._boxes_name = "detected_boxes:0"
    det._scores_name = "detected_scores:0"
    det._classes_name = "detected_classes:0"

    prev_inst = MouthActionDetector._instance
    try:
        MouthActionDetector._instance = det
        MouthActionDetector.request_arena_shrink(gpu_id=2)
        assert det._shrink_pending is True
        assert det._shrink_gpu_id == 2

        score = det.score(np.zeros((3, 32, 32), dtype=np.uint8))
        assert score == pytest.approx(0.8)
        assert det._shrink_pending is False
        call_args = fake_sess.run.call_args
        assert call_args.args[0] == ["detected_scores:0", "detected_classes:0"]
        assert "run_options" in call_args.kwargs
        assert call_args.kwargs["run_options"] is not None
    finally:
        MouthActionDetector._instance = prev_inst


def test_mouth_action_detector_get_releases_class_lock_during_lazy_load(
    monkeypatch,
) -> None:
    MouthActionDetector.unload()
    lock_was_free_during_load: list[bool] = []

    def _fake_lazy_load(self, models_processor=None):
        acquired = MouthActionDetector._class_lock.acquire(blocking=False)
        lock_was_free_during_load.append(acquired)
        if acquired:
            MouthActionDetector._class_lock.release()
        self._session = object()
        self._load_error = None

    monkeypatch.setattr(MouthActionDetector, "_lazy_load", _fake_lazy_load)
    try:
        det = MouthActionDetector.get()
        assert det.available is True
        assert lock_was_free_during_load == [True]
    finally:
        MouthActionDetector.unload()


def test_mouth_action_detector_does_not_cache_failed_load_and_unloads_safely(
    monkeypatch,
) -> None:
    MouthActionDetector.unload()
    monkeypatch.setattr(
        "app.processors.mouth_action_detector._MODEL_PATH",
        "nonexistent_mouth_action_model.onnx",
    )
    d1 = MouthActionDetector.get()
    assert not d1.available
    assert MouthActionDetector._instance is None
    MouthActionDetector.unload()
