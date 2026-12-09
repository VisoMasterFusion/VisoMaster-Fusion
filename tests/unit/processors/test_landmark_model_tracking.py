"""Regression coverage for model tracking during concurrent unloads."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.processors.face_landmark_detectors import FaceLandmarkDetectors


class LockedSet(set):
    def __init__(self, lock, values=()):
        super().__init__(values)
        self.lock = lock

    def __iter__(self):
        assert self.lock.locked()
        return super().__iter__()

    def add(self, value):
        assert self.lock.locked()
        super().add(value)

    def discard(self, value):
        assert self.lock.locked()
        super().discard(value)


@pytest.mark.parametrize("model", ["YawNet", "DEIMv2Wholebody49Head"])
def test_dependency_registration_uses_cache_lock(model):
    mp = MagicMock()
    mp.device = "cpu"
    session = MagicMock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="image", shape=[1, 3, 128, 128])
    ]
    mp.models = {model: session}
    detector = FaceLandmarkDetectors(mp, MagicMock())
    detector.active_landmark_models = LockedSet(detector._cache_lock)
    detector._run_onnx_binding = MagicMock(return_value=[])
    frame = torch.zeros(3, 128, 128)
    if model == "YawNet":
        detector.estimate_head_yaw_yawnet(
            frame, np.array([16, 16, 100, 100]), head_bboxes=[]
        )
    else:
        detector.detect_head_bboxes_wholebody49(frame)
    assert model in detector.active_landmark_models


@pytest.mark.parametrize("keep_essential", [False, True])
def test_overlapping_unloads_preserve_new_registrations(keep_essential):
    detector = FaceLandmarkDetectors(MagicMock(), MagicMock())
    detector.active_landmark_models = LockedSet(
        detector._cache_lock, ["YawNet", "FaceLandmark203"]
    )
    entered = threading.Event()
    resume = threading.Event()

    def unload(name):
        # Model-manager calls must allow another thread to acquire the cache lock.
        assert detector._cache_lock.acquire(timeout=2)
        detector._cache_lock.release()
        if name == "YawNet" and threading.current_thread().name.startswith("tracking"):
            entered.set()
            assert resume.wait(5)

    detector.models_processor.unload_model.side_effect = unload
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracking") as pool:
        pending = pool.submit(detector.unload_models, keep_essential)
        try:
            assert entered.wait(5)
            detector.unload_models(keep_essential)
            with detector._cache_lock:
                detector.active_landmark_models.add("DEIMv2Wholebody49Head")
        finally:
            resume.set()
        pending.result(timeout=5)
    assert "YawNet" not in detector.active_landmark_models
    assert "DEIMv2Wholebody49Head" in detector.active_landmark_models
    assert ("FaceLandmark203" in detector.active_landmark_models) == keep_essential


def test_landmark5_flips_rgb_to_bgr_before_mean_subtraction():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {"FaceLandmark5": MagicMock()}
    mp.check_and_clear_pending_build.return_value = False
    fld = FaceLandmarkDetectors(mp, MagicMock())

    captured_center: list[list[float]] = []

    def fake_binding(_model_name, inputs, _output_names):
        captured_center.append(inputs["input"][0, :, 256, 256].tolist())
        return None

    fld._run_onnx_binding = fake_binding  # type: ignore[method-assign]
    rgb = torch.zeros((3, 512, 512), dtype=torch.uint8)
    rgb[0] = 200
    rgb[1] = 100
    rgb[2] = 10
    fld.detect_face_landmark_5(
        rgb, np.array([0, 0, 512, 512]), [], from_points=False, score=0.5
    )
    assert len(captured_center) == 1
    np.testing.assert_allclose(
        captured_center[0], [10.0 - 104.0, 100.0 - 117.0, 200.0 - 123.0], atol=1.0
    )


def test_landmark5_anchors_and_scale_cache_cleared_on_unload():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    fld = FaceLandmarkDetectors(mp, MagicMock())
    fld._ensure_landmark_5_anchors()
    assert fld.landmark_5_priors is not None
    assert fld.landmark_5_priors.device == torch.device("cpu")
    fld.landmark_5_scale1_cache[(512, 512, "cpu")] = torch.ones(10)
    fld.unload_models(keep_essential=False)
    assert fld.landmark_5_priors is None
    assert fld.landmark_5_scale1_cache == {}


def test_run_detect_landmark_forces_from_points_false_when_det_kpss_none():
    mp = MagicMock()
    mp.models = {"FaceLandmark203": MagicMock()}
    fld = FaceLandmarkDetectors(mp, MagicMock())

    observed: dict[str, bool] = {}

    def fake_detect(_img, bbox=None, det_kpss=None, from_points=False, **_kwargs):
        observed["from_points"] = from_points
        return (
            np.zeros((5, 2), dtype=np.float32),
            np.zeros((203, 2), dtype=np.float32),
            [],
        )

    fld.detector_map["203"]["function"] = fake_detect
    fld.run_detect_landmark(
        torch.zeros((3, 64, 64), dtype=torch.uint8),
        bbox=np.array([0, 0, 64, 64], dtype=np.float32),
        det_kpss=None,
        detect_mode="203",
        from_points=True,
    )
    assert observed["from_points"] is False
    assert "FaceLandmark203" in fld.active_landmark_models
