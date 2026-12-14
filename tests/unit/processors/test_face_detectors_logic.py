"""Unit tests for FaceDetectors and BYTETracker lifecycle, locking, and scene-cut handling."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from app.processors.external.yolox.tracker.byte_tracker import BYTETracker, STrack
from app.processors.face_detectors import FaceDetectors

def test_face_orientation_rejects_invalid_landmarks_without_raising():
    from app.processors.utils import faceutil

    template = faceutil.arcface_src[0]
    rotated = template @ np.array([[0, 1], [-1, 0]], dtype=np.float32)
    np.testing.assert_allclose(faceutil.get_face_orientation(112, rotated), -90, atol=1e-5)

    with np.errstate(all="raise"):
        assert faceutil.get_face_orientation(112, np.zeros_like(template)) is None
        assert faceutil.get_face_orientation(112, np.full_like(template, np.nan)) is None
        assert faceutil.get_face_orientation(112, template * np.float32(3e36)) is None




def test_face_detectors_center_cache_lock_and_single_landmark_refinement():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {"RetinaFace": MagicMock()}
    mp.main_window.control = {"ByteTrackEnableToggle": False}
    fd = FaceDetectors(mp, MagicMock())

    assert hasattr(fd, "_center_cache_lock")

    received_use_lmk: list[bool] = []

    def fake_detect(**kwargs):
        received_use_lmk.append(kwargs["use_landmark_detection"])
        return (
            np.array([[10, 10, 50, 50]], dtype=np.float32),
            np.zeros((1, 5, 2), dtype=np.float32),
            np.zeros((1, 5, 2), dtype=np.float32),
            np.array([0.95], dtype=np.float32),
        )

    fd.detector_map["RetinaFace"]["function"] = fake_detect
    fd._refine_landmarks = MagicMock(
        return_value=(
            np.array([[10, 10, 50, 50]], dtype=np.float32),
            np.zeros((1, 5, 2), dtype=np.float32),
            np.zeros((1, 5, 2), dtype=np.float32),
            np.array([0.95], dtype=np.float32),
        )
    )

    fd.run_detect(
        torch.zeros((3, 128, 128), dtype=torch.uint8),
        "RetinaFace",
        use_landmark_detection=True,
    )
    assert received_use_lmk == [False]
    fd._refine_landmarks.assert_called_once()


def test_face_detectors_unload_models_releases_ort_lock_before_unload_model():
    fd_lock_free: list[bool] = []
    mp_fd = SimpleNamespace(
        models={"RetinaFace": object()},
        unload_model=lambda _name: (
            fd_lock_free.append(fd._ort_model_lock.acquire(blocking=False)),
            fd._ort_model_lock.release() if fd_lock_free[-1] else None,
        ),
    )
    fd = FaceDetectors(cast(Any, mp_fd), MagicMock())
    fd.current_detector_model = "RetinaFace"
    fd.unload_models()
    assert fd_lock_free == [True]


def test_bytetracker_removes_expired_tracks_same_frame_without_unbounded_set():
    args = SimpleNamespace(
        track_thresh=0.4, match_thresh=0.8, track_buffer=1, mot20=False
    )
    tracker = BYTETracker(args, frame_rate=30)
    # max_time_lost = int(30/30 * 1) = 1
    det = np.array([[10.0, 10.0, 50.0, 50.0, 0.9]], dtype=np.float32)
    empty = np.empty((0, 5), dtype=np.float32)

    t1 = tracker.update(det, (100, 100), (100, 100))
    assert len(t1) == 1
    # Frame 2: track becomes lost
    tracker.update(empty, (100, 100), (100, 100))
    assert len(tracker.lost_stracks) == 1
    # Frame 3: frame_id - end_frame == 2 > max_time_lost(1) -> removed same frame
    tracker.update(empty, (100, 100), (100, 100))
    assert tracker.lost_stracks == []
    assert tracker._removed_track_ids == set()


def test_bytetrack_tlwh_to_xyah_guards_zero_height():
    out = STrack.tlwh_to_xyah(np.array([10.0, 20.0, 30.0, 0.0], dtype=np.float32))
    assert np.all(np.isfinite(out))


def test_tracker_coasts_zero_detections_and_resets_after_3_low_match_frames():
    class _FakeTrack:
        def __init__(self, tid: int, tlwh):
            self.track_id = tid
            self.tlwh = np.array(tlwh, dtype=np.float32)
            self.score = 0.9

    class _FakeByteTracker:
        instances = 0

        def __init__(self, _args):
            _FakeByteTracker.instances += 1
            self.tracked_stracks = [_FakeTrack(1, [10, 10, 40, 40])]
            self.next_outputs: list[Any] = []

        def update(self, _dets, _img_hw, _img_hw2):
            return self.next_outputs

    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = cast(
        Any,
        SimpleNamespace(
            device=torch.device("cpu"),
            models={"RetinaFace": object()},
            load_model=lambda _name: object(),
            model_lock=threading.RLock(),
        ),
    )
    fd.function_worker = cast(Any, SimpleNamespace())
    fd._ort_model_lock = threading.Lock()
    fd.current_detector_model = None
    fd.tracker = None
    fd.track_history = {}
    fd._track_history_lock = threading.Lock()
    fd._tracker_lock = threading.Lock()
    fd._tracker_frame_seq = 0
    fd._low_match_streak = 0
    fd.lambda_s = 0.3

    det_box = np.array([[10, 10, 50, 50]], dtype=np.float32)
    kps5 = np.zeros((1, 5, 2), dtype=np.float32)
    kps_all = np.zeros((1, 5, 2), dtype=np.float32)
    scores = np.array([0.9], dtype=np.float32)
    img = torch.zeros((3, 100, 100), dtype=torch.uint8)
    control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackBufferSlider": 2,
    }

    with patch("app.processors.face_detectors.BYTETracker", _FakeByteTracker):
        # Frame 1: healthy match -> track_history populated at seq=1
        def _det_matched(*_a, **_kw):
            return det_box, kps5, kps_all, scores

        fd.detector_map = {
            "RetinaFace": {"model_name": "RetinaFace", "function": _det_matched}
        }
        fd.tracker = _FakeByteTracker(None)
        fd.tracker.next_outputs = [_FakeTrack(1, [10, 10, 40, 40])]
        fd.run_detect(img, "RetinaFace", control_override=control)
        assert fd._tracker_frame_seq == 1
        assert fd._low_match_streak == 0
        assert fd.track_history[1]["last_seen"] == 1

        # Frame 2 & 3: 0 detections (brief occlusion) -> no reset or streak bump
        def _det_empty(*_a, **_kw):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        fd.detector_map = {
            "RetinaFace": {"model_name": "RetinaFace", "function": _det_empty}
        }
        fd.tracker.next_outputs = []
        fd.run_detect(img, "RetinaFace", control_override=control)
        fd.run_detect(img, "RetinaFace", control_override=control)
        assert fd.tracker is not None
        assert fd._low_match_streak == 0
        assert fd._tracker_frame_seq == 3

        # Frame 4: seq=4, last_seen=1, 4-1=3 > track_buffer(2) -> stale history evicted
        fd.run_detect(img, "RetinaFace", control_override=control)
        assert 1 not in fd.track_history

        # Frames 5, 6, 7: len(det) > 0 with 0 matches -> resets on 3rd frame
        fd.detector_map = {
            "RetinaFace": {"model_name": "RetinaFace", "function": _det_matched}
        }
        fd.tracker.next_outputs = []
        fd.run_detect(img, "RetinaFace", control_override=control)
        assert fd.tracker is not None and fd._low_match_streak == 1
        fd.run_detect(img, "RetinaFace", control_override=control)
        assert fd.tracker is not None and fd._low_match_streak == 2
        fd.run_detect(img, "RetinaFace", control_override=control)
        assert fd.tracker is None and fd._low_match_streak == 0


def test_real_bytetracker_scene_cut_resets_after_3_frames():
    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = cast(
        Any,
        SimpleNamespace(
            device=torch.device("cpu"),
            models={"RetinaFace": object()},
            load_model=lambda _name: object(),
            model_lock=threading.RLock(),
        ),
    )
    fd.function_worker = cast(Any, SimpleNamespace())
    fd._ort_model_lock = threading.Lock()
    fd.current_detector_model = None
    fd.tracker = None
    fd.track_history = {}
    fd._track_history_lock = threading.Lock()
    fd._tracker_lock = threading.Lock()
    fd._tracker_frame_seq = 0
    fd._low_match_streak = 0
    fd._scene_cut_baseline_ids = set()
    fd.lambda_s = 0.3

    scene_a = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    scene_b = np.array([[400.0, 400.0, 460.0, 460.0]], dtype=np.float32)
    kps5 = np.zeros((1, 5, 2), dtype=np.float32)
    scores = np.array([0.95], dtype=np.float32)
    img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }

    # Establish Scene A track over 2 frames
    fd.detector_map = {
        "RetinaFace": {
            "model_name": "RetinaFace",
            "function": lambda *_a, **_kw: (scene_a, kps5, kps5, scores),
        }
    }
    fd.run_detect(img, "RetinaFace", control_override=control)
    fd.run_detect(img, "RetinaFace", control_override=control)
    assert fd.tracker is not None and len(fd.tracker.tracked_stracks) == 1

    # Hard cut to Scene B: baseline survival stays 0% -> 3rd cut frame resets tracker
    fd.detector_map = {
        "RetinaFace": {
            "model_name": "RetinaFace",
            "function": lambda *_a, **_kw: (scene_b, kps5, kps5, scores),
        }
    }
    fd.run_detect(img, "RetinaFace", control_override=control)
    assert fd.tracker is not None and fd._low_match_streak == 1
    fd.run_detect(img, "RetinaFace", control_override=control)
    assert fd.tracker is not None and fd._low_match_streak == 2
    fd.run_detect(img, "RetinaFace", control_override=control)
    assert fd.tracker is None and fd._low_match_streak == 0


# ---------------------------------------------------------------------------
# P1 Coverage: _unrotate_bboxes, _filter_detections_gpu, _synthesize_kps, reset_tracker
# ---------------------------------------------------------------------------


def test_unrotate_bboxes_handles_90_180_270_and_empty():
    import cv2

    empty = np.empty((0, 4), dtype=np.float32)
    assert (
        len(FaceDetectors._unrotate_bboxes(empty, np.eye(2, 3, dtype=np.float32))) == 0
    )

    orig_box = np.array([[40.0, 20.0, 120.0, 100.0]], dtype=np.float32)
    center = (100.0, 100.0)
    for angle in (90.0, 180.0, 270.0):
        fwd = cv2.getRotationMatrix2D(center, angle, 1.0)
        inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
        rotated = FaceDetectors._unrotate_bboxes(orig_box, fwd)
        recovered = FaceDetectors._unrotate_bboxes(rotated, inv)
        np.testing.assert_allclose(recovered, orig_box, atol=1e-3)


def test_filter_detections_gpu_nms_kps_boundary_and_max_num():
    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = SimpleNamespace(device="cpu")

    # Box 0 (high score) and Box 1 (overlapping duplicate, lower score) -> NMS keeps Box 0
    # Box 2 (disjoint, valid KPS), Box 3 (disjoint, KPS wildly outside box -> filtered out)
    bboxes = np.array(
        [
            [10.0, 10.0, 110.0, 110.0],
            [12.0, 12.0, 112.0, 112.0],
            [200.0, 200.0, 300.0, 300.0],
            [400.0, 10.0, 460.0, 70.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([[0.95], [0.70], [0.88], [0.99]], dtype=np.float32)
    valid_kps_0 = np.array(
        [[30, 40], [80, 40], [55, 60], [35, 85], [75, 85]], dtype=np.float32
    )
    valid_kps_2 = valid_kps_0 + np.array([190.0, 190.0], dtype=np.float32)
    bad_kps_3 = np.array(
        [[0, 0], [5, 5], [10, 10], [15, 15], [20, 20]], dtype=np.float32
    )
    kpss = np.stack([valid_kps_0, valid_kps_0, valid_kps_2, bad_kps_3], axis=0)

    det, kpss_out, score_out = fd._filter_detections_gpu(
        [scores], [bboxes], [kpss], 512, 512, torch.tensor(1.0), max_num=10
    )
    assert det is not None and det.shape == (2, 4)
    assert kpss_out.shape == (2, 5, 2)
    assert len(score_out) == 2

    # max_num=1 caps output to single best detection
    det1, kpss1, scores1 = fd._filter_detections_gpu(
        [scores], [bboxes], [kpss], 512, 512, torch.tensor(1.0), max_num=1
    )
    assert det1.shape == (1, 4)
    assert kpss1.shape == (1, 5, 2)
    assert len(scores1) == 1


def test_synthesize_kps_from_bboxes_and_reset_tracker():
    from app.processors.external.yolox.tracker.basetrack import BaseTrack

    empty_kps = FaceDetectors._synthesize_kps_from_bboxes(
        np.empty((0, 4), dtype=np.float32)
    )
    assert empty_kps.shape == (0, 5, 2)

    boxes = np.array(
        [[10.0, 20.0, 110.0, 140.0], [200.0, 50.0, 300.0, 150.0]], dtype=np.float32
    )
    kps = FaceDetectors._synthesize_kps_from_bboxes(boxes)
    assert kps.shape == (2, 5, 2)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        assert np.all(kps[i, :, 0] > x1) and np.all(kps[i, :, 0] < x2)
        assert np.all(kps[i, :, 1] > y1) and np.all(kps[i, :, 1] < y2)

    fd = FaceDetectors.__new__(FaceDetectors)
    fd._tracker_lock = threading.Lock()
    fd._track_history_lock = threading.Lock()
    fd.tracker = object()
    fd._low_match_streak = 5
    fd._scene_cut_baseline_ids = {1, 2}
    fd.track_history = {1: [(0, 0, 10, 10)]}
    BaseTrack._count = 42

    fd.reset_tracker()
    assert fd.tracker is None
    assert fd._low_match_streak == 0
    assert fd._scene_cut_baseline_ids == set()
    assert fd.track_history == {}
    assert BaseTrack._count == 0


# --- CPU NMS & filtered anchor decode regression test ---
from types import SimpleNamespace
import numpy as np
import torch


def test_face_detectors_filter_detections_cpu_path_matches_expected():
    from app.processors.face_detectors import FaceDetectors

    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = SimpleNamespace(device="cpu")

    scores = [np.array([[0.95], [0.80], [0.90]], dtype=np.float32)]
    bboxes = [
        np.array(
            [
                [10.0, 10.0, 110.0, 110.0],
                [12.0, 12.0, 108.0, 108.0],  # overlaps box 0 -> suppressed by NMS
                [200.0, 200.0, 300.0, 300.0],
            ],
            dtype=np.float32,
        )
    ]
    kpss = [
        np.array(
            [
                [[30, 40], [80, 40], [55, 65], [35, 85], [75, 85]],
                [[30, 40], [80, 40], [55, 65], [35, 85], [75, 85]],
                [[230, 240], [280, 240], [255, 265], [235, 285], [275, 285]],
            ],
            dtype=np.float32,
        )
    ]

    det, kpss_out, score_out = fd._filter_detections_gpu(
        scores, bboxes, kpss, 512, 512, torch.tensor(0.5), max_num=10
    )
    assert det is not None and len(det) == 2
    assert np.allclose(score_out, [0.95, 0.90])
    assert np.allclose(det[0], [20.0, 20.0, 220.0, 220.0])
    assert kpss_out.shape == (2, 5, 2)
