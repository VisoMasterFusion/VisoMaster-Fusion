"""Unit tests for FaceDetectors and BYTETracker lifecycle, locking, and scene-cut handling."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.processors.external.yolox.tracker.byte_tracker import BYTETracker, STrack
from app.processors.face_detectors import FaceDetectors


def test_face_orientation_rejects_invalid_landmarks_without_raising():
    from app.processors.utils import faceutil

    template = faceutil.arcface_src[0]
    rotated = template @ np.array([[0, 1], [-1, 0]], dtype=np.float32)
    np.testing.assert_allclose(
        faceutil.get_face_orientation(112, rotated), -90, atol=1e-5
    )

    with np.errstate(all="raise"):
        assert faceutil.get_face_orientation(112, np.zeros_like(template)) is None
        assert (
            faceutil.get_face_orientation(112, np.full_like(template, np.nan)) is None
        )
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


def test_prepare_detection_image_avoids_1px_portrait_truncation_drift():
    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = SimpleNamespace(device="cpu")

    # 4K portrait pre-downscaled to 288x512 -> _prepare_detection_image must NOT truncate width to 287
    img = torch.zeros((3, 512, 288), dtype=torch.uint8)
    det_img, det_scale, final_size = fd._prepare_detection_image(
        img, (512, 512), "retinaface"
    )
    assert final_size == (512, 512)
    assert det_img.shape == (3, 512, 512)
    assert det_scale.numel() == 2
    assert abs(float(det_scale[0].item()) - 1.0) < 1e-6
    assert abs(float(det_scale[1].item()) - 1.0) < 1e-6


def test_filter_detections_keeps_profile_secondary_face_without_rotations():
    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = SimpleNamespace(device="cpu")

    scores = [np.array([[0.95], [0.85]], dtype=np.float32)]
    bboxes = [
        np.array(
            [
                [10.0, 10.0, 110.0, 110.0],
                [200.0, 200.0, 300.0, 300.0],
            ],
            dtype=np.float32,
        )
    ]
    # Face 1 has one profile nose keypoint 22% outside its tight bbox
    kpss = [
        np.array(
            [
                [[30, 40], [80, 40], [55, 65], [35, 85], [75, 85]],
                [[230, 240], [280, 240], [322, 265], [235, 285], [275, 285]],
            ],
            dtype=np.float32,
        )
    ]

    det_upright, _, _ = fd._filter_detections_gpu(
        scores,
        bboxes,
        kpss,
        512,
        512,
        torch.tensor([1.0, 1.0]),
        max_num=10,
        has_rotations=False,
    )
    assert det_upright is not None and len(det_upright) == 2

    det_rot, _, _ = fd._filter_detections_gpu(
        scores,
        bboxes,
        kpss,
        512,
        512,
        torch.tensor([1.0, 1.0]),
        max_num=10,
        has_rotations=True,
    )
    # Side-profile secondary face must also survive when AutoRotation (has_rotations=True) is ON
    assert det_rot is not None and len(det_rot) == 2

    # Grossly corrupted keypoints (4+ points far outside bbox) are still dropped
    corrupted_kpss = [
        np.array(
            [
                [[30, 40], [80, 40], [55, 65], [35, 85], [75, 85]],
                [[10, 10], [15, 10], [12, 15], [10, 20], [15, 20]],
            ],
            dtype=np.float32,
        )
    ]
    det_corrupt, _, _ = fd._filter_detections_gpu(
        scores,
        bboxes,
        corrupted_kpss,
        512,
        512,
        torch.tensor([1.0, 1.0]),
        max_num=10,
        has_rotations=True,
    )
    assert det_corrupt is not None and len(det_corrupt) == 1


def test_landmark_detector_degenerate_check_only_on_5pt_and_drops_bad_eyes_in_bbox_fallback():
    from app.processors.face_landmark_detectors import FaceLandmarkDetectors

    fld = FaceLandmarkDetectors.__new__(FaceLandmarkDetectors)
    fld._cache_lock = threading.Lock()
    fld.active_landmark_models = set()
    fld.models_processor = SimpleNamespace(
        models={"FaceLandmark203": object()},
        load_model=lambda _name: object(),
    )

    seen_calls: list[tuple[bool, object]] = []

    def _fake_203(img, bbox=None, det_kpss=None, from_points=False, **_kw):
        seen_calls.append((from_points, det_kpss))
        return (
            np.zeros((5, 2), dtype=np.float32),
            np.zeros((203, 2), dtype=np.float32),
            np.array([]),
        )

    fld.detector_map = {"203": {"model_name": "FaceLandmark203", "function": _fake_203}}

    img = torch.zeros((3, 128, 128), dtype=torch.uint8)
    bbox = np.array([10.0, 10.0, 100.0, 100.0], dtype=np.float32)

    # 1. >5-point input (e.g. 68 points) must NOT trigger _kps5_is_degenerate
    kps_68 = np.zeros((68, 2), dtype=np.float32)
    fld.run_detect_landmark(img, bbox, kps_68, detect_mode="203", from_points=True)
    assert seen_calls[-1][0] is True
    assert seen_calls[-1][1] is kps_68

    # 2. Collapsed 5-point profile must force from_points=False AND pass det_kpss=None
    collapsed_5 = np.array(
        [[50.0, 40.0], [51.0, 40.5], [75.0, 60.0], [48.0, 80.0], [52.0, 80.0]],
        dtype=np.float32,
    )
    fld.run_detect_landmark(img, bbox, collapsed_5, detect_mode="203", from_points=True)
    assert seen_calls[-1][0] is False
    assert seen_calls[-1][1] is None


def test_keypoint_aware_nms_preserves_embracing_faces_and_suppresses_duplicates():
    # Two embracing faces overlapping with IoU ~0.52 but clearly separated 5-pt centroids
    boxes = torch.tensor(
        [
            [100.0, 100.0, 200.0, 200.0],  # Person A
            [132.0, 100.0, 232.0, 200.0],  # Person B (IoU ~ 0.515 with A)
            [104.0, 102.0, 204.0, 202.0],  # Duplicate of A (IoU ~ 0.88)
        ],
        dtype=torch.float32,
    )
    scores = torch.tensor([0.95, 0.90, 0.85], dtype=torch.float32)
    kps_a = torch.tensor(
        [
            [120.0, 135.0],
            [150.0, 135.0],
            [135.0, 150.0],
            [125.0, 170.0],
            [145.0, 170.0],
        ],
        dtype=torch.float32,
    )
    kps_b = kps_a + torch.tensor([50.0, 0.0], dtype=torch.float32)
    kpss = torch.stack([kps_a, kps_b, kps_a + 1.0], dim=0)

    keep = FaceDetectors.apply_keypoint_aware_nms(boxes, scores, kpss)
    assert keep.tolist() == [0, 1]


def test_apply_keypoint_aware_nms_preserves_second_face_under_high_anchor_count():
    # Regression test: Person A generates 400 raw high-scoring overlapping anchors
    # (0.95-0.99) while non-overlapping Person B next to A has anchors at 0.85.
    # Pre-NMS truncation to 256 anchors would delete Person B before NMS runs.
    n_anchors_a = 400
    jitter = torch.linspace(-2.0, 2.0, n_anchors_a).unsqueeze(1)
    boxes_a = torch.tensor([[40.0, 60.0, 180.0, 200.0]], dtype=torch.float32).repeat(
        n_anchors_a, 1
    ) + torch.cat([jitter, jitter, jitter, jitter], dim=1)
    scores_a = torch.linspace(0.99, 0.95, n_anchors_a, dtype=torch.float32)
    kps_a = (
        torch.tensor(
            [
                [75.0, 105.0],
                [145.0, 105.0],
                [110.0, 130.0],
                [85.0, 165.0],
                [135.0, 165.0],
            ],
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .repeat(n_anchors_a, 1, 1)
    )

    boxes_b = torch.tensor(
        [[260.0, 60.0, 400.0, 200.0], [262.0, 62.0, 402.0, 202.0]],
        dtype=torch.float32,
    )
    scores_b = torch.tensor([0.86, 0.84], dtype=torch.float32)
    kps_b = (
        (kps_a[0] + torch.tensor([220.0, 0.0], dtype=torch.float32))
        .unsqueeze(0)
        .repeat(2, 1, 1)
    )

    all_boxes = torch.cat([boxes_a, boxes_b], dim=0)
    all_scores = torch.cat([scores_a, scores_b], dim=0)
    all_kpss = torch.cat([kps_a, kps_b], dim=0)

    keep = FaceDetectors.apply_keypoint_aware_nms(all_boxes, all_scores, all_kpss)
    kept_list = keep.tolist()
    assert len(kept_list) == 2
    assert kept_list[0] < n_anchors_a
    assert kept_list[1] == n_anchors_a


def test_bytetracker_handles_exact_threshold_and_no_init_dead_zone():
    from app.processors.external.yolox.tracker.byte_tracker import BYTETracker
    from app.processors.external.yolox.tracker.basetrack import BaseTrack

    BaseTrack._count = 0
    args = SimpleNamespace(
        track_thresh=0.40, match_thresh=0.80, track_buffer=30, mot20=False
    )
    tracker = BYTETracker(args, frame_rate=30)
    assert abs(tracker.det_thresh - 0.40) < 1e-6

    # Detection right at track_thresh == 0.40 must not fall into > / < gap
    dets = np.array([[50.0, 50.0, 150.0, 150.0, 0.40]], dtype=np.float32)
    tracks = tracker.update(dets, [512, 512], [512, 512])
    assert len(tracks) == 1


def test_bytetrack_reassociation_is_exclusive_and_translates_coasted_kps():
    class _TwoTrackTracker:
        def __init__(self, _args, frame_rate=30):
            self.call = 0
            self.tracked_stracks = []

        def update(self, dets, img_hw, _img_size):
            self.call += 1
            if self.call == 1:
                t1 = SimpleNamespace(
                    tlwh=np.array([10.0, 10.0, 100.0, 100.0], dtype=np.float32),
                    track_id=1,
                    score=0.95,
                    is_activated=True,
                )
                t2 = SimpleNamespace(
                    tlwh=np.array([80.0, 10.0, 100.0, 100.0], dtype=np.float32),
                    track_id=2,
                    score=0.90,
                    is_activated=True,
                )
                self.tracked_stracks = [t1, t2]
                return [t1, t2]
            # Frame 2: only track 1 moves right by +20px while coasting (0 raw detections)
            t1 = SimpleNamespace(
                tlwh=np.array([30.0, 10.0, 100.0, 100.0], dtype=np.float32),
                track_id=1,
                score=0.95,
                is_activated=True,
            )
            self.tracked_stracks = [t1]
            return [t1]

    kps_1 = np.array(
        [[40, 40], [80, 40], [60, 60], [45, 80], [75, 80]], dtype=np.float32
    )
    kps_2 = kps_1 + np.array([70.0, 0.0], dtype=np.float32)
    frame_dets = [
        (
            np.array(
                [[10.0, 10.0, 110.0, 110.0], [80.0, 10.0, 180.0, 110.0]],
                dtype=np.float32,
            ),
            np.stack([kps_1, kps_2], axis=0),
            np.stack([kps_1, kps_2], axis=0),
            np.array([0.95, 0.90], dtype=np.float32),
        ),
        (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        ),
    ]
    idx = {"n": 0}

    def _fake_det(**_kw):
        out = frame_dets[min(idx["n"], len(frame_dets) - 1)]
        idx["n"] += 1
        return out

    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = SimpleNamespace(
        models={"RetinaFace": object()}, load_model=lambda _n: object()
    )
    fd.function_worker = SimpleNamespace()
    fd.detector_map = {
        "RetinaFace": {"model_name": "RetinaFace", "function": _fake_det}
    }
    fd._ort_model_lock = threading.Lock()
    fd._tracker_lock = threading.Lock()
    fd._track_history_lock = threading.Lock()
    fd.current_detector_model = "RetinaFace"
    fd.tracker = None
    fd.track_history = {}
    fd._tracker_frame_seq = 0
    fd._low_match_streak = 0
    fd._scene_cut_baseline_ids = set()
    fd.last_track_ids = []
    fd.lambda_s = 0.3

    control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }
    img = torch.zeros((3, 256, 256), dtype=torch.uint8)

    with patch("app.processors.face_detectors.BYTETracker", _TwoTrackTracker):
        det1, kps1_out, _ = fd.run_detect(img, "RetinaFace", control_override=control)
        assert len(det1) == 2
        assert fd.last_track_ids == [1, 2]
        np.testing.assert_allclose(kps1_out[0], kps_1)
        np.testing.assert_allclose(kps1_out[1], kps_2)

        # Frame 2 coasted track 1 moved +20px in X -> kps must also shift +20px in X
        det2, kps2_out, _ = fd.run_detect(img, "RetinaFace", control_override=control)
        assert len(det2) == 1
        assert fd.last_track_ids == [1]
        np.testing.assert_allclose(
            kps2_out[0], kps_1 + np.array([20.0, 0.0], dtype=np.float32)
        )


def test_large_face_replicate_padding_fallback_unshifts_all_outputs():
    """FaceDetectors.run_detect 25% replicate padding covers tight crops, close-up fallback,
    object-array dense kpss unshifting, return_scores=True, and skips 16:9 empty frames."""
    # 1. _should_retry_with_padding aspect-ratio & detector guard
    portrait_img = torch.zeros((3, 800, 600), dtype=torch.uint8)
    square_img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    landscape_16x9 = torch.zeros((3, 1080, 1920), dtype=torch.uint8)

    assert (
        FaceDetectors._should_retry_with_padding(portrait_img, "RetinaFace", (640, 640))
        is True
    )
    assert (
        FaceDetectors._should_retry_with_padding(square_img, "SCRFD", (640, 640))
        is True
    )
    assert (
        FaceDetectors._should_retry_with_padding(
            landscape_16x9, "RetinaFace", (640, 640)
        )
        is False
    )
    assert (
        FaceDetectors._should_retry_with_padding(portrait_img, "Yolov8", (640, 640))
        is False
    )

    # 2. Automatic 25% replicate fallback retry unshifts det, kpss_5, object-array dense kpss,
    #    and preserves return_scores=True
    seen_imgs: list[torch.Tensor] = []
    base_bbox = np.array([[50.0, 60.0, 350.0, 460.0]], dtype=np.float32)
    base_kps5 = np.array(
        [
            [
                [140.0, 200.0],
                [260.0, 200.0],
                [200.0, 280.0],
                [155.0, 360.0],
                [245.0, 360.0],
            ]
        ],
        dtype=np.float32,
    )
    base_dense = np.linspace(100.0, 300.0, 203 * 2, dtype=np.float32).reshape(203, 2)

    def _retry_det(**kw):
        im = kw["img"]
        seen_imgs.append(im)
        if len(seen_imgs) == 1:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                np.empty((0,), dtype=object),
                np.empty((0,), dtype=np.float32),
            )
        # Portrait 400x300 padded by 25% -> pad_y=100, pad_x=75 -> shape (3, 600, 450)
        pad_x, pad_y = 75.0, 100.0
        shift = np.array([pad_x, pad_y], dtype=np.float32)
        dense_obj = np.empty(1, dtype=object)
        dense_obj[0] = base_dense + shift
        return (
            base_bbox + np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32),
            base_kps5 + shift,
            dense_obj,
            np.array([0.88], dtype=np.float32),
        )

    fd = FaceDetectors.__new__(FaceDetectors)
    fd.models_processor = SimpleNamespace(
        models={"RetinaFace": object(), "YoloFace8n": object()},
        load_model=lambda _n: object(),
        unload_model=lambda _n: None,
        main_window=SimpleNamespace(control={}),
    )
    fd.function_worker = SimpleNamespace()
    fd.detector_map = {
        "RetinaFace": {"model_name": "RetinaFace", "function": _retry_det},
        "Yolov8": {"model_name": "YoloFace8n", "function": _retry_det},
    }
    fd._ort_model_lock = threading.Lock()
    fd._tracker_lock = threading.Lock()
    fd._track_history_lock = threading.Lock()
    fd.current_detector_model = "RetinaFace"
    fd.tracker = None
    fd.track_history = {}
    fd._tracker_frame_seq = 0
    fd.last_track_ids = []

    img_400x300 = torch.full((3, 400, 300), 42, dtype=torch.uint8)
    img_400x300[:, 0, :] = 111  # top border value to verify replicate padding
    det, k5, k_all, scores = fd.run_detect(
        img_400x300,
        "RetinaFace",
        input_size=(640, 640),
        return_scores=True,
        control_override={},
    )
    assert len(seen_imgs) == 2
    assert tuple(seen_imgs[0].shape) == (3, 400, 300)
    assert tuple(seen_imgs[1].shape) == (3, 600, 450)
    # Replicate padding must extend top edge pixel (111), not constant gray
    assert int(seen_imgs[1][0, 0, 150].item()) == 111
    np.testing.assert_allclose(det, base_bbox, atol=1e-4)
    np.testing.assert_allclose(k5, base_kps5, atol=1e-4)
    assert k_all.dtype == object and len(k_all) == 1
    np.testing.assert_allclose(k_all[0], base_dense, atol=1e-4)
    np.testing.assert_allclose(scores, [0.88], atol=1e-5)

    # 3. large_face_pad_fallback=False suppresses automatic retry
    seen_imgs.clear()
    det_no_fb, _, _ = fd.run_detect(
        img_400x300,
        "RetinaFace",
        input_size=(640, 640),
        large_face_pad_fallback=False,
        control_override={},
    )
    assert len(seen_imgs) == 1
    assert len(det_no_fb) == 0

    # 4. Explicit pad_frac=0.25 runs single-pass replicate padding for any detector (e.g. Yolov8)
    explicit_shapes: list[tuple[int, ...]] = []

    def _explicit_det(**kw):
        im = kw["img"]
        explicit_shapes.append(tuple(im.shape))
        shift = np.array([128.0, 128.0], dtype=np.float32)
        return (
            base_bbox + np.array([128.0, 128.0, 128.0, 128.0], dtype=np.float32),
            base_kps5 + shift,
            base_kps5 + shift,
            np.array([0.92], dtype=np.float32),
        )

    fd.detector_map["Yolov8"]["function"] = _explicit_det
    crop_512 = torch.full((3, 512, 512), 120, dtype=torch.uint8)
    det_exp, k5_exp, k_all_exp = fd.run_detect(
        crop_512,
        "Yolov8",
        pad_frac=0.25,
        control_override={},
    )
    assert explicit_shapes == [(3, 768, 768)]
    np.testing.assert_allclose(det_exp, base_bbox, atol=1e-4)
    np.testing.assert_allclose(k5_exp, base_kps5, atol=1e-4)
    np.testing.assert_allclose(k_all_exp, base_kps5, atol=1e-4)


def test_bypass_bytetrack_does_not_clobber_last_track_ids_and_return_track_ids_atomic():
    """Worker calls with bypass_bytetrack=True must never clobber sequential ByteTrack IDs
    or evict a resident VR180 bbox-only detector."""
    unloaded: list[str] = []
    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        models={"RetinaFace": object(), "YoloFace11nVR180": object()},
        load_model=lambda name: mp.models.get(name),
        unload_model=lambda name: unloaded.append(name),
        model_lock=threading.RLock(),
        main_window=SimpleNamespace(control={}),
    )
    fd = FaceDetectors(cast(Any, mp), MagicMock())

    box = np.array([[10.0, 10.0, 60.0, 60.0]], dtype=np.float32)
    k5 = np.array(
        [[[20, 20], [50, 20], [35, 35], [25, 48], [45, 48]]], dtype=np.float32
    )
    sc = np.array([0.95], dtype=np.float32)

    fd.detector_map["RetinaFace"]["function"] = lambda **_kw: (
        box.copy(),
        k5.copy(),
        k5.copy(),
        sc.copy(),
    )
    fd.detector_map["Yolov11 VR180"]["function"] = lambda **_kw: (
        box.copy(),
        k5.copy(),
        k5.copy(),
        sc.copy(),
    )

    img = torch.zeros((3, 128, 128), dtype=torch.uint8)
    bt_ctrl = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }

    # Establish ByteTrack ID across two frames and verify atomic return_track_ids=True
    fd.run_detect(
        img,
        "RetinaFace",
        control_override=bt_ctrl,
        return_scores=True,
        return_track_ids=True,
    )
    _d, _k5, _ka, _sc, tids = fd.run_detect(
        img,
        "RetinaFace",
        control_override=bt_ctrl,
        return_scores=True,
        return_track_ids=True,
    )
    assert len(tids) == 1 and isinstance(tids[0], int)
    assert fd.get_last_track_ids() == tids

    # Concurrent worker bypass_bytetrack=True must NOT clobber last_track_ids
    _d2, _k52, _ka2, tids_bypass = fd.run_detect(
        img,
        "RetinaFace",
        bypass_bytetrack=True,
        control_override=bt_ctrl,
        return_track_ids=True,
    )
    assert tids_bypass == [None]
    assert fd.get_last_track_ids() == tids

    # Resident VR180 detector must not be evicted by a one-off bypass_bytetrack RetinaFace call
    fd.current_detector_model = "YoloFace11nVR180"
    unloaded.clear()
    fd.run_detect(
        img,
        "RetinaFace",
        bypass_bytetrack=True,
        control_override=bt_ctrl,
    )
    assert "YoloFace11nVR180" not in unloaded
    assert fd.current_detector_model == "YoloFace11nVR180"

    # Conversely, switching from RetinaFace into VR180 bbox detector while VR180 mode is ON
    # must not evict RetinaFace (since perspective crop fallback needs it immediately).
    fd.current_detector_model = "RetinaFace"
    unloaded.clear()
    vr_ctrl = dict(bt_ctrl)
    vr_ctrl["VR180ModeEnableToggle"] = True
    fd.run_detect(
        img,
        "Yolov11 VR180",
        bypass_bytetrack=True,
        control_override=vr_ctrl,
    )
    assert "RetinaFace" not in unloaded
    assert fd.current_detector_model == "YoloFace11nVR180"


def test_warp_face_by_face_landmark_5_fast_matches_kornia_reference():
    import kornia.geometry.transform as kgm
    from torchvision.transforms import v2
    from app.processors.utils import faceutil

    rng = np.random.default_rng(7)
    img_np = rng.integers(0, 256, size=(3, 256, 256), dtype=np.uint8)
    img_t = torch.from_numpy(img_np)
    kps5 = np.array(
        [[95, 105], [160, 108], [128, 138], [102, 175], [156, 172]], dtype=np.float32
    )
    for interp, mode_str in (
        (v2.InterpolationMode.BILINEAR, "bilinear"),
        (v2.InterpolationMode.BICUBIC, "bicubic"),
    ):
        fast_out, M = faceutil.warp_face_by_face_landmark_5(
            img_t, kps5, image_size=224, mode="inswapper128", interpolation=interp
        )
        padded = faceutil.pad_image_by_size(img_t, 224).unsqueeze(0).float()
        M_t = torch.from_numpy(M).float().unsqueeze(0)
        ref_f = kgm.warp_affine(
            padded, M_t, dsize=(224, 224), mode=mode_str, align_corners=True
        ).squeeze(0)
        ref_out = faceutil._cast_warped_to_dtype(ref_f, img_t.dtype)
        # Allow <= 1 uint8 rounding step from float64 vs float32 theta precision
        assert int((fast_out.int() - ref_out.int()).abs().max().item()) <= 1

    # For NEAREST mode, verify >=99.5% exact pixel match on random noise (single-ULP
    # half-pixel ties can flip an isolated noise pixel) AND <=1 uint8 diff on a smooth ramp.
    fast_n, M_n = faceutil.warp_face_by_face_landmark_5(
        img_t,
        kps5,
        image_size=224,
        mode="inswapper128",
        interpolation=v2.InterpolationMode.NEAREST,
    )
    padded_n = faceutil.pad_image_by_size(img_t, 224).unsqueeze(0).float()
    ref_n = faceutil._cast_warped_to_dtype(
        kgm.warp_affine(
            padded_n,
            torch.from_numpy(M_n).float().unsqueeze(0),
            dsize=(224, 224),
            mode="nearest",
            align_corners=True,
        ).squeeze(0),
        img_t.dtype,
    )
    exact_ratio = float((fast_n == ref_n).float().mean().item())
    assert exact_ratio >= 0.995

    ramp = (
        torch.arange(256, dtype=torch.uint8)
        .view(1, 1, 256)
        .expand(3, 256, 256)
        .contiguous()
    )
    fast_r, M_r = faceutil.warp_face_by_face_landmark_5(
        ramp,
        kps5,
        image_size=224,
        mode="inswapper128",
        interpolation=v2.InterpolationMode.NEAREST,
    )
    ref_r = faceutil._cast_warped_to_dtype(
        kgm.warp_affine(
            faceutil.pad_image_by_size(ramp, 224).unsqueeze(0).float(),
            torch.from_numpy(M_r).float().unsqueeze(0),
            dsize=(224, 224),
            mode="nearest",
            align_corners=True,
        ).squeeze(0),
        ramp.dtype,
    )
    assert int((fast_r.int() - ref_r.int()).abs().max().item()) <= 1


def test_vr180_yolo_detectors_honor_multi_angle_rotations_with_box_nms():
    """Both VR180 YOLO detectors must run all requested rotation angles (not silently drop
    90/180/270) and deduplicate multi-angle hits via box-only NMS (use_keypoint_nms=False)."""
    for method_name in ("detect_yoloface11_vr180", "detect_yoloface12_vr180"):
        mp = SimpleNamespace(
            device="cpu",
            device_type="cpu",
            binding_device_id=0,
            models={},
            main_window=SimpleNamespace(control={}),
        )
        fd = FaceDetectors(cast(Any, mp), MagicMock())

        call_idx = {"n": 0}

        # Only angle #2 (180 deg) and angle #3 (270 deg) fire on the same face box!
        def _fake_ort_run(_model_name, _session, _iob):
            idx = call_idx["n"]
            call_idx["n"] += 1
            if idx == 2:
                # 180 deg hit: centered box (cx=320, cy=320, w=120, h=120, score=0.90) + dummy anchor
                return [
                    np.array(
                        [
                            [
                                [320.0, 0.0],
                                [320.0, 0.0],
                                [120.0, 0.0],
                                [120.0, 0.0],
                                [0.90, 0.0],
                            ]
                        ],
                        dtype=np.float32,
                    )
                ]
            if idx == 3:
                # 270 deg duplicate hit on same face with slightly lower score
                return [
                    np.array(
                        [
                            [
                                [320.0, 0.0],
                                [320.0, 0.0],
                                [120.0, 0.0],
                                [120.0, 0.0],
                                [0.80, 0.0],
                            ]
                        ],
                        dtype=np.float32,
                    )
                ]
            return [np.zeros((1, 5, 2), dtype=np.float32)]

        fd._run_model_with_lazy_build_check = _fake_ort_run
        seen_use_kps_nms: list[bool] = []
        orig_filter = fd._filter_detections_gpu

        def _spy_filter(*args, **kwargs):
            seen_use_kps_nms.append(kwargs.get("use_keypoint_nms", True))
            return orig_filter(*args, **kwargs)

        fd._filter_detections_gpu = _spy_filter

        class _DummySession:
            def io_binding(self):
                return SimpleNamespace(
                    bind_input=lambda **_kw: None,
                    bind_output=lambda *_a, **_kw: None,
                )

        img = torch.zeros((3, 512, 512), dtype=torch.uint8)
        det, kps5, _kps_all, scores = getattr(fd, method_name)(
            ort_session=_DummySession(),
            img=img,
            score=0.5,
            rotation_angles=[0, 90, 180, 270],
            max_num=10,
            use_landmark_detection=False,
            landmark_detect_mode="203",
            landmark_score=0.5,
            from_points=False,
        )
        # All 4 angles executed, box-only NMS used, duplicate collapsed to 1 detection (score ~0.90)
        assert call_idx["n"] == 4
        assert seen_use_kps_nms == [False]
        assert det.shape == (1, 4)
        assert kps5.shape == (1, 5, 2)
        assert float(scores[0]) == pytest.approx(0.90, abs=1e-4)


def test_vr_coresident_detector_unloads_both_and_box_only_prefers_angle0():
    """M1 & M2: Co-resident YoloFace*VR180 + RetinaFace stays resident across repeated
    VR frames (no per-frame unload thrashing), preserves RetinaFace when switching
    between VR180 YOLO variants, unloads both on switch to another detector or
    unload_models(), and box-only multi-angle suppresses rotated duplicates overlapping angle 0."""
    unloaded: list[str] = []
    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        models={
            "RetinaFace": object(),
            "YoloFace11nVR180": object(),
            "YoloFace12nVR180": object(),
            "SCRFD2.5g": object(),
        },
        load_model=lambda name: mp.models.get(name),
        unload_model=lambda name: unloaded.append(name),
        model_lock=threading.RLock(),
        main_window=SimpleNamespace(control={}),
    )
    fd = FaceDetectors(cast(Any, mp), MagicMock())
    box = np.array([[10.0, 10.0, 60.0, 60.0]], dtype=np.float32)
    k5 = np.array(
        [[[20, 20], [50, 20], [35, 35], [25, 48], [45, 48]]], dtype=np.float32
    )
    sc = np.array([0.9], dtype=np.float32)
    for mode in ("RetinaFace", "Yolov11 VR180", "Yolov12 VR180", "SCRFD"):
        fd.detector_map[mode]["function"] = lambda **_kw: (
            box.copy(),
            k5.copy(),
            k5.copy(),
            sc.copy(),
        )
    img = torch.zeros((3, 128, 128), dtype=torch.uint8)
    vr_ctrl = {"VR180ModeEnableToggle": True}

    # Frame 0 equirectangular YoloFace11nVR180 -> Frame 0 crop/restorer RetinaFace
    fd.run_detect(img, "Yolov11 VR180", bypass_bytetrack=True, control_override=vr_ctrl)
    fd.run_detect(img, "RetinaFace", bypass_bytetrack=True, control_override=vr_ctrl)
    assert {"YoloFace11nVR180", "RetinaFace"}.issubset(fd._loaded_detector_models)
    assert fd.current_detector_model == "YoloFace11nVR180"

    # Frame 1 repeat: equirectangular YoloFace11nVR180 -> RetinaFace must NOT unload RetinaFace
    unloaded.clear()
    fd.run_detect(img, "Yolov11 VR180", bypass_bytetrack=True, control_override=vr_ctrl)
    assert unloaded == []
    assert {"YoloFace11nVR180", "RetinaFace"}.issubset(fd._loaded_detector_models)
    assert fd.current_detector_model == "YoloFace11nVR180"

    fd.run_detect(img, "RetinaFace", bypass_bytetrack=True, control_override=vr_ctrl)
    assert unloaded == []

    # Frame 2 without bypass_bytetrack / VR180ModeEnableToggle still keeps RetinaFace co-resident
    fd.run_detect(img, "Yolov11 VR180", control_override={})
    assert unloaded == []
    assert {"YoloFace11nVR180", "RetinaFace"}.issubset(fd._loaded_detector_models)

    # Switching Yolov11 VR180 -> Yolov12 VR180 unloads only Yolov11 while keeping RetinaFace
    unloaded.clear()
    fd.run_detect(img, "Yolov12 VR180", bypass_bytetrack=True, control_override=vr_ctrl)
    assert unloaded == ["YoloFace11nVR180"]
    assert {"YoloFace12nVR180", "RetinaFace"}.issubset(fd._loaded_detector_models)
    assert fd.current_detector_model == "YoloFace12nVR180"

    # Switching in VR mode (bypass_bytetrack=True) to SCRFD must unload BOTH co-resident models
    unloaded.clear()
    fd.run_detect(img, "SCRFD", bypass_bytetrack=True, control_override=vr_ctrl)
    assert "YoloFace12nVR180" in unloaded
    assert "RetinaFace" in unloaded
    assert fd.current_detector_model == "SCRFD2.5g"

    # Normal switch to SCRFD (bypass_bytetrack=False) also unloads BOTH co-resident models
    fd.run_detect(img, "Yolov11 VR180", control_override={})
    fd.run_detect(img, "RetinaFace", bypass_bytetrack=True, control_override={})
    unloaded.clear()
    fd.run_detect(img, "SCRFD", control_override={})
    assert "YoloFace11nVR180" in unloaded
    assert "RetinaFace" in unloaded

    # Re-establish co-resident pair then call unload_models() -> unloads both
    fd.run_detect(img, "Yolov11 VR180", control_override={})
    fd.run_detect(img, "RetinaFace", bypass_bytetrack=True, control_override={})
    unloaded.clear()
    fd.unload_models()
    assert "YoloFace11nVR180" in unloaded
    assert "RetinaFace" in unloaded

    # M2: Higher-scoring 90-deg box overlapping angle-0 box is suppressed; non-overlapping kept
    b0 = np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32)
    b90_overlap = np.array([[102.0, 98.0, 198.0, 202.0]], dtype=np.float32)
    b90_distinct = np.array([[350.0, 100.0, 450.0, 200.0]], dtype=np.float32)
    s_out, b_out, _k_out = FaceDetectors._filter_box_only_rotated_duplicates(
        [0, 90],
        [
            np.array([[0.85]], dtype=np.float32),
            np.array([[0.87], [0.82]], dtype=np.float32),
        ],
        [b0, np.vstack([b90_overlap, b90_distinct])],
        [k5, np.vstack([k5, k5])],
    )
    stacked_b = np.vstack(b_out)
    assert stacked_b.shape == (2, 4)
    np.testing.assert_allclose(stacked_b[0], b0[0])
    np.testing.assert_allclose(stacked_b[1], b90_distinct[0])


def test_prepare_detection_image_and_filter_use_cpu_scale_functional_resize_and_batched_copy():
    """_prepare_detection_image keeps det_scale on CPU and uses v2.functional.resize;
    _filter_detections_gpu transfers boxes/kpss/scores via platform_support.copy_many_to_cpu."""
    from unittest.mock import patch
    from torchvision.transforms import v2
    from app.processors.utils import platform_support

    fd = FaceDetectors.__new__(FaceDetectors)
    # Use a non-CPU sentinel device so det_scale.device.type == "cpu" genuinely
    # fails if _prepare_detection_image ever passes device=self.models_processor.device.
    fd.models_processor = SimpleNamespace(device="meta")

    img = torch.zeros((3, 480, 640), dtype=torch.uint8)
    with patch.object(v2, "Resize", side_effect=AssertionError("should not instantiate v2.Resize")):
        det_img, det_scale, final_size = fd._prepare_detection_image(
            img, (320, 320), "retinaface"
        )
    assert final_size == (320, 320)
    assert det_img.shape == (3, 320, 320)
    assert det_scale.device.type == "cpu"
    assert det_scale.numel() == 2

    fd.models_processor.device = "cpu"

    scores = [np.array([[0.95]], dtype=np.float32)]
    bboxes = [np.array([[10.0, 20.0, 110.0, 120.0]], dtype=np.float32)]
    kpss = [
        np.array(
            [[[30.0, 40.0], [80.0, 40.0], [55.0, 65.0], [35.0, 95.0], [75.0, 95.0]]],
            dtype=np.float32,
        )
    ]
    with patch.object(
        platform_support, "copy_many_to_cpu", wraps=platform_support.copy_many_to_cpu
    ) as spy_many:
        det, kpss_out, score_out = fd._filter_detections_gpu(
            scores, bboxes, kpss, 320, 320, det_scale, 1, use_keypoint_nms=False
        )
    assert spy_many.call_count == 1
    assert det.shape == (1, 4)
    assert kpss_out.shape == (1, 5, 2)
    assert np.allclose(score_out, [0.95])
