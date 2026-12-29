"""Unit tests for the offline issue scan.

The scan was extracted from VideoProcessor into
``app.processors.video_utils.issue_scanner.IssueScanner``, which owns the state
snapshots, the marker-segment resolution and the detection loop. These tests
drive the scanner directly; the VideoProcessor facade is only covered where it
still adds behaviour of its own (restoring the live playback position).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.processors import step_times
from app.processors.video_processor import VideoProcessor
from app.processors.video_utils import vr_detection
from app.processors.video_utils.issue_scanner import IssueScanner
from app.processors.video_utils.sequential_detector import SequentialDetector

MARKER_DATA_PATH = (
    "app.processors.video_utils.issue_scanner"
    ".video_control_actions._get_marker_data_for_position"
)
VIDEO_CAPTURE_PATH = (
    "app.processors.video_utils.issue_scanner.misc_helpers.open_video_capture"
)
READ_FRAME_PATH = "app.processors.video_utils.issue_scanner.misc_helpers.read_frame_gpu"
SEEK_FRAME_PATH = "app.processors.video_utils.issue_scanner.misc_helpers.seek_frame"
RELEASE_CAPTURE_PATH = (
    "app.processors.video_utils.issue_scanner.misc_helpers.release_capture"
)


class _DummyCapture:
    def isOpened(self):
        return True

    def set(self, *_args, **_kwargs):
        return True


class _RecordingFunctionWorker:
    """Minimal function_worker stand-in for the scanner.

    Tracker resets, recognition and cosine matching all go through the
    function_worker now, so the scan tests observe them here.
    """

    def __init__(self, embedding=None, cosine_similarity=1.0):
        self.reset_calls: list[str] = []
        self.recognize_calls: list[tuple[str, str]] = []
        self.embedding = (
            embedding if embedding is not None else np.array([3.0], dtype=np.float32)
        )
        self.cosine_similarity = cosine_similarity

    def reset_face_tracker(self):
        self.reset_calls.append("reset")

    def run_recognize_direct(self, _image, _kps, similarity_type, recognition_model):
        self.recognize_calls.append((recognition_model, similarity_type))
        return self.embedding, None

    def findCosineDistance(self, _detected, _target):
        return self.cosine_similarity


def _make_main_window(**overrides):
    defaults = dict(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        job_marker_pairs=[],
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=_RecordingFunctionWorker(),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_scanner(
    *,
    media_path="dummy.mp4",
    max_frame_number=100,
    media_rotation=0,
    **main_window_overrides,
) -> IssueScanner:
    main_window = _make_main_window(**main_window_overrides)
    return IssueScanner(
        main_window=main_window,
        sequential_detector=SequentialDetector(main_window),
        media_path=media_path,
        max_frame_number=max_frame_number,
        media_rotation=media_rotation,
    )


class _DummyTargetFace:
    def __init__(self, face_id, embeddings):
        self.face_id = face_id
        self._embeddings = embeddings

    def get_embedding(self, recognition_model):
        return self._embeddings.get(recognition_model)


def _empty_scan_detection_result():
    return (
        np.empty((0, 4), dtype=np.float32),
        np.empty((0, 5, 2), dtype=np.float32),
        np.empty((0, 68, 2), dtype=np.float32),
        np.empty((0, 203, 2), dtype=np.float32),
    )


def _make_target_snapshot(face_id, embeddings_by_model=None):
    return {
        str(face_id): {
            "face_id": str(face_id),
            "embeddings_by_model": embeddings_by_model or {},
        }
    }


def _scan_patches(scanner, *, read_frame=None, seek_frame=None):
    """Patch the capture/IO helpers the scan loop reaches for."""
    read_kwargs = (
        {"side_effect": read_frame}
        if callable(read_frame)
        else {"return_value": (True, np.zeros((4, 4, 3), dtype=np.uint8))}
    )
    seek_kwargs = {"side_effect": seek_frame} if callable(seek_frame) else {}
    return (
        patch(VIDEO_CAPTURE_PATH, return_value=_DummyCapture()),
        patch(READ_FRAME_PATH, **read_kwargs),
        patch(SEEK_FRAME_PATH, **seek_kwargs),
        patch(RELEASE_CAPTURE_PATH),
    )


def test_filter_scan_control_keeps_only_allowlisted_keys():
    filtered = IssueScanner._filter_scan_control(
        {
            "DetectorScoreSlider": 42,
            "FaceTrackingEnableToggle": True,
            "SimilarityTypeSelection": "Pearl",
            "IgnoredControl": "skip",
        }
    )

    assert filtered == {
        "DetectorScoreSlider": 42,
        "FaceTrackingEnableToggle": True,
    }


def test_filter_scan_face_params_keeps_only_threshold_for_target_faces():
    filtered = IssueScanner._filter_scan_face_params(
        {
            "face_1": {
                "SimilarityThresholdSlider": 61,
                "FaceExpressionEnableBothToggle": True,
            },
            "face_2": {"SimilarityThresholdSlider": 75},
        },
        ["face_1"],
    )

    assert filtered == {
        "face_1": {
            "SimilarityThresholdSlider": 61,
        }
    }


def test_get_issue_scan_unavailable_reason_allows_marker_enabled_vr180_within_range():
    reason = _make_scanner().get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": False},
        scan_ranges=[(10, 20)],
        markers={
            15: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            }
        },
    )

    assert reason is None


def test_get_issue_scan_unavailable_reason_allows_marker_enabled_vr180_outside_range():
    reason = _make_scanner().get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": False},
        scan_ranges=[(10, 20)],
        markers={
            25: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            }
        },
    )

    assert reason is None


def test_get_issue_scan_unavailable_reason_allows_mixed_ranges_when_one_uses_vr180():
    reason = _make_scanner().get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": False},
        scan_ranges=[(0, 5), (10, 20)],
        markers={
            12: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            }
        },
    )

    assert reason is None


def test_get_issue_scan_unavailable_reason_allows_range_when_start_marker_turns_vr180_off():
    reason = _make_scanner().get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": True},
        scan_ranges=[(10, 20)],
        markers={
            10: {
                "control": {
                    "VR180ModeEnableToggle": False,
                }
            },
            30: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            },
        },
        fallback_control={"VR180ModeEnableToggle": True},
    )

    assert reason is None


def test_get_issue_scan_unavailable_reason_allows_live_vr180_when_no_start_marker_override():
    reason = _make_scanner().get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": True},
        scan_ranges=[(10, 20)],
        markers={
            30: {
                "control": {
                    "VR180ModeEnableToggle": False,
                }
            }
        },
        fallback_control={"VR180ModeEnableToggle": True},
    )

    assert reason is None


def test_scan_issue_frames_restores_the_live_sequential_detector_state():
    scanner = _make_scanner()
    detector = scanner.sequential_detector
    detector.last_detected_faces = [{"id": 1}]
    detector._smoothed_kps = {1: np.array([[1.0, 2.0]], dtype=np.float32)}
    detector._smoothed_dense_kps = {1: np.array([[3.0, 4.0]], dtype=np.float32)}
    detector._smoothed_dense_kps_203 = {1: np.array([[5.0, 6.0]], dtype=np.float32)}

    with (
        patch(VIDEO_CAPTURE_PATH, return_value=_DummyCapture()),
        patch(RELEASE_CAPTURE_PATH),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(1, 0)],
            base_control={},
            base_params={},
            target_faces_snapshot={},
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 0,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    np.testing.assert_array_equal(
        detector._smoothed_dense_kps[1], np.array([[3.0, 4.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        detector._smoothed_kps[1], np.array([[1.0, 2.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        detector._smoothed_dense_kps_203[1],
        np.array([[5.0, 6.0]], dtype=np.float32),
    )
    assert detector.last_detected_faces == [{"id": 1}]


def test_scan_issue_frames_allows_when_marker_enables_vr180():
    scanner = _make_scanner(
        control={"VR180ModeEnableToggle": False},
        markers={10: {"control": {"VR180ModeEnableToggle": True}}},
    )
    frame_rgb = np.zeros((64, 128, 3), dtype=np.uint8)
    vr_calls: list[dict] = []

    def _fake_vr_detect(_mp, _img, ctrl, **_kwargs):
        vr_calls.append(dict(ctrl))
        return []

    with (
        patch(VIDEO_CAPTURE_PATH, return_value=_DummyCapture()),
        patch(SEEK_FRAME_PATH, return_value=True),
        patch(READ_FRAME_PATH, return_value=(True, frame_rgb)),
        patch(RELEASE_CAPTURE_PATH),
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
        patch(
            "app.processors.video_utils.vr_detection.detect_and_embed_vr_faces",
            side_effect=_fake_vr_detect,
        ),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(9, 11)],
            base_control={"VR180ModeEnableToggle": False},
            base_params={},
            target_faces_snapshot={
                "1": {
                    "face_id": "1",
                    "embeddings_by_model": {
                        "Inswapper128ArcFace": {"Auto": np.ones(512, dtype=np.float32)}
                    },
                }
            },
        )

    assert result["cancelled"] is False
    assert result["frames_scanned"] == 3
    assert len(vr_calls) == 2
    assert all(call.get("VR180ModeEnableToggle") is True for call in vr_calls)


def test_video_processor_restores_the_playback_frame_after_a_scan():
    """The scanner walks the media with its own capture, so the facade has to
    put the live playback position back where the user left it."""
    scan_calls = []
    scanner = SimpleNamespace(
        scan_issue_frames=lambda *args: scan_calls.append(args) or {"frames_scanned": 0}
    )
    dummy = SimpleNamespace(
        current_frame_number=99,
        main_window=SimpleNamespace(videoSeekSlider=SimpleNamespace(value=lambda: 7)),
        _get_issue_scanner_instance=lambda: scanner,
    )

    result = VideoProcessor.scan_issue_frames(
        dummy, scan_ranges=[(0, 1)], reset_frame_number=3
    )

    assert result == {"frames_scanned": 0}
    assert dummy.current_frame_number == 3
    # The reset frame stays in the facade; the scanner never receives it.
    assert scan_calls[0][3] == [(0, 1)]
    assert len(scan_calls[0]) == 9


def test_video_processor_falls_back_to_the_seek_slider_after_a_scan():
    dummy = SimpleNamespace(
        current_frame_number=99,
        main_window=SimpleNamespace(videoSeekSlider=SimpleNamespace(value=lambda: 7)),
        _get_issue_scanner_instance=lambda: SimpleNamespace(
            scan_issue_frames=lambda *_args: None
        ),
    )

    assert VideoProcessor.scan_issue_frames(dummy) is None
    assert dummy.current_frame_number == 7


def test_describe_issue_scan_scope_uses_normalized_effective_ranges():
    scanner = _make_scanner(job_marker_pairs=[(20, 30), (10, 25), (40, None)])

    scope_text = scanner.describe_issue_scan_scope([(10, 30), (40, 100)])

    assert scope_text == "Scanning 1 marked range and record start frame 40 to end"


def test_describe_issue_scan_scope_uses_raw_open_start_when_ranges_merge():
    scanner = _make_scanner(job_marker_pairs=[(10, 30), (20, None)])

    scope_text = scanner.describe_issue_scan_scope([(10, 100)])

    assert scope_text == "Scanning 1 marked range and record start frame 20 to end"


def test_build_issue_scan_state_segments_switches_only_at_marker_boundaries():
    scanner = _make_scanner(markers={5: {"id": 5}, 8: {"id": 8}})
    resolved_frames = []

    def fake_resolve(frame_number, *_args, **_kwargs):
        resolved_frames.append(frame_number)
        return {"frame": frame_number}, {"params": frame_number}

    scanner._resolve_scan_state_for_frame = fake_resolve

    segments = scanner._build_issue_scan_state_segments(
        [(3, 10)],
        {},
        {},
        {},
    )

    assert resolved_frames == [3, 5, 8]
    assert segments == [
        (3, 4, {"frame": 3}, {"params": 3}),
        (5, 7, {"frame": 5}, {"params": 5}),
        (8, 10, {"frame": 8}, {"params": 8}),
    ]


def test_resolve_scan_state_uses_control_defaults_snapshot_not_live_widgets():
    class _FailingWidgets:
        def items(self):
            raise AssertionError(
                "parameter_widgets should not be read in scan state resolution"
            )

    scanner = _make_scanner(
        parameter_widgets=_FailingWidgets(),
        control={"DetectorModelSelection": "live"},
    )

    with patch(
        MARKER_DATA_PATH,
        return_value={
            "parameters": {},
            "control": {
                "DetectorModelSelection": "marker",
                "IgnoredControl": "marker-only",
            },
        },
    ):
        local_control, local_params = scanner._resolve_scan_state_for_frame(
            10,
            {"DetectorModelSelection": "base"},
            {},
            {},
            {
                "DetectorModelSelection": "default",
                "DetectorScoreSlider": 33,
                "IgnoredDefault": "skip",
            },
        )

    assert local_control == {
        "DetectorModelSelection": "marker",
        "DetectorScoreSlider": 33,
    }
    assert local_params == {}


def test_resolve_scan_state_respects_explicitly_empty_target_faces_snapshot():
    scanner = _make_scanner(target_faces={"live-face": object()})

    with patch(MARKER_DATA_PATH, return_value={"parameters": {}, "control": {}}):
        _local_control, local_params = scanner._resolve_scan_state_for_frame(
            10,
            {},
            {},
            {},
            {},
        )

    assert local_params == {}


def test_resolve_scan_state_filters_non_scan_face_params_and_fills_defaults():
    scanner = _make_scanner(
        target_faces={"live-face": object()},
        default_parameters=SimpleNamespace(
            data={
                "SimilarityThresholdSlider": 50,
                "FaceExpressionEnableBothToggle": True,
            }
        ),
    )

    with patch(
        MARKER_DATA_PATH,
        return_value={
            "parameters": {
                "face_1": {
                    "SimilarityThresholdSlider": 72,
                    "FaceExpressionEnableBothToggle": True,
                }
            },
            "control": {"IgnoredControl": "skip"},
        },
    ):
        local_control, local_params = scanner._resolve_scan_state_for_frame(
            10,
            {"DetectorScoreSlider": 41, "IgnoredBase": "skip"},
            {"face_2": {"SimilarityThresholdSlider": 63}},
            {"face_1": {}, "face_2": {}},
            {"DetectorModelSelection": "SCRFD", "IgnoredDefault": "skip"},
        )

    assert local_control == {"DetectorModelSelection": "SCRFD"}
    assert local_params == {
        "face_1": {"SimilarityThresholdSlider": 72},
        "face_2": {"SimilarityThresholdSlider": 50},
    }


def test_prepare_issue_scan_match_context_uses_auto_snapshot_embeddings():
    scanner = _make_scanner()
    target_faces_snapshot = _make_target_snapshot(
        "face_1",
        {
            "arcface_128": {
                "Auto": np.array([3.0], dtype=np.float32),
                "Opal": np.array([1.0], dtype=np.float32),
                "Pearl": np.array([2.0], dtype=np.float32),
            }
        },
    )

    match_context = scanner._prepare_issue_scan_match_context(
        {
            "RecognitionModelSelection": "arcface_128",
            "SimilarityTypeSelection": "Pearl",
        },
        {"face_1": {"SimilarityThresholdSlider": 65}},
        target_faces_snapshot,
    )

    assert match_context["recognition_model"] == "arcface_128"
    assert match_context["similarity_type"] == "Auto"
    prepared_targets = match_context["prepared_targets"]
    assert len(prepared_targets) == 1
    assert prepared_targets[0][0] == "face_1"
    assert prepared_targets[0][1] == 65.0
    np.testing.assert_array_equal(
        prepared_targets[0][2],
        np.array([3.0], dtype=np.float32),
    )


def test_prepare_issue_scan_target_faces_snapshot_uses_auto_similarity_mode():
    class _TargetFaceWithoutEmbeddingAccess:
        def __init__(self):
            self.face_id = "face_1"
            self.cropped_face = np.zeros((8, 8, 3), dtype=np.uint8)

        def get_embedding(self, _recognition_model):
            raise AssertionError(
                "scan target snapshot should not call widget get_embedding"
            )

    function_worker = _RecordingFunctionWorker()
    scanner = _make_scanner(
        target_faces={"face_1": _TargetFaceWithoutEmbeddingAccess()},
        function_worker=function_worker,
    )

    with patch.object(
        scanner,
        "_build_issue_scan_state_segments",
        return_value=[
            (
                0,
                0,
                {
                    "RecognitionModelSelection": "arcface_128",
                    "SimilarityTypeSelection": "Opal",
                },
                {},
            ),
            (
                1,
                1,
                {
                    "RecognitionModelSelection": "arcface_128",
                    "SimilarityTypeSelection": "Pearl",
                },
                {},
            ),
        ],
    ):
        snapshot = scanner.prepare_issue_scan_target_faces_snapshot(
            [(0, 1)],
            {},
            {},
            {},
        )

    assert function_worker.recognize_calls == [("arcface_128", "Auto")]
    np.testing.assert_array_equal(
        snapshot["face_1"]["embeddings_by_model"]["arcface_128"]["Auto"],
        np.array([3.0], dtype=np.float32),
    )


def test_scan_issue_frames_filters_scan_state_before_detection():
    scanner = _make_scanner()
    captured = {}

    def fake_run(
        frame_rgb=None,
        local_control_for_worker=None,
        local_params_for_worker=None,
        is_master_edit_active=False,
        frame_tensor=None,
        detector_control_override=None,
        frame_number=-1,
    ):
        captured["local_control"] = local_control_for_worker
        captured["local_params"] = local_params_for_worker
        captured["detector_control_override"] = detector_control_override
        return _empty_scan_detection_result()

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(scanner.sequential_detector, "run", side_effect=fake_run),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control={
                "DetectorScoreSlider": 42,
                "KPSSmoothingEnableToggle": False,
                "FaceEditorEnableToggle": True,
            },
            base_params={
                "face_1": {
                    "SimilarityThresholdSlider": 77,
                    "FaceExpressionEnableBothToggle": True,
                }
            },
            target_faces_snapshot={},
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 1,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert captured["local_control"] == {
        "DetectorScoreSlider": 42,
        "KPSSmoothingEnableToggle": False,
    }
    assert captured["local_params"] == {"face_1": {"SimilarityThresholdSlider": 77}}
    assert captured["detector_control_override"] == captured["local_control"]


def test_scan_issue_frames_is_not_timed_as_playback(monkeypatch):
    scanner = _make_scanner()
    times = step_times.step_times
    wait = MagicMock()
    monkeypatch.setattr(step_times.platform_support, "blocking_stream_sync", wait)
    monkeypatch.setattr(times, "enabled", True)
    frames = []

    def fake_run(**arguments):
        with times.part("track", step_times.TRACKING):
            frames.append(arguments["frame_number"])
        return _empty_scan_detection_result()

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(scanner.sequential_detector, "run", side_effect=fake_run),
    ):
        scanner.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control={},
            base_params={},
            target_faces_snapshot={},
        )

    assert frames == [0]
    wait.assert_not_called()
    assert not times._parts


def test_scan_issue_frames_uses_marker_resolved_resize_per_segment():
    scanner = _make_scanner()
    preview_heights = []

    def fake_read_frame(_capture, _rotation, preview_target_height=None):
        preview_heights.append(preview_target_height)
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(
        scanner, read_frame=fake_read_frame
    )
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, {"DetectorScoreSlider": 40}, {}),
                (
                    1,
                    1,
                    {
                        "GlobalInputResizeToggle": True,
                        "GlobalInputResizeSizeSelection": "720p",
                    },
                    {},
                ),
                (
                    2,
                    2,
                    {
                        "GlobalInputResizeToggle": True,
                        "GlobalInputResizeSizeSelection": "1080p",
                    },
                    {},
                ),
                (
                    3,
                    3,
                    {
                        "GlobalInputResizeToggle": False,
                        "GlobalInputResizeSizeSelection": "720p",
                    },
                    {},
                ),
            ],
        ),
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 3)],
            base_control={},
            base_params={},
            target_faces_snapshot={},
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 4,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert preview_heights == [None, 720, 1080, None]


def test_scan_issue_frames_uses_explicit_target_height_when_segment_has_no_resize_state():
    scanner = _make_scanner()
    preview_heights = []

    def fake_read_frame(_capture, _rotation, preview_target_height=None):
        preview_heights.append(preview_target_height)
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(
        scanner, read_frame=fake_read_frame
    )
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner,
            "_build_issue_scan_state_segments",
            return_value=[(0, 0, {"DetectorScoreSlider": 40}, {})],
        ),
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        scanner.scan_issue_frames(
            scan_ranges=[(0, 0)],
            target_height=256,
            base_control={},
            base_params={},
            target_faces_snapshot={},
        )

    assert preview_heights == [256]


def test_scan_issue_frames_reports_progress_per_frame_and_skips_dropped_runs():
    scanner = _make_scanner(
        target_faces={
            "1": _DummyTargetFace(
                "1", {"arcface_128": np.array([1.0], dtype=np.float32)}
            )
        },
        dropped_frames={2, 3, 4, 11},
    )
    progress_updates = []
    seek_calls = []

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(
        scanner,
        seek_frame=lambda _capture, frame_number: seek_calls.append(frame_number),
    )
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner,
            "_build_issue_scan_state_segments",
            return_value=[(0, 24, {}, {})],
        ),
        patch.object(
            scanner,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Auto",
                "prepared_targets": [],
            },
        ),
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 24)],
            base_control={},
            base_params={},
            target_faces_snapshot=_make_target_snapshot("1"),
            progress_callback=lambda processed, total, frame_number: (
                progress_updates.append((processed, total, frame_number))
            ),
        )

    assert result == {
        "issue_frames_by_face": {
            "1": list(range(0, 2)) + list(range(5, 11)) + list(range(12, 25))
        },
        "frames_scanned": 21,
        "faces_with_issues": 1,
        "cancelled": False,
    }
    assert progress_updates == [
        (1, 21, 0),
        (2, 21, 1),
        (3, 21, 5),
        (4, 21, 6),
        (5, 21, 7),
        (6, 21, 8),
        (7, 21, 9),
        (8, 21, 10),
        (9, 21, 12),
        (10, 21, 13),
        (11, 21, 14),
        (12, 21, 15),
        (13, 21, 16),
        (14, 21, 17),
        (15, 21, 18),
        (16, 21, 19),
        (17, 21, 20),
        (18, 21, 21),
        (19, 21, 22),
        (20, 21, 23),
        (21, 21, 24),
    ]
    assert seek_calls == [0, 5, 12]


def test_scan_issue_frames_emits_incremental_issue_callback():
    scanner = _make_scanner()
    issue_updates = []

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner,
            "_build_issue_scan_state_segments",
            return_value=[(0, 0, {}, {})],
        ),
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control={},
            base_params={},
            target_faces_snapshot=_make_target_snapshot("1"),
            issue_found_callback=lambda face_id, frame_number: issue_updates.append(
                (face_id, frame_number)
            ),
        )

    assert result == {
        "issue_frames_by_face": {"1": [0]},
        "frames_scanned": 1,
        "faces_with_issues": 1,
        "cancelled": False,
    }
    assert issue_updates == [("1", 0)]


def test_scan_issue_frames_returns_partial_results_on_cancel():
    scanner = _make_scanner()
    issue_updates = []
    cancel_state = {"count": 0}

    def should_cancel():
        cancel_state["count"] += 1
        return cancel_state["count"] > 1

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner,
            "_build_issue_scan_state_segments",
            return_value=[(0, 1, {}, {})],
        ),
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 1)],
            base_control={},
            base_params={},
            target_faces_snapshot=_make_target_snapshot("1"),
            issue_found_callback=lambda face_id, frame_number: issue_updates.append(
                (face_id, frame_number)
            ),
            is_cancelled=should_cancel,
        )

    assert result == {
        "issue_frames_by_face": {"1": [0]},
        "frames_scanned": 1,
        "faces_with_issues": 1,
        "cancelled": True,
    }
    assert issue_updates == [("1", 0)]


# --- Tracker lifecycle -------------------------------------------------------
# Every reset goes through function_worker.reset_face_tracker: once directly and
# once via SequentialDetector.reset_state(). A scan with tracking enabled
# therefore resets three times (initial state reset, pre-scan tracker reset and
# the post-scan restore), plus two more for every tracking (re)configuration.


def test_scan_issue_frames_resets_tracker_before_and_after_tracking_scan():
    function_worker = _RecordingFunctionWorker()
    control = {
        "FaceTrackingEnableToggle": True,
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 1,
        "DetectorScoreSlider": 50,
        "LandmarkDetectToggle": False,
        "LandmarkDetectModelSelection": "203",
        "LandmarkDetectScoreSlider": 50,
        "DetectFromPointsToggle": False,
        "AutoRotationToggle": False,
        "LandmarkMeanEyesToggle": False,
        "KPSSmoothingEnableToggle": False,
        "RecognitionModelSelection": "arcface_128",
    }
    scanner = _make_scanner(control=control, function_worker=function_worker)

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner.sequential_detector,
            "run",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control=control,
            base_params={},
            target_faces_snapshot={},
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 1,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert function_worker.reset_calls == ["reset"] * 3


def _run_tracking_segment_scan(segments, scan_ranges):
    """Run a scan over pre-resolved segments and report the tracker resets."""
    function_worker = _RecordingFunctionWorker()
    scanner = _make_scanner(
        control={"FaceTrackingEnableToggle": False}, function_worker=function_worker
    )
    local_controls_seen = []

    def fake_run(
        frame_rgb=None,
        local_control_for_worker=None,
        detector_control_override=None,
        **_kwargs,
    ):
        local_controls_seen.append(
            (dict(local_control_for_worker), dict(detector_control_override or {}))
        )
        return _empty_scan_detection_result()

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner, "_build_issue_scan_state_segments", return_value=segments
        ),
        patch.object(scanner.sequential_detector, "run", side_effect=fake_run),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=scan_ranges,
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
        )

    return result, function_worker.reset_calls, local_controls_seen


def test_scan_issue_frames_resets_tracker_when_marker_segment_enables_tracking():
    result, reset_calls, _ = _run_tracking_segment_scan(
        [
            (0, 0, {"FaceTrackingEnableToggle": False}, {}),
            (1, 1, {"FaceTrackingEnableToggle": True}, {}),
        ],
        [(0, 1)],
    )

    assert result["frames_scanned"] == 2
    assert reset_calls == ["reset"] * 5


@pytest.mark.parametrize(
    ("changed_key", "second_value"),
    [
        ("ByteTrackTrackThreshSlider", 55),
        ("ByteTrackMatchThreshSlider", 65),
        ("ByteTrackTrackBufferSlider", 45),
    ],
)
def test_scan_issue_frames_resets_tracker_when_bytetrack_config_changes_between_tracking_segments(
    changed_key, second_value
):
    first_control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }
    second_control = dict(first_control)
    second_control[changed_key] = second_value

    result, reset_calls, local_controls_seen = _run_tracking_segment_scan(
        [(0, 0, first_control, {}), (1, 1, second_control, {})],
        [(0, 1)],
    )

    assert result["frames_scanned"] == 2
    assert reset_calls == ["reset"] * 5
    assert local_controls_seen == [
        (first_control, first_control),
        (second_control, second_control),
    ]


def test_scan_issue_frames_keeps_tracker_when_bytetrack_config_is_unchanged_between_tracking_segments():
    shared_control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }

    result, reset_calls, _ = _run_tracking_segment_scan(
        [(0, 0, shared_control, {}), (1, 1, dict(shared_control), {})],
        [(0, 1)],
    )

    assert result["frames_scanned"] == 2
    # No mid-scan reconfiguration, so only the three lifecycle resets happen.
    assert reset_calls == ["reset"] * 3


def test_scan_issue_frames_resets_tracker_when_tracking_re_enters_after_disabled_segment():
    result, reset_calls, _ = _run_tracking_segment_scan(
        [
            (0, 0, {"FaceTrackingEnableToggle": True}, {}),
            (1, 1, {"FaceTrackingEnableToggle": False}, {}),
            (2, 2, {"FaceTrackingEnableToggle": True}, {}),
        ],
        [(0, 2)],
    )

    assert result["frames_scanned"] == 3
    assert reset_calls == ["reset"] * 5


def test_scan_issue_frames_clears_sequential_state_when_tracking_re_enters():
    scanner = _make_scanner(control={"FaceTrackingEnableToggle": False})
    detector = scanner.sequential_detector
    detector.last_detected_faces = [{"persisted": True}]
    detector._smoothed_kps = {1: np.array([[1.0, 2.0]], dtype=np.float32)}
    detector._smoothed_dense_kps = {1: np.array([[3.0, 4.0]], dtype=np.float32)}
    detector._smoothed_dense_kps_203 = {1: np.array([[5.0, 6.0]], dtype=np.float32)}
    state_snapshots = []
    frame_counter = {"value": 0}

    def fake_run(**_kwargs):
        state_snapshots.append(
            (
                list(detector.last_detected_faces),
                dict(detector._smoothed_kps),
                dict(detector._smoothed_dense_kps),
                dict(detector._smoothed_dense_kps_203),
            )
        )
        marker = frame_counter["value"]
        frame_counter["value"] += 1
        detector.last_detected_faces = [{"from_segment": marker}]
        detector._smoothed_kps = {marker: np.array([[9.0, 9.0]], dtype=np.float32)}
        detector._smoothed_dense_kps = {
            marker: np.array([[8.0, 8.0]], dtype=np.float32)
        }
        detector._smoothed_dense_kps_203 = {
            marker: np.array([[7.0, 7.0]], dtype=np.float32)
        }
        return _empty_scan_detection_result()

    capture_patch, read_patch, seek_patch, release_patch = _scan_patches(scanner)
    with (
        capture_patch,
        read_patch,
        seek_patch,
        release_patch,
        patch.object(
            scanner,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, {"FaceTrackingEnableToggle": True}, {}),
                (1, 1, {"FaceTrackingEnableToggle": False}, {}),
                (2, 2, {"FaceTrackingEnableToggle": True}, {}),
            ],
        ),
        patch.object(scanner.sequential_detector, "run", side_effect=fake_run),
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 2)],
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
        )

    assert result["frames_scanned"] == 3
    # Cleared once up front and again when tracking re-enters.
    assert state_snapshots[0] == ([], {}, {}, {})
    assert state_snapshots[2] == ([], {}, {}, {})
    # The live state the user left behind survives the scan untouched.
    np.testing.assert_array_equal(
        detector._smoothed_dense_kps_203[1],
        np.array([[5.0, 6.0]], dtype=np.float32),
    )
    assert detector.last_detected_faces == [{"persisted": True}]


# ---------------------------------------------------------------------------
# VR Issue Scanner, allowlist completeness, and target embedding extraction
# ---------------------------------------------------------------------------


def test_issue_scanner_allowlist_and_vr_scan_execution():
    import torch
    from app.processors.video_utils.issue_scanner import (
        SCAN_CONTROL_ALLOWLIST,
        IssueScanner,
    )
    from app.processors.video_utils.sequential_detector import SequentialDetector
    from app.processors.video_utils.vr_detection import VRFaceDetection

    expected_keys = {
        "VR180ModeEnableToggle",
        "VR180EyeModeSelection",
        "VRProjectionSelection",
        "VRCoverageSlider",
        "VR180TileDetectionToggle",
        "VR180MaxFOVSlider",
        "VR180CropResolutionSelection",
        "ManualRotationEnableToggle",
        "ManualRotationAngleSlider",
        "PyNvVideoCodecDecodeToggle",
    }
    assert expected_keys.issubset(SCAN_CONTROL_ALLOWLIST)

    vr_ctrl = {
        "VR180ModeEnableToggle": True,
        "VR180EyeModeSelection": "Both Eyes",
        "VRProjectionSelection": "Equirectangular",
        "VRCoverageSlider": 180,
        "VR180TileDetectionToggle": False,
        "VR180MaxFOVSlider": 120,
        "VR180CropResolutionSelection": "512",
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 10,
        "DetectorScoreSlider": 50,
        "LandmarkDetectModelSelection": "203",
        "LandmarkDetectScoreSlider": 50,
        "LandmarkMeanEyesToggle": False,
        "RecognitionModelSelection": "Inswapper128ArcFace",
    }

    target_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    other_emb = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    function_worker = SimpleNamespace(
        reset_face_tracker=lambda: None,
        findCosineDistance=lambda a, b: float(
            50.0
            + 50.0
            * np.dot(a, b)
            / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
        ),
    )
    main_window = SimpleNamespace(
        control=vr_ctrl,
        parameters={"face_1": {"SimilarityThresholdSlider": 70}},
        target_faces={},
        dropped_frames=set(),
        markers={},
        job_marker_pairs=[],
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 70}),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=function_worker,
    )
    scanner = IssueScanner(
        main_window=main_window,
        sequential_detector=SequentialDetector(main_window),
        media_path="vr_clip.mp4",
        max_frame_number=10,
    )
    assert scanner.get_issue_scan_unavailable_reason(vr_ctrl) is None

    kps = np.array(
        [[180, 200], [320, 200], [250, 260], [200, 330], [300, 330]], dtype=np.float32
    )
    det_match = VRFaceDetection(
        bbox=np.array([10.0, 10.0, 80.0, 80.0], dtype=np.float32),
        kps_5=kps,
        cropped_face_rgb_chw=torch.zeros((3, 64, 64), dtype=torch.uint8),
        embeddings={"Inswapper128ArcFace": target_emb},
    )
    det_miss = VRFaceDetection(
        bbox=np.array([10.0, 10.0, 80.0, 80.0], dtype=np.float32),
        kps_5=kps,
        cropped_face_rgb_chw=torch.zeros((3, 64, 64), dtype=torch.uint8),
        embeddings={"Inswapper128ArcFace": other_emb},
    )

    dummy_capture = SimpleNamespace(isOpened=lambda: True, set=lambda *_a, **_k: True)
    with (
        patch(
            "app.processors.video_utils.issue_scanner.misc_helpers.open_video_capture",
            return_value=dummy_capture,
        ),
        patch(
            "app.processors.video_utils.issue_scanner.misc_helpers.read_frame_gpu",
            return_value=(True, np.zeros((32, 64, 3), dtype=np.uint8)),
        ),
        patch("app.processors.video_utils.issue_scanner.misc_helpers.seek_frame"),
        patch("app.processors.video_utils.issue_scanner.misc_helpers.release_capture"),
        patch(
            "app.processors.video_utils.vr_detection.detect_and_embed_vr_faces",
            side_effect=[[det_match], [det_miss]],
        ) as mock_vr_detect,
    ):
        result = scanner.scan_issue_frames(
            scan_ranges=[(0, 1)],
            base_control=vr_ctrl,
            base_params={"face_1": {"SimilarityThresholdSlider": 70}},
            target_faces_snapshot={
                "face_1": {
                    "face_id": "face_1",
                    "embeddings_by_model": {
                        "Inswapper128ArcFace": {"Auto": target_emb}
                    },
                }
            },
        )

    assert mock_vr_detect.call_count == 2
    assert all(
        call.kwargs["deduplicate_stereo"] is False
        for call in mock_vr_detect.call_args_list
    )
    assert result["frames_scanned"] == 2
    assert result["issue_frames_by_face"] == {"face_1": [1]}


def test_issue_scanner_prefers_embedding_store_and_converts_bgr_to_rgb():
    from app.processors.video_utils.issue_scanner import IssueScanner
    from app.processors.video_utils.sequential_detector import SequentialDetector

    seen_tensors: list[torch.Tensor] = []

    def fake_rec(img_tensor, _kps, _sim, _model):
        seen_tensors.append(img_tensor.clone())
        return np.array([1.0, 2.0], dtype=np.float32), None

    mw = SimpleNamespace(
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(run_recognize_direct=fake_rec),
    )
    scanner = IssueScanner(
        main_window=mw,
        sequential_detector=SequentialDetector(mw),
        media_path="a.mp4",
        max_frame_number=10,
    )

    stored = np.array([7.0, 8.0], dtype=np.float32)
    tf_stored = SimpleNamespace(
        embedding_store={"Inswapper128ArcFace": stored},
        cropped_face=np.zeros((8, 8, 3), dtype=np.uint8),
    )
    out_stored = scanner._build_issue_scan_target_embedding(
        tf_stored, "Inswapper128ArcFace", "Auto"
    )
    np.testing.assert_array_equal(out_stored, stored)
    assert seen_tensors == []

    bgr_crop = np.zeros((8, 8, 3), dtype=np.uint8)
    bgr_crop[:, :, 0] = 10  # B
    bgr_crop[:, :, 1] = 20  # G
    bgr_crop[:, :, 2] = 30  # R
    tf_fallback = SimpleNamespace(cropped_face=bgr_crop)
    scanner._build_issue_scan_target_embedding(
        tf_fallback, "Inswapper128ArcFace", "Auto"
    )
    assert len(seen_tensors) == 1
    assert int(seen_tensors[0][0, 0, 0]) == 30  # R
    assert int(seen_tensors[0][1, 0, 0]) == 20  # G
    assert int(seen_tensors[0][2, 0, 0]) == 10  # B


# --- Contiguous decode, deferred embeddings, and VR early tile skip tests ---


def test_issue_scanner_contiguous_decode_deferred_embeddings_and_vr_early_tile_skip():
    # 1. Deferred embeddings: snapshot does NOT invoke run_recognize_direct; worker resolves it
    crop = np.full((64, 64, 3), 128, dtype=np.uint8)
    target_face = SimpleNamespace(face_id="1", embedding_store={}, cropped_face=crop)
    fw = MagicMock()
    fw.run_recognize_direct.return_value = (np.ones(512, dtype=np.float32), None)
    mw = SimpleNamespace(
        target_faces={"1": target_face},
        markers={},
        control={"RecognitionModelSelection": "Inswapper128ArcFace"},
        parameters={"1": {}},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu", device_type="cpu"),
        function_worker=fw,
    )
    vp = SimpleNamespace(
        main_window=mw,
        media_path="fake.mp4",
        media_rotation=0,
        max_frame_number=5,
        sequential_detector=MagicMock(
            last_detected_faces=[],
            _smoothed_kps={},
            _smoothed_dense_kps={},
            _smoothed_dense_kps_203={},
        ),
    )
    scanner = IssueScanner(
        mw,
        vp.sequential_detector,
        media_path="fake.mp4",
        max_frame_number=5,
        media_rotation=0,
    )

    snap = scanner.prepare_issue_scan_target_faces_snapshot(
        [(0, 5)],
        mw.control,
        mw.parameters,
        defer_missing_embeddings=True,
    )
    assert fw.run_recognize_direct.call_count == 0
    assert "pending_cropped_face" in snap["1"]

    scanner._resolve_deferred_snapshot_embeddings(snap)
    assert fw.run_recognize_direct.call_count == 1
    assert "pending_cropped_face" not in snap["1"]
    assert snap["1"]["embeddings_by_model"]["Inswapper128ArcFace"]["Auto"].shape == (
        512,
    )

    # 2. Contiguous marker segments skip redundant seek_frame
    mw.markers = {
        3: {
            "control": {"RecognitionModelSelection": "Inswapper128ArcFace"},
            "parameters": {"1": {}},
        }
    }
    vp.sequential_detector.run.return_value = (
        np.empty((0, 4)),
        np.empty((0, 5, 2)),
        None,
        None,
    )
    vp.sequential_detector._last_frame_embeddings = None
    fake_cap = SimpleNamespace(isOpened=lambda: True)
    frame_img = np.zeros((32, 32, 3), dtype=np.uint8)

    with (
        patch(
            "app.processors.video_utils.issue_scanner.misc_helpers.open_video_capture",
            return_value=fake_cap,
        ),
        patch("app.processors.video_utils.issue_scanner.misc_helpers.release_capture"),
        patch(
            "app.processors.video_utils.issue_scanner.misc_helpers.seek_frame"
        ) as mock_seek,
        patch(
            "app.processors.video_utils.issue_scanner.misc_helpers.read_frame_gpu",
            return_value=(True, frame_img),
        ),
    ):
        scanner.scan_issue_frames(
            scan_ranges=[(0, 5)],
            base_control=mw.control,
            base_params=mw.parameters,
            target_faces_snapshot=snap,
            markers_snapshot=mw.markers,
            dropped_frames_snapshot_override=set(),
            default_params_snapshot={"SimilarityThresholdSlider": 50},
            is_master_edit_snapshot=False,
        )

    # Segments [0..2] and [3..5] are contiguous -> seek_frame called ONCE at frame 0 only!
    assert [c.args[1] for c in mock_seek.call_args_list] == [0]

    # 3. VR early tile-skip when equirectangular pass matches all targets
    det_calls = 0

    class FakeVRRunner:
        def run_detect(self, tensor, *_a, **_kw):
            nonlocal det_calls
            det_calls += 1
            if det_calls == 1:
                return (
                    np.array([[100.0, 80.0, 180.0, 160.0, 0.99]], dtype=np.float32),
                    None,
                    None,
                )
            return np.empty((0, 4), dtype=np.float32), None, None

        def run_detect_landmark(self, **_kw):
            kps = np.array(
                [[10, 10], [20, 10], [15, 15], [12, 20], [18, 20]], dtype=np.float32
            )
            return kps, kps, None

        def run_recognize_direct(self, *_a, **_kw):
            return np.ones(512, dtype=np.float32), None

    vr_img = torch.zeros((3, 256, 512), dtype=torch.uint8)
    vr_ctrl = {
        "VR180ModeEnableToggle": True,
        "VR180EyeModeSelection": "Left Eye",
        "VR180TileDetectionToggle": True,
        "VR180CropResolutionSelection": "128",
        "RecognitionModelSelection": "Inswapper128ArcFace",
    }

    fake_conv = MagicMock()
    fake_conv.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    fake_conv.get_perspective_crop.return_value = torch.zeros(
        (3, 128, 128), dtype=torch.uint8
    )
    fake_conv.e2p_instance = SimpleNamespace(_img_float=None)

    with patch(
        "app.processors.video_utils.vr_detection.EquirectangularConverter",
        return_value=fake_conv,
    ):
        res = vr_detection.detect_and_embed_vr_faces(
            FakeVRRunner(),
            vr_img,
            vr_ctrl,
            extract_embeddings=True,
            recognition_models=["Inswapper128ArcFace"],
            deduplicate_stereo=False,
            skip_tiles_if_all_matched=lambda dets: len(dets) >= 1,
        )

    assert len(res) == 1
    # Only the 2 per-eye equirectangular detections ran; the tile loop was skipped!
    assert det_calls == 2

    # When skip_tiles_if_all_matched returns False, the tile loop MUST execute
    det_calls = 0
    with patch(
        "app.processors.video_utils.vr_detection.EquirectangularConverter",
        return_value=fake_conv,
    ):
        vr_detection.detect_and_embed_vr_faces(
            FakeVRRunner(),
            vr_img,
            vr_ctrl,
            extract_embeddings=True,
            recognition_models=["Inswapper128ArcFace"],
            deduplicate_stereo=False,
            skip_tiles_if_all_matched=lambda _dets: False,
        )
    assert det_calls > 2
