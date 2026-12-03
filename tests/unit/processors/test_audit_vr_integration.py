"""Regression tests for VR App Integration audit fixes:
- VR-F1: VR-aware Find Faces / Auto-Swap / Batch Images (vr_detection + card_actions)
- VR-F2: VR-enabled Issue Scanner (issue_scanner)
- VR-F4a / VR-Q3 / VR-F4b: VR Settings UI levels, options, and toggle callback
- VR-F5: VR Temporal KPS EMA Smoother in SequentialDetector
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from app.ui import main_ui  # noqa: F401 -- match application import order
from app.processors.video_utils.issue_scanner import (
    SCAN_CONTROL_ALLOWLIST,
    IssueScanner,
)
from app.processors.video_utils.sequential_detector import SequentialDetector
from app.processors.video_utils.vr_detection import (
    VRFaceDetection,
    _resolve_crop_resolution,
    detect_and_embed_vr_faces,
)
from app.helpers.vr_geometry import VRGeometry
from app.ui.widgets.actions import card_actions, control_actions
from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA


def _sample_kps_5(offset: float = 0.0) -> np.ndarray:
    return np.array(
        [
            [180.0 + offset, 200.0],
            [320.0 + offset, 200.0],
            [250.0 + offset, 260.0],
            [200.0 + offset, 330.0],
            [300.0 + offset, 330.0],
        ],
        dtype=np.float32,
    )


def _base_vr_control(**overrides) -> dict:
    ctrl = {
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
    ctrl.update(overrides)
    return ctrl


class _FakeVRProcessor:
    """Deterministic fake FunctionWorker / ModelsProcessor for VR detection tests."""

    def __init__(self, detect_fn, landmark_fn=None, recognize_fn=None):
        self.device = "cpu"
        self.detect_calls: list[dict] = []
        self.landmark_calls: list[dict] = []
        self.recognize_calls: list[dict] = []
        self._detect_fn = detect_fn
        self._landmark_fn = landmark_fn
        self._recognize_fn = recognize_fn

    def run_detect(self, img, *args, **kwargs):
        self.detect_calls.append(
            {
                "shape": tuple(img.shape),
                "bypass_bytetrack": kwargs.get("bypass_bytetrack"),
            }
        )
        return self._detect_fn(img, *args, **kwargs)

    def run_detect_landmark(self, img, bbox, det_kpss, *args, **kwargs):
        self.landmark_calls.append({"shape": tuple(img.shape), "bbox": bbox.copy()})
        if self._landmark_fn is not None:
            return self._landmark_fn(img, bbox, det_kpss, *args, **kwargs)
        return _sample_kps_5(), [], []

    def run_recognize_direct(self, img, kps, similarity_type, arcface_model):
        self.recognize_calls.append(
            {
                "shape": tuple(img.shape),
                "model": arcface_model,
                "similarity_type": similarity_type,
            }
        )
        if self._recognize_fn is not None:
            return self._recognize_fn(img, kps, similarity_type, arcface_model)
        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        thumb = torch.zeros((112, 112, 3), dtype=torch.uint8)
        return emb, thumb


# ---------------------------------------------------------------------------
# 1. detect_and_embed_vr_faces tests
# ---------------------------------------------------------------------------


def test_detect_and_embed_vr_faces_sbs_per_eye_and_stereo_dedup():
    # SBS frame: 320H x 640W -> each eye is 320x320.
    # Same person appears at identical eye-relative position in left & right eyes.
    frame = torch.zeros((3, 320, 640), dtype=torch.uint8)

    def fake_detect(img, *_args, **_kwargs):
        # Return a centered face in each 320x320 eye half
        bbox = np.array([[100.0, 100.0, 220.0, 220.0, 0.95]], dtype=np.float32)
        return bbox, np.empty((0, 5, 2), dtype=np.float32), None

    proc = _FakeVRProcessor(fake_detect)
    ctrl = _base_vr_control(VR180CropResolutionSelection="512")

    deduped = detect_and_embed_vr_faces(
        proc, frame, ctrl, extract_embeddings=True, deduplicate_stereo=True
    )

    # Two per-eye detection calls, each on half-width (3, 320, 320), bypassing ByteTrack
    assert len(proc.detect_calls) == 2
    assert all(c["shape"] == (3, 320, 320) for c in proc.detect_calls)
    assert all(c["bypass_bytetrack"] is True for c in proc.detect_calls)

    # Landmarks and embeddings ran on undistorted 512x512 perspective crops
    assert len(proc.landmark_calls) == 2
    assert all(c["shape"] == (3, 512, 512) for c in proc.landmark_calls)
    assert len(proc.recognize_calls) == 2
    assert all(c["shape"] == (3, 512, 512) for c in proc.recognize_calls)

    # Stereo deduplication collapses matching L/R pair into 1 detection
    assert len(deduped) == 1
    det = deduped[0]
    assert isinstance(det, VRFaceDetection)
    assert det.kps_5.shape == (5, 2)
    assert det.cropped_face_rgb_chw.shape == (3, 512, 512)
    assert "Inswapper128ArcFace" in det.embeddings

    # With deduplicate_stereo=False, both eyes are returned
    proc2 = _FakeVRProcessor(fake_detect)
    both = detect_and_embed_vr_faces(
        proc2, frame, ctrl, extract_embeddings=True, deduplicate_stereo=False
    )
    assert len(both) == 2
    assert {d.is_left_eye for d in both} == {True, False}


def test_detect_and_embed_vr_faces_dedup_by_cosine_similarity_and_keeps_distinct_people():
    frame = torch.zeros((3, 320, 640), dtype=torch.uint8)
    call_idx = {"n": 0}

    def fake_detect(img, *_args, **_kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            # Left eye: person A at top-left, person B at bottom-right
            return (
                np.array(
                    [
                        [40.0, 40.0, 120.0, 120.0, 0.95],
                        [200.0, 200.0, 280.0, 280.0, 0.90],
                    ],
                    dtype=np.float32,
                ),
                np.empty((0, 5, 2), dtype=np.float32),
                None,
            )
        # Right eye: person A shifted far enough to bypass epipolar tolerance,
        # so cosine similarity (>= 0.85) must deduplicate it, while person B stays distinct.
        return (
            np.array([[100.0, 80.0, 180.0, 160.0, 0.85]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )

    rec_idx = {"n": 0}
    embs = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),  # L person A
        np.array([0.0, 1.0, 0.0], dtype=np.float32),  # L person B
        np.array([0.99, 0.05, 0.0], dtype=np.float32),  # R person A (cos > 0.85)
    ]

    def fake_rec(_img, _kps, _sim, _model):
        e = embs[rec_idx["n"]]
        rec_idx["n"] += 1
        return e, torch.zeros((112, 112, 3), dtype=torch.uint8)

    proc = _FakeVRProcessor(fake_detect, recognize_fn=fake_rec)
    results = detect_and_embed_vr_faces(
        proc, frame, _base_vr_control(), deduplicate_stereo=True
    )

    # Person A deduplicated across eyes; Person B preserved -> 2 total
    assert len(results) == 2


def test_detect_and_embed_vr_faces_top_bottom_and_single_eye_and_auto_crop_res():
    # Top-Bottom stereo frame: 640H x 320W -> two 320x320 halves stacked vertically
    tb_frame = torch.zeros((3, 640, 320), dtype=torch.uint8)
    proc_tb = _FakeVRProcessor(
        lambda *_a, **_k: (
            np.array([[100.0, 100.0, 200.0, 200.0, 0.9]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )
    )
    res_tb = detect_and_embed_vr_faces(
        proc_tb,
        tb_frame,
        _base_vr_control(
            VR180EyeModeSelection="Both Eyes (TB)",
            VR180CropResolutionSelection="Auto",
        ),
        deduplicate_stereo=False,
    )
    assert len(proc_tb.detect_calls) == 2
    assert all(c["shape"] == (3, 320, 320) for c in proc_tb.detect_calls)
    assert len(res_tb) == 2
    # Bottom half bbox y-coordinates must be offset by +320
    assert res_tb[0].bbox[1] < 320.0
    assert res_tb[1].bbox[1] >= 320.0

    # Single Eye mode: single full-frame detection call
    se_frame = torch.zeros((3, 320, 320), dtype=torch.uint8)
    proc_se = _FakeVRProcessor(
        lambda *_a, **_k: (
            np.array([[100.0, 100.0, 200.0, 200.0, 0.9]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )
    )
    res_se = detect_and_embed_vr_faces(
        proc_se,
        se_frame,
        _base_vr_control(VR180EyeModeSelection="Single Eye"),
        deduplicate_stereo=True,
    )
    assert len(proc_se.detect_calls) == 1
    assert proc_se.detect_calls[0]["shape"] == (3, 320, 320)
    assert len(res_se) == 1
    assert res_se[0].is_left_eye is None

    # Auto crop resolution buckets
    low_geom = VRGeometry(frame_height=512, frame_width=1024, both_eyes=True)
    high_geom = VRGeometry(frame_height=2048, frame_width=4096, both_eyes=True)
    assert (
        _resolve_crop_resolution({"VR180CropResolutionSelection": "Auto"}, low_geom, 60)
        == 512
    )
    assert (
        _resolve_crop_resolution(
            {"VR180CropResolutionSelection": "Auto"}, high_geom, 100
        )
        == 1024
    )


def test_detect_and_embed_vr_faces_tiled_detection_merges_novel_face():
    frame = torch.zeros((3, 320, 640), dtype=torch.uint8)
    # Per-eye equirect detection finds nothing; tile detection finds one face on tile #1
    call_count = {"n": 0}

    def fake_detect(_img, *_args, **_kwargs):
        call_count["n"] += 1
        if call_count["n"] == 3:
            # First tile call (after 2 per-eye calls)
            return (
                np.array([[180.0, 180.0, 320.0, 320.0, 0.92]], dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                None,
            )
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )

    proc = _FakeVRProcessor(fake_detect)
    res = detect_and_embed_vr_faces(
        proc,
        frame,
        _base_vr_control(VR180TileDetectionToggle=True),
        deduplicate_stereo=True,
    )
    assert len(res) == 1
    assert call_count["n"] > 2


# ---------------------------------------------------------------------------
# 2. VR-F1: find_target_faces in VR mode
# ---------------------------------------------------------------------------


def test_find_target_faces_uses_vr_detection_when_vr_mode_enabled():
    fake_emb = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    fake_thumb = torch.full((64, 64, 3), 128, dtype=torch.uint8)
    fake_crop = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    fake_det = VRFaceDetection(
        bbox=np.array([10.0, 10.0, 100.0, 100.0], dtype=np.float32),
        kps_5=_sample_kps_5(),
        cropped_face_rgb_chw=fake_crop,
        embeddings={"Inswapper128ArcFace": fake_emb},
        theta=-90.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        score=0.95,
        cropped_thumbnail_hwc=fake_thumb,
    )

    added_cards: list[dict] = []

    def fake_add_card(_mw, face_img, emb_store, q_image, face_id):
        added_cards.append(
            {
                "shape": face_img.shape,
                "emb_store": emb_store,
                "face_id": face_id,
                "q_image_valid": not q_image.isNull(),
            }
        )

    main_window = SimpleNamespace(
        control=_base_vr_control(),
        video_processor=SimpleNamespace(
            media_path="vr_test.png",
            file_type="image",
            media_capture=None,
            processing=False,
        ),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            run_detect=MagicMock(
                side_effect=AssertionError("raw run_detect must not run in VR mode")
            ),
            findCosineDistance=lambda _a, _b: 0.0,
        ),
        target_faces={},
        parameters={},
        selected_target_face_id=None,
        _removed_target_face_embeddings=[],
    )

    with (
        patch(
            "app.ui.widgets.actions.video_control_actions.block_if_issue_scan_active",
            return_value=False,
        ),
        patch(
            "app.ui.widgets.actions.card_actions.misc_helpers.read_image_file",
            return_value=np.zeros((160, 320, 3), dtype=np.uint8),
        ),
        patch(
            "app.processors.video_utils.vr_detection.detect_and_embed_vr_faces",
            return_value=[fake_det],
        ) as mock_vr_detect,
        patch(
            "app.ui.widgets.actions.card_actions.list_view_actions.add_media_thumbnail_to_target_faces_list",
            side_effect=fake_add_card,
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.refresh_frame"
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.update_gpu_memory_progressbar"
        ),
        patch(
            "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
        ),
    ):
        card_actions.find_target_faces(main_window)

    mock_vr_detect.assert_called_once()
    assert mock_vr_detect.call_args.kwargs["deduplicate_stereo"] is True
    assert len(added_cards) == 1
    assert added_cards[0]["shape"] == (64, 64, 3)
    assert added_cards[0]["q_image_valid"] is True
    np.testing.assert_array_equal(
        added_cards[0]["emb_store"]["Inswapper128ArcFace"], fake_emb
    )


# ---------------------------------------------------------------------------
# 3. VR-F2: IssueScanner in VR mode
# ---------------------------------------------------------------------------


def test_issue_scanner_allowlist_and_vr_scan_execution():
    expected_vr_keys = {
        "VR180ModeEnableToggle",
        "VR180EyeModeSelection",
        "VRProjectionSelection",
        "VRCoverageSlider",
        "VR180TileDetectionToggle",
        "VR180MaxFOVSlider",
        "VR180CropResolutionSelection",
    }
    assert expected_vr_keys.issubset(SCAN_CONTROL_ALLOWLIST)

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
        control=_base_vr_control(),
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

    # VR scanning is no longer blocked
    assert scanner.get_issue_scan_unavailable_reason(_base_vr_control()) is None

    # Frame 0: target face found; Frame 1: only non-matching face found -> Frame 1 flagged
    det_match = VRFaceDetection(
        bbox=np.array([10.0, 10.0, 80.0, 80.0], dtype=np.float32),
        kps_5=_sample_kps_5(),
        cropped_face_rgb_chw=torch.zeros((3, 64, 64), dtype=torch.uint8),
        embeddings={"Inswapper128ArcFace": target_emb},
    )
    det_miss = VRFaceDetection(
        bbox=np.array([10.0, 10.0, 80.0, 80.0], dtype=np.float32),
        kps_5=_sample_kps_5(),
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
            base_control=_base_vr_control(),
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


# ---------------------------------------------------------------------------
# 4. VR-F5: SequentialDetector.smooth_vr_crop_landmarks
# ---------------------------------------------------------------------------


def test_sequential_detector_smooth_vr_crop_landmarks_ema_and_reset():
    mw = SimpleNamespace(
        function_worker=SimpleNamespace(reset_face_tracker=lambda: None)
    )
    det = SequentialDetector(mw)

    kps_1 = np.full((5, 2), 100.0, dtype=np.float32)
    kps_2 = np.full((5, 2), 200.0, dtype=np.float32)

    out_1 = det.smooth_vr_crop_landmarks("L", -90.0, 5.0, kps_1, alpha=0.25)
    np.testing.assert_allclose(out_1, kps_1)

    # Within max_ang_dist=10.0 -> EMA: 0.25 * 200 + 0.75 * 100 = 125
    out_2 = det.smooth_vr_crop_landmarks("L", -88.0, 6.0, kps_2, alpha=0.25)
    np.testing.assert_allclose(out_2, np.full((5, 2), 125.0, dtype=np.float32))

    # Different eye_key ("R") does not blend with "L"
    out_r = det.smooth_vr_crop_landmarks("R", -88.0, 6.0, kps_2, alpha=0.25)
    np.testing.assert_allclose(out_r, kps_2)

    # Different landmark shape (203, 2) does not collide with (5, 2) on same eye
    kps_203 = np.full((203, 2), 50.0, dtype=np.float32)
    out_203 = det.smooth_vr_crop_landmarks("L", -88.0, 6.0, kps_203, alpha=0.5)
    np.testing.assert_allclose(out_203, kps_203)

    # Distant face (> max_ang_dist) starts a new track without blending
    out_far = det.smooth_vr_crop_landmarks(
        "L", -40.0, 30.0, kps_2, alpha=0.25, max_ang_dist=10.0
    )
    np.testing.assert_allclose(out_far, kps_2)

    # Invalid (all-zero or NaN) landmarks pass through untouched
    zeros = np.zeros((5, 2), dtype=np.float32)
    np.testing.assert_array_equal(
        det.smooth_vr_crop_landmarks("L", -88.0, 6.0, zeros, alpha=0.5), zeros
    )
    nan_kps = np.full((5, 2), np.nan, dtype=np.float32)
    assert np.isnan(
        det.smooth_vr_crop_landmarks("L", -88.0, 6.0, nan_kps, alpha=0.5)
    ).all()

    # reset_state() clears VR EMA tracks
    assert len(det._vr_kps_ema) > 0
    det.reset_state()
    assert det._vr_kps_ema == {}


def test_sequential_detector_smooth_vr_crop_landmarks_thread_safe():
    mw = SimpleNamespace(
        function_worker=SimpleNamespace(reset_face_tracker=lambda: None)
    )
    det = SequentialDetector(mw)
    errors: list[Exception] = []

    def _worker(eye: str):
        try:
            for i in range(50):
                kps = np.full((5, 2), float(100 + i), dtype=np.float32)
                res = det.smooth_vr_crop_landmarks(eye, -90.0, 0.0, kps, alpha=0.3)
                assert res.shape == (5, 2)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(e,)) for e in ("L", "R", "L", "R")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []


# ---------------------------------------------------------------------------
# 5. VR-F4a / VR-Q3 / VR-F4b: Settings layout & handle_vr_mode_toggle_change
# ---------------------------------------------------------------------------


def test_vr_settings_layout_levels_options_and_exec_function():
    swap = SETTINGS_LAYOUT_DATA["Swap settings"]

    toggle = swap["VR180ModeEnableToggle"]
    assert toggle["level"] == 1
    assert toggle["exec_function"] is control_actions.handle_vr_mode_toggle_change

    vr_children = (
        "VR180EyeModeSelection",
        "VRProjectionSelection",
        "VRCoverageSlider",
        "VR180TileDetectionToggle",
        "VR180MaxFOVSlider",
        "VR180CropResolutionSelection",
    )
    for key in vr_children:
        assert swap[key]["level"] == 2, f"{key} must have level=2"
        assert swap[key]["parentToggle"] == "VR180ModeEnableToggle"

    assert swap["VR180EyeModeSelection"]["options"] == [
        "Both Eyes",
        "Both Eyes (TB)",
        "Single Eye",
    ]
    assert swap["VR180EyeModeSelection"]["default"] == "Both Eyes"

    assert swap["VR180CropResolutionSelection"]["options"] == [
        "Auto",
        "512",
        "768",
        "1024",
    ]
    assert swap["VR180CropResolutionSelection"]["default"] == "512"


def test_handle_vr_mode_toggle_change_resets_state_and_refreshes_scan_buttons():
    seq_reset = MagicMock()
    tracker_reset = MagicMock()
    main_window = SimpleNamespace(
        control={"VR180ModeEnableToggle": False},
        video_processor=SimpleNamespace(
            sequential_detector=SimpleNamespace(reset_state=seq_reset)
        ),
        function_worker=SimpleNamespace(reset_face_tracker=tracker_reset),
    )

    with patch(
        "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
    ) as mock_update_scan:
        control_actions.handle_vr_mode_toggle_change(main_window, True)

    assert main_window.control["VR180ModeEnableToggle"] is True
    seq_reset.assert_called_once()
    tracker_reset.assert_called_once()
    mock_update_scan.assert_called_once_with(main_window)
