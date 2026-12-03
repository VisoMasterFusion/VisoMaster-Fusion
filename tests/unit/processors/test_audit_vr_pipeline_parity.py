"""Regression tests for VR Frame Worker, Pipeline Parity & Stereo Eye Consistency audit fixes.

Covers:
- VR-C2: 203-landmark crash guards in frame_edits.py & 203-pt extraction in frame_worker_vr.py
- VR-C3: ForceSwapToggle no longer swaps unmatched bystanders in VR
- VR-C4: AlphaFace FaceScaleAmountSlider paste-back scaling in VR
- VR-C5: No duplicate BordermaskEnableToggle multiplication in VR
- VR-C6: frame_worker.py VR180ModeEnableToggle typo, Single-Eye bypass_bytetrack=True,
         dead VR tracking state removed, state_lock snapshot, min-face eligibility gate
- VR-C7: _project_crop_bbox_to_frame eye-bounds clipping & 360° seam wrap-around
- VR-Q1/Q2: persp_alpha_mask passed to stitch_single_perspective, .round_() before .byte(),
            e2p_instance._img_float cleared after Phase 1
- VR-Q3: "Auto" crop resolution per-face sizing & high-latitude pole multi-angle detection
- VR-Q4: Stereoscopic L/R eye pairing (12° disparity mirror, shared target match,
         single Auto-Mouth EMA tick per pair, shared _color_stats_ema snapshot)
- VR-F3a-f: MaskShowSelection, FaceDetailer, YawNet + Ring, SwapOnlyBestMatch,
            ShowLandmarks + AutoMouthShowDebugOutline, Compare View early-return,
            and optional VR temporal KPS EMA smoothing.
"""

from __future__ import annotations

import inspect
import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.helpers.miscellaneous import ParametersDict
from app.helpers.vr_geometry import VRGeometry
from app.processors.workers import frame_worker_vr as vr_module
from app.processors.workers.frame_worker import FrameWorker
from app.processors.workers.frame_worker_vr import VRProcessor

CPU = torch.device("cpu")


def _base_control(**overrides) -> dict:
    ctrl = {
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 10,
        "DetectorScoreSlider": 50,
        "LandmarkDetectModelSelection": "68",
        "LandmarkDetectScoreSlider": 50,
        "LandmarkMeanEyesToggle": False,
        "LandmarkDetectToggle": True,
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "VR180EyeModeSelection": "Both Eyes",
        "VR180CropResolutionSelection": "512",
        "VR180MaxFOVSlider": 120,
        "ForceSwapToggle": True,
        "SwapOnlyBestMatchEnableToggle": False,
        "ShowAllDetectedFacesBBoxToggle": False,
        "ShowByteTrackBBoxToggle": False,
        "ShowLandmarksEnableToggle": False,
        "YawNetEnableToggle": False,
        "ShowYawNetRingToggle": False,
        "FaceDetailerEnableToggle": False,
        "KPSSmoothingEnableToggle": False,
        "swap_enabled": True,
        "edit_enabled": False,
    }
    ctrl.update(overrides)
    return ctrl


def _base_params(**overrides) -> ParametersDict:
    d = {
        "SwapModelSelection": "Inswapper128",
        "DFMModelSelection": "",
        "FaceAdjEnableToggle": False,
        "FaceScaleAmountSlider": 0,
        "BordermaskEnableToggle": False,
        "FaceExpressionEnableBothToggle": False,
        "AutoMouthExpressionEnableToggle": False,
        "FaceEditorEnableToggle": False,
        "FaceMakeupEnableToggle": False,
        "HairMakeupEnableToggle": False,
        "EyeBrowsMakeupEnableToggle": False,
        "LipsMakeupEnableToggle": False,
        "LandmarksPositionAdjEnableToggle": False,
        "FaceReagingEnableToggle": False,
        "SimilarityThresholdSlider": 50,
    }
    d.update(overrides)
    return ParametersDict(d, d)


def _make_target_button(face_id: int = 1, has_input: bool = True) -> MagicMock:
    tb = MagicMock()
    tb.face_id = face_id
    emb = np.ones(512, dtype=np.float32) * float(face_id)
    tb.assigned_input_embedding = {"Inswapper128ArcFace": emb} if has_input else {}
    tb.aged_input_embedding = {}
    tb.assigned_input_faces = (
        {1: {"kps_5": np.zeros((5, 2), dtype=np.float32)}} if has_input else {}
    )
    tb.assigned_merged_embeddings = {}
    tb.assigned_kv_map = None
    tb.aged_kv_map = None
    tb.get_embedding.return_value = emb
    return tb


def _make_worker() -> MagicMock:
    worker = MagicMock()
    worker.lock = threading.Lock()
    worker._MIN_FACE_PIXELS = 20
    worker.is_view_face_compare = False
    worker.is_view_face_mask = False
    worker.is_single_frame = False
    worker.frame_number = 0
    worker.models_processor = MagicMock()
    worker.models_processor.device = CPU
    worker.models_processor.model_lock = threading.Lock()
    worker.models_processor.face_detailer = None
    worker.video_processor = MagicMock()
    worker.video_processor.state_lock = threading.Lock()
    worker.video_processor.sequential_detector = None
    worker.main_window = MagicMock()
    worker.main_window.target_faces = {1: _make_target_button(1)}
    worker.main_window.default_parameters = _base_params()
    worker.function_worker = MagicMock()
    worker.function_worker.get_arcface_model.return_value = "Inswapper128ArcFace"
    worker.function_worker.run_recognize_direct.return_value = (
        np.ones(512, dtype=np.float32),
        None,
    )
    worker.function_worker.run_detect_head_bboxes.return_value = []
    worker.function_worker.estimate_head_yaw.return_value = None
    worker.t512 = MagicMock(side_effect=lambda x: x)
    worker.t512_mask = MagicMock(side_effect=lambda x: x)
    worker.get_border_mask.return_value = (torch.ones((1, 512, 512)), None)
    worker._apply_auto_mouth.side_effect = lambda params, *a, **kw: params

    class _IdentityTform:
        params = np.eye(3, dtype=np.float32)

    worker.get_face_similarity_tform.return_value = _IdentityTform()
    worker.swap_core.return_value = (
        torch.full((3, 512, 512), 200.0, dtype=torch.float32),
        torch.ones((1, 512, 512), dtype=torch.float32),
        None,
    )
    return worker


# ---------------------------------------------------------------------------
# VR-C6 (typo): frame_worker.py checks VR180ModeEnableToggle
# ---------------------------------------------------------------------------


def test_vr_c6_frame_worker_uses_vr180_mode_enable_toggle():
    src = inspect.getsource(FrameWorker.process_and_emit_task)
    assert '"VR180ModeEnableToggle"' in src
    assert '"ModeEnableToggle"' not in src


# ---------------------------------------------------------------------------
# VR-C2: 203-landmark crash guards in frame_edits.py & extraction in VR
# ---------------------------------------------------------------------------


def test_vr_c2_frame_edits_guards_non_203_driving_kps():
    from app.processors.frame_edits import FrameEdits

    fe = FrameEdits.__new__(FrameEdits)
    fe.function_worker = MagicMock()
    # Fallback detection returns empty → should safely return target without crashing
    fe.function_worker.run_detect_landmark.return_value = (
        np.empty((0, 2)),
        np.empty((0, 2)),
        None,
    )
    fe.interpolation_expression_faceeditor_back = None
    fe.t256_face = MagicMock()

    driving = torch.zeros((3, 512, 512), dtype=torch.uint8)
    target = torch.full((3, 512, 512), 42, dtype=torch.uint8)
    # 68-pt landmarks (NOT 203) must NOT be accepted directly into calc_eye_close_ratio
    non_203_kps = np.ones((68, 2), dtype=np.float32) * 100.0

    out = fe.apply_face_expression_restorer(
        driving,
        target,
        parameters={"FaceExpressionModeSelection": "Advanced"},
        control={"VR180ModeEnableToggle": True},
        driving_kps=non_203_kps,
    )
    assert out is target
    fe.function_worker.run_detect_landmark.assert_called_once()
    assert (
        fe.function_worker.run_detect_landmark.call_args.kwargs["detect_mode"] == "203"
    )


def test_vr_c2_vr_extracts_kps_203_when_expression_restorer_active():
    worker = _make_worker()
    vr = VRProcessor(worker)
    kps_203 = np.ones((203, 2), dtype=np.float32) * 256.0
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        kps_203,
        None,
    )
    crop = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0
    kps_68 = np.ones((68, 2), dtype=np.float32) * 256.0

    vr._process_single_vr_perspective_crop_multi(
        crop,
        _make_target_button(1),
        _base_params(FaceExpressionEnableBothToggle=True),
        _base_control(),
        kps_5_on_crop_param=kps_5,
        kps_all_on_crop_param=kps_68,
        swap_button_is_checked_global=True,
        edit_button_is_checked_global=False,
    )

    worker.function_worker.run_detect_landmark.assert_called_once()
    assert (
        worker.function_worker.run_detect_landmark.call_args.kwargs["detect_mode"]
        == "203"
    )
    assert worker.swap_core.call_args.kwargs["kps_203"] is kps_203


# ---------------------------------------------------------------------------
# VR-C3: ForceSwapToggle must NOT swap unmatched bystanders
# ---------------------------------------------------------------------------


def test_vr_c3_force_swap_does_not_swap_unmatched_bystander():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # 1 face detected in Single Eye mode, but _find_best_target_match returns None
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        np.ones((68, 2), dtype=np.float32) * 256.0,
        None,
    )
    worker._find_best_target_match.return_value = (None, None, 0.0)

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=torch.zeros(1))

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(VR180EyeModeSelection="Single Eye", ForceSwapToggle=True)

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter") as mock_pc_cls,
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    worker.swap_core.assert_not_called()
    mock_pc_cls.assert_not_called()


# ---------------------------------------------------------------------------
# VR-C4: AlphaFace FaceScaleAmountSlider paste-back scaling in VR
# ---------------------------------------------------------------------------


def test_vr_c4_alphaface_scale_matrix_applied_before_pasting():
    worker = _make_worker()
    vr = VRProcessor(worker)
    crop = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0

    captured_tforms = []
    real_get_grid = vr_module.get_grid_for_pasting

    def _spy_get_grid(tform, *args, **kwargs):
        captured_tforms.append(tform.params.copy())
        return real_get_grid(tform, *args, **kwargs)

    with patch.object(vr_module, "get_grid_for_pasting", side_effect=_spy_get_grid):
        vr._process_single_vr_perspective_crop_multi(
            crop,
            _make_target_button(1),
            _base_params(
                SwapModelSelection="AlphaFace",
                FaceAdjEnableToggle=True,
                FaceScaleAmountSlider=50,  # scale = 1.5 -> inv_scale = 2/3
            ),
            _base_control(),
            kps_5_on_crop_param=kps_5,
            kps_all_on_crop_param=None,
            swap_button_is_checked_global=True,
            edit_button_is_checked_global=False,
        )

    assert len(captured_tforms) == 1
    M = captured_tforms[0]
    expected_inv = 1.0 / 1.5
    assert np.isclose(M[0, 0], expected_inv, atol=1e-5)
    assert np.isclose(M[1, 1], expected_inv, atol=1e-5)
    assert np.isclose(M[0, 2], 256.0 * (1.0 - expected_inv), atol=1e-4)
    assert np.isclose(M[1, 2], 256.0 * (1.0 - expected_inv), atol=1e-4)


# ---------------------------------------------------------------------------
# VR-C5: No duplicate BordermaskEnableToggle multiplication
# ---------------------------------------------------------------------------


def test_vr_c5_no_duplicate_border_mask_multiplication():
    worker = _make_worker()
    vr = VRProcessor(worker)
    crop = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0

    vr._process_single_vr_perspective_crop_multi(
        crop,
        _make_target_button(1),
        _base_params(BordermaskEnableToggle=True),
        _base_control(),
        kps_5_on_crop_param=kps_5,
        kps_all_on_crop_param=None,
        swap_button_is_checked_global=True,
        edit_button_is_checked_global=False,
    )

    # swap_core already multiplied border_mask — VR must NOT call get_border_mask again
    worker.get_border_mask.assert_not_called()


# ---------------------------------------------------------------------------
# VR-C6: Single-Eye bypass_bytetrack=True, dead state removed, state_lock, min-face gate
# ---------------------------------------------------------------------------


def test_vr_c6_single_eye_bypass_bytetrack_and_no_dead_state():
    worker = _make_worker()
    vr = VRProcessor(worker)
    assert not hasattr(vr, "last_detected_faces_vr")
    assert not hasattr(vr, "last_processed_frame_number_vr")

    # Track whether video_processor.state_lock was entered
    lock_entered = {"count": 0}

    class _CountingLock:
        def __enter__(self):
            lock_entered["count"] += 1

        def __exit__(self, *args):
            pass

    worker.video_processor.state_lock = _CountingLock()
    # Return a tiny 10x10 bbox (below _MIN_FACE_PIXELS=20) to verify eligibility gate
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 110.0, 110.0, 0.9]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        np.ones((68, 2), dtype=np.float32) * 256.0,
        None,
    )

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=torch.zeros(1))

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(VR180EyeModeSelection="Single Eye")

    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    assert lock_entered["count"] == 1
    assert (
        worker.function_worker.run_detect.call_args.kwargs["bypass_bytetrack"] is True
    )
    # Tiny face rejected before recognition
    worker.function_worker.run_recognize_direct.assert_not_called()


# ---------------------------------------------------------------------------
# VR-C7: _project_crop_bbox_to_frame eye-bounds clipping & 360° wrap-around
# ---------------------------------------------------------------------------


def test_vr_c7_project_crop_bbox_clips_to_eye_bounds():
    # SBS 2:1 frame: left eye x in [0, 359], right eye x in [360, 719]
    geom = VRGeometry(
        frame_height=360, frame_width=720, both_eyes=True, coverage_deg=180.0
    )
    # Near the right edge of the left eye (theta ≈ -5°) with wide crop
    bbox = VRProcessor._project_crop_bbox_to_frame(
        np.array([100.0, 100.0, 500.0, 400.0], dtype=np.float32),
        theta=-5.0,
        phi=0.0,
        fov=90.0,
        crop_size=512,
        geometry=geom,
        is_left_eye=True,
    )
    assert bbox is not None
    x_lo, x_hi = geom.eye_x_bounds(True)
    assert bbox[0] >= x_lo
    assert bbox[2] <= x_hi  # Must never bleed into right eye (>= 360)


def test_vr_c7_project_crop_bbox_handles_360_wrap_around():
    # Full 360° single-eye equirectangular where ±180° wraps across x=0 and x=719
    geom = VRGeometry(
        frame_height=360, frame_width=720, both_eyes=False, coverage_deg=360.0
    )
    bbox = VRProcessor._project_crop_bbox_to_frame(
        np.array([200.0, 200.0, 312.0, 312.0], dtype=np.float32),
        theta=178.0,
        phi=0.0,
        fov=60.0,
        crop_size=512,
        geometry=geom,
        is_left_eye=None,
    )
    assert bbox is not None
    # Unwrapped bbox must stay compact near the seam, NOT span > half the frame width
    assert (bbox[2] - bbox[0]) < (geom.frame_width * 0.25)


# ---------------------------------------------------------------------------
# VR-Q1 + VR-Q2: persp_alpha_mask to stitch, .round_(), _img_float clear
# ---------------------------------------------------------------------------


def test_vr_q1_q2_persp_alpha_mask_round_and_img_float_clear():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # Fractional swap output 127.6 with mask=1.0 should round to 128 (not truncate to 127)
    worker.swap_core.return_value = (
        torch.full((3, 512, 512), 127.6, dtype=torch.float32),
        torch.ones((1, 512, 512), dtype=torch.float32),
        None,
    )

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=torch.ones((3, 10, 10)))

    img_float_during_swap = {}

    def _spy_swap_core(*args, **kwargs):
        img_float_during_swap["val"] = mock_ec.e2p_instance._img_float
        return (
            torch.full((3, 512, 512), 127.6, dtype=torch.float32),
            torch.ones((1, 512, 512), dtype=torch.float32),
            None,
        )

    worker.swap_core.side_effect = _spy_swap_core
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        np.ones((68, 2), dtype=np.float32) * 256.0,
        None,
    )
    worker._find_best_target_match.return_value = (
        _make_target_button(1),
        _base_params(),
        0.9,
    )

    mock_pc = MagicMock()
    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(VR180EyeModeSelection="Single Eye")

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # VR-Q2: _img_float cleared BEFORE swap_core ran
    assert img_float_during_swap["val"] is None
    # VR-Q1: persp_alpha_mask passed to stitch_single_perspective
    mock_pc.stitch_single_perspective.assert_called_once()
    stitch_kw = mock_pc.stitch_single_perspective.call_args.kwargs
    assert "persp_alpha_mask" in stitch_kw
    assert stitch_kw["persp_alpha_mask"].shape == (1, 512, 512)
    # VR-Q2: 127.6 rounded to 128
    assert (
        int(stitch_kw["processed_crop_torch_cxhxw_rgb_uint8"][0, 256, 256].item())
        == 128
    )


# ---------------------------------------------------------------------------
# VR-Q3: "Auto" crop resolution & high-latitude pole rotation angles
# ---------------------------------------------------------------------------


def test_vr_q3_auto_crop_resolution_computes_per_face_size():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # 8K SBS frame: eye_pixel_span ≈ 3839.5 for 180° -> deg_per_px ≈ 0.0469
    # A ~40° FOV crop -> 40 / 0.0469 ≈ 853 -> quantized to multiple of 64 -> 832 (or 896)
    worker.function_worker.run_detect.return_value = (
        np.array([[1000.0, 1000.0, 1600.0, 1600.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        [],
        None,
    )
    worker._find_best_target_match.return_value = (None, None, 0.0)

    requested_sizes = []
    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)

    def _fake_get_crop(fov, theta, phi, h, w, is_left_eye=None):
        requested_sizes.append((h, w))
        return torch.zeros((3, h, w), dtype=torch.uint8)

    mock_ec.get_perspective_crop.side_effect = _fake_get_crop
    mock_ec.e2p_instance = MagicMock(_img_float=None)

    equirect = torch.zeros((3, 3840, 7680), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye",
        VR180CropResolutionSelection="Auto",
    )

    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    assert len(requested_sizes) == 1
    h, w = requested_sizes[0]
    assert h == w
    assert 512 <= h <= 1024
    assert h % 64 == 0


def test_vr_q3_high_latitude_tiles_use_multi_angle_when_auto_rotation_enabled():
    worker = _make_worker()
    vr = VRProcessor(worker)

    seen_calls = []

    def _fake_run_detect(tile_crop, *args, **kwargs):
        seen_calls.append(kwargs.get("rotation_angles"))
        return np.empty((0, 5), dtype=np.float32), None, None

    worker.function_worker.run_detect.side_effect = _fake_run_detect

    mock_ec = MagicMock()
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )

    geom = MagicMock(spec=VRGeometry)
    geom.tile_grid.return_value = [(0.0, 0.0), (0.0, 75.0), (0.0, -70.0)]
    geom.eye_of_theta.return_value = None

    ctrl = _base_control(AutoRotationToggle=True)
    vr._detect_faces_vr_tiled(mock_ec, ctrl, geom, 512)

    assert seen_calls == [[0], [0, 90, 180, 270], [0, 90, 180, 270]]


# ---------------------------------------------------------------------------
# VR-Q4: Stereoscopic L/R Pairing, 12° Landmark Mirror, 1 Auto-Mouth tick, Color EMA
# ---------------------------------------------------------------------------


def test_vr_q4_stereo_pairing_shares_target_and_ticks_auto_mouth_once():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # Both Eyes 720x360: Left eye x in [0, 360), Right eye x in [360, 720)
    # Left face at x=[120, 200] (theta=-90°, phi=0°), Right face at x=[496, 576] (theta=+98°, phi=0.5°)
    # Notice 8° horizontal stereo disparity (< 12°), 0.5° vertical (< 2°)!
    left_bbox = np.array([[120.0, 140.0, 200.0, 220.0, 0.95]], dtype=np.float32)
    # Right detection is in right-half local coords [136, 140, 216, 220] -> offset +360 = [496, 576]
    right_bbox = np.array([[136.0, 140.0, 216.0, 220.0, 0.95]], dtype=np.float32)
    worker.function_worker.run_detect.side_effect = [
        (left_bbox, None, None),
        (right_bbox, None, None),
    ]

    # Landmark detection succeeds on Left, fails on Right (even on retry) -> tests 12° VR-LANDMARK-MIRROR!
    kps5_left = np.ones((5, 2), dtype=np.float32) * 256.0
    worker.function_worker.run_detect_landmark.side_effect = [
        (kps5_left, np.ones((68, 2), dtype=np.float32) * 256.0, None),  # Left Phase 1
        ([], [], None),  # Right Phase 1 (fails)
        (
            [],
            [],
            None,
        ),  # Right retry (fails -> mirrored from Left across 8° disparity!)
        (kps5_left, np.ones((203, 2), dtype=np.float32) * 256.0, None),  # 203-pt for L
        (kps5_left, np.ones((203, 2), dtype=np.float32) * 256.0, None),  # 203-pt for R
    ]

    target_1 = _make_target_button(1)
    auto_mouth_params = _base_params(AutoMouthExpressionEnableToggle=True)
    # Left matches target_1, Right returns None -> pairing must share target_1 to Right!
    worker._find_best_target_match.side_effect = [
        (target_1, auto_mouth_params, 0.85),
        (None, None, 0.20),
    ]

    # Pipeline mouth detector returns 0.3 for L and 0.8 for R -> pair must pass max (0.8) once!
    worker.pipeline_processor = MagicMock()
    worker.pipeline_processor._detect_mouth_action_score.side_effect = [0.3, 0.8]
    auto_mouth_calls = []

    def _spy_auto_mouth(params, tb, **kwargs):
        auto_mouth_calls.append(kwargs)
        p = dict(params)
        p["_mouth_applied"] = True
        return p

    worker._apply_auto_mouth.side_effect = _spy_auto_mouth

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.side_effect = [(-90.0, 0.0), (98.0, 0.5)]
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=None)

    mock_pc = MagicMock()
    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(VR180EyeModeSelection="Both Eyes")

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # Both eyes swapped (no one-eye-only swap!)
    assert worker.swap_core.call_count == 2
    # _apply_auto_mouth ticked ONCE with max score 0.8
    assert len(auto_mouth_calls) == 1
    assert auto_mouth_calls[0]["use_precomputed_ratio"] is True
    assert auto_mouth_calls[0]["precomputed_ratio"] == pytest.approx(0.8)
    # Second eye has _vr_reuse_color_stats_ema=True so L/R share identical color EMA stats
    p0 = worker.swap_core.call_args_list[0].kwargs["parameters"]
    p1 = worker.swap_core.call_args_list[1].kwargs["parameters"]
    assert p0.get("_vr_reuse_color_stats_ema", False) is False
    assert p1.get("_vr_reuse_color_stats_ema", False) is True


# ---------------------------------------------------------------------------
# VR-F3b/c/d/e/f: FaceDetailer, YawNet, SwapOnlyBestMatch, Landmarks, Compare early-return
# ---------------------------------------------------------------------------


def test_vr_f3b_f3c_f3e_detailer_yawnet_and_landmarks_on_crop():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # Setup FaceDetailer mock
    detailed_tensor = torch.full((3, 512, 512), 77, dtype=torch.uint8)
    worker.models_processor.face_detailer = MagicMock()
    worker.models_processor.face_detailer.apply.return_value = detailed_tensor

    # Setup YawNet mock
    worker.function_worker.estimate_head_yaw.return_value = (45.0, 0.9)

    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.array(
            [[200, 200], [300, 200], [250, 250], [210, 310], [290, 310]],
            dtype=np.float32,
        ),
        [],
        None,
    )
    worker._find_best_target_match.return_value = (
        _make_target_button(1),
        _base_params(),
        0.9,
    )

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=None)
    mock_pc = MagicMock()

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye",
        FaceDetailerEnableToggle=True,
        YawNetEnableToggle=True,
        ShowYawNetRingToggle=True,
        ShowLandmarksEnableToggle=True,
    )

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
        patch.object(
            vr_module, "paint_landmarks_on_image", side_effect=lambda img, lm: img
        ) as mock_paint_lm,
        patch.object(
            vr_module, "draw_head_yaw_ring_on_faces", side_effect=lambda img, d: img
        ) as mock_draw_yaw,
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # VR-F3b: FaceDetailer called
    worker.models_processor.face_detailer.apply.assert_called_once()
    # VR-F3c: yawnet_deg passed to swap_core & ring drawn
    assert worker.swap_core.call_args.kwargs["yawnet_deg"] == pytest.approx(45.0)
    mock_draw_yaw.assert_called_once()
    # VR-F3e: landmarks drawn on perspective crop
    mock_paint_lm.assert_called_once()


def test_vr_f3d_swap_only_best_match_keeps_single_best_pair():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # Two people detected in Single Eye mode, both match target_1 (scores 0.65 and 0.92)
    worker.function_worker.run_detect.return_value = (
        np.array(
            [
                [50.0, 100.0, 150.0, 200.0, 0.95],
                [400.0, 100.0, 500.0, 200.0, 0.95],
            ],
            dtype=np.float32,
        ),
        None,
        None,
    )
    kps5 = np.ones((5, 2), dtype=np.float32) * 256.0
    worker.function_worker.run_detect_landmark.return_value = (kps5, [], None)

    t1 = _make_target_button(1)
    worker._find_best_target_match.side_effect = [
        (t1, _base_params(), 0.65),
        (t1, _base_params(), 0.92),
    ]

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.side_effect = [(-60.0, 0.0), (60.0, 0.0)]
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=None)
    mock_pc = MagicMock()

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye",
        SwapOnlyBestMatchEnableToggle=True,
    )

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # Only the best match (theta=+60.0, score=0.92) was swapped and stitched
    assert worker.swap_core.call_count == 1
    assert mock_pc.stitch_single_perspective.call_count == 1
    assert mock_pc.stitch_single_perspective.call_args.kwargs["theta"] == pytest.approx(
        60.0
    )


def test_vr_f3f_compare_view_renders_unmatched_crops_when_zero_matched():
    worker = _make_worker()
    worker.is_view_face_compare = True
    vr = VRProcessor(worker)

    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        [],
        None,
    )
    worker._find_best_target_match.return_value = (None, None, 0.0)

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.return_value = torch.full(
        (3, 512, 512), 55, dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=None)

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(VR180EyeModeSelection="Single Eye")

    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        out = vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # Compare strip of 1 unmatched 512x512 crop side-by-side -> (3, 512, 1024), NOT raw equirect (3, 360, 720)
    assert out.shape == (3, 512, 1024)


def test_vr_f3a_f3e_pipeline_perspective_crop_mask_selection_and_debug_outline():
    from app.processors.workers.frame_worker_pipeline import PipelineProcessor

    src = inspect.getsource(PipelineProcessor.swap_core)
    assert 'parameters.get("AutoMouthShowDebugOutlineToggle", False)' in src
    assert 'parameters.get("MaskShowSelection", "swap_mask")' in src
    assert 'parameters.get("_vr_reuse_color_stats_ema", False)' in src


def test_vr_optional_kps_ema_smoothing_called_when_available():
    worker = _make_worker()
    vr = VRProcessor(worker)

    smoothed_kps = np.ones((5, 2), dtype=np.float32) * 200.0
    seq_det = MagicMock()
    seq_det.smooth_vr_crop_landmarks.return_value = (smoothed_kps, None)
    worker.video_processor.sequential_detector = seq_det

    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.ones((5, 2), dtype=np.float32) * 256.0,
        [],
        None,
    )
    worker._find_best_target_match.return_value = (None, None, 0.0)

    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    mock_ec.e2p_instance = MagicMock(_img_float=None)

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye",
        KPSSmoothingEnableToggle=True,
    )

    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    seq_det.smooth_vr_crop_landmarks.assert_called_once()
    # Recognition received the smoothed landmarks
    rec_kps = worker.function_worker.run_recognize_direct.call_args.args[1]
    assert np.allclose(rec_kps, smoothed_kps)


# ---------------------------------------------------------------------------
# VR masking regressions: single-pass feathering (no alpha^2), VR-F3a isolation,
# and FaceEditor/FaceMakeup/FaceDetailer non-clipping
# ---------------------------------------------------------------------------


def test_vr_q1_feathered_mask_not_double_blended_in_p2e_stitch():
    from app.helpers.vr_utils import PerspectiveConverter

    worker = _make_worker()
    vr = VRProcessor(worker)

    # Circular feathered mask: 1.0 in core (r <= 0.15), 0.5 in feather band (0.15 < r <= 0.30), 0.0 outside
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 512),
        torch.linspace(-1.0, 1.0, 512),
        indexing="ij",
    )
    rr = torch.sqrt(xx**2 + yy**2)
    feathered_mask = torch.where(
        rr <= 0.15,
        torch.ones_like(rr),
        torch.where(rr <= 0.30, torch.full_like(rr, 0.5), torch.zeros_like(rr)),
    ).unsqueeze(0)

    worker.swap_core.return_value = (
        torch.full((3, 512, 512), 200.0, dtype=torch.float32),
        feathered_mask,
        None,
    )

    crop = torch.full((3, 512, 512), 40, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0
    processed_crop, _, stitch_alpha = vr._process_single_vr_perspective_crop_multi(
        crop,
        _make_target_button(1),
        _base_params(),
        _base_control(),
        kps_5_on_crop_param=kps_5,
        kps_all_on_crop_param=kps_5,
        swap_button_is_checked_global=True,
        edit_button_is_checked_global=False,
    )

    assert stitch_alpha is not None and stitch_alpha.shape == (1, 512, 512)
    # In crop space: center is 200, middle of 0.5 feather ring (x=312 -> r≈0.219) is 120
    assert int(processed_crop[0, 256, 256].item()) == 200
    assert 118 <= int(processed_crop[0, 256, 312].item()) <= 122
    # Support mask is strictly 1.0 over core + feather band, and 0.0 well outside
    assert float(stitch_alpha[0, 256, 256].item()) == pytest.approx(1.0)
    assert float(stitch_alpha[0, 256, 312].item()) == pytest.approx(1.0)
    assert float(stitch_alpha[0, 10, 10].item()) == pytest.approx(0.0)

    # Stitch back onto an equirectangular frame (360x720, 2 px/deg per eye)
    h, w = 360, 720
    geom = VRGeometry(frame_height=h, frame_width=w)
    target = torch.full((3, h, w), 40, dtype=torch.uint8)
    # Add high-frequency checkerboard in far background outside the face mask
    gy, gx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    checker = (((gy + gx) % 2) * 200 + 20).to(torch.uint8)
    target[:, :80, :80] = checker[:80, :80].unsqueeze(0).repeat(3, 1, 1)
    target[:, :, 360:] = checker[:, 360:].unsqueeze(0).repeat(3, 1, 1)
    original = target.clone()

    pc = PerspectiveConverter(target, CPU, geometry=geom)
    pc.stitch_single_perspective(
        target,
        processed_crop,
        theta=-90.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        persp_alpha_mask=stitch_alpha,
    )

    # Center of left eye (y=180, x=180) is ~200
    assert int(target[0, 180, 180].item()) >= 195
    # Midpoint of 0.5 feather band (y=180, x=195 -> ~7.5° -> r≈0.228) must stay ~120
    # (0.5 * 200 + 0.5 * 40), NOT ~80 (which alpha^2 = 0.25 would produce)
    feather_val = int(target[0, 180, 195].item())
    assert 114 <= feather_val <= 126, f"Expected ~120 (single-pass alpha), got {feather_val}"
    # Far background & right eye remain bit-identical
    assert torch.equal(target[:, :80, :80], original[:, :80, :80])
    assert torch.equal(target[:, :, 360:], original[:, :, 360:])


def test_vr_f3a_diagnostic_mask_does_not_corrupt_paste_back():
    from app.processors.workers.frame_worker_pipeline import PipelineProcessor

    worker = _make_worker()
    worker.is_view_face_mask = True
    vr = VRProcessor(worker)

    real_swap_mask = torch.zeros((1, 512, 512), dtype=torch.float32)
    real_swap_mask[:, 192:320, 192:320] = 1.0
    texture_diag_mask = torch.full((1, 512, 512), 0.25, dtype=torch.float32)

    worker.swap_core.return_value = (
        torch.full((3, 512, 512), 200.0, dtype=torch.float32),
        real_swap_mask,
        texture_diag_mask,
    )

    crop = torch.full((3, 512, 512), 40, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0
    processed_crop, vr_mask_for_compare, _ = (
        vr._process_single_vr_perspective_crop_multi(
            crop,
            _make_target_button(1),
            _base_params(MaskShowSelection="texture"),
            _base_control(),
            kps_5_on_crop_param=kps_5,
            kps_all_on_crop_param=kps_5,
            swap_button_is_checked_global=True,
            edit_button_is_checked_global=False,
        )
    )

    # Paste-back used real_swap_mask (center=200, corner=40), NOT texture_diag_mask (0.25 -> 80)
    assert int(processed_crop[0, 256, 256].item()) == 200
    assert int(processed_crop[0, 10, 10].item()) == 40
    # Diagnostic mask view still receives texture_diag_mask
    assert vr_mask_for_compare is texture_diag_mask

    src = inspect.getsource(PipelineProcessor.swap_core)
    assert "return swap, swap_mask, _persp_diag_mask" in src


def test_vr_fallback_makeup_clears_stitch_alpha_mask_to_prevent_clipping():
    worker = _make_worker()
    vr = VRProcessor(worker)

    kps_203 = np.ones((203, 2), dtype=np.float32) * 256.0
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 400.0, 400.0, 0.95]], dtype=np.float32),
        None,
        [kps_203],
    )
    edited_crop = torch.full((3, 512, 512), 150, dtype=torch.uint8)
    worker.function_worker.swap_edit_face_core_makeup.return_value = edited_crop

    crop = torch.full((3, 512, 512), 40, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0
    processed_crop, _, stitch_alpha = vr._process_single_vr_perspective_crop_multi(
        crop,
        _make_target_button(1),
        _base_params(HairMakeupEnableToggle=True),
        _base_control(edit_enabled=True),
        kps_5_on_crop_param=kps_5,
        kps_all_on_crop_param=kps_203,
        swap_button_is_checked_global=True,
        edit_button_is_checked_global=True,
    )

    assert processed_crop is edited_crop
    assert stitch_alpha is None


def test_vr_c4_alphaface_shrink_keeps_unscaled_mask_and_fills_void():
    worker = _make_worker()
    vr = VRProcessor(worker)

    # Circle radius 0.30 around center:
    # swapped face (200) inside r <= 0.30, surrounding hair/neck/background (120) outside.
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 512),
        torch.linspace(-1.0, 1.0, 512),
        indexing="ij",
    )
    rr = torch.sqrt(xx**2 + yy**2)
    swapped_512 = torch.where(
        rr <= 0.30,
        torch.full_like(rr, 200.0),
        torch.full_like(rr, 120.0),
    ).unsqueeze(0).repeat(3, 1, 1)
    swap_mask = (rr <= 0.30).float().unsqueeze(0)

    worker.swap_core.return_value = (swapped_512, swap_mask, None)

    crop = torch.full((3, 512, 512), 40, dtype=torch.uint8)
    kps_5 = np.ones((5, 2), dtype=np.float32) * 256.0
    processed_crop, _, stitch_alpha = vr._process_single_vr_perspective_crop_multi(
        crop,
        _make_target_button(1),
        _base_params(
            SwapModelSelection="AlphaFace",
            FaceAdjEnableToggle=True,
            FaceScaleAmountSlider=-10,  # scale = 0.90 -> shrunk face edge at r = 0.27
        ),
        _base_control(),
        kps_5_on_crop_param=kps_5,
        kps_all_on_crop_param=kps_5,
        swap_button_is_checked_global=True,
        edit_button_is_checked_global=False,
    )

    assert stitch_alpha is not None
    # Center (r=0): shrunk swapped face (200)
    assert int(processed_crop[0, 256, 256].item()) == 200
    # Void ring (x=256+73 -> r≈0.285, outside shrunk 0.27 but inside original 0.30):
    # filled with surrounding hair/background (120), NOT original contour (40)!
    void_val = int(processed_crop[0, 256, 256 + 73].item())
    assert 116 <= void_val <= 124, f"Expected ~120 void fill, got {void_val}"
    # Outside original contour (x=256+100 -> r≈0.39 > 0.30): original background (40) untouched
    assert int(processed_crop[0, 256, 256 + 100].item()) == 40
