"""Unit tests for VR frame processing (VRProcessor, FrameWorker VR dispatch, and vr_detection)."""

from __future__ import annotations

from collections import OrderedDict
import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from app.helpers.miscellaneous import ParametersDict
from app.helpers.vr_geometry import VRGeometry
from app.helpers.vr_utils import PerspectiveConverter
from app.processors.video_utils.vr_detection import (
    VRFaceDetection,
    _deduplicate_stereo_detections,
    _project_crop_bbox_to_frame,
    _resolve_crop_resolution,
    detect_and_embed_vr_faces,
)
from app.processors.workers import frame_worker_vr as vr_module
from app.processors.workers.frame_worker import FrameWorker
from app.processors.workers.frame_worker_vr import VRProcessor

CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# Shared helpers & fixtures
# ---------------------------------------------------------------------------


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
        "VR180ModeEnableToggle": True,
        "VR180EyeModeSelection": "Both Eyes",
        "VRProjectionSelection": "Equirectangular",
        "VRCoverageSlider": 180,
        "VR180TileDetectionToggle": False,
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


def _make_vr_worker() -> MagicMock:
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


def _make_bare_frame_worker(main_window) -> FrameWorker:
    worker = FrameWorker.__new__(FrameWorker)
    threading.Thread.__init__(worker)
    worker.stop_event = threading.Event()
    worker.main_window = main_window
    worker.models_processor = main_window.models_processor
    worker.video_processor = main_window.video_processor
    worker_any: Any = worker
    worker_any.frame_enhancers = MagicMock()
    worker_any.frame_edits = MagicMock()
    worker.function_worker = main_window.function_worker
    worker_any.set_scaling_transforms = MagicMock()
    worker.frame_queue = None
    worker.worker_id = -1
    worker.frame = None
    worker.frame_number = -1
    worker.is_single_frame = True
    worker.is_pool_worker = False
    worker.name = "FrameWorker-Test"
    worker.parameters = {}
    worker.last_processed_frame_number = -1
    worker.last_detected_faces = []
    worker_any.VR_PERSPECTIVE_RENDER_SIZE = 512
    worker_any.VR_FOV_SCALE_FACTOR = 1.5
    worker.is_view_face_compare = False
    worker.is_view_face_mask = False
    worker.lock = threading.Lock()
    worker._tracker_lock = threading.Lock()
    worker.local_control_state_from_feeder = {}
    worker_any.kernel_lap = None
    worker_any.kernel_sobel_x = None
    worker_any.kernel_sobel_y = None
    worker._last_scaling_control = None
    worker._resize_cache = OrderedDict()
    worker_any._gabor_kernels_cache = OrderedDict()
    worker_any._smoothed_kps = {}
    worker_any._color_stats_ema = {}
    worker.t512 = MagicMock()
    worker.t384 = MagicMock()
    worker.t256 = MagicMock()
    worker.t128 = MagicMock()
    worker.interpolation_get_cropped_face_kps = None
    worker.interpolation_original_face_128_384 = None
    worker.interpolation_original_face_512 = None
    worker.interpolation_Untransform = None
    worker.interpolation_scaleback = None
    worker.t256_face = MagicMock()
    worker.interpolation_expression_faceeditor_back = None
    worker.interpolation_block_shift = None
    worker.t512_mask = MagicMock()
    worker.t128_mask = MagicMock()
    worker.t256_near = MagicMock()
    worker.vr_processor = VRProcessor(worker)
    worker.standard_processor = MagicMock()
    return worker


def _run_vr_frame(worker, small_equirect, control, converter_cls):
    original_tensor = torch.from_numpy(small_equirect).permute(2, 0, 1).to(CPU)
    base_control = {
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 10,
        "DetectorScoreSlider": 50,
        "LandmarkDetectModelSelection": "2dfan4",
        "LandmarkDetectScoreSlider": 50,
        "LandmarkMeanEyesToggle": False,
        "VR180EyeModeSelection": "Both Eyes",
    }
    with patch.object(vr_module, "EquirectangularConverter", converter_cls):
        worker.vr_processor.process_frame_vr180(
            img_numpy_rgb_uint8=small_equirect,
            original_equirect_tensor_for_vr=original_tensor,
            control={**base_control, **control},
            stop_event=threading.Event(),
        )


# ---------------------------------------------------------------------------
# FrameWorker VR dispatch & converter caching
# ---------------------------------------------------------------------------


def test_frame_worker_process_and_emit_task_triggers_on_vr180_mode_enable_toggle():
    """VR180ModeEnableToggle=True must trigger processing even when swap/edit toggles are off."""
    emitted: list[tuple] = []
    frame = np.zeros((32, 64, 3), dtype=np.uint8)

    def _run_with(vr_enabled: bool):
        mw = MagicMock()
        mw.models_processor = SimpleNamespace(device=CPU)
        mw.video_processor = MagicMock()
        mw.video_processor.is_single_frame = True
        mw.function_worker = MagicMock()
        mw.control = {
            "VR180ModeEnableToggle": vr_enabled,
            "FrameEnhancerEnableToggle": False,
            "ShowAllDetectedFacesBBoxToggle": False,
            "ShowByteTrackBBoxToggle": False,
            "ShowLandmarksEnableToggle": False,
            "ShowYawNetRingToggle": False,
        }
        mw.parameters = {}
        mw.swapfacesButton.isChecked.return_value = False
        mw.editFacesButton.isChecked.return_value = False
        mw.faceCompareCheckBox.isChecked.return_value = False
        mw.faceMaskCheckBox.isChecked.return_value = False

        worker = _make_bare_frame_worker(mw)
        worker.frame = frame.copy()
        worker.frame_number = 0
        worker.worker_stream = None
        worker.is_single_frame = True
        worker.local_control_state_from_feeder = dict(mw.control)
        worker.main_window.video_processor.store_frame_to_display = lambda *a, **k: (
            emitted.append(a)
        )
        mock_process_frame = MagicMock(return_value=frame.copy())
        cast(Any, worker).process_frame = mock_process_frame
        worker.process_and_emit_task()
        return mock_process_frame.call_count

    assert _run_with(True) == 1
    assert _run_with(False) == 0


def test_frame_worker_process_frame_routes_vr_vs_standard():
    frame = np.zeros((64, 128, 3), dtype=np.uint8)
    expected_out = torch.full((3, 64, 128), 7, dtype=torch.uint8)

    mw = MagicMock()
    mw.models_processor = SimpleNamespace(device=CPU)
    mw.video_processor = MagicMock()
    mw.function_worker = MagicMock()
    worker = _make_bare_frame_worker(mw)
    worker.frame = frame
    worker.vr_processor = MagicMock()
    worker.vr_processor.process_frame_vr180.return_value = expected_out
    worker.standard_processor = MagicMock()
    worker.standard_processor.process_standard_frame.return_value = expected_out

    worker.process_frame(
        {"VR180ModeEnableToggle": True, "FrameEnhancerEnableToggle": False},
        threading.Event(),
    )
    worker.vr_processor.process_frame_vr180.assert_called_once()
    worker.standard_processor.process_standard_frame.assert_not_called()

    worker.vr_processor.reset_mock()
    worker.process_frame(
        {"VR180ModeEnableToggle": False, "FrameEnhancerEnableToggle": False},
        threading.Event(),
    )
    worker.standard_processor.process_standard_frame.assert_called_once()
    worker.vr_processor.process_frame_vr180.assert_not_called()


def test_empty_bboxes_returns_original(mock_main_window, small_equirect_np):
    mock_main_window.function_worker.run_detect.return_value = (
        np.empty((0, 5), dtype=np.float32),
        None,
        None,
    )
    original_tensor = torch.from_numpy(small_equirect_np).permute(2, 0, 1).to(CPU)
    worker = _make_bare_frame_worker(mock_main_window)
    mock_ec = MagicMock(
        height=small_equirect_np.shape[0], width=small_equirect_np.shape[1]
    )

    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        result = worker.vr_processor.process_frame_vr180(
            img_numpy_rgb_uint8=small_equirect_np,
            original_equirect_tensor_for_vr=original_tensor,
            control=_base_control(),
            stop_event=threading.Event(),
        )

    assert result is original_tensor


@pytest.mark.parametrize(
    "changed_control",
    [
        {"VRCoverageSlider": 200},
        {"VRProjectionSelection": "Fisheye (equidistant)"},
        {"VR180EyeModeSelection": "Single Eye"},
    ],
    ids=["coverage", "projection", "eye_mode"],
)
def test_converter_is_rebuilt_when_the_geometry_changes(
    mock_main_window, small_equirect_np, changed_control
):
    mock_main_window.function_worker.run_detect.return_value = (
        np.empty((0, 5), dtype=np.float32),
        None,
        None,
    )
    mock_ec = MagicMock(
        height=small_equirect_np.shape[0], width=small_equirect_np.shape[1]
    )
    worker = _make_bare_frame_worker(mock_main_window)
    converter_cls = MagicMock(return_value=mock_ec)

    _run_vr_frame(worker, small_equirect_np, {}, converter_cls)
    assert converter_cls.call_count == 1

    _run_vr_frame(worker, small_equirect_np, {}, converter_cls)
    assert converter_cls.call_count == 1

    _run_vr_frame(worker, small_equirect_np, changed_control, converter_cls)
    assert converter_cls.call_count == 2


def test_converter_receives_the_geometry_from_the_control_dict(
    mock_main_window, small_equirect_np
):
    mock_main_window.function_worker.run_detect.return_value = (
        np.empty((0, 5), dtype=np.float32),
        None,
        None,
    )
    mock_ec = MagicMock(
        height=small_equirect_np.shape[0], width=small_equirect_np.shape[1]
    )
    worker = _make_bare_frame_worker(mock_main_window)
    converter_cls = MagicMock(return_value=mock_ec)
    _run_vr_frame(
        worker,
        small_equirect_np,
        {"VRCoverageSlider": 200, "VRProjectionSelection": "Fisheye (equidistant)"},
        converter_cls,
    )

    geometry = converter_cls.call_args.kwargs["geometry"]
    assert geometry.coverage_deg == 200.0
    assert geometry.is_fisheye is True
    assert geometry.both_eyes is True
    assert geometry.frame_height == small_equirect_np.shape[0]
    assert geometry.frame_width == small_equirect_np.shape[1]


def test_no_crops_skips_perspective_converter(mock_main_window, small_equirect_np):
    original_tensor = torch.from_numpy(small_equirect_np).permute(2, 0, 1).to(CPU)
    mock_main_window.function_worker.run_detect.return_value = (
        np.empty((0, 5), dtype=np.float32),
        None,
        None,
    )
    mock_ec = MagicMock(
        height=small_equirect_np.shape[0], width=small_equirect_np.shape[1]
    )
    worker = _make_bare_frame_worker(mock_main_window)

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter") as mock_pc_cls,
    ):
        worker.vr_processor.process_frame_vr180(
            img_numpy_rgb_uint8=small_equirect_np,
            original_equirect_tensor_for_vr=original_tensor,
            control=_base_control(),
            stop_event=threading.Event(),
        )
        mock_pc_cls.assert_not_called()


def test_ghostface_models_frozenset():
    assert FrameWorker.GHOSTFACE_MODELS == {
        "GhostFace-v1",
        "GhostFace-v2",
        "GhostFace-v3",
    }
    assert isinstance(FrameWorker.GHOSTFACE_MODELS, frozenset)


# ---------------------------------------------------------------------------
# VRProcessor pipeline parity, stereo pairing, masking & TB stereo
# ---------------------------------------------------------------------------


def test_vr_extracts_kps_203_when_expression_restorer_active():
    worker = _make_vr_worker()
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


def test_force_swap_does_not_swap_unmatched_bystander():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.array(
            [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
            dtype=np.float32,
        ),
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


def test_alphaface_scale_matrix_applied_before_pasting():
    worker = _make_vr_worker()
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
                FaceScaleAmountSlider=50,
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


def test_no_duplicate_border_mask_multiplication():
    worker = _make_vr_worker()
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
    worker.get_border_mask.assert_not_called()


def test_single_eye_bypass_bytetrack_min_face_gate_and_no_dead_state():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    assert not hasattr(vr, "last_detected_faces_vr")
    assert not hasattr(vr, "last_processed_frame_number_vr")

    lock_entered = {"count": 0}

    class _CountingLock:
        def __enter__(self):
            lock_entered["count"] += 1

        def __exit__(self, *args):
            pass

    worker.video_processor.state_lock = _CountingLock()
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 110.0, 110.0, 0.9]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.array(
            [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
            dtype=np.float32,
        ),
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
    worker.function_worker.run_recognize_direct.assert_not_called()


def test_vr_processor_project_crop_bbox_clips_to_eye_bounds():
    geom = VRGeometry(
        frame_height=360, frame_width=720, both_eyes=True, coverage_deg=180.0
    )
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
    assert bbox[0] >= x_lo and bbox[2] <= x_hi


def test_vr_processor_project_crop_bbox_handles_360_wrap_around():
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
    assert (bbox[2] - bbox[0]) < (geom.frame_width * 0.25)


def test_persp_alpha_mask_round_and_img_float_clear():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)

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
        np.array(
            [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
            dtype=np.float32,
        ),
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

    assert img_float_during_swap["val"] is None
    mock_pc.stitch_single_perspective.assert_called_once()
    stitch_kw = mock_pc.stitch_single_perspective.call_args.kwargs
    assert stitch_kw["persp_alpha_mask"].shape == (1, 512, 512)
    assert (
        int(stitch_kw["processed_crop_torch_cxhxw_rgb_uint8"][0, 256, 256].item())
        == 128
    )


def test_auto_crop_resolution_computes_per_face_size():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    worker.function_worker.run_detect.return_value = (
        np.array([[1000.0, 1000.0, 1600.0, 1600.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.array(
            [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
            dtype=np.float32,
        ),
        [],
        None,
    )
    worker._find_best_target_match.return_value = (None, None, 0.0)

    requested_sizes = []
    mock_ec = MagicMock()
    mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
    mock_ec.get_perspective_crop.side_effect = (
        lambda fov, theta, phi, h, w, is_left_eye=None: (
            requested_sizes.append((h, w)) or torch.zeros((3, h, w), dtype=torch.uint8)
        )
    )
    mock_ec.e2p_instance = MagicMock(_img_float=None)

    equirect = torch.zeros((3, 3840, 7680), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye", VR180CropResolutionSelection="Auto"
    )

    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    assert len(requested_sizes) == 1
    h, w = requested_sizes[0]
    assert h == w and 512 <= h <= 1024 and h % 64 == 0


def test_high_latitude_tiles_use_multi_angle_when_auto_rotation_enabled():
    worker = _make_vr_worker()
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

    vr._detect_faces_vr_tiled(
        mock_ec, _base_control(AutoRotationToggle=True), geom, 512
    )
    assert seen_calls == [[0], [0, 90, 180, 270], [0, 90, 180, 270]]


def test_stereo_pairing_shares_target_and_ticks_auto_mouth_once():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)

    left_bbox = np.array([[120.0, 140.0, 200.0, 220.0, 0.95]], dtype=np.float32)
    right_bbox = np.array([[136.0, 140.0, 216.0, 220.0, 0.95]], dtype=np.float32)
    worker.function_worker.run_detect.side_effect = [
        (left_bbox, None, None),
        (right_bbox, None, None),
    ]

    kps5_left = np.array(
        [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
        dtype=np.float32,
    )
    worker.function_worker.run_detect_landmark.side_effect = [
        (kps5_left, np.ones((68, 2), dtype=np.float32) * 256.0, None),
        ([], [], None),
        ([], [], None),
        (kps5_left, np.ones((203, 2), dtype=np.float32) * 256.0, None),
        (kps5_left, np.ones((203, 2), dtype=np.float32) * 256.0, None),
    ]

    target_1 = _make_target_button(1)
    auto_mouth_params = _base_params(AutoMouthExpressionEnableToggle=True)
    worker._find_best_target_match.side_effect = [
        (target_1, auto_mouth_params, 0.85),
        (None, None, 0.20),
    ]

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

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
    ):
        vr.process_frame_vr180(
            equirect,
            None,
            _base_control(VR180EyeModeSelection="Both Eyes"),
            threading.Event(),
        )

    assert worker.swap_core.call_count == 2
    assert len(auto_mouth_calls) == 1
    assert auto_mouth_calls[0]["use_precomputed_ratio"] is True
    assert auto_mouth_calls[0]["precomputed_ratio"] == pytest.approx(0.8)
    p0 = worker.swap_core.call_args_list[0].kwargs["parameters"]
    p1 = worker.swap_core.call_args_list[1].kwargs["parameters"]
    assert p0.get("_vr_reuse_color_stats_ema", False) is False
    assert p1.get("_vr_reuse_color_stats_ema", False) is True


def test_detailer_yawnet_and_landmarks_on_crop():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    worker.models_processor.face_detailer = MagicMock()
    worker.models_processor.face_detailer.apply.return_value = torch.full(
        (3, 512, 512), 77, dtype=torch.uint8
    )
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
        patch.object(vr_module, "PerspectiveConverter", return_value=MagicMock()),
        patch.object(
            vr_module, "paint_landmarks_on_image", side_effect=lambda img, lm: img
        ) as mock_paint_lm,
        patch.object(
            vr_module, "draw_head_yaw_ring_on_faces", side_effect=lambda img, d: img
        ) as mock_draw_yaw,
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    worker.models_processor.face_detailer.apply.assert_called_once()
    assert worker.swap_core.call_args.kwargs["yawnet_deg"] == pytest.approx(45.0)
    mock_draw_yaw.assert_called_once()
    mock_paint_lm.assert_called_once()


def test_swap_only_best_match_keeps_single_best_pair():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    worker.function_worker.run_detect.return_value = (
        np.array(
            [[50.0, 100.0, 150.0, 200.0, 0.95], [400.0, 100.0, 500.0, 200.0, 0.95]],
            dtype=np.float32,
        ),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.array(
            [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
            dtype=np.float32,
        ),
        [],
        None,
    )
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
        VR180EyeModeSelection="Single Eye", SwapOnlyBestMatchEnableToggle=True
    )

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    assert worker.swap_core.call_count == 1
    assert mock_pc.stitch_single_perspective.call_count == 1
    assert mock_pc.stitch_single_perspective.call_args.kwargs["theta"] == pytest.approx(
        60.0
    )


def test_compare_view_renders_unmatched_crops_when_zero_matched():
    worker = _make_vr_worker()
    worker.is_view_face_compare = True
    vr = VRProcessor(worker)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        np.array(
            [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
            dtype=np.float32,
        ),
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
    with patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec):
        out = vr.process_frame_vr180(
            equirect,
            None,
            _base_control(VR180EyeModeSelection="Single Eye"),
            threading.Event(),
        )
    assert out.shape == (3, 512, 1024)


def test_optional_kps_ema_smoothing_called_when_available():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    raw_kps = np.array(
        [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
        dtype=np.float32,
    )
    smoothed_kps = raw_kps - 20.0
    seq_det = MagicMock()
    seq_det.smooth_vr_crop_landmarks.return_value = smoothed_kps
    worker.video_processor.sequential_detector = seq_det

    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (
        raw_kps.copy(),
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

    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye", KPSSmoothingEnableToggle=True
    )

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=MagicMock()),
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # Recognition uses raw unsmoothed landmarks; EMA runs after Phase 2 with resolved identity_key
    rec_kps = worker.function_worker.run_recognize_direct.call_args.args[1]
    assert np.allclose(rec_kps, raw_kps)
    seq_det.smooth_vr_crop_landmarks.assert_called_once()
    assert seq_det.smooth_vr_crop_landmarks.call_args.kwargs.get("identity_key") == "1"
    swap_kps = worker.swap_core.call_args.args[1]
    assert np.allclose(swap_kps, smoothed_kps)


def test_feathered_mask_not_double_blended_in_p2e_stitch():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)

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
    assert int(processed_crop[0, 256, 256].item()) == 200
    assert 118 <= int(processed_crop[0, 256, 312].item()) <= 122
    assert float(stitch_alpha[0, 256, 256].item()) == pytest.approx(1.0)
    assert float(stitch_alpha[0, 256, 312].item()) == pytest.approx(1.0)
    assert float(stitch_alpha[0, 10, 10].item()) == pytest.approx(0.0)

    h, w = 360, 720
    geom = VRGeometry(frame_height=h, frame_width=w)
    target = torch.full((3, h, w), 40, dtype=torch.uint8)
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

    assert int(target[0, 180, 180].item()) >= 195
    feather_val = int(target[0, 180, 195].item())
    assert 114 <= feather_val <= 126
    assert torch.equal(target[:, :80, :80], original[:, :80, :80])
    assert torch.equal(target[:, :, 360:], original[:, :, 360:])


def test_diagnostic_mask_does_not_corrupt_paste_back():
    worker = _make_vr_worker()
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

    assert int(processed_crop[0, 256, 256].item()) == 200
    assert int(processed_crop[0, 10, 10].item()) == 40
    assert vr_mask_for_compare is texture_diag_mask


def test_fallback_makeup_clears_stitch_alpha_mask_to_prevent_clipping():
    worker = _make_vr_worker()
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


def test_alphaface_shrink_keeps_unscaled_mask_and_fills_void_in_vr():
    worker = _make_vr_worker()
    vr = VRProcessor(worker)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 512),
        torch.linspace(-1.0, 1.0, 512),
        indexing="ij",
    )
    rr = torch.sqrt(xx**2 + yy**2)
    swapped_512 = (
        torch.where(
            rr <= 0.30,
            torch.full_like(rr, 200.0),
            torch.full_like(rr, 120.0),
        )
        .unsqueeze(0)
        .repeat(3, 1, 1)
    )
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
            FaceScaleAmountSlider=-10,
        ),
        _base_control(),
        kps_5_on_crop_param=kps_5,
        kps_all_on_crop_param=kps_5,
        swap_button_is_checked_global=True,
        edit_button_is_checked_global=False,
    )

    assert stitch_alpha is not None
    assert int(processed_crop[0, 256, 256].item()) == 200
    void_val = int(processed_crop[0, 256, 256 + 73].item())
    assert 116 <= void_val <= 124
    assert int(processed_crop[0, 256, 256 + 100].item()) == 40


def test_vr_top_bottom_splits_vertically_mirrors_vertically_and_uses_y():
    tb_frame = torch.zeros((3, 200, 400), dtype=torch.uint8)
    detect_shapes: list[tuple[int, ...]] = []

    def fake_run_detect(tensor, *_args, **_kwargs):
        detect_shapes.append(tuple(tensor.shape))
        if len(detect_shapes) == 1:
            return (
                np.array([[150.0, 20.0, 250.0, 80.0, 0.95]], dtype=np.float32),
                None,
                None,
            )
        return np.empty((0, 5), dtype=np.float32), None, None

    eye_flags_seen: list[bool | None] = []

    class FakeConverter:
        equirect_tensor_cxhxw_rgb_uint8 = tb_frame.clone()
        e2p_instance = SimpleNamespace(_img_float=None)

        def calculate_theta_phi_from_bbox(self, bbox):
            return 0.0, 0.0

        def get_perspective_crop(self, fov, theta, phi, h, w, is_left_eye=None):
            eye_flags_seen.append(is_left_eye)
            return None

    fw = SimpleNamespace(
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(run_detect=fake_run_detect),
        main_window=SimpleNamespace(target_faces={"f1": object()}),
        video_processor=SimpleNamespace(state_lock=threading.Lock()),
        lock=threading.Lock(),
        set_scaling_transforms=MagicMock(),
        is_view_face_mask=False,
        is_view_face_compare=False,
        frame_number=0,
    )
    vr = VRProcessor(cast(Any, fw))
    vr._vr_converter = FakeConverter()
    vr._vr_geometry = VRGeometry.from_control(
        {
            "VR180EyeModeSelection": "Both Eyes (TB)",
            "VRProjectionSelection": "Equirectangular",
            "VRCoverageSlider": 180,
        },
        frame_height=200,
        frame_width=400,
    )

    vr.process_frame_vr180(
        tb_frame,
        None,
        _base_control(VR180EyeModeSelection="Both Eyes (TB)"),
        threading.Event(),
    )

    assert detect_shapes == [(3, 100, 400), (3, 100, 400)]
    assert eye_flags_seen == [True, False]


# ---------------------------------------------------------------------------
# VR Detection (app.processors.video_utils.vr_detection)
# ---------------------------------------------------------------------------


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


class _FakeVRDetectionRunner:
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
        return (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            torch.zeros((112, 112, 3), dtype=torch.uint8),
        )


def test_detect_and_embed_vr_faces_sbs_per_eye_and_stereo_dedup():
    frame = torch.zeros((3, 320, 640), dtype=torch.uint8)

    def fake_detect(_img, *_args, **_kwargs):
        return (
            np.array([[100.0, 100.0, 220.0, 220.0, 0.95]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )

    proc = _FakeVRDetectionRunner(fake_detect)
    ctrl = _base_control(VR180CropResolutionSelection="512")

    deduped = detect_and_embed_vr_faces(
        proc, frame, ctrl, extract_embeddings=True, deduplicate_stereo=True
    )
    assert len(proc.detect_calls) == 2
    assert all(c["shape"] == (3, 320, 320) for c in proc.detect_calls)
    assert all(c["bypass_bytetrack"] is True for c in proc.detect_calls)
    assert len(proc.landmark_calls) == 2
    assert all(c["shape"] == (3, 512, 512) for c in proc.landmark_calls)
    assert len(deduped) == 1
    assert isinstance(deduped[0], VRFaceDetection)
    assert deduped[0].kps_5.shape == (5, 2)
    assert "Inswapper128ArcFace" in deduped[0].embeddings

    proc2 = _FakeVRDetectionRunner(fake_detect)
    both = detect_and_embed_vr_faces(
        proc2, frame, ctrl, extract_embeddings=True, deduplicate_stereo=False
    )
    assert len(both) == 2
    assert {d.is_left_eye for d in both} == {True, False}


def test_detect_and_embed_vr_faces_dedup_by_cosine_similarity_and_keeps_distinct_people():
    frame = torch.zeros((3, 320, 640), dtype=torch.uint8)
    call_idx = {"n": 0}

    def fake_detect(_img, *_args, **_kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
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
        return (
            np.array([[100.0, 80.0, 180.0, 160.0, 0.85]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )

    rec_idx = {"n": 0}
    embs = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.99, 0.05, 0.0], dtype=np.float32),
    ]

    def fake_rec(_img, _kps, _sim, _model):
        e = embs[rec_idx["n"]]
        rec_idx["n"] += 1
        return e, torch.zeros((112, 112, 3), dtype=torch.uint8)

    proc = _FakeVRDetectionRunner(fake_detect, recognize_fn=fake_rec)
    results = detect_and_embed_vr_faces(
        proc, frame, _base_control(), deduplicate_stereo=True
    )
    assert len(results) == 2


def test_detect_and_embed_vr_faces_top_bottom_single_eye_and_auto_crop_res():
    tb_frame = torch.zeros((3, 640, 320), dtype=torch.uint8)
    proc_tb = _FakeVRDetectionRunner(
        lambda *_a, **_k: (
            np.array([[100.0, 100.0, 200.0, 200.0, 0.9]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )
    )
    res_tb = detect_and_embed_vr_faces(
        proc_tb,
        tb_frame,
        _base_control(
            VR180EyeModeSelection="Both Eyes (TB)", VR180CropResolutionSelection="Auto"
        ),
        deduplicate_stereo=False,
    )
    assert len(proc_tb.detect_calls) == 2
    assert all(c["shape"] == (3, 320, 320) for c in proc_tb.detect_calls)
    assert res_tb[0].bbox[1] < 320.0 and res_tb[1].bbox[1] >= 320.0

    se_frame = torch.zeros((3, 320, 320), dtype=torch.uint8)
    proc_se = _FakeVRDetectionRunner(
        lambda *_a, **_k: (
            np.array([[100.0, 100.0, 200.0, 200.0, 0.9]], dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )
    )
    res_se = detect_and_embed_vr_faces(
        proc_se,
        se_frame,
        _base_control(VR180EyeModeSelection="Single Eye"),
        deduplicate_stereo=True,
    )
    assert len(proc_se.detect_calls) == 1
    assert len(res_se) == 1 and res_se[0].is_left_eye is None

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
    call_count = {"n": 0}

    def fake_detect(_img, *_args, **_kwargs):
        call_count["n"] += 1
        if call_count["n"] == 3:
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

    proc = _FakeVRDetectionRunner(fake_detect)
    res = detect_and_embed_vr_faces(
        proc,
        frame,
        _base_control(VR180TileDetectionToggle=True),
        deduplicate_stereo=True,
    )
    assert len(res) == 1 and call_count["n"] > 2


def test_vr_detection_project_crop_bbox_clips_to_eye_bounds():
    geom = VRGeometry(
        frame_width=1024,
        frame_height=512,
        both_eyes=True,
        projection="Equirectangular",
        coverage_deg=180.0,
        stereo_layout="sbs",
    )
    bbox = _project_crop_bbox_to_frame(
        np.array([10.0, 10.0, 240.0, 240.0], dtype=np.float32),
        theta=-90.0,
        phi=0.0,
        fov=90.0,
        crop_size=256,
        geometry=geom,
        is_left_eye=True,
    )
    assert bbox is not None
    x_lo, x_hi = geom.eye_x_bounds(True)
    assert bbox[0] >= x_lo and bbox[2] <= x_hi


def test_vr_detection_stereo_dedup_keeps_distinct_nearby_people_when_embeddings_disagree():
    geom = VRGeometry(
        frame_width=1024,
        frame_height=512,
        both_eyes=True,
        projection="equirectangular",
        coverage_deg=180.0,
        stereo_layout="sbs",
    )
    dummy_crop = torch.zeros((3, 64, 64), dtype=torch.uint8)
    person_a_left = VRFaceDetection(
        bbox=np.array([100, 100, 200, 200], dtype=np.float32),
        kps_5=np.zeros((5, 2), dtype=np.float32),
        cropped_face_rgb_chw=dummy_crop,
        embeddings={"m": np.array([1.0, 0.0, 0.0], dtype=np.float32)},
        theta=-90.0,
        phi=0.0,
        is_left_eye=True,
        score=0.95,
    )
    person_b_right = VRFaceDetection(
        bbox=np.array([612, 100, 712, 200], dtype=np.float32),
        kps_5=np.zeros((5, 2), dtype=np.float32),
        cropped_face_rgb_chw=dummy_crop,
        embeddings={"m": np.array([0.0, 1.0, 0.0], dtype=np.float32)},
        theta=90.0,
        phi=0.0,
        is_left_eye=False,
        score=0.90,
    )
    kept = _deduplicate_stereo_detections([person_a_left, person_b_right], geom)
    assert len(kept) == 2


# --- VR 4-channel packed paste-back & AlphaFace shrink 1ch mask warp tests ---


def _make_textured_frame(h: int, w: int, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0, 255, h, dtype=np.float32),
        np.linspace(0, 255, w, dtype=np.float32),
        indexing="ij",
    )
    r = (0.5 * xx + 0.5 * yy + rng.integers(0, 16, size=(h, w))).clip(0, 255)
    g = (
        127.5
        + 100.0 * np.sin(xx * 0.04) * np.cos(yy * 0.04)
        + rng.integers(0, 12, size=(h, w))
    ).clip(0, 255)
    b = (255.0 - 0.7 * xx + rng.integers(0, 12, size=(h, w))).clip(0, 255)
    arr = np.stack([r, g, b], axis=0).astype(np.uint8)
    return torch.from_numpy(arr)


def test_vr_crop_paste_4ch_packed_and_alphaface_shrink():
    """Verify 4ch packed single grid_sample in normal mode and 1ch mask warp in shrink mode."""
    worker = SimpleNamespace(
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=MagicMock(),
        is_view_face_mask=False,
        is_view_face_compare=False,
        t512_mask=lambda x: x,
        _apply_auto_mouth=lambda p, *a, **kw: p,
    )
    worker.function_worker.get_arcface_model.return_value = "Inswapper128ArcFace"
    worker.get_face_similarity_tform = MagicMock(
        return_value=SimpleNamespace(params=np.eye(3, dtype=np.float32))
    )

    swapped_512 = _make_textured_frame(512, 512, seed=55)
    mask_1hw = torch.zeros((1, 512, 512), dtype=torch.float32)
    mask_1hw[:, 128:384, 128:384] = 0.8
    worker.swap_core = MagicMock(return_value=(swapped_512, mask_1hw, mask_1hw))

    vr_proc = VRProcessor(worker)  # type: ignore[arg-type]
    persp_crop = _make_textured_frame(512, 512, seed=77)
    kps_5 = np.array(
        [[180, 200], [330, 200], [256, 270], [200, 350], [310, 350]], dtype=np.float32
    )
    target_btn = SimpleNamespace(
        assigned_input_embedding={
            "Inswapper128ArcFace": np.ones(512, dtype=np.float32)
        },
        assigned_input_faces={},
        get_embedding=lambda _m: np.ones(512, dtype=np.float32),
    )
    control = {
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "LandmarkDetectScoreSlider": 50,
    }

    # 1. Normal path: exactly 1 F.grid_sample call (4ch packed RGB+mask)
    params_normal = ParametersDict(
        {"SwapModelSelection": "Inswapper128", "DFMModelSelection": ""}, {}
    )
    with patch(
        "torch.nn.functional.grid_sample", wraps=F.grid_sample
    ) as spy_grid_sample:
        out_crop, _, stitch_mask = vr_proc._process_single_vr_perspective_crop_multi(
            persp_crop,
            target_btn,  # type: ignore[arg-type]
            params_normal,
            control,
            kps_5,
            None,
            swap_button_is_checked_global=True,
            edit_button_is_checked_global=False,
        )
        assert spy_grid_sample.call_count == 1
        assert spy_grid_sample.call_args.args[0].shape == (1, 4, 512, 512)
        assert out_crop.shape == (3, 512, 512)
        assert stitch_mask is not None and stitch_mask.shape == (1, 512, 512)

    # 2. AlphaFace shrink path: 2 grid_sample calls, second one is 1ch mask (not 3ch!)
    params_shrink = ParametersDict(
        {
            "SwapModelSelection": "AlphaFace",
            "DFMModelSelection": "",
            "FaceAdjEnableToggle": True,
            "FaceScaleAmountSlider": -10,
        },
        {},
    )
    with patch(
        "torch.nn.functional.grid_sample", wraps=F.grid_sample
    ) as spy_grid_sample:
        out_shrink, _, stitch_mask_shrink = (
            vr_proc._process_single_vr_perspective_crop_multi(
                persp_crop,
                target_btn,  # type: ignore[arg-type]
                params_shrink,
                control,
                kps_5,
                None,
                swap_button_is_checked_global=True,
                edit_button_is_checked_global=False,
            )
        )
        assert spy_grid_sample.call_count == 2
        assert spy_grid_sample.call_args_list[0].args[0].shape == (1, 3, 512, 512)
        assert spy_grid_sample.call_args_list[1].args[0].shape == (1, 1, 512, 512)
        assert out_shrink.shape == (3, 512, 512)
        assert stitch_mask_shrink is not None


def test_project_frame_bbox_to_perspective_crop_produces_tight_centered_bbox():
    from app.processors.video_utils.vr_detection import (
        project_frame_bbox_to_perspective_crop,
    )

    geometry = VRGeometry(frame_height=1080, frame_width=2160)
    # Face centered in the left eye equirectangular half
    bbox_eq = np.array([440.0, 440.0, 640.0, 640.0], dtype=np.float32)
    theta, phi = geometry.bbox_to_theta_phi(bbox_eq)
    ang_w, ang_h = geometry.bbox_angular_size_deg(bbox_eq, phi)
    fov = max(ang_w, ang_h) * 1.5

    crop_bbox = project_frame_bbox_to_perspective_crop(
        bbox_eq,
        theta=theta,
        phi=phi,
        fov=fov,
        crop_size=512,
        geometry=geometry,
        is_left_eye=True,
    )
    assert crop_bbox is not None
    # Projected face box is centered around (256, 256) and strictly tighter than full-crop dummy
    cx = 0.5 * (crop_bbox[0] + crop_bbox[2])
    cy = 0.5 * (crop_bbox[1] + crop_bbox[3])
    assert abs(cx - 256.0) < 25.0
    assert abs(cy - 256.0) < 25.0
    assert (crop_bbox[2] - crop_bbox[0]) < 450.0
    assert (crop_bbox[3] - crop_bbox[1]) < 450.0


def test_vr_single_frame_skips_ema_and_iris_only_skips_pre_swap_203():
    """Paused single-frame VR refreshes must not mutate VR EMA state, and
    IrisColorEnableToggle alone must not force redundant pre-swap 203 detection."""
    worker = _make_vr_worker()
    worker.is_single_frame = True
    vr = VRProcessor(worker)
    seq_det = MagicMock()
    worker.video_processor.sequential_detector = seq_det

    raw_kps = np.array(
        [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
        dtype=np.float32,
    )
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
        None,
        None,
    )
    worker.function_worker.run_detect_landmark.return_value = (raw_kps.copy(), [], None)
    worker._find_best_target_match.return_value = (
        _make_target_button(1),
        _base_params(IrisColorEnableToggle=True),
        0.9,
    )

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
        LandmarkDetectModelSelection="68",
    )

    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=MagicMock()),
    ):
        vr.process_frame_vr180(equirect, None, ctrl, threading.Event())

    # Face must actually pass Phase 1 and reach swap_core (non-vacuous check)
    assert worker.swap_core.call_count == 1
    # Paused single-frame must not call smooth_vr_crop_landmarks
    seq_det.smooth_vr_crop_landmarks.assert_not_called()
    # IrisColor-only must not trigger pre-swap detect_mode="203"
    called_modes = [
        c.kwargs.get("detect_mode")
        for c in worker.function_worker.run_detect_landmark.call_args_list
    ]
    assert "203" not in called_modes


def test_vr_tiled_nms_prefers_centered_box_over_clipped_edge_box_and_uses_scores():
    """Tiled detection must request scores and weight by border centrality so a centered
    unclipped tile detection beats a bloated edge-clipped projection of the same face."""
    worker = _make_vr_worker()
    vr = VRProcessor(worker)

    # Tile 0: edge-clipped bloated detection with slightly higher raw score (0.88 * 0.60 = 0.528)
    # Tile 1: centered unclipped detection with score 0.85 (0.85 * 1.0 = 0.850)
    tile_calls = {"n": 0}

    def _fake_run_detect(_tensor, *_a, **kw):
        idx = tile_calls["n"]
        tile_calls["n"] += 1
        if idx == 0:
            # Equirect pass: empty
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                None,
                np.empty((0,), dtype=np.float32),
            )
        if idx == 1:
            # Tile 0: clipped at left edge x1=0
            return (
                np.array([[0.0, 150.0, 260.0, 390.0]], dtype=np.float32),
                np.zeros((1, 5, 2), dtype=np.float32),
                None,
                np.array([0.88], dtype=np.float32),
            )
        if idx == 2:
            # Tile 1: centered unclipped
            return (
                np.array([[180.0, 180.0, 332.0, 332.0]], dtype=np.float32),
                np.zeros((1, 5, 2), dtype=np.float32),
                None,
                np.array([0.85], dtype=np.float32),
            )
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
            np.empty((0,), dtype=np.float32),
        )

    worker.function_worker.run_detect.side_effect = _fake_run_detect
    mock_ec = MagicMock()
    mock_ec.get_perspective_crop.return_value = torch.zeros(
        (3, 512, 512), dtype=torch.uint8
    )
    geom = VRGeometry(frame_height=360, frame_width=720, both_eyes=False)

    # First verify centrality weights directly
    w_clipped = vr._tile_border_centrality_weight(
        np.array([0.0, 150.0, 260.0, 390.0], dtype=np.float32), 512
    )
    w_centered = vr._tile_border_centrality_weight(
        np.array([180.0, 180.0, 332.0, 332.0], dtype=np.float32), 512
    )
    assert w_clipped == pytest.approx(0.60, abs=1e-4)
    assert w_centered == pytest.approx(1.0, abs=1e-4)

    # Verify _detect_faces_vr_tiled attaches centrality-weighted scores from 4-tuple return_scores
    tile_calls["n"] = 1
    with patch.object(VRGeometry, "tile_grid", return_value=[(0.0, 0.0), (0.0, 0.0)]):
        found = vr._detect_faces_vr_tiled(
            mock_ec, _base_control(VR180TileDetectionToggle=True), geom, 512
        )
    assert len(found) == 2
    assert found[0].shape == (5,) and found[1].shape == (5,)
    assert float(found[0][4]) == pytest.approx(0.88 * 0.60, abs=1e-3)
    assert float(found[1][4]) == pytest.approx(0.85 * 1.0, abs=1e-3)
    assert float(found[1][4]) > float(found[0][4])


def test_project_frame_bbox_to_perspective_crop_clamps_eye_boundary_seam():
    """A left-eye SBS bbox touching x2 == eye_width (or top-eye TB touching y2 == eye_height)
    must clamp inside the addressed eye so rays never flip to the opposite eye."""
    from app.processors.video_utils.vr_detection import (
        project_frame_bbox_to_perspective_crop,
    )

    geom_sbs = VRGeometry(
        frame_height=1080,
        frame_width=2160,
        both_eyes=True,
        stereo_layout="sbs",
    )
    # Left eye owns x in [0, 1079]; bbox touches x2 == 1080 (eye_width)
    bbox_seam_sbs = np.array([920.0, 440.0, 1080.0, 640.0], dtype=np.float32)
    theta, phi = geom_sbs.bbox_to_theta_phi(bbox_seam_sbs)
    crop_bbox_sbs = project_frame_bbox_to_perspective_crop(
        bbox_seam_sbs,
        theta=theta,
        phi=phi,
        fov=60.0,
        crop_size=512,
        geometry=geom_sbs,
        is_left_eye=True,
    )
    assert crop_bbox_sbs is not None
    assert (crop_bbox_sbs[2] - crop_bbox_sbs[0]) < 460.0

    geom_tb = VRGeometry(
        frame_height=2160,
        frame_width=1080,
        both_eyes=True,
        stereo_layout="tb",
    )
    # Top eye owns y in [0, 1079]; bbox touches y2 == 1080 (eye_height)
    bbox_seam_tb = np.array([440.0, 920.0, 640.0, 1080.0], dtype=np.float32)
    theta_tb, phi_tb = geom_tb.bbox_to_theta_phi(bbox_seam_tb)
    crop_bbox_tb = project_frame_bbox_to_perspective_crop(
        bbox_seam_tb,
        theta=theta_tb,
        phi=phi_tb,
        fov=60.0,
        crop_size=512,
        geometry=geom_tb,
        is_left_eye=True,
    )
    assert crop_bbox_tb is not None
    assert (crop_bbox_tb[3] - crop_bbox_tb[1]) < 460.0


def test_vr_phase1_excludes_self_duplicate_neighbors_and_retries_corrupt_landmarks():
    """Duplicate detections on the same face must never mask themselves as neighbor_bboxes,
    and out-of-bounds or neighbor-hijacked Phase 1 landmarks must trigger clean retry."""
    target = np.array([150.0, 150.0, 360.0, 360.0], dtype=np.float32)
    dup = np.array([165.0, 160.0, 375.0, 370.0], dtype=np.float32)
    real_neighbor = np.array([390.0, 150.0, 500.0, 360.0], dtype=np.float32)

    assert VRProcessor._is_duplicate_of_target_crop_bbox(dup, target) is True
    assert VRProcessor._is_duplicate_of_target_crop_bbox(real_neighbor, target) is False

    # Valid landmarks inside target pass
    good_kps = np.array(
        [[210, 210], [300, 210], [255, 255], [220, 310], [290, 310]], dtype=np.float32
    )
    assert (
        VRProcessor._is_valid_phase1_kps5(good_kps, 512, target, [real_neighbor])
        is True
    )

    # Out-of-bounds landmarks fail
    oob_kps = good_kps + 400.0
    assert VRProcessor._is_valid_phase1_kps5(oob_kps, 512, target, []) is False

    # Neighbor-hijacked landmarks (centroid landed inside real_neighbor outside target) fail
    hijacked_kps = np.array(
        [[410, 210], [480, 210], [445, 255], [420, 310], [470, 310]], dtype=np.float32
    )
    assert (
        VRProcessor._is_valid_phase1_kps5(hijacked_kps, 512, target, [real_neighbor])
        is False
    )

    # End-to-end Phase 1 retry when first landmark call returns OOB landmarks
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32),
        None,
        None,
        np.array([0.95], dtype=np.float32),
    )
    worker.function_worker.run_detect_landmark.side_effect = [
        (oob_kps, [], None),  # Phase 1 corrupt OOB -> rejected
        (good_kps, [], None),  # Retry with clean _dummy_bb -> accepted!
    ]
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
    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
    ):
        vr.process_frame_vr180(
            equirect,
            None,
            _base_control(VR180EyeModeSelection="Single Eye"),
            threading.Event(),
        )

    assert worker.function_worker.run_detect_landmark.call_count == 2
    assert (
        "neighbor_bboxes"
        not in worker.function_worker.run_detect_landmark.call_args_list[1].kwargs
    )
    assert worker.swap_core.call_count == 1


def test_vr_phase1_retry_validation_collapsed_kps_distant_bbox_and_vstack():
    """HIGH-5, M6, M7, M8: Collapsed landmarks rejected, neighbor-hijacked retry rejected,
    distant 8K crop bbox accepted, and mixed (N,4)/(N,5) per-eye boxes vstack safely."""
    from app.processors.video_utils.vr_detection import (
        _is_plausible_target_crop_bbox,
        _is_valid_phase1_kps5,
        _unpack_detect_bboxes_with_scores,
        _vstack_bboxes,
    )

    target = np.array([150.0, 150.0, 360.0, 360.0], dtype=np.float32)
    neighbor = np.array([390.0, 150.0, 500.0, 360.0], dtype=np.float32)

    # HIGH-5: all-zero and collapsed landmarks rejected
    assert (
        _is_valid_phase1_kps5(np.zeros((5, 2), dtype=np.float32), 512, target, [])
        is False
    )
    assert (
        _is_valid_phase1_kps5(np.full((5, 2), 250.0, dtype=np.float32), 512, target, [])
        is False
    )

    # M6: distant 8K face (~0.10 * cs) is plausible; tiny degenerate (<0.05 * cs) rejected
    distant_box = np.array([230.0, 230.0, 282.0, 282.0], dtype=np.float32)
    assert _is_plausible_target_crop_bbox(distant_box, 512) is True
    tiny_box = np.array([250.0, 250.0, 260.0, 260.0], dtype=np.float32)
    assert _is_plausible_target_crop_bbox(tiny_box, 512) is False

    # M8: non-finite scores sanitized to 0.9 and mixed 4/5-col arrays vstack cleanly
    unpacked_nan = _unpack_detect_bboxes_with_scores(
        (
            np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32),
            None,
            None,
            np.array([np.nan]),
        )
    )
    assert unpacked_nan.shape == (1, 5)
    assert float(unpacked_nan[0, 4]) == pytest.approx(0.9, abs=1e-5)
    stacked = _vstack_bboxes(
        [
            np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32),
            np.array([[100.0, 10.0, 140.0, 50.0, 0.85]], dtype=np.float32),
        ]
    )
    assert stacked.shape == (2, 5)

    # HIGH-5 end-to-end: retry locking onto neighbor must be rejected (no swap of neighbor!)
    worker = _make_vr_worker()
    vr = VRProcessor(worker)
    hijacked_kps = np.array(
        [[410, 210], [480, 210], [445, 255], [420, 310], [470, 310]], dtype=np.float32
    )
    worker.function_worker.run_detect.return_value = (
        np.array(
            [
                [100.0, 100.0, 200.0, 200.0],
                [215.0, 100.0, 315.0, 200.0],
            ],
            dtype=np.float32,
        ),
        None,
        None,
        np.array([0.95, 0.94], dtype=np.float32),
    )
    # Force face 0 Pass 1 + retry both to hijack onto neighbor; face 1 returns empty -> 0 swaps
    worker.function_worker.run_detect_landmark.side_effect = [
        (hijacked_kps, [], None),
        ([], [], None),
        (hijacked_kps, [], None),
        ([], [], None),
    ]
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
    with (
        patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
        patch.object(vr_module, "PerspectiveConverter", return_value=mock_pc),
        patch.object(
            vr_module,
            "project_frame_bbox_to_perspective_crop",
            side_effect=[target, neighbor, target, neighbor],
        ),
    ):
        vr.process_frame_vr180(
            equirect,
            None,
            _base_control(VR180EyeModeSelection="Single Eye"),
            threading.Event(),
        )
    assert worker.swap_core.call_count == 0


def test_vr_tiled_gated_containment_and_legacy_list_tile_return():
    """M7: Gated containment preserves unclipped small background faces inside a large
    foreground box while suppressing border-clipped fragments and comparable-scale nested
    duplicates, and legacy list returns from _detect_faces_vr_tiled do not crash."""
    valid_kps = np.array(
        [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
        dtype=np.float32,
    )
    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)
    ctrl = _base_control(
        VR180EyeModeSelection="Single Eye",
        VR180TileDetectionToggle=True,
    )

    large_fg = np.array([100.0, 50.0, 300.0, 250.0, 0.95], dtype=np.float32)
    small_bg_unclipped = np.array([170.0, 120.0, 220.0, 170.0, 0.90], dtype=np.float32)
    clipped_frag = np.array([105.0, 55.0, 200.0, 150.0, 0.54], dtype=np.float32)
    comparable_dup = np.array([120.0, 70.0, 280.0, 230.0, 0.85], dtype=np.float32)

    def _run_case(eq_boxes: np.ndarray, tile_return: Any) -> int:
        worker = _make_vr_worker()
        vr = VRProcessor(worker)
        worker.function_worker.run_detect.return_value = (
            eq_boxes,
            None,
            None,
        )
        worker.function_worker.run_detect_landmark.return_value = (
            valid_kps.copy(),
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
        with (
            patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
            patch.object(vr_module, "PerspectiveConverter", return_value=MagicMock()),
            patch.object(vr, "_detect_faces_vr_tiled", return_value=tile_return),
            patch.object(
                vr_module, "project_frame_bbox_to_perspective_crop", return_value=None
            ),
        ):
            vr.process_frame_vr180(equirect, None, ctrl, threading.Event())
        return int(worker.swap_core.call_count)

    # Sub-case A (tile vs equirect): large equirect face + unclipped small bg survives;
    # border-clipped fragment and comparable-scale nested duplicate are suppressed.
    assert (
        _run_case(
            np.array([large_fg], dtype=np.float32),
            ([small_bg_unclipped, clipped_frag, comparable_dup], [False, True, False]),
        )
        == 2
    )

    # Sub-case B (intra-tile, 0 equirect faces): same gating applies among tile boxes.
    assert (
        _run_case(
            np.empty((0, 4), dtype=np.float32),
            (
                [large_fg, small_bg_unclipped, clipped_frag, comparable_dup],
                [False, False, True, False],
            ),
        )
        == 2
    )

    # Sub-case C (legacy/mock 2-element list return, not a tuple): no mis-unpacking or crash.
    list_boxes = [
        np.array([40.0, 40.0, 140.0, 140.0, 0.95], dtype=np.float32),
        np.array([240.0, 40.0, 340.0, 140.0, 0.92], dtype=np.float32),
    ]
    assert _run_case(np.empty((0, 4), dtype=np.float32), list_boxes) == 2


def test_vr_show_landmarks_matches_2d_cascade_with_face_adj_and_203():
    """ShowLandmarksEnableToggle in VR matches Standard 2D mode:
    1. FaceAdjEnableToggle / FaceKeypointsReplaceEnableToggle alone still paint dense kps_all (cyan).
    2. LandmarksPositionAdjEnableToggle paints adjusted 5-pt landmarks (red).
    3. When base landmark mode has <= 5 pts and Expression Restorer extracts 203 pts, paints 203 pts (orange).
    """
    valid_kps5 = np.array(
        [[200, 210], [312, 210], [256, 256], [215, 310], [297, 310]],
        dtype=np.float32,
    )
    dense_68 = np.linspace(180.0, 330.0, 68 * 2, dtype=np.float32).reshape(68, 2)
    dense_203 = np.linspace(180.0, 330.0, 203 * 2, dtype=np.float32).reshape(203, 2)
    equirect = torch.zeros((3, 360, 720), dtype=torch.uint8)

    def _run_overlay(params_overrides: dict, landmark_mode: str, lm_side_effect: Any):
        worker = _make_vr_worker()
        vr = VRProcessor(worker)
        worker.function_worker.run_detect.return_value = (
            np.array([[100.0, 100.0, 200.0, 200.0, 0.95]], dtype=np.float32),
            None,
            None,
        )
        worker.function_worker.run_detect_landmark.side_effect = lm_side_effect
        worker._find_best_target_match.return_value = (
            _make_target_button(1),
            _base_params(**params_overrides),
            0.9,
        )
        mock_ec = MagicMock()
        mock_ec.calculate_theta_phi_from_bbox.return_value = (0.0, 0.0)
        mock_ec.get_perspective_crop.return_value = torch.zeros(
            (3, 512, 512), dtype=torch.uint8
        )
        mock_ec.e2p_instance = MagicMock(_img_float=None)

        painted: list[list[dict[str, Any]]] = []

        def _spy_paint(img, data):
            painted.append(data)
            return img

        ctrl = _base_control(
            VR180EyeModeSelection="Single Eye",
            ShowLandmarksEnableToggle=True,
            LandmarkDetectModelSelection=landmark_mode,
        )
        with (
            patch.object(vr_module, "EquirectangularConverter", return_value=mock_ec),
            patch.object(vr_module, "PerspectiveConverter", return_value=MagicMock()),
            patch.object(vr_module, "paint_landmarks_on_image", side_effect=_spy_paint),
        ):
            vr.process_frame_vr180(equirect, None, ctrl, threading.Event())
        assert len(painted) == 1 and len(painted[0]) == 1
        return painted[0][0]

    # 1. FaceAdjEnableToggle + FaceKeypointsReplaceEnableToggle ON (LandmarksPositionAdj OFF)
    #    -> MUST still paint dense 68-pt landmarks in cyan (0, 255, 255), NOT 5 red dots!
    drawn_dense = _run_overlay(
        {
            "FaceAdjEnableToggle": True,
            "FaceKeypointsReplaceEnableToggle": True,
            "LandmarksPositionAdjEnableToggle": False,
        },
        "68",
        [(valid_kps5.copy(), dense_68.copy(), None)],
    )
    assert drawn_dense["kps"].shape == (68, 2)
    assert drawn_dense["color"] == (0, 255, 255)

    # 2. LandmarksPositionAdjEnableToggle ON -> adjusted 5-pt landmarks in red (255, 0, 0)
    drawn_adj = _run_overlay(
        {
            "LandmarksPositionAdjEnableToggle": True,
            "EyeLeftXAmountSlider": 5.0,
        },
        "68",
        [(valid_kps5.copy(), dense_68.copy(), None)],
    )
    assert drawn_adj["kps"].shape == (5, 2)
    assert drawn_adj["color"] == (255, 0, 0)
    assert float(drawn_adj["kps"][0, 0]) == pytest.approx(205.0, abs=1e-4)

    # 3. 5-pt base landmark mode + FaceExpressionEnableBothToggle ON -> orange 203-pt cascade
    drawn_203 = _run_overlay(
        {
            "FaceExpressionEnableBothToggle": True,
            "LandmarksPositionAdjEnableToggle": False,
        },
        "5",
        [
            (valid_kps5.copy(), valid_kps5.copy(), None),  # Phase 1 5-pt
            (valid_kps5.copy(), dense_203.copy(), None),  # Pre-swap 203-pt
        ],
    )
    assert drawn_203["kps"].shape == (203, 2)
    assert drawn_203["color"] == (0, 165, 255)
