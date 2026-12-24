"""Unit tests for Phase 1 + Phase 2 ROI-only crop/paste and CPU-resident 4K frame processing."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import kornia.geometry.transform as kgm
import numpy as np
import pytest
import torch
from skimage import transform as trans

from app.helpers.miscellaneous import ParametersDict
from app.processors.utils import faceutil
from app.processors.video_utils.sequential_detector import SequentialDetector
from app.processors.workers.frame_worker import FrameWorker
from app.processors.workers.frame_worker_standard import StandardProcessor


def _make_similarity_matrix(
    cx: float,
    cy: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
    dst_size: int = 512,
) -> np.ndarray:
    t = (
        trans.SimilarityTransform(translation=(-cx, -cy))
        + trans.SimilarityTransform(rotation=np.deg2rad(angle_deg), scale=scale)
        + trans.SimilarityTransform(translation=(dst_size / 2.0, dst_size / 2.0))
    )
    return t.params[:2, :].astype(np.float32)


@pytest.mark.parametrize(
    ("cx", "cy", "scale", "angle_deg", "mode", "padding_mode"),
    [
        (960.0, 540.0, 1.3, 0.0, "bilinear", "zeros"),
        (960.0, 540.0, 1.4, 27.5, "bicubic", "zeros"),
        (960.0, 540.0, 1.2, -18.0, "bilinear", "border"),
        # Face partially crossing the top-left border
        (45.0, 60.0, 1.5, 15.0, "bilinear", "zeros"),
        # Face partially crossing the bottom-right border
        (1890.0, 1040.0, 1.25, -22.0, "bilinear", "border"),
    ],
)
def test_forward_warp_roi_matches_full_frame_warp(
    cx, cy, scale, angle_deg, mode, padding_mode
):
    rng = np.random.default_rng(42)
    h, w = 1080, 1920
    img = torch.from_numpy(rng.integers(0, 256, size=(3, h, w), dtype=np.uint8))

    M = _make_similarity_matrix(cx, cy, scale=scale, angle_deg=angle_deg, dst_size=512)
    M_t = torch.from_numpy(M).float().unsqueeze(0)

    full_out = kgm.warp_affine(
        img.unsqueeze(0).float(),
        M_t,
        dsize=(512, 512),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    ).squeeze(0)

    roi_info = faceutil.compute_forward_warp_roi(M, h, w, 512, 512, pad=4)
    assert roi_info is not None
    x1, y1, x2, y2, M_roi = roi_info
    assert (x2 - x1) < w and (y2 - y1) < h

    roi_out = kgm.warp_affine(
        img[:, y1:y2, x1:x2].unsqueeze(0).float(),
        torch.from_numpy(M_roi).float().unsqueeze(0),
        dsize=(512, 512),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    ).squeeze(0)

    diff = (full_out - roi_out).abs()
    # Inputs are random [0..255] uint8: float32 normalized grid precision (~1e-4 px * 255) is ~0.07
    assert float(diff.max().item()) < 0.15, f"max_diff={diff.max().item()}"
    assert float(diff.mean().item()) < 0.01, f"mean_diff={diff.mean().item()}"
    assert int((full_out.round().int() - roi_out.round().int()).abs().max().item()) <= 1


@pytest.mark.parametrize(
    ("cx", "cy", "scale", "angle_deg"),
    [
        (960.0, 540.0, 1.4, 0.0),
        (960.0, 540.0, 1.1, 31.0),
        (40.0, 50.0, 1.5, -14.0),
        (1880.0, 1050.0, 1.2, 20.0),
    ],
)
def test_inverse_paste_roi_matches_full_frame_composite(cx, cy, scale, angle_deg):
    rng = np.random.default_rng(7)
    h, w = 1080, 1920
    bg = torch.from_numpy(rng.integers(0, 256, size=(3, h, w), dtype=np.uint8))
    swap = torch.from_numpy(rng.integers(0, 256, size=(3, 512, 512), dtype=np.uint8))
    # Smooth interior mask (0 on edges, 1 in center)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 512), torch.linspace(-1.0, 1.0, 512), indexing="ij"
    )
    mask = ((1.0 - (xx**2 + yy**2).clamp(0.0, 1.0)) * 1.2).clamp(0.0, 1.0).unsqueeze(0)

    M_fwd = _make_similarity_matrix(
        cx, cy, scale=scale, angle_deg=angle_deg, dst_size=512
    )
    M_inv = faceutil.invertAffineTransform(M_fwd).astype(np.float32)

    # Full-frame reference
    M_inv_t = torch.from_numpy(M_inv).float().unsqueeze(0)
    swap_full = kgm.warp_affine(
        (swap.float() * mask).unsqueeze(0),
        M_inv_t,
        dsize=(h, w),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    mask_full = kgm.warp_affine(
        mask.unsqueeze(0),
        M_inv_t,
        dsize=(h, w),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    ref = (swap_full + bg.float() * (1.0 - mask_full)).clamp(0, 255).to(torch.uint8)

    # Localized ROI version
    out = bg.clone()
    paste_roi = faceutil.compute_inverse_paste_roi(M_inv, 512, 512, h, w, pad=2)
    assert paste_roi is not None
    x1, y1, x2, y2, M_local = paste_roi
    assert (x2 - x1) < w and (y2 - y1) < h

    M_local_t = torch.from_numpy(M_local).float().unsqueeze(0)
    swap_roi = kgm.warp_affine(
        (swap.float() * mask).unsqueeze(0),
        M_local_t,
        dsize=(y2 - y1, x2 - x1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    mask_roi = kgm.warp_affine(
        mask.unsqueeze(0),
        M_local_t,
        dsize=(y2 - y1, x2 - x1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    out[:, y1:y2, x1:x2] = (
        (swap_roi + out[:, y1:y2, x1:x2].float() * (1.0 - mask_roi))
        .clamp(0, 255)
        .to(torch.uint8)
    )

    # Must match within 1 LSB uint8 everywhere and 0 outside ROI
    assert int((ref.int() - out.int()).abs().max().item()) <= 1
    outside_mask = torch.ones((h, w), dtype=torch.bool)
    outside_mask[y1:y2, x1:x2] = False
    assert torch.equal(out[:, outside_mask], bg[:, outside_mask])


def test_sequential_detector_uses_downscaled_detect_and_roi_crops_on_4k():
    seen_shapes: dict[str, tuple[int, ...]] = {}
    seen_rec_kps: list[np.ndarray] = []
    seen_lm_bbox: list[np.ndarray] = []

    def fake_run_detect(img_t, *_args, **_kwargs):
        seen_shapes["detect"] = tuple(img_t.shape)
        # Return one face in the middle of the downscaled image
        dh, dw = img_t.shape[1], img_t.shape[2]
        bx1, by1, bx2, by2 = dw * 0.45, dh * 0.4, dw * 0.55, dh * 0.6
        bbox = np.array([[bx1, by1, bx2, by2]], dtype=np.float32)
        cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        kps5 = np.array(
            [
                [
                    [cx - 8, cy - 6],
                    [cx + 8, cy - 6],
                    [cx, cy],
                    [cx - 6, cy + 8],
                    [cx + 6, cy + 8],
                ]
            ],
            dtype=np.float32,
        )
        return bbox, kps5, None

    def fake_run_recognize(img_t, kps5, *_args, **_kwargs):
        seen_shapes["recognize"] = tuple(img_t.shape)
        seen_rec_kps.append(np.asarray(kps5, dtype=np.float32))
        return np.ones(512, dtype=np.float32), None

    def fake_run_landmark(img_t, bbox, kps5, **_kwargs):
        seen_shapes["landmark"] = tuple(img_t.shape)
        seen_lm_bbox.append(np.asarray(bbox, dtype=np.float32))
        # Return 68 landmarks centered at local bbox center
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        pts = np.tile(np.array([[cx, cy]], dtype=np.float32), (68, 1))
        return np.empty((0, 2), dtype=np.float32), pts, None

    fw = SimpleNamespace(
        run_detect=fake_run_detect,
        run_recognize_direct=fake_run_recognize,
        run_detect_landmark=fake_run_landmark,
        findCosineDistance=lambda _a, _b: 0.0,
    )
    mw = SimpleNamespace(
        target_faces={"t1": SimpleNamespace()},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=fw,
    )
    det = SequentialDetector(mw)
    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    control = {
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 5,
        "DetectorScoreSlider": 50,
        "LandmarkDetectToggle": True,
        "LandmarkDetectModelSelection": "68",
        "LandmarkDetectScoreSlider": 50,
        "DetectFromPointsToggle": False,
        "AutoRotationToggle": False,
        "LandmarkMeanEyesToggle": False,
        "KPSSmoothingEnableToggle": False,
    }

    with patch(
        "app.processors.video_utils.sequential_detector.find_best_target_match",
        return_value=(object(), None, 0.9),
    ):
        bboxes, kpss_5, kpss, _ = det.run(frame_4k, control, {})

    # Detector received <= 512px max side, NOT 2160x3840
    assert max(seen_shapes["detect"][1:]) <= 512
    # Recognition and landmark received small face ROIs, NOT 2160x3840
    assert seen_shapes["recognize"][1] < 2160 and seen_shapes["recognize"][2] < 3840
    assert seen_shapes["landmark"][1] < 2160 and seen_shapes["landmark"][2] < 3840
    # Returned bboxes & landmarks are accurately mapped back to 4K coordinates (~1920, ~1080)
    assert np.isclose(0.5 * (bboxes[0, 0] + bboxes[0, 2]), 1920.0, atol=20.0)
    assert np.isclose(0.5 * (bboxes[0, 1] + bboxes[0, 3]), 1080.0, atol=20.0)
    assert np.isclose(kpss[0, 0, 0], 1920.0, atol=20.0)
    assert np.isclose(kpss[0, 0, 1], 1080.0, atol=20.0)


def test_standard_processor_roi_cpu_only_uploads_face_roi_and_preserves_background():
    frame_h, frame_w = 1080, 1920
    rng = np.random.default_rng(123)
    frame_rgb = rng.integers(10, 240, size=(frame_h, frame_w, 3), dtype=np.uint8)

    kps_5 = np.array(
        [
            [920.0, 500.0],
            [1000.0, 500.0],
            [960.0, 545.0],
            [930.0, 590.0],
            [990.0, 590.0],
        ],
        dtype=np.float32,
    )
    bbox = np.array([880.0, 460.0, 1040.0, 630.0], dtype=np.float32)

    captured_swap_shapes: list[tuple[int, ...]] = []

    def fake_swap_core(roi_gpu, kps_5_local, *_args, **_kwargs):
        captured_swap_shapes.append(tuple(roi_gpu.shape))
        # Paint a distinct constant RGB marker inside the ROI center
        ch, rh, rw = roi_gpu.shape
        assert ch == 3
        roi_out = roi_gpu.clone()
        roi_out[:, rh // 4 : (3 * rh) // 4, rw // 4 : (3 * rw) // 4] = torch.tensor(
            [250, 10, 20], dtype=torch.uint8
        ).view(3, 1, 1)
        return roi_out, None, None

    default_params = {
        "SwapModelSelection": "Inswapper128",
        "DFMModelSelection": "",
        "FaceAdjEnableToggle": False,
        "FaceScaleAmountSlider": 0,
        "FaceMakeupEnableToggle": False,
        "HairMakeupEnableToggle": False,
        "EyeBrowsMakeupEnableToggle": False,
        "LipsMakeupEnableToggle": False,
        "SimilarityThresholdSlider": 50,
    }
    target_face = SimpleNamespace(
        face_id=1,
        assigned_kv_map=None,
        assigned_input_faces={},
        assigned_input_embedding={
            "Inswapper128ArcFace": np.ones(512, dtype=np.float32)
        },
        get_embedding=lambda _m: np.ones(512, dtype=np.float32),
    )

    worker = FrameWorker.__new__(FrameWorker)
    worker.is_single_frame = False
    worker.lock = threading.Lock()
    worker._MIN_FACE_PIXELS = 20
    worker.precomputed_bboxes = np.array([bbox], dtype=np.float32)
    worker.precomputed_kpss_5 = np.array([kps_5], dtype=np.float32)
    worker.precomputed_kpss = None
    worker.precomputed_kpss_203 = None
    worker.parameters = {"1": ParametersDict(default_params, default_params)}
    worker.models_processor = SimpleNamespace(
        device="cpu", device_type="cpu", model_lock=threading.RLock()
    )
    worker.main_window = SimpleNamespace(
        swapfacesButton=SimpleNamespace(isChecked=lambda: True),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        target_faces={"1": target_face},
        default_parameters=SimpleNamespace(data=default_params),
    )
    worker.function_worker = SimpleNamespace(
        run_recognize_direct=lambda img_t, _kps, _s, _m: (
            np.ones(512, dtype=np.float32),
            None,
        ),
        get_arcface_model=lambda _m: "Inswapper128ArcFace",
    )
    worker._find_best_target_match = lambda *_a, **_kw: (
        target_face,
        ParametersDict(default_params, default_params),
        0.95,
    )
    worker._apply_auto_mouth = lambda p, *_a, **_kw: p
    worker.swap_core = fake_swap_core

    control = {
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "SwapOnlyBestMatchEnableToggle": False,
        "ForceSwapToggle": True,
    }

    out_bgr = StandardProcessor(worker).process_standard_frame_roi_cpu(
        frame_rgb, control, threading.Event()
    )

    assert out_bgr.shape == (frame_h, frame_w, 3)
    assert out_bgr.flags["C_CONTIGUOUS"]
    # swap_core received a tight face ROI, NOT the full 1080x1920 frame!
    assert len(captured_swap_shapes) == 1
    assert captured_swap_shapes[0][1] < frame_h
    assert captured_swap_shapes[0][2] < frame_w

    # Far corners outside face ROI are bit-for-bit identical to original BGR
    orig_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    assert np.array_equal(out_bgr[:100, :100], orig_bgr[:100, :100])
    assert np.array_equal(out_bgr[-100:, -100:], orig_bgr[-100:, -100:])
    # Center of face has the swapped BGR marker [20, 10, 250]
    assert np.array_equal(out_bgr[540, 960], np.array([20, 10, 250], dtype=np.uint8))


def test_frame_worker_process_frame_routes_to_cpu_roi_or_full_gpu_fallback():
    def _make_worker():
        w = FrameWorker.__new__(FrameWorker)
        w.frame_number = 0
        w.last_processed_frame_number = -1
        w._last_scaling_control = None
        w.set_scaling_transforms = MagicMock()
        w.is_view_face_mask = False
        w.is_view_face_compare = False
        w.models_processor = SimpleNamespace(device="cpu", device_type="cuda")
        w.standard_processor = SimpleNamespace(
            process_standard_frame_roi_cpu=MagicMock(
                return_value=np.zeros((720, 1280, 3), dtype=np.uint8)
            ),
            process_standard_frame=MagicMock(
                return_value=torch.zeros((3, 720, 1280), dtype=torch.uint8)
            ),
        )
        w.vr_processor = SimpleNamespace(
            process_frame_vr180=MagicMock(
                return_value=torch.zeros((3, 720, 1280), dtype=torch.uint8)
            )
        )
        w.function_worker = SimpleNamespace(
            enhance_core=MagicMock(
                return_value=torch.zeros((3, 720, 1280), dtype=torch.uint8)
            )
        )
        w.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        return w

    base_control = {
        "VR180ModeEnableToggle": False,
        "FrameEnhancerEnableToggle": False,
        "FaceDetailerEnableToggle": False,
        "ManualRotationEnableToggle": False,
        "LandmarkDetectToggle": True,
        "YawNetEnableToggle": False,
        "ShowAllDetectedFacesBBoxToggle": False,
        "ShowByteTrackBBoxToggle": False,
        "ShowLandmarksEnableToggle": False,
        "ShowYawNetRingToggle": False,
    }

    # Standard HD/4K CUDA frame -> uses CPU-resident ROI fast path
    w1 = _make_worker()
    out1 = w1.process_frame(dict(base_control), threading.Event())
    assert out1.shape == (720, 1280, 3)
    w1.standard_processor.process_standard_frame_roi_cpu.assert_called_once()
    w1.standard_processor.process_standard_frame.assert_not_called()

    # Any full-frame feature (e.g. FrameEnhancer, FaceDetailer, YawNet, Overlay) -> falls back to full GPU path
    for flag in (
        "FrameEnhancerEnableToggle",
        "FaceDetailerEnableToggle",
        "ManualRotationEnableToggle",
        "YawNetEnableToggle",
        "ShowLandmarksEnableToggle",
    ):
        w_fb = _make_worker()
        ctl = dict(base_control)
        ctl[flag] = True
        w_fb.process_frame(ctl, threading.Event())
        w_fb.standard_processor.process_standard_frame_roi_cpu.assert_not_called()
        w_fb.standard_processor.process_standard_frame.assert_called_once()


def test_shift_points_preserves_all_zero_landmark_sentinels():
    """H4 regression: all-zero landmark sentinels must stay all-zero after ROI shift."""
    zeros_203 = np.zeros((203, 2), dtype=np.float32)
    shifted = StandardProcessor._shift_points(zeros_203, -240.0, -120.0)
    assert shifted is not None
    assert np.all(shifted == 0)

    valid = np.array([[300.0, 200.0], [350.0, 210.0]], dtype=np.float32)
    shifted_valid = StandardProcessor._shift_points(valid, -240.0, -120.0)
    assert shifted_valid is not None
    assert np.allclose(shifted_valid, np.array([[60.0, 80.0], [110.0, 90.0]]))


# --- ROI CPU makeup fallback & single BGR conversion regression tests ---


def test_roi_cpu_preserves_swapped_face_when_makeup_fails():
    from app.processors.workers.frame_worker_standard import StandardProcessor

    sp = StandardProcessor.__new__(StandardProcessor)
    frame_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    kps_5 = np.array(
        [[20.0, 20.0], [40.0, 20.0], [30.0, 30.0], [22.0, 42.0], [38.0, 42.0]],
        dtype=np.float32,
    )

    swapped_roi = torch.full((3, 32, 32), 200, dtype=torch.uint8)
    target_face = SimpleNamespace(
        face_id="t1",
        assigned_input_faces={},
        assigned_merged_embeddings={},
        assigned_input_embedding={"Inswapper128ArcFace": np.ones(4, dtype=np.float32)},
        assigned_kv_map=None,
        get_embedding=lambda _m: np.ones(4, dtype=np.float32),
    )

    def failing_makeup(*_a, **_kw):
        raise RuntimeError("makeup OOM")

    sp._compute_swap_union_roi = lambda *_a, **_kw: (16, 16, 48, 48)
    sp._upload_cpu_roi = lambda *_a, **_kw: torch.zeros((3, 32, 32), dtype=torch.uint8)
    sp._shift_points = lambda pts, dx, dy: (
        None if pts is None else pts + np.array([dx, dy], dtype=np.float32)
    )

    params = {
        "SwapModelSelection": "Inswapper128",
        "DFMModelSelection": "",
        "FaceMakeupEnableToggle": True,
        "HairMakeupEnableToggle": False,
        "EyeBrowsMakeupEnableToggle": False,
        "LipsMakeupEnableToggle": False,
        "FaceKeypointsReplaceEnableToggle": False,
    }
    control = {
        "swap_enabled": True,
        "edit_enabled": True,
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "SwapOnlyBestMatchEnableToggle": False,
        "ForceSwapToggle": True,
        "ShowLandmarksEnableToggle": False,
        "ShowAllDetectedFacesBBoxToggle": False,
        "ShowHeadYawEnableToggle": False,
        "FrameEnhancerEnableToggle": False,
        "SendVirtCamFramesEnableToggle": False,
        "is_view_face_compare": False,
        "is_view_face_mask": False,
    }
    sp.worker = SimpleNamespace(
        lock=threading.Lock(),
        video_processor=None,
        is_single_frame=False,
        _MIN_FACE_PIXELS=1,
        precomputed_bboxes=np.array([[10, 10, 50, 50]], dtype=np.float32),
        precomputed_kpss_5=np.array([kps_5.copy()], dtype=np.float32),
        precomputed_kpss=None,
        precomputed_kpss_203=None,
        precomputed_embeddings=(
            "Inswapper128ArcFace",
            [np.ones(4, dtype=np.float32)],
        ),
        main_window=SimpleNamespace(
            target_faces={"t1": target_face},
            swap_faces_enabled=True,
            edit_faces_enabled=True,
            view_face_compare_enabled=False,
            view_face_mask_enabled=False,
        ),
        models_processor=SimpleNamespace(device="cpu", device_type="cpu"),
        function_worker=SimpleNamespace(
            get_arcface_model=lambda _m: "Inswapper128ArcFace",
            swap_edit_face_core_makeup=failing_makeup,
        ),
        parameters={"t1": params},
        control=control,
        _find_best_target_match=lambda *_a, **_kw: (target_face, params, 99.0),
        _apply_auto_mouth=lambda p, *_a, **_kw: p,
        swap_core=lambda *_a, **_kw: (swapped_roi, None, None),
        check_cancelled=lambda: False,
    )

    out_bgr = sp.process_standard_frame_roi_cpu(
        frame_rgb,
        control=control,
        stop_event=threading.Event(),
    )

    assert np.all(out_bgr[16:48, 16:48] == 200)


def test_process_standard_frame_roi_cpu_single_bgr_conversion():
    import cv2

    from app.processors.workers.frame_worker import FrameWorker
    from app.helpers.miscellaneous import ParametersDict

    h, w = 240, 320
    frame_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    frame_rgb[:, :, 0] = 200  # R
    frame_rgb[:, :, 1] = 100  # G
    frame_rgb[:, :, 2] = 50  # B

    # Paint a distinct swapped color inside the ROI
    def fake_swap_core(roi_gpu, *_args, **_kwargs):
        out = roi_gpu.clone()
        out[0] = 10  # R
        out[1] = 20  # G
        out[2] = 240  # B
        return out, None, None

    default_params = {
        "SwapModelSelection": "Inswapper128",
        "DFMModelSelection": "",
        "SimilarityThresholdSlider": 50,
        "FaceAdjEnableToggle": False,
        "FaceScaleAmountSlider": 0,
        "FaceMakeupEnableToggle": False,
        "HairMakeupEnableToggle": False,
        "EyeBrowsMakeupEnableToggle": False,
        "LipsMakeupEnableToggle": False,
    }
    tf = SimpleNamespace(
        face_id="1",
        assigned_input_embedding={
            "Inswapper128ArcFace": np.ones(512, dtype=np.float32)
        },
        assigned_kv_map=None,
        assigned_input_faces={},
        get_embedding=lambda _m: np.ones(512, dtype=np.float32),
    )

    det_bboxes = np.array([[80.0, 60.0, 200.0, 180.0]], dtype=np.float32)
    det_kpss_5 = np.array(
        [
            [
                [115.0, 100.0],
                [165.0, 100.0],
                [140.0, 120.0],
                [120.0, 145.0],
                [160.0, 145.0],
            ]
        ],
        dtype=np.float32,
    )

    worker = FrameWorker.__new__(FrameWorker)
    worker.is_single_frame = False
    worker.lock = threading.Lock()
    worker._MIN_FACE_PIXELS = 10
    worker.precomputed_bboxes = det_bboxes
    worker.precomputed_kpss_5 = det_kpss_5
    worker.precomputed_kpss = None
    worker.precomputed_kpss_203 = None
    worker.parameters = {"1": ParametersDict(default_params, default_params)}
    worker.models_processor = SimpleNamespace(
        device=torch.device("cpu"), device_type="cpu", model_lock=threading.RLock()
    )
    worker.video_processor = SimpleNamespace(state_lock=threading.Lock(), max_threads=1)
    worker.main_window = SimpleNamespace(
        target_faces={"1": tf},
        default_parameters=SimpleNamespace(data=default_params),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        swapfacesButton=SimpleNamespace(isChecked=lambda: True),
        control={},
    )
    worker.function_worker = SimpleNamespace(
        run_detect=lambda *_a, **_kw: (det_bboxes, det_kpss_5, None),
        run_recognize_direct=lambda *_a, **_kw: (np.ones(512, dtype=np.float32), None),
        get_arcface_model=lambda _m: "Inswapper128ArcFace",
    )
    worker._apply_auto_mouth = lambda p, *_a, **_kw: p
    worker.swap_core = fake_swap_core
    worker._find_best_target_match = lambda *_a, **_kw: (
        tf,
        ParametersDict(default_params, default_params),
        0.99,
    )

    proc = StandardProcessor(worker)
    control = {
        "SwapOnlyBestMatchEnableToggle": False,
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "LandmarkDetectToggle": False,
        "ForceSwapToggle": True,
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "MaxFacesToDetectSlider": 5,
    }

    orig_cvt = cv2.cvtColor
    cvt_calls = []

    def spy_cvt(src, code, *args, **kwargs):
        cvt_calls.append((src.shape, code))
        return orig_cvt(src, code, *args, **kwargs)

    with patch.object(cv2, "cvtColor", side_effect=spy_cvt):
        out_bgr = proc.process_standard_frame_roi_cpu(
            frame_rgb, control, threading.Event()
        )

    assert out_bgr.shape == (h, w, 3) and out_bgr.dtype == np.uint8
    # Exactly one full-frame RGB->BGR conversion (lazy single-pass)
    full_frame_cvts = [c for c in cvt_calls if c[0] == (h, w, 3)]
    assert len(full_frame_cvts) == 1
    # Corner outside ROI: RGB (200, 100, 50) -> BGR (50, 100, 200)
    assert tuple(int(v) for v in out_bgr[0, 0]) == (50, 100, 200)
    # Center inside ROI: RGB (10, 20, 240) -> BGR (240, 20, 10)
    assert tuple(int(v) for v in out_bgr[120, 140]) == (240, 20, 10)


def test_frame_worker_unpacks_10_element_and_legacy_9_element_tasks():
    import queue as py_queue

    seen_meta: list[object] = []

    def _make_worker(task_tuple):
        q: py_queue.Queue = py_queue.Queue()
        q.put(task_tuple)
        q.put(None)
        fw = FrameWorker.__new__(FrameWorker)
        threading.Thread.__init__(fw, name="TestWorker")
        fw.is_pool_worker = True
        fw.frame_queue = q
        fw.stop_event = threading.Event()
        fw.main_window = SimpleNamespace(
            models_processor=SimpleNamespace(device_type="cpu", gpu_id=0)
        )
        fw.precomputed_embeddings = None
        fw.precomputed_face_metadata = None
        fw.parameters = {}
        fw.local_control_state_from_feeder = {}
        fw.process_and_emit_task = lambda: seen_meta.append(
            fw.precomputed_face_metadata
        )
        fw._cleanup_worker_caches = lambda: None
        return fw

    meta_payload = [{"track_id": 7, "locked_target_id": "2", "match_status": "matched"}]
    task_10 = (0, None, {}, {}, None, None, None, None, None, meta_payload)
    task_9 = (1, None, {}, {}, None, None, None, None, None)

    _make_worker(task_10).run()
    _make_worker(task_9).run()
    assert seen_meta == [meta_payload, None]


def test_sequential_playback_with_precomputed_face_metadata_does_not_raise_unbound_mapping():
    """Regression: Mapping must not be shadowed by local imports inside the else branch."""
    h, w = 540, 960
    frame_rgb = np.full((h, w, 3), 80, dtype=np.uint8)
    kps_5 = np.array(
        [
            [440.0, 230.0],
            [520.0, 230.0],
            [480.0, 275.0],
            [450.0, 320.0],
            [510.0, 320.0],
        ],
        dtype=np.float32,
    )
    bbox = np.array([400.0, 190.0, 560.0, 360.0], dtype=np.float32)

    default_params = {
        "SwapModelSelection": "Inswapper128",
        "DFMModelSelection": "",
        "FaceAdjEnableToggle": False,
        "FaceScaleAmountSlider": 0,
        "FaceMakeupEnableToggle": False,
        "HairMakeupEnableToggle": False,
        "EyeBrowsMakeupEnableToggle": False,
        "LipsMakeupEnableToggle": False,
        "SimilarityThresholdSlider": 50,
    }
    target_face = SimpleNamespace(
        face_id=1,
        display_name="Face 1",
        assigned_kv_map=None,
        assigned_input_faces={},
        assigned_input_embedding={
            "Inswapper128ArcFace": np.ones(512, dtype=np.float32)
        },
        get_embedding=lambda _m: np.ones(512, dtype=np.float32),
    )

    def _build_worker():
        worker = FrameWorker.__new__(FrameWorker)
        worker.is_single_frame = False
        worker.is_view_face_mask = False
        worker.is_view_face_compare = False
        worker.lock = threading.Lock()
        worker._MIN_FACE_PIXELS = 20
        worker.precomputed_bboxes = np.array([bbox], dtype=np.float32)
        worker.precomputed_kpss_5 = np.array([kps_5], dtype=np.float32)
        worker.precomputed_kpss = None
        worker.precomputed_kpss_203 = None
        worker.precomputed_embeddings = None
        worker.precomputed_face_metadata = [
            {
                "track_id": 42,
                "locked_target_id": "1",
                "match_status": "matched",
                "match_score": 0.92,
                "landmarks_rejected": False,
            }
        ]
        worker.parameters = {"1": ParametersDict(default_params, default_params)}
        worker.models_processor = SimpleNamespace(
            device=torch.device("cpu"), device_type="cpu", model_lock=threading.RLock()
        )
        worker.video_processor = SimpleNamespace(
            state_lock=threading.Lock(), max_threads=1
        )
        worker.main_window = SimpleNamespace(
            swapfacesButton=SimpleNamespace(isChecked=lambda: True),
            editFacesButton=SimpleNamespace(isChecked=lambda: False),
            target_faces={"1": target_face},
            default_parameters=SimpleNamespace(data=default_params),
        )
        worker.function_worker = SimpleNamespace(
            run_recognize_direct=lambda *_a, **_kw: (
                np.ones(512, dtype=np.float32),
                None,
            ),
            get_arcface_model=lambda _m: "Inswapper128ArcFace",
        )
        worker._find_best_target_match = lambda *_a, **_kw: (
            target_face,
            ParametersDict(default_params, default_params),
            0.92,
        )
        worker._apply_auto_mouth = lambda p, *_a, **_kw: p
        worker.swap_core = lambda img_t, *_a, **_kw: (img_t.clone(), None, None)
        return worker

    control = {
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "SwapOnlyBestMatchEnableToggle": False,
        "ForceSwapToggle": True,
        "ManualRotationEnableToggle": False,
        "ManualRotationAngleSlider": 0,
        "LandmarkDetectToggle": False,
        "YawNetEnableToggle": False,
        "ShowAllDetectedFacesBBoxToggle": False,
        "ShowByteTrackBBoxToggle": False,
        "ShowLandmarksEnableToggle": False,
        "ShowYawNetRingToggle": False,
    }

    # 1. CPU-resident ROI fast path (process_standard_frame_roi_cpu)
    out_bgr = StandardProcessor(_build_worker()).process_standard_frame_roi_cpu(
        frame_rgb, control, threading.Event()
    )
    assert out_bgr.shape == (h, w, 3)

    # 2. Full-frame GPU/tensor path (process_standard_frame)
    img_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).contiguous()
    out_tensor = StandardProcessor(_build_worker()).process_standard_frame(
        img_tensor, control, threading.Event()
    )
    assert tuple(out_tensor.shape) == (3, h, w)


def test_frame_worker_unpacks_typed_frame_detections_bundle_and_single_frame_stateless_delegation():
    """FrameWorker.run unpacks 5-tuple FrameDetections (including head_bboxes) alongside
    legacy 8/9/10-tuples, and StandardProcessor single-frame delegates to stateless run_bundle."""
    import queue as py_queue
    from app.processors.video_utils.sequential_detector import (
        FrameDetections,
        SequentialDetector,
    )

    seen_unpacks: list[tuple[object, object, object]] = []

    def _run_one(task_tuple):
        q: py_queue.Queue = py_queue.Queue()
        q.put(task_tuple)
        q.put(None)
        fw = FrameWorker.__new__(FrameWorker)
        threading.Thread.__init__(fw, name="TestBundleWorker")
        fw.is_pool_worker = True
        fw.frame_queue = q
        fw.stop_event = threading.Event()
        fw.main_window = SimpleNamespace(
            models_processor=SimpleNamespace(device_type="cpu", gpu_id=0)
        )
        fw.precomputed_embeddings = None
        fw.precomputed_face_metadata = None
        fw.precomputed_head_bboxes = None
        fw.parameters = {}
        fw.local_control_state_from_feeder = {}
        fw.process_and_emit_task = lambda: seen_unpacks.append(
            (
                fw.precomputed_bboxes,
                fw.precomputed_face_metadata,
                fw.precomputed_head_bboxes,
            )
        )
        fw._cleanup_worker_caches = lambda: None
        fw.run()

    bbox = np.array([[10.0, 10.0, 90.0, 90.0]], dtype=np.float32)
    k5 = np.zeros((1, 5, 2), dtype=np.float32)
    hb = np.array([[5.0, 5.0, 95.0, 100.0, 0.9]], dtype=np.float32)
    meta = [{"track_id": 3, "locked_target_id": "1", "match_status": "matched"}]
    bundle = FrameDetections(
        bboxes=bbox,
        kpss_5=k5,
        kpss=k5,
        kpss_203=np.empty((0, 203, 2), dtype=np.float32),
        embeddings=("Inswapper128ArcFace", [np.ones(4, dtype=np.float32)]),
        face_metadata=meta,
        head_bboxes=hb,
    )

    _run_one((0, None, {}, {}, bundle))
    _run_one((1, None, {}, {}, None))  # VR180 bypass bundle
    assert seen_unpacks[0][0] is bbox
    assert seen_unpacks[0][1] == meta
    assert seen_unpacks[0][2] is hb
    assert seen_unpacks[1] == (None, None, None)

    # Verify StandardProcessor single-frame delegates to stateless SequentialDetector.run_bundle
    emb = np.ones(4, dtype=np.float32)
    k5_sf = np.array(
        [[[200, 200], [312, 200], [256, 256], [215, 310], [297, 310]]],
        dtype=np.float32,
    )
    box_sf = np.array([[150.0, 150.0, 362.0, 362.0]], dtype=np.float32)
    target = SimpleNamespace(
        face_id="1",
        display_name="Face 1",
        assigned_kv_map=None,
        assigned_input_faces={},
        assigned_input_embedding={"Inswapper128ArcFace": emb},
        get_embedding=lambda _m: emb,
    )
    fw_stub = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            box_sf.copy(),
            k5_sf.copy(),
            None,
            np.array([0.95], dtype=np.float32),
        ),
        run_recognize_direct=lambda *_a, **_k: (emb.copy(), None),
        run_detect_landmark=lambda *_a, **_k: (
            k5_sf[0].copy(),
            np.zeros((68, 2), dtype=np.float32),
            [],
        ),
        findCosineDistance=lambda a, b: 95.0,
        get_arcface_model=lambda _m: "Inswapper128ArcFace",
    )
    mw_stub = SimpleNamespace(
        models_processor=SimpleNamespace(device="cpu", device_type="cpu"),
        function_worker=fw_stub,
        target_faces={"1": target},
        default_parameters=SimpleNamespace(
            data={
                "SwapModelSelection": "Inswapper128",
                "DFMModelSelection": "",
                "FaceAdjEnableToggle": False,
                "FaceScaleAmountSlider": 0,
                "FaceMakeupEnableToggle": False,
                "HairMakeupEnableToggle": False,
                "EyeBrowsMakeupEnableToggle": False,
                "LipsMakeupEnableToggle": False,
                "SimilarityThresholdSlider": 50,
            }
        ),
    )
    real_seq_det = SequentialDetector(mw_stub)
    bundle_spy_calls: list[dict] = []
    orig_run_bundle = real_seq_det.run_bundle

    def _spy_run_bundle(*args, **kwargs):
        bundle_spy_calls.append(dict(kwargs))
        return orig_run_bundle(*args, **kwargs)

    real_seq_det.run_bundle = _spy_run_bundle  # type: ignore[method-assign]

    worker_sf = FrameWorker.__new__(FrameWorker)
    worker_sf.is_single_frame = True
    worker_sf.frame_number = 5
    worker_sf.is_view_face_mask = False
    worker_sf.is_view_face_compare = False
    worker_sf.lock = threading.Lock()
    worker_sf._MIN_FACE_PIXELS = 20
    worker_sf.precomputed_bboxes = None
    worker_sf.precomputed_kpss_5 = None
    worker_sf.precomputed_kpss = None
    worker_sf.precomputed_kpss_203 = None
    worker_sf.precomputed_embeddings = None
    worker_sf.precomputed_face_metadata = None
    worker_sf.precomputed_head_bboxes = None
    worker_sf.parameters = {"1": dict(mw_stub.default_parameters.data)}
    worker_sf.local_control_state_from_feeder = {}
    worker_sf.models_processor = mw_stub.models_processor
    worker_sf.function_worker = fw_stub
    worker_sf.main_window = mw_stub
    worker_sf.video_processor = SimpleNamespace(
        state_lock=threading.Lock(), sequential_detector=real_seq_det
    )
    worker_sf._apply_auto_mouth = lambda params, *_a, **_k: params
    worker_sf.swap_core = lambda img, *_a, **_k: (img, None, None)

    ctrl_sf = {
        "swap_enabled": True,
        "edit_enabled": False,
        "ManualRotationEnableToggle": False,
        "ManualRotationAngleSlider": 0,
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "MaxFacesToDetectSlider": 5,
        "LandmarkDetectToggle": False,
        "LandmarkDetectModelSelection": "203",
        "DetectFromPointsToggle": False,
        "LandmarkDetectScoreSlider": 50,
        "LandmarkMeanEyesToggle": False,
        "AutoRotationToggle": False,
        "ShowAllDetectedFacesBBoxToggle": False,
        "ShowByteTrackBBoxToggle": False,
        "ShowLandmarksEnableToggle": False,
        "ShowYawNetRingToggle": False,
        "YawNetEnableToggle": False,
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "SimilarityTypeSelection": "Opal",
        "ForceSwapToggle": True,
        "SwapOnlyBestMatchEnableToggle": False,
    }
    out_sf = StandardProcessor(worker_sf).process_standard_frame(
        torch.zeros((3, 512, 512), dtype=torch.uint8), ctrl_sf, threading.Event()
    )
    assert tuple(out_sf.shape) == (3, 512, 512)
    assert len(bundle_spy_calls) == 1
    assert bundle_spy_calls[0]["stateless"] is True
    assert bundle_spy_calls[0]["skip_manual_rotation"] is True
