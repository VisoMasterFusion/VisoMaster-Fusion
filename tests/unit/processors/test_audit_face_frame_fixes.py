"""Regression tests for Subsystem 2 (Face & Frame Processing) audit fixes."""

from collections import OrderedDict
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pytest
import torch

from app.processors.face_detailer import FaceDetailer
from app.processors.face_detectors import FaceDetectors
from app.processors.face_editors import FaceEditors
from app.processors.face_landmark_detectors import FaceLandmarkDetectors
from app.processors.face_masks import FaceMasks
from app.processors.face_reaging import FaceReaging
from app.processors.face_restorers import FaceRestorers
from app.processors.face_swappers import FaceSwappers
from app.processors.frame_edits import FrameEdits
from app.processors.frame_enhancers import FrameEnhancers
from app.processors.perform_recast import PerformRecast
from app.processors.utils import faceutil
from app.processors.utils.dfm_model import DFMModel
from app.processors.utils.ref_ldm_kv_embedding import KVExtractor


# ---------------------------------------------------------------------------
# C-04 & H-16d & C-06 & M-11 & M-13 (faceutil)
# ---------------------------------------------------------------------------


def test_c04_arcface128_shifts_all_x_coords_without_mutating_template():
    orig_copy = faceutil.arcface_src.copy()
    tpl = faceutil.get_arcface_template(image_size=128, mode="arcface128")
    np.testing.assert_allclose(faceutil.arcface_src, orig_copy)
    np.testing.assert_allclose(tpl[:, :, 0], orig_copy[:, :, 0] + 8.0)
    np.testing.assert_allclose(tpl[:, :, 1], orig_copy[:, :, 1])


def test_h16d_umeyama_similarity_recovers_exact_transform():
    src = np.array(
        [[10.0, 20.0], [40.0, 20.0], [25.0, 45.0], [15.0, 60.0], [35.0, 60.0]],
        dtype=np.float64,
    )
    theta = np.deg2rad(30.0)
    scale = 1.5
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = np.array([12.0, -7.0])
    dst = (scale * (src @ R.T)) + t
    T = faceutil.umeyama(src, dst, True)
    pred = (src @ T[:2, :2].T) + T[:2, 2]
    np.testing.assert_allclose(pred, dst, atol=1e-5)


def test_c06_rgb_yuv_roundtrip_and_luma_weights():
    # Pure red, green, blue pixels in [0, 1]
    rgb = torch.tensor(
        [
            [[1.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    yuv = faceutil.rgb_to_yuv(rgb, normalize=False)
    torch.testing.assert_close(
        yuv[0, 0],
        torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )
    recovered = faceutil.yuv_to_rgb(yuv, normalize=False)
    torch.testing.assert_close(recovered, rgb, atol=1e-4, rtol=1e-4)


def test_m11_clahe_dark_uint8_crop_does_not_blow_out():
    # Dark uint8 RGB image (mean < 30 triggers CLAHE branch)
    img = torch.full((3, 128, 128), 10, dtype=torch.uint8)
    bbox = np.array([20, 20, 100, 100], dtype=np.float32)
    crop, _ = faceutil.warp_face_by_bounding_box_for_landmark_68(img, bbox, (64, 64))
    assert crop.dtype == torch.uint8
    # A uniform dark image must not be blown out to 255 by * 2.55 on uint8 Lab
    assert float(crop.float().mean()) < 100.0


def test_m13_convert_landmark_x_to_5_and_reinhard_guard():
    pts68 = np.arange(68 * 2, dtype=np.float32).reshape(68, 2)
    pts98 = np.arange(98 * 2, dtype=np.float32).reshape(98, 2)

    out68 = faceutil.convert_face_landmark_x_to_5(pts68)
    out98 = faceutil.convert_face_landmark_x_to_5(pts98)
    assert isinstance(out68, np.ndarray) and out68.shape == (5, 2)
    assert isinstance(out98, np.ndarray) and out98.shape == (5, 2)

    # Single valid pixel in source must not produce NaN in Reinhard transfer
    src = torch.zeros((3, 16, 16), dtype=torch.float32)
    src[:, 0, 0] = 100.0
    tgt = torch.full((3, 16, 16), 120.0, dtype=torch.float32)
    res = faceutil.apply_reinhard_color_transfer(src, tgt, mask=None, diffslider=100.0)
    assert torch.isfinite(res).all()


# ---------------------------------------------------------------------------
# C-08 (paste_back_adv & FrameEdits)
# ---------------------------------------------------------------------------


def test_c08_paste_back_adv_float_255_and_inference_tensor():
    with torch.inference_mode():
        inf_img = torch.full((3, 64, 64), 40, dtype=torch.uint8)

    crop_255_f = torch.full((3, 32, 32), 200.0, dtype=torch.float32)
    mask_1_f = torch.ones((1, 32, 32), dtype=torch.float32)
    M_c2o = np.array([[1.0, 0.0, 16.0], [0.0, 1.0, 16.0]], dtype=np.float32)

    out = faceutil.paste_back_adv(crop_255_f, M_c2o, inf_img, mask_1_f)
    assert out.dtype == torch.uint8
    assert int(out[0, 32, 32]) == 200
    assert int(out[0, 0, 0]) == 40

    # Float [0, 255] target image stays in [0, 255] scale
    float_img = torch.full((3, 64, 64), 40.0, dtype=torch.float32)
    out_f = faceutil.paste_back_adv(crop_255_f, M_c2o, float_img, mask_1_f)
    assert out_f.dtype == torch.float32
    assert pytest.approx(float(out_f[0, 32, 32]), abs=1.0) == 200.0


# ---------------------------------------------------------------------------
# C-07 (ReF_LDM_KV_Extractor._normalize_image)
# ---------------------------------------------------------------------------


def test_c07_normalize_image_consistent_across_pil_float_uint8_no_mutation():
    pil_img = Image.new("RGB", (512, 512), (255, 128, 0))
    t_u8 = (
        torch.tensor([255, 128, 0], dtype=torch.uint8)
        .view(3, 1, 1)
        .expand(3, 512, 512)
        .clone()
    )
    t_f01 = t_u8.float() / 255.0
    t_f01_orig = t_f01.clone()

    out_pil = KVExtractor._normalize_image(pil_img)
    out_u8 = KVExtractor._normalize_image(t_u8)
    out_f01 = KVExtractor._normalize_image(t_f01)

    # Caller float tensor must not be mutated
    torch.testing.assert_close(t_f01, t_f01_orig)
    torch.testing.assert_close(out_f01, out_pil, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_u8, out_pil, atol=1e-4, rtol=1e-4)
    assert pytest.approx(float(out_f01[0, 0, 0, 0]), abs=1e-4) == 1.0
    assert pytest.approx(float(out_f01[0, 2, 0, 0]), abs=1e-4) == -1.0


# ---------------------------------------------------------------------------
# C-05, H-11, H-12, H-14, M-08 (FaceMasks)
# ---------------------------------------------------------------------------


def _make_face_masks():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.model_lock = threading.Lock()
    mp.models = {}
    mp.clip_session = None
    mp.check_and_clear_pending_build.return_value = False
    fw = MagicMock()
    return FaceMasks(mp, fw), mp, fw


def test_c05_faceparser_resizes_non_512_and_teeth_helper_aligns():
    fm, mp, fw = _make_face_masks()
    sess = MagicMock()
    mp.models["FaceParser"] = sess

    img_256 = torch.zeros((3, 256, 256), dtype=torch.uint8)
    labels = fm._faceparser_labels(img_256)
    assert labels.shape == (512, 512)
    assert "FaceParser" in fm.active_models

    # Teeth helper with mismatched spatial dimensions (512 labels vs 256 image)
    labels_512 = torch.zeros((512, 512), dtype=torch.long)
    labels_512[200:240, 200:260] = 11
    bright_256 = torch.full((3, 256, 256), 220, dtype=torch.uint8)
    keep = fm._build_upper_teeth_keep_mask(labels_512, bright_256)
    assert keep is not None and keep.shape == (512, 512)


@pytest.mark.parametrize("mode", ["conv", "pool", "iter_pool"])
def test_h11_dilate_binary_erosion_vs_dilation(mode):
    fm, _, _ = _make_face_masks()
    m = torch.zeros((32, 32), dtype=torch.float32)
    m[10:22, 10:22] = 1.0
    dilated = fm._dilate_binary(m, 2, mode=mode)
    eroded = fm._dilate_binary(m, -2, mode=mode)
    assert dilated.sum() > m.sum()
    assert eroded.sum() < m.sum()
    assert eroded[16, 16] == 1.0
    assert eroded[10, 10] == 0.0


def test_h12_clip_session_published_only_after_full_init():
    fm, mp, _ = _make_face_masks()
    observed_during_to = []

    class _FakeClip:
        def __init__(self, **kwargs):
            self.ready = False

        def eval(self):
            return self

        def load_state_dict(self, state, strict=False):
            return self

        def to(self, device):
            # Must not be published yet!
            observed_during_to.append(mp.clip_session)
            self.ready = True
            return self

        def __call__(self, x, prompts):
            return (torch.zeros((len(prompts), 1, 352, 352)),)

    with (
        patch("app.processors.face_masks.CLIPDensePredT", _FakeClip),
        patch("app.processors.face_masks.torch.load", return_value={}),
    ):
        fm.run_CLIPs(torch.zeros((3, 64, 64), dtype=torch.uint8), "face", 50)

    assert observed_during_to == [None]
    assert mp.clip_session is not None and mp.clip_session.ready is True


def test_h14_apply_perceptual_diff_fallback_when_session_none():
    fm, mp, _ = _make_face_masks()
    mp.load_model.return_value = None
    swapped = torch.zeros((3, 256, 256), dtype=torch.uint8)
    orig = torch.zeros((3, 256, 256), dtype=torch.uint8)
    mask = torch.ones((1, 128, 128), dtype=torch.float32)

    res, diff = fm.apply_perceptual_diff_onnx(
        swapped, orig, mask, 0.1, 0.5, 0.0, 0.5, 1.0, "combo_relu3_3_relu3_1", False
    )
    assert res.shape == (1, 128, 128) and float(res.abs().max()) == 0.0
    assert diff.shape == (1, 128, 128) and float(diff.abs().max()) == 0.0


def test_m08_meshgrid_lru_and_clipped_restore_mouth():
    fm, _, _ = _make_face_masks()
    assert isinstance(fm._meshgrid_cache, OrderedDict)
    fm._meshgrid_cache_max_size = 3
    for s in range(10, 15):
        fm.soft_oval_mask(s, s, (s // 2, s // 2), 2, 2, device="cpu")
    assert len(fm._meshgrid_cache) == 3
    fm.unload_models()
    assert len(fm._meshgrid_cache) == 0

    # Off-screen mouth early-returns safely
    img = torch.zeros((3, 64, 64), dtype=torch.float32)
    kps = np.array([[0, 0], [0, 0], [0, 0], [-50, -50], [-40, -50]], dtype=np.float32)
    out = fm.restore_mouth(img, img.clone(), kps)
    assert out.shape == img.shape


# ---------------------------------------------------------------------------
# C-05, M-12, M-13 (FaceRestorers)
# ---------------------------------------------------------------------------


def test_c05_m12_m13_face_restorers():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {}
    mp.main_window.control = {}
    mp.main_window.fixed_unet_model_name = "UNet"
    mp.is_model_active_in_ui.return_value = False
    fr = FaceRestorers(mp, MagicMock())

    # M-13: run_ref_ldm_unet returns False when session is missing
    ok = fr.run_ref_ldm_unet(
        torch.zeros((1, 16, 8, 8)),
        torch.zeros((1,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.bool),
        torch.zeros((1,), dtype=torch.bool),
        None,
        torch.empty((1, 8, 8, 8)),
    )
    assert ok is False

    # M-12: _get_osdface_alpha uses immutable schedule without shared mutable state
    fr._osdface_alphas_cumprod = (0.9, 0.5, 0.1)
    assert fr._get_osdface_alpha(0) == (0, 0.9)
    assert fr._get_osdface_alpha(2) == (2, 0.1)

    # C-05: 256x256 input in Original mode resizes to 512 for GFPGAN and back to 256
    seen_shapes = []

    def fake_gfpgan(temp, outpred):
        seen_shapes.append(tuple(temp.shape))
        outpred.fill_(0.0)
        return True

    fr.run_GFPGAN = fake_gfpgan
    inp = torch.full((3, 256, 256), 128, dtype=torch.uint8)
    out = fr.apply_facerestorer(inp, "Original", "GFPGAN-v1.4", 100.0, 0.5, 0.5)
    assert seen_shapes == [(1, 3, 512, 512)]
    assert out.shape == (3, 256, 256)


# ---------------------------------------------------------------------------
# H-10 & H-16b (FaceDetectors)
# ---------------------------------------------------------------------------


def test_h10_and_h16b_face_detectors():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {"RetinaFace": MagicMock()}
    mp.main_window.control = {"ByteTrackEnableToggle": False}
    fd = FaceDetectors(mp, MagicMock())

    assert hasattr(fd, "_center_cache_lock")

    received_use_lmk = []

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


# ---------------------------------------------------------------------------
# H-13 (DFMModel.rct)
# ---------------------------------------------------------------------------


def test_h13_dfm_rct_computes_stats_only_on_valid_mask():
    dfm = object.__new__(DFMModel)
    # Create an image where left half is bright (mask=1) and right half is black (mask=0)
    img = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    img[:, :, :8, :] = 180
    like = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    like[:, :, :8, :] = 180
    mask = torch.zeros((1, 16, 16, 1), dtype=torch.float32)
    mask[:, :, :8, :] = 1.0

    out = dfm.rct(img, like, mask=mask, like_mask=mask, mask_cutoff=0.5)
    assert out.shape == (1, 16, 16, 3)
    # Since valid regions are identical, masked foreground should remain ~180
    assert abs(float(out[0, 4, 4, 0]) - 180.0) < 5.0


# ---------------------------------------------------------------------------
# H-15 (FrameEnhancers)
# ---------------------------------------------------------------------------


def test_h15_frame_enhancer_zeroes_output_on_channel_mismatch():
    mp = MagicMock()
    mp.model_lock = threading.Lock()
    mp.models = {}
    mp.load_model.return_value = None
    fe = FrameEnhancers(mp, MagicMock())

    img = torch.ones((1, 3, 16, 16), dtype=torch.float32)
    out = torch.full((1, 2, 16, 16), 99.0, dtype=torch.float32)
    fe._run_enhancer_model("DDColor", img, out)
    assert float(out.abs().max()) == 0.0


# ---------------------------------------------------------------------------
# H-16a & L-02 (FaceSwappers)
# ---------------------------------------------------------------------------


def test_h16a_non_contiguous_output_receives_ort_result():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {"Inswapper128": MagicMock()}
    mp.check_and_clear_pending_build.return_value = False
    fs = FaceSwappers(mp, MagicMock())

    # Capture bound output buffer pointer and write sentinel into contiguous copy
    written = []

    def fake_run(model_name, model, io_binding):
        # Write directly into the bound output tensor via ctypes
        import ctypes

        out_call = io_binding.bind_output.call_args.kwargs
        ptr = out_call["buffer_ptr"]
        arr = (ctypes.c_float * (3 * 128 * 128)).from_address(ptr)
        arr[0] = 42.0
        written.append(ptr)

    fs._run_model_with_lazy_build_check = fake_run
    non_contig = torch.zeros((1, 3, 128, 128), dtype=torch.float32).transpose(2, 3)
    assert not non_contig.is_contiguous()
    fs.run_inswapper(
        torch.zeros((1, 3, 128, 128), dtype=torch.float32),
        torch.zeros((1, 512), dtype=torch.float32),
        non_contig,
    )
    assert len(written) == 1
    assert float(non_contig[0, 0, 0, 0]) == 42.0


def test_l02_dark_uint8_not_scaled_by_255_in_recognize_embedding():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    sess = MagicMock()
    sess.get_inputs.return_value = [SimpleNamespace(name="input")]
    sess.get_outputs.return_value = [SimpleNamespace(name="output")]
    mp.models = {"Inswapper128ArcFace": sess}
    mp.check_and_clear_pending_build.return_value = False
    fw = MagicMock()
    fs = FaceSwappers(mp, fw)

    captured = []

    def fake_iobind(s, io_b):
        import ctypes

        ptr = io_b.bind_input.call_args.kwargs["buffer_ptr"]
        val = ctypes.c_float.from_address(ptr).value
        captured.append(val)

    fw.run_ort_with_iobinding.side_effect = fake_iobind
    dark_u8 = torch.ones((3, 128, 128), dtype=torch.uint8)  # max == 1
    kps = np.array([[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]], dtype=np.float32)
    fs.recognize("Inswapper128ArcFace", dark_u8, kps, "Original")
    # (1.0 - 127.5) / 127.5 ~= -0.992, NOT (255.0 - 127.5) / 127.5 == +1.0
    assert captured and captured[0] < -0.9


# ---------------------------------------------------------------------------
# H-16c (FaceLandmarkDetectors & FrameEdits) & H-26b & M-12
# ---------------------------------------------------------------------------


def test_h16c_landmark5_flips_rgb_to_bgr_before_mean():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {"FaceLandmark5": MagicMock()}
    mp.check_and_clear_pending_build.return_value = False
    fw = MagicMock()
    fld = FaceLandmarkDetectors(mp, fw)

    captured_center = []

    def fake_binding(model_name, inputs, output_names):
        inp = inputs["input"]
        captured_center.append(inp[0, :, 256, 256].tolist())
        return None

    fld._run_onnx_binding = fake_binding
    # RGB image: R=200, G=100, B=10 -> after RGB->BGR, [10, 100, 200] - [104, 117, 123]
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


def test_h16c_h26b_m12_frame_edits():
    mp = MagicMock()
    mp.device = "cpu"
    fw = MagicMock()
    fw.run_detect_landmark.return_value = (None, np.array([]), None)
    fe = FrameEdits(mp, fw)

    img = torch.full((3, 128, 256), 50, dtype=torch.uint8)
    out = fe.swap_edit_face_core(
        img,
        img,
        {"FaceEditorEnableToggle": True, "LandmarkMeanEyesToggle": False},
        {"LandmarkMeanEyesToggle": True},
    )
    assert out is img
    call_kw = fw.run_detect_landmark.call_args.kwargs
    # H-26b: reads from control (True), not parameters (False)
    assert call_kw["use_mean_eyes"] is True
    # H-16c: bbox matches actual (W, H) = (256, 128), not hardcoded 512x512
    np.testing.assert_allclose(call_kw["bbox"], [0, 0, 256, 128])


# ---------------------------------------------------------------------------
# M-09 (FaceDetailer)
# ---------------------------------------------------------------------------


def test_m09_face_detailer_constant_zero_pad_and_ffhq_validity():
    # Box touching edge of 64x64 crop: constant-0 padding decays mask at border
    mask = FaceDetailer._build_face_mask(
        64,
        (0.0, 0.0, 64.0, 64.0),
        dilation_canvas=0.0,
        feather_canvas=12.0,
        device=torch.device("cpu"),
    )
    assert float(mask[0, 32]) < 0.75

    # FFHQ validity mask is 1 at nose center and 0 at far corners
    kps = np.array([[26, 26], [38, 26], [32, 32], [28, 40], [36, 40]], dtype=np.float32)
    valid = FaceDetailer._build_ffhq_validity_mask(
        64,
        kps,
        np.array(
            [
                [192.98, 239.95],
                [318.90, 240.19],
                [256.63, 314.02],
                [201.26, 371.41],
                [313.09, 371.15],
            ],
            dtype=np.float32,
        ),
        torch.device("cpu"),
    )
    assert valid is not None
    assert float(valid[32, 32]) == pytest.approx(1.0, abs=1e-3)
    assert float(valid[0, 0]) == 0.0


# ---------------------------------------------------------------------------
# M-10 (PerformRecast), M-12 (FaceEditors), L-02 (FaceReaging)
# ---------------------------------------------------------------------------


def test_m10_perform_recast_to_input_t_does_not_mutate_caller():
    mp = MagicMock()
    mp.device = "cpu"
    pr = PerformRecast(mp, MagicMock())
    src = torch.full((3, 16, 16), 255.0, dtype=torch.float32)
    out = pr._to_input_t(src)
    assert float(src.max()) == 255.0
    assert float(out.max()) == pytest.approx(1.0)


def test_m12_face_editors_rlock_and_l02_face_reaging_cpu_error():
    mp = MagicMock()
    mp.device = "cpu"
    mp.load_model.return_value = None
    with patch.object(FaceEditors, "load_lip_array", side_effect=FileNotFoundError()):
        fe = FaceEditors(mp, MagicMock())
    assert isinstance(fe.editor_lock, type(threading.RLock()))
    fe.current_face_editor_type = "Human-Face"
    # Re-entrant call inside editor_lock must not deadlock
    with fe.editor_lock:
        fe.unload_models()
    assert fe.current_face_editor_type is None

    reager = FaceReaging(mp, MagicMock())
    inp = torch.zeros((3, 32, 32), dtype=torch.uint8)
    out = reager.apply_reaging(inp, 30.0, 60.0)
    assert out.device.type == "cpu"
