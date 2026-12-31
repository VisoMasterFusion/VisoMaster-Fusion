"""Unit tests for app.processors.utils.faceutil geometry, warping, and color math."""

from __future__ import annotations

import kornia.geometry.transform as kgm
import numpy as np
import pytest
from skimage import transform as trans
import torch
from torchvision.transforms import v2

from app.processors.utils import faceutil


def test_arcface128_shifts_all_x_coords_without_mutating_template():
    orig_copy = faceutil.arcface_src.copy()
    tpl = faceutil.get_arcface_template(image_size=128, mode="arcface128")
    np.testing.assert_allclose(faceutil.arcface_src, orig_copy)
    np.testing.assert_allclose(tpl[:, :, 0], orig_copy[:, :, 0] + 8.0)
    np.testing.assert_allclose(tpl[:, :, 1], orig_copy[:, :, 1])


def test_umeyama_similarity_recovers_exact_transform():
    src = np.array(
        [[10.0, 20.0], [40.0, 20.0], [25.0, 45.0], [15.0, 60.0], [35.0, 60.0]],
        dtype=np.float64,
    )
    theta = np.deg2rad(30.0)
    scale = 1.5
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    trans = np.array([12.0, -7.0])
    dst = (scale * (src @ rot.T)) + trans
    mat = faceutil.umeyama(src, dst, True)
    pred = (src @ mat[:2, :2].T) + mat[:2, 2]
    np.testing.assert_allclose(pred, dst, atol=1e-5)


def test_rgb_yuv_roundtrip_and_luma_weights():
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


def test_clahe_dark_uint8_crop_does_not_blow_out():
    img = torch.full((3, 128, 128), 10, dtype=torch.uint8)
    bbox = np.array([20, 20, 100, 100], dtype=np.float32)
    crop, _ = faceutil.warp_face_by_bounding_box_for_landmark_68(img, bbox, (64, 64))
    assert crop.dtype == torch.uint8
    assert float(crop.float().mean()) < 100.0


def test_warp_face_by_bounding_box_for_landmark_98_handles_offscreen_negative_bbox():
    img = torch.full((3, 64, 64), 128, dtype=torch.uint8)
    crop, _meta = faceutil.warp_face_by_bounding_box_for_landmark_98(
        img, np.array([-30.0, -30.0, 20.0, 20.0], dtype=np.float32), (64, 64)
    )
    assert crop is not None and crop.shape == (3, 64, 64)


def test_convert_face_landmark_x_to_5_and_68_to_5_1d_scores():
    pts68 = np.arange(68 * 2, dtype=np.float32).reshape(68, 2)
    pts98 = np.arange(98 * 2, dtype=np.float32).reshape(98, 2)

    out68 = faceutil.convert_face_landmark_x_to_5(pts68)
    out98 = faceutil.convert_face_landmark_x_to_5(pts98)
    assert isinstance(out68, np.ndarray) and out68.shape == (5, 2)
    assert isinstance(out98, np.ndarray) and out98.shape == (5, 2)

    scores_1d = np.linspace(0.5, 1.0, 68, dtype=np.float32)
    lmk5, sc5 = faceutil.convert_face_landmark_68_to_5(pts68, scores_1d)
    assert lmk5.shape == (5, 2)
    assert sc5.shape == (5,)


def test_paste_back_adv_inference_tensor_explicit_ranges_and_nan_guard():
    with torch.inference_mode():
        inf_img = torch.full((3, 64, 64), 40, dtype=torch.uint8)

    crop_255_f = torch.full((3, 32, 32), 200.0, dtype=torch.float32)
    mask_1_f = torch.ones((1, 32, 32), dtype=torch.float32)
    m_c2o = np.array([[1.0, 0.0, 16.0], [0.0, 1.0, 16.0]], dtype=np.float32)

    out = faceutil.paste_back_adv(crop_255_f, m_c2o, inf_img, mask_1_f)
    assert out.dtype == torch.uint8
    assert int(out[0, 32, 32]) == 200
    assert int(out[0, 0, 0]) == 40

    # Float [0, 255] target image stays in [0, 255] scale
    float_img = torch.full((3, 64, 64), 40.0, dtype=torch.float32)
    out_f = faceutil.paste_back_adv(crop_255_f, m_c2o, float_img, mask_1_f)
    assert out_f.dtype == torch.float32
    assert pytest.approx(float(out_f[0, 32, 32]), abs=1.0) == 200.0

    # Explicit crop_range="0_1" and img_range="0_255"
    bg = torch.full((3, 32, 32), 200, dtype=torch.uint8)
    fg_01 = torch.full((3, 16, 16), 0.5, dtype=torch.float32)
    mask_16 = torch.ones((1, 16, 16), dtype=torch.float32)
    m_small = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 8.0]], dtype=np.float32)
    out_01 = faceutil.paste_back_adv(
        fg_01, m_small, bg.clone(), mask_16, crop_range="0_1", img_range="0_255"
    )
    assert out_01.dtype == torch.uint8
    center_val = float(out_01[:, 14:18, 14:18].float().mean().item())
    assert 120.0 <= center_val <= 135.0

    # Explicit input_range="0_255" keeps 0.5 foreground dark against 200.0 background
    bg_f = torch.full((3, 32, 32), 200.0, dtype=torch.float32)
    pasted = faceutil.paste_back_adv(
        fg_01, m_small, bg_f.clone(), mask_16, input_range="0_255"
    )
    assert float(pasted[:, 12:20, 12:20].mean().item()) < 1.0
    assert 195.0 <= float(pasted[:, 0:4, 0:4].mean().item()) <= 205.0

    # Non-finite transform returns original image safely
    bad_m = np.array([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    unchanged = faceutil.paste_back_adv(fg_01, bad_m, bg.clone(), mask_16)
    assert torch.equal(unchanged, bg)


def test_warp_affine_torchvision_uint8_bicubic_clamps_without_wraparound():
    img = torch.zeros((3, 64, 64), dtype=torch.uint8)
    img[:, 16:48, 16:48] = 255
    mat = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]], dtype=np.float32)
    warped = faceutil.warp_affine_torchvision(
        img, mat, (64, 64), interpolation_value=v2.InterpolationMode.BICUBIC
    )
    assert warped.dtype == torch.uint8
    assert int(warped.min().item()) >= 0 and int(warped.max().item()) <= 255
    assert int(warped[:, 0:12, 0:12].max().item()) < 30


def test_reinhard_color_transfer_preserves_float32_and_guards_single_pixel():
    # Single valid pixel in source must not produce NaN
    src_single = torch.zeros((3, 16, 16), dtype=torch.float32)
    src_single[:, 0, 0] = 100.0
    tgt = torch.full((3, 16, 16), 120.0, dtype=torch.float32)
    res_single = faceutil.apply_reinhard_color_transfer(
        src_single, tgt, mask=None, diffslider=100.0
    )
    assert torch.isfinite(res_single).all()

    # Preserves float32 target dtype with float32 or uint8 source
    src_f32 = torch.full((3, 32, 32), 140.0, dtype=torch.float32)
    tgt_f32 = torch.full((3, 32, 32), 100.0, dtype=torch.float32)
    out = faceutil.apply_reinhard_color_transfer(src_f32, tgt_f32, 50)
    assert out.dtype == torch.float32
    assert out.shape == tgt_f32.shape

    res_zero = faceutil.apply_reinhard_color_transfer(
        torch.zeros((3, 16, 16), dtype=torch.uint8),
        torch.zeros((3, 16, 16), dtype=torch.float32),
        50.0,
    )
    assert res_zero.dtype == torch.float32


def test_histogram_matching_and_adain_preserve_float32_and_handle_empty_masks():
    src_u8 = torch.full((3, 16, 16), 120, dtype=torch.uint8)
    tgt_f32 = torch.full((3, 16, 16), 140.0, dtype=torch.float32)

    res_hist = faceutil.histogram_matching(src_u8, tgt_f32, 50.0)
    assert res_hist.dtype == torch.float32

    tiny_float_mask = torch.full((1, 16, 16), 0.01, dtype=torch.float32)
    res_hist_m = faceutil.histogram_matching_withmask(
        src_u8, tgt_f32, tiny_float_mask, 100.0
    )
    assert res_hist_m.dtype == torch.float32
    assert torch.allclose(res_hist_m, tgt_f32)

    zero_mask = torch.zeros((1, 16, 16), dtype=torch.float32)
    res_adain = faceutil.apply_adain_color_transfer(tgt_f32, src_u8, zero_mask, 100.0)
    assert res_adain.dtype == torch.float32
    assert torch.isfinite(res_adain).all()
    assert torch.allclose(res_adain, tgt_f32)


def test_estimate_norm_returns_finite_fallback_on_nan_landmarks():
    nan_lmk = np.full((5, 2), np.nan, dtype=np.float32)
    mat, _idx = faceutil.estimate_norm(nan_lmk)
    assert (
        isinstance(mat, np.ndarray) and mat.shape == (2, 3) and np.all(np.isfinite(mat))
    )


def test_gaussian_kernel_cache_is_bounded_lru():
    faceutil.clear_faceutil_caches()
    try:
        for i in range(80):
            faceutil.get_gaussian_kernel(1.0 + i * 0.01, 5)
        assert (
            len(faceutil._gaussian_kernel_cache) == faceutil._GAUSSIAN_KERNEL_CACHE_MAX
        )
    finally:
        faceutil.clear_faceutil_caches()


# ---------------------------------------------------------------------------
# P1 Coverage: sRGB gamma, RGB<->LAB round-trips & 106/203/478->5 landmarks
# ---------------------------------------------------------------------------


def test_srgb_gamma_and_rgb_lab_round_trips():
    srgb = torch.linspace(0.0, 1.0, steps=48, dtype=torch.float32).view(3, 4, 4)
    linear = faceutil.gamma_decode_srgb_to_linear_rgb(srgb)
    recovered = faceutil.gamma_encode_linear_rgb_to_srgb(linear)
    torch.testing.assert_close(recovered, srgb, atol=1e-4, rtol=1e-4)

    # Clamps out-of-range inputs cleanly (Kornia expects (*, 3, H, W))
    oob = torch.tensor([[[-0.5, 1.5]]] * 3, dtype=torch.float32)
    clamped = faceutil.gamma_decode_srgb_to_linear_rgb(oob)
    assert float(clamped[0, 0, 0].item()) == 0.0
    assert float(clamped[0, 0, 1].item()) == 1.0

    # 3D (C, H, W) normalized [0, 1] round-trip
    lab_3d = faceutil.rgb_to_lab(srgb, normalize=False)
    rgb_3d = faceutil.lab_to_rgb(lab_3d, normalize=False)
    assert lab_3d.shape == srgb.shape
    torch.testing.assert_close(rgb_3d, srgb, atol=2e-3, rtol=2e-3)

    # 4D (B, C, H, W) uint8-scale [0, 255] round-trip with normalize=True
    rgb_255 = (srgb * 255.0).unsqueeze(0)
    lab_4d = faceutil.rgb_to_lab(rgb_255, normalize=True)
    rec_255 = faceutil.lab_to_rgb(lab_4d, normalize=True)
    assert lab_4d.shape == rgb_255.shape
    torch.testing.assert_close(rec_255, rgb_255, atol=0.6, rtol=1e-2)


def test_convert_face_landmarks_106_203_478_to_5():
    ratio = faceutil._EYE_CORNER_UPWARD_OFFSET_RATIO

    def _expected_compensated(le, re, ll, lr):
        offset = (0.5 * (le + re) - 0.5 * (ll + lr)) * ratio
        return le + offset, re + offset

    # 68 always uses rigid eye corners [36, 39] / [42, 45] with upward compensation
    lm68 = np.arange(68 * 2, dtype=np.float32).reshape(68, 2)
    out68, _ = faceutil.convert_face_landmark_68_to_5(lm68, [])
    exp68_le, exp68_re = _expected_compensated(
        lm68[[36, 39]].mean(axis=0),
        lm68[[42, 45]].mean(axis=0),
        lm68[48],
        lm68[54],
    )
    np.testing.assert_allclose(out68[0], exp68_le, atol=1e-5)
    np.testing.assert_allclose(out68[1], exp68_re, atol=1e-5)
    np.testing.assert_allclose(out68[2:], lm68[[30, 48, 54]])

    # 98: pupils 96/97 when False, rigid corners [60, 64] / [68, 72] + compensation when True
    lm98 = np.arange(98 * 2, dtype=np.float32).reshape(98, 2)
    scores98 = np.linspace(0.1, 1.0, 98, dtype=np.float32)
    out98_direct, sc98_direct = faceutil.convert_face_landmark_98_to_5(
        lm98, scores98, use_mean_eyes=False
    )
    np.testing.assert_allclose(out98_direct, lm98[[96, 97, 54, 76, 82]])
    np.testing.assert_allclose(sc98_direct, scores98[[96, 97, 54, 76, 82]])
    out98_mean, sc98_mean = faceutil.convert_face_landmark_98_to_5(
        lm98, scores98, use_mean_eyes=True
    )
    exp98_le, exp98_re = _expected_compensated(
        lm98[[60, 64]].mean(axis=0),
        lm98[[68, 72]].mean(axis=0),
        lm98[76],
        lm98[82],
    )
    np.testing.assert_allclose(out98_mean[0], exp98_le, atol=1e-5)
    np.testing.assert_allclose(out98_mean[1], exp98_re, atol=1e-5)
    np.testing.assert_allclose(sc98_mean[0], scores98[[60, 64]].mean(), atol=1e-5)
    np.testing.assert_allclose(sc98_mean[1], scores98[[68, 72]].mean(), atol=1e-5)
    np.testing.assert_allclose(
        faceutil.convert_face_landmark_x_to_5(lm98, use_mean_eyes=True), out98_mean
    )

    # 106: pupils 38/88 when False, rigid corners [35, 39] / [89, 93] + compensation when True
    lm106 = np.arange(106 * 2, dtype=np.float32).reshape(106, 2)
    out106 = faceutil.convert_face_landmark_106_to_5(lm106)
    assert out106.shape == (5, 2)
    np.testing.assert_allclose(out106, lm106[[38, 88, 86, 52, 61]])
    out106_mean = faceutil.convert_face_landmark_106_to_5(lm106, use_mean_eyes=True)
    exp106_le, exp106_re = _expected_compensated(
        lm106[[35, 39]].mean(axis=0),
        lm106[[89, 93]].mean(axis=0),
        lm106[52],
        lm106[61],
    )
    np.testing.assert_allclose(out106_mean[0], exp106_le, atol=1e-5)
    np.testing.assert_allclose(out106_mean[1], exp106_re, atol=1e-5)
    np.testing.assert_allclose(
        faceutil.convert_face_landmark_x_to_5(lm106, use_mean_eyes=True), out106_mean
    )

    # 203: pupils 197/198 when False, rigid corners [0, 12] / [24, 36] + compensation when True
    lm203 = np.arange(203 * 2, dtype=np.float32).reshape(203, 2)
    out203_direct = faceutil.convert_face_landmark_203_to_5(lm203, use_mean_eyes=False)
    np.testing.assert_allclose(out203_direct, lm203[[197, 198, 201, 48, 66]])
    out203_mean = faceutil.convert_face_landmark_203_to_5(lm203, use_mean_eyes=True)
    exp203_le, exp203_re = _expected_compensated(
        lm203[[0, 12]].mean(axis=0),
        lm203[[24, 36]].mean(axis=0),
        lm203[48],
        lm203[66],
    )
    np.testing.assert_allclose(out203_mean[0], exp203_le, atol=1e-5)
    np.testing.assert_allclose(out203_mean[1], exp203_re, atol=1e-5)

    # 314: pupils 312/313 when False, rigid corners [28, 126] / [186, 283] + compensation when True
    lm314 = np.arange(314 * 2, dtype=np.float32).reshape(314, 2)
    out314_direct, _ = faceutil.convert_face_landmark_314_to_5(
        lm314, np.array([]), use_mean_eyes=False
    )
    np.testing.assert_allclose(out314_direct, lm314[[312, 313, 154, 51, 258]])
    out314_mean, _ = faceutil.convert_face_landmark_314_to_5(
        lm314, np.array([]), use_mean_eyes=True
    )
    exp314_le, exp314_re = _expected_compensated(
        lm314[faceutil.LANDMARK_314_EYE_LEFT_CORNERS].mean(axis=0),
        lm314[faceutil.LANDMARK_314_EYE_RIGHT_CORNERS].mean(axis=0),
        lm314[faceutil.LANDMARK_314_LIP_LEFT],
        lm314[faceutil.LANDMARK_314_LIP_RIGHT],
    )
    np.testing.assert_allclose(out314_mean[0], exp314_le, atol=1e-5)
    np.testing.assert_allclose(out314_mean[1], exp314_re, atol=1e-5)

    # 478: iris centers 468/473 when False, rigid corners [33, 133] / [362, 263] + compensation when True
    lm478 = np.arange(478 * 2, dtype=np.float32).reshape(478, 2)
    out478_direct = faceutil.convert_face_landmark_478_to_5(lm478, use_mean_eyes=False)
    np.testing.assert_allclose(out478_direct, lm478[[468, 473, 4, 61, 291]])
    out478_mean = faceutil.convert_face_landmark_478_to_5(lm478, use_mean_eyes=True)
    exp478_le, exp478_re = _expected_compensated(
        lm478[[33, 133]].mean(axis=0),
        lm478[[362, 263]].mean(axis=0),
        lm478[61],
        lm478[291],
    )
    np.testing.assert_allclose(out478_mean[0], exp478_le, atol=1e-5)
    np.testing.assert_allclose(out478_mean[1], exp478_re, atol=1e-5)


def test_mean_eyes_rotation_blink_gaze_and_profile_invariance():
    # Canonical upright synthetic face geometry (eye corners at y=210, lips at y=350)
    le_corners = np.array([[170.0, 210.0], [210.0, 210.0]], dtype=np.float32)
    re_corners = np.array([[302.0, 210.0], [342.0, 210.0]], dtype=np.float32)
    nose = np.array([256.0, 280.0], dtype=np.float32)
    lip_l = np.array([216.0, 350.0], dtype=np.float32)
    lip_r = np.array([296.0, 350.0], dtype=np.float32)
    center = np.array([256.0, 256.0], dtype=np.float32)

    specs = [
        (68, [36, 39], [42, 45], 30, 48, 54),
        (98, [60, 64], [68, 72], 54, 76, 82),
        (106, [35, 39], [89, 93], 86, 52, 61),
        (203, [0, 12], [24, 36], 201, 48, 66),
        (
            314,
            faceutil.LANDMARK_314_EYE_LEFT_CORNERS,
            faceutil.LANDMARK_314_EYE_RIGHT_CORNERS,
            faceutil.LANDMARK_314_NOSE_TIP,
            faceutil.LANDMARK_314_LIP_LEFT,
            faceutil.LANDMARK_314_LIP_RIGHT,
        ),
        (478, [33, 133], [362, 263], 4, 61, 291),
    ]

    def _rotate_pts(pts: np.ndarray, deg: float) -> np.ndarray:
        rad = np.deg2rad(deg)
        c, s = np.cos(rad), np.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return ((pts.astype(np.float64) - center) @ rot.T + center).astype(np.float32)

    # 1. Exact rotation invariance across 0, 37, 90, 180, 270 deg for all 6 topologies
    for count, le_idx, re_idx, nose_idx, ll_idx, lr_idx in specs:
        pts = np.zeros((count, 2), dtype=np.float32)
        pts[le_idx] = le_corners
        pts[re_idx] = re_corners
        pts[nose_idx] = nose
        pts[ll_idx] = lip_l
        pts[lr_idx] = lip_r
        base_5 = faceutil.convert_face_landmark_x_to_5(pts, use_mean_eyes=True)
        assert base_5[0, 1] == pytest.approx(
            210.0 - 140.0 * faceutil._EYE_CORNER_UPWARD_OFFSET_RATIO, abs=1e-4
        )
        for angle in (0.0, 37.0, 90.0, 180.0, 270.0):
            rot_pts = _rotate_pts(pts, angle)
            rot_5 = faceutil.convert_face_landmark_x_to_5(rot_pts, use_mean_eyes=True)
            np.testing.assert_allclose(rot_5, _rotate_pts(base_5, angle), atol=1e-4)

    # 2. Blink & gaze invariance on 203 (upper lids 6/30 and pupils 197/198 must not move mean eyes)
    pts203 = np.zeros((203, 2), dtype=np.float32)
    pts203[[0, 12]] = le_corners
    pts203[[24, 36]] = re_corners
    pts203[201] = nose
    pts203[48] = lip_l
    pts203[66] = lip_r
    pts203[[6, 30]] = [[190.0, 195.0], [322.0, 195.0]]
    pts203[[18, 42]] = [[190.0, 222.0], [322.0, 222.0]]
    pts203[[197, 198]] = [[190.0, 206.0], [322.0, 206.0]]
    open_5 = faceutil.convert_face_landmark_203_to_5(pts203, use_mean_eyes=True)
    open_pt2 = faceutil.parse_pt2_from_pt203(pts203, use_mean_eyes=True)

    pts203_blink_gaze = pts203.copy()
    pts203_blink_gaze[[6, 30]] = pts203[[18, 42]]
    pts203_blink_gaze[[197, 198]] = [[208.0, 218.0], [340.0, 218.0]]
    np.testing.assert_allclose(
        faceutil.convert_face_landmark_203_to_5(pts203_blink_gaze, use_mean_eyes=True),
        open_5,
        atol=0.0,
    )
    np.testing.assert_allclose(
        faceutil.parse_pt2_from_pt203(pts203_blink_gaze, use_mean_eyes=True),
        open_pt2,
        atol=0.0,
    )

    # 3. Gaze invariance on 478 (moving iris center + ring 468..477 must not move mean eyes)
    pts478 = np.zeros((478, 2), dtype=np.float32)
    pts478[[33, 133]] = le_corners
    pts478[[362, 263]] = re_corners
    pts478[4] = nose
    pts478[61] = lip_l
    pts478[291] = lip_r
    pts478[468:478] = 200.0
    base478_5 = faceutil.convert_face_landmark_478_to_5(pts478, use_mean_eyes=True)
    base478_pt2 = faceutil.parse_pt2_from_pt478(pts478, use_mean_eyes=True)

    pts478_gaze = pts478.copy()
    pts478_gaze[468:478] += np.array([25.0, -15.0], dtype=np.float32)
    np.testing.assert_allclose(
        faceutil.convert_face_landmark_478_to_5(pts478_gaze, use_mean_eyes=True),
        base478_5,
        atol=0.0,
    )
    np.testing.assert_allclose(
        faceutil.parse_pt2_from_pt478(pts478_gaze, use_mean_eyes=True),
        base478_pt2,
        atol=0.0,
    )

    # 4. Extreme side profile where eye_left == eye_right (eye_dist == 0) remains finite and shifts along mouth->eye
    profile_eye = np.array([250.0, 200.0], dtype=np.float32)
    profile_lip = np.array([260.0, 340.0], dtype=np.float32)
    comp_le, comp_re = faceutil._compensate_eye_corner_offset(
        profile_eye, profile_eye, profile_lip, profile_lip
    )
    expected_profile = (
        profile_eye
        + (profile_eye - profile_lip) * faceutil._EYE_CORNER_UPWARD_OFFSET_RATIO
    )
    assert np.all(np.isfinite(comp_le)) and np.all(np.isfinite(comp_re))
    np.testing.assert_allclose(comp_le, expected_profile, atol=1e-5)
    np.testing.assert_allclose(comp_re, expected_profile, atol=1e-5)


# --- Fast GPU warp/blur, Umeyama, and zero-sync color transfer regression tests ---


def _make_affine_matrix(
    cx: float, cy: float, scale: float, angle_deg: float, dst_size: int
) -> np.ndarray:
    t = (
        trans.SimilarityTransform(translation=(-cx, -cy))
        + trans.SimilarityTransform(rotation=np.deg2rad(angle_deg), scale=scale)
        + trans.SimilarityTransform(translation=(dst_size / 2.0, dst_size / 2.0))
    )
    return t.params[:2, :].astype(np.float32)


@pytest.mark.parametrize(
    ("mode", "padding_mode", "align_corners"),
    [
        ("bilinear", "zeros", True),
        ("bilinear", "border", True),
        ("bicubic", "zeros", True),
        ("bilinear", "zeros", False),
    ],
)
def test_warp_affine_fast_matches_kornia(
    mode: str, padding_mode: str, align_corners: bool
):
    rng = np.random.default_rng(123)
    img = torch.from_numpy(
        rng.uniform(0.0, 255.0, size=(4, 512, 512)).astype(np.float32)
    )
    M = _make_affine_matrix(240.0, 260.0, scale=1.18, angle_deg=-19.5, dst_size=320)

    ref = kgm.warp_affine(
        img.unsqueeze(0),
        torch.from_numpy(M).unsqueeze(0),
        dsize=(320, 320),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    ).squeeze(0)

    out = faceutil.warp_affine_fast(
        img,
        M,
        dsize=(320, 320),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

    assert out.shape == ref.shape
    # Float64 inverse in warp_affine_fast vs float32 inverse in kornia: < 0.03 on [0..255] random noise (<= 1 LSB uint8)
    max_diff = float((out - ref).abs().max().item())
    assert max_diff < 0.05, f"max_diff={max_diff}"
    assert int((out.round().int() - ref.round().int()).abs().max().item()) <= 1


@pytest.mark.parametrize(("k", "sigma"), [(1, 0.5), (3, 0.8), (11, 2.2), (25, 5.0)])
def test_gaussian_blur_fast_matches_torchvision(k: int, sigma: float):
    torch.manual_seed(7)
    x3 = torch.rand((3, 128, 128), dtype=torch.float32)
    x4 = torch.rand((2, 1, 64, 64), dtype=torch.float32)

    ref3 = v2.functional.gaussian_blur(x3, kernel_size=[k, k], sigma=[sigma, sigma])
    out3 = faceutil.gaussian_blur_fast(x3, kernel_size=k, sigma=sigma)
    assert float((out3 - ref3).abs().max().item()) < 1e-5

    ref4 = v2.functional.gaussian_blur(x4, kernel_size=[k, k], sigma=[sigma, sigma])
    out4 = faceutil.gaussian_blur_fast(x4, kernel_size=k, sigma=sigma)
    assert float((out4 - ref4).abs().max().item()) < 1e-5


def test_estimate_norm_matches_skimage_umeyama():
    rng = np.random.default_rng(99)
    base_kps = np.array(
        [
            [190.0, 210.0],
            [310.0, 205.0],
            [252.0, 268.0],
            [208.0, 330.0],
            [298.0, 326.0],
        ],
        dtype=np.float32,
    )
    for _ in range(10):
        jitter = rng.normal(0.0, 8.0, size=base_kps.shape).astype(np.float32)
        lmk = base_kps + jitter

        M_fast, idx_fast = faceutil.estimate_norm(lmk, 256, mode="arcfacemap")

        # Reference via skimage.transform.SimilarityTransform loop
        best_err = float("inf")
        best_M = None
        best_idx = 0
        ratio = 256.0 / 112.0
        for i in range(faceutil.src_map[112].shape[0]):
            dst = faceutil.src_map[112][i] * ratio
            if hasattr(trans.SimilarityTransform, "from_estimate"):
                t = trans.SimilarityTransform.from_estimate(lmk, dst)
            else:
                t = trans.SimilarityTransform()
                t.estimate(lmk, dst)
            M_cand = t.params[0:2, :]
            pred = np.hstack([lmk, np.ones((5, 1))]) @ M_cand.T
            err = float(np.sum(np.sqrt(np.sum((pred - dst) ** 2, axis=1))))
            if err < best_err:
                best_err = err
                best_M = M_cand
                best_idx = i

        assert idx_fast == best_idx
        assert np.allclose(M_fast, best_M, atol=1e-4)


def test_warp_face_by_bounding_box_and_landmark_variants():
    rng = np.random.default_rng(17)
    img = torch.from_numpy(rng.integers(0, 256, size=(3, 720, 1280), dtype=np.uint8))
    bbox = np.array([420.0, 180.0, 660.0, 440.0], dtype=np.float32)

    crop68, M68 = faceutil.warp_face_by_bounding_box_for_landmark_68(
        img, bbox, (256, 256)
    )
    assert crop68.shape == (3, 256, 256)
    assert M68.shape == (2, 3)

    crop98, box98 = faceutil.warp_face_by_bounding_box_for_landmark_98(
        img, bbox, (256, 256)
    )
    assert crop98.shape == (3, 256, 256)
    assert len(box98) == 5
    assert crop98.dtype == torch.uint8

    # Also check warp_face_by_bounding_box ROI-sliced vs full warp
    crop_bb, M_bb = faceutil.warp_face_by_bounding_box(img, bbox, image_size=256)
    ref_bb = (
        kgm.warp_affine(
            img.unsqueeze(0).float(),
            torch.from_numpy(M_bb).float().unsqueeze(0),
            dsize=(256, 256),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        .squeeze(0)
        .to(torch.uint8)
    )
    assert int((crop_bb.int() - ref_bb.int()).abs().max().item()) <= 1


def test_paste_back_adv_packed_warp_matches_unpacked():
    rng = np.random.default_rng(31)
    target = torch.from_numpy(rng.integers(0, 256, size=(3, 480, 640), dtype=np.uint8))
    crop = torch.from_numpy(rng.integers(0, 256, size=(3, 256, 256), dtype=np.uint8))
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, 256), torch.linspace(-1, 1, 256), indexing="ij"
    )
    mask = ((1.0 - (xx**2 + yy**2)).clamp(0.0, 1.0)).unsqueeze(0)

    M = _make_affine_matrix(320.0, 240.0, scale=1.1, angle_deg=14.0, dst_size=256)
    IM = faceutil.invertAffineTransform(M)
    out = faceutil.paste_back_adv(crop, IM, target.clone(), mask)

    IM_t = torch.from_numpy(IM).float().unsqueeze(0)
    w_crop = kgm.warp_affine(
        crop.float().unsqueeze(0),
        IM_t,
        dsize=(480, 640),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    w_mask = kgm.warp_affine(
        mask.float().unsqueeze(0),
        IM_t,
        dsize=(480, 640),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    ref = (
        (w_mask * w_crop + (1.0 - w_mask) * target.float())
        .clamp(0, 255)
        .to(torch.uint8)
    )

    assert int((out.int() - ref.int()).abs().max().item()) <= 1


def test_color_transfer_functions_zero_sync_and_edge_masks():
    rng = np.random.default_rng(55)
    src = torch.from_numpy(rng.integers(20, 235, size=(3, 128, 128), dtype=np.uint8))
    dst = torch.from_numpy(rng.integers(20, 235, size=(3, 128, 128), dtype=np.uint8))
    mask_valid = torch.zeros((1, 128, 128), dtype=torch.float32)
    mask_valid[:, 32:96, 32:96] = 1.0
    mask_empty = torch.zeros((1, 128, 128), dtype=torch.float32)

    # Histogram matching unmasked & masked vs numpy reference CDF
    h_out = faceutil.histogram_matching(src, dst, 100)
    assert h_out.shape == dst.shape and h_out.dtype == torch.uint8
    assert torch.isfinite(h_out.float()).all()

    hm_out = faceutil.histogram_matching_withmask(src, dst, mask_valid, 100)
    assert hm_out.shape == dst.shape and hm_out.dtype == torch.uint8
    # Verify exact identity when source == target (zero banding / zero darkening)
    id_out = faceutil.histogram_matching(src, src, 100)
    assert torch.equal(id_out, src)
    id_mask_out = faceutil.histogram_matching_withmask(src, src, mask_valid, 100)
    assert torch.equal(id_mask_out, src)
    # Verify shadows 0..25 preserve smooth monotonicity with no dark cutoff contour at <= 11
    dark_ramp = (
        torch.arange(0, 26, dtype=torch.uint8).view(1, 1, 26).expand(3, 26, 26).clone()
    )
    dark_out = faceutil.histogram_matching(dark_ramp, dark_ramp, 100)
    assert torch.equal(dark_out, dark_ramp)
    dark_src_lifted = (dark_ramp.int() + 5).clamp(0, 255).to(torch.uint8)
    dark_mask = torch.ones((1, 26, 26), dtype=torch.float32)
    dark_matched = faceutil.histogram_matching_withmask(
        dark_src_lifted, dark_ramp, dark_mask, 100
    )
    # Dark gray pixels (e.g. 5..11) must be matched smoothly, not left untouched
    assert int(dark_matched[0, 0, 8].item()) >= 12
    # Empty mask must be a clean no-op
    hm_empty = faceutil.histogram_matching_withmask(src, dst, mask_empty, 100)
    assert torch.equal(hm_empty, dst)

    # Reinhard unmasked, masked, and empty mask
    r_out = faceutil.apply_reinhard_color_transfer(src, dst, 80)
    assert r_out.shape == dst.shape and torch.isfinite(r_out.float()).all()
    rm_out = faceutil.apply_reinhard_color_transfer(src, dst, 80, mask=mask_valid)
    assert rm_out.shape == dst.shape and torch.isfinite(rm_out.float()).all()
    rm_empty = faceutil.apply_reinhard_color_transfer(src, dst, 80, mask=mask_empty)
    assert torch.isfinite(rm_empty.float()).all()

    # AdaIN valid & empty mask
    a_out = faceutil.apply_adain_color_transfer(
        dst, src, mask_valid, 80, calc_mask=mask_valid
    )
    assert a_out.shape == dst.shape and torch.isfinite(a_out.float()).all()
    a_empty = faceutil.apply_adain_color_transfer(
        dst, src, mask_empty, 80, calc_mask=mask_empty
    )
    assert torch.equal(a_empty, dst)


def test_calc_face_yaw_pitch_is_roll_invariant_and_src_map_has_five_templates():
    assert faceutil.src_map[112].shape == (5, 5, 2)

    # Upright frontal face
    kps = np.array(
        [[40.0, 50.0], [80.0, 50.0], [60.0, 70.0], [45.0, 90.0], [75.0, 90.0]],
        dtype=np.float32,
    )
    yaw0, pitch0 = faceutil.calc_face_yaw_pitch(kps)
    assert abs(yaw0) < 1e-3
    assert abs(pitch0) < 1e-3

    # Rotate 90 degrees (lying down): de-rolled yaw/pitch must remain identical
    center = np.array([60.0, 70.0], dtype=np.float32)
    for deg in (45.0, 90.0, -75.0):
        rad = np.radians(deg)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        kps_rot = (kps - center) @ rot.T + center
        y_r, p_r = faceutil.calc_face_yaw_pitch(kps_rot)
        assert abs(y_r - yaw0) < 1e-3
        assert abs(p_r - pitch0) < 1e-3


def test_warp_face_by_landmark_5_honors_bicubic_and_rounds_uint8():
    from torchvision.transforms import v2

    # Constant 100 image warped with subpixel translation must stay 100 (no -0.5 LSB floor drop)
    img = torch.full((3, 128, 128), 100, dtype=torch.uint8)
    kps = faceutil.arcface_src[0].copy() + np.array([0.37, 0.41], dtype=np.float32)
    warped_bi, _ = faceutil.warp_face_by_face_landmark_5(
        img,
        kps,
        image_size=112,
        mode="arcface112",
        interpolation=v2.InterpolationMode.BILINEAR,
    )
    warped_bc, _ = faceutil.warp_face_by_face_landmark_5(
        img,
        kps,
        image_size=112,
        mode="arcface112",
        interpolation=v2.InterpolationMode.BICUBIC,
    )
    assert int(warped_bi[0, 56, 56].item()) == 100
    assert int(warped_bc[0, 56, 56].item()) == 100


def test_estimate_face_roll_and_extreme_profile_yaw_pitch():
    # Upright frontal face -> ~0 deg roll
    kps_upright = np.array(
        [[40.0, 50.0], [80.0, 50.0], [60.0, 70.0], [45.0, 90.0], [75.0, 90.0]],
        dtype=np.float32,
    )
    assert abs(faceutil.estimate_face_roll_angle_deg(kps_upright)) < 1.0

    # 90 deg clockwise rolled extreme-profile face with collapsed eyes:
    # Eyes at (100, 60), mouth at (50, 60) -> vertical axis (-50, 0) -> +90 deg
    kps_rolled_profile = np.array(
        [[100.0, 59.0], [100.0, 61.0], [80.0, 85.0], [50.0, 58.0], [50.0, 62.0]],
        dtype=np.float32,
    )
    assert abs(faceutil.estimate_face_roll_angle_deg(kps_rolled_profile) - 90.0) < 2.0

    # Extreme upright right-facing profile where right eye crossed left eye slightly
    # Must NOT flip yaw sign or blow up pitch
    kps_crossed_eyes = np.array(
        [[51.0, 40.0], [49.0, 40.0], [75.0, 60.0], [48.0, 80.0], [52.0, 80.0]],
        dtype=np.float32,
    )
    yaw, pitch = faceutil.calc_face_yaw_pitch(kps_crossed_eyes)
    assert yaw > 45.0
    assert abs(pitch) < 15.0


def test_warp_face_by_bounding_box_for_landmark_98_uses_max_side_on_tall_profile():
    img = torch.zeros((3, 300, 300), dtype=torch.uint8)
    # Tall narrow side-profile bbox: width=40, height=120
    bbox = np.array([100.0, 80.0, 140.0, 200.0], dtype=np.float32)
    crop, meta = faceutil.warp_face_by_bounding_box_for_landmark_98(
        img, bbox, (256, 256)
    )
    assert crop is not None and meta is not None
    # Square crop side must cover 1.4 * height (~168px), not 1.4 * width (~56px)
    assert meta[0] >= 160 and meta[1] >= 160


def test_validate_refined_kps5_accepts_good_heatmaps_and_blocks_hijack():
    bbox_a = np.array([10.0, 10.0, 110.0, 110.0], dtype=np.float32)
    bbox_b = np.array([95.0, 10.0, 195.0, 110.0], dtype=np.float32)
    orig_a = np.array(
        [[40.0, 45.0], [80.0, 45.0], [60.0, 65.0], [45.0, 85.0], [75.0, 85.0]],
        dtype=np.float32,
    )
    refined_good_a = orig_a + np.array([2.0, -1.5], dtype=np.float32)
    # Heatmap score 0.65 (below typical 0.95 detector score) MUST be accepted
    assert faceutil.validate_refined_kps5(
        refined_good_a,
        face_bbox=bbox_a,
        original_kps5=orig_a,
        all_face_bboxes=[bbox_a, bbox_b],
        face_index=0,
        landmark_scores=np.full(5, 0.65, dtype=np.float32),
        min_landmark_score=0.25,
    )

    # Very low noisy heatmap score rejected
    assert not faceutil.validate_refined_kps5(
        refined_good_a,
        face_bbox=bbox_a,
        original_kps5=orig_a,
        landmark_scores=np.full(5, 0.10, dtype=np.float32),
        min_landmark_score=0.25,
    )

    # Hijacked landmarks jumping into neighbor bbox_b MUST be rejected
    hijacked_onto_b = orig_a + np.array([85.0, 0.0], dtype=np.float32)
    assert not faceutil.validate_refined_kps5(
        hijacked_onto_b,
        face_bbox=bbox_a,
        original_kps5=orig_a,
        all_face_bboxes=[bbox_a, bbox_b],
        face_index=0,
        landmark_scores=np.full(5, 0.92, dtype=np.float32),
    )


def test_inswapper128_template_is_centered_symmetric_and_scaled():
    """inswapper128 mode restores legacy 0.8877x scale/chin room without horizontal/eye skew."""
    tpl_ins = np.squeeze(
        faceutil.get_arcface_template(image_size=512, mode="inswapper128")
    )
    tpl_128 = np.squeeze(
        faceutil.get_arcface_template(image_size=512, mode="arcface128")
    )
    assert tpl_ins.shape == (5, 2)

    # Centered horizontally at x=256 and vertically at y=294
    assert np.isclose(tpl_ins[:, 0].mean(), 256.0, atol=0.05)
    assert np.isclose(tpl_ins[:, 1].mean(), 294.0, atol=0.05)

    # Eyes stay level (no legacy +32px left-eye Y corruption) and match ~0.8877x scale
    assert abs(float(tpl_ins[0, 1] - tpl_ins[1, 1])) < 1.0
    ed_ins = float(np.linalg.norm(tpl_ins[1] - tpl_ins[0]))
    ed_128 = float(np.linalg.norm(tpl_128[1] - tpl_128[0]))
    assert np.isclose(ed_ins / ed_128, 0.8877, atol=1e-3)
    # Canonical arcface128 remains unchanged (1.00x)
    assert np.isclose(ed_128, 140.95, atol=0.1)

    # estimate_norm must share get_arcface_template so mode='inswapper128' matches 0.8877x
    kps = faceutil.arcface_src[0].copy() * 4.0 + np.array(
        [120.0, 80.0], dtype=np.float32
    )
    M_ins, _ = faceutil.estimate_norm(kps, image_size=512, mode="inswapper128")
    scale_ins = float(np.hypot(M_ins[0, 0], M_ins[0, 1]))
    assert np.isclose(scale_ins, 0.8877, atol=1e-3)


def test_calc_face_yaw_pitch_continuous_across_vertical_basis_boundary():
    """Yaw must not drop abruptly when eye_dist crosses 0.25 * vertical_len."""
    # vertical_len = 40.0 -> boundary at eye_dist = 10.0; nose offset = +6.4px right
    kps_above = np.array(
        [[44.8, 40.0], [55.2, 40.0], [56.4, 60.0], [48.0, 80.0], [52.0, 80.0]],
        dtype=np.float32,
    )
    kps_below = np.array(
        [[45.2, 40.0], [54.8, 40.0], [56.4, 60.0], [48.0, 80.0], [52.0, 80.0]],
        dtype=np.float32,
    )
    yaw_above, _ = faceutil.calc_face_yaw_pitch(kps_above)
    yaw_below, _ = faceutil.calc_face_yaw_pitch(kps_below)
    assert yaw_above > 85.0
    assert yaw_below > 85.0
    assert abs(yaw_above - yaw_below) < 5.0


@pytest.mark.parametrize("size", [(2, 2), (64, 48), (720, 1280)])
def test_affine_grid_gives_the_positions_of_pytorch(size):
    theta = np.array([[0.93, 0.21, 0.013], [-0.19, 0.88, -0.27]])
    height, width = size
    grid = faceutil._affine_grid(
        theta, height, width, torch.device("cpu"), torch.float32
    )
    expected = torch.nn.functional.affine_grid(
        torch.from_numpy(theta.astype(np.float32))[None],
        [1, 3, height, width],
        align_corners=True,
    )
    assert grid.shape == expected.shape
    assert (grid - expected).abs().max() < 1e-6
