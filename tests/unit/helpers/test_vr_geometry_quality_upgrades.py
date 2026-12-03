"""Regression tests for VR geometry, projection, ROI-only RGBA P2E,
bicubic clamping, and top-bottom stereo upgrades:
VR-C1, VR-C7, VR-F4b, VR-Q1, VR-Q2, VR-Q3.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from app.helpers.vr_geometry import (
    EYE_MODE_BOTH,
    EYE_MODE_BOTH_SBS,
    EYE_MODE_BOTH_TB,
    EYE_MODE_SINGLE,
    PROJECTION_EQUIRECTANGULAR,
    PROJECTION_FISHEYE,
    STEREO_LAYOUT_MONO,
    STEREO_LAYOUT_SBS,
    STEREO_LAYOUT_TB,
    VRGeometry,
    frame_pixel_rays,
    rays_to_frame_pixels,
)
from app.helpers.vr_utils import EquirectangularConverter, PerspectiveConverter
from app.processors.external import Equirec2Perspec_vr as e2p_mod
from app.processors.external import Perspec2Equirec_vr as p2e_mod
from app.processors.external.Equirec2Perspec_vr import (
    Equirectangular as E2P_Equirectangular,
    clear_persp_grid_cache,
)
from app.processors.external.Perspec2Equirec_vr import (
    Perspective as P2E_Perspective,
    clear_p2e_caches,
)

CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# VR-C1: bbox_angular_size_deg cos(phi) formula
# ---------------------------------------------------------------------------


def test_vr_c1_bbox_angular_width_multiplies_by_cos_phi():
    geom = VRGeometry(frame_height=180, frame_width=360)
    bbox = (80.0, 40.0, 100.0, 60.0)
    w0, h0 = geom.bbox_angular_size_deg(bbox, phi_deg=0.0)
    w45, h45 = geom.bbox_angular_size_deg(bbox, phi_deg=45.0)
    w60, h60 = geom.bbox_angular_size_deg(bbox, phi_deg=60.0)
    w_neg60, _ = geom.bbox_angular_size_deg(bbox, phi_deg=-60.0)
    w89, _ = geom.bbox_angular_size_deg(bbox, phi_deg=89.0)

    assert w45 == pytest.approx(w0 * math.cos(math.radians(45.0)))
    assert w60 == pytest.approx(w0 * 0.5)
    assert w_neg60 == pytest.approx(w60)
    assert w89 == pytest.approx(w0 * 0.15)
    assert h0 == pytest.approx(h45) == pytest.approx(h60)


# ---------------------------------------------------------------------------
# VR-C7: odd width bounds, rectangular fisheye, 360 SBS wrap, P2E geometry=None,
# 5-element bbox
# ---------------------------------------------------------------------------


def test_vr_c7_odd_frame_width_partitions_sbs_cleanly():
    geom = VRGeometry(frame_height=90, frame_width=181)
    assert geom.eye_width == 90
    assert geom.eye_x_bounds(True) == (0.0, 89.0)
    assert geom.eye_x_bounds(False) == (90.0, 180.0)

    _, valid_left = frame_pixel_rays(geom, True, CPU)
    _, valid_right = frame_pixel_rays(geom, False, CPU)
    assert valid_left is not None and valid_right is not None
    assert bool((valid_left | valid_right).all()), "No column may be dropped"
    assert not bool((valid_left & valid_right).any()), "Eyes must not overlap"


def test_vr_c7_rectangular_fisheye_uses_shorter_side():
    geom = VRGeometry(
        frame_height=100,
        frame_width=360,
        both_eyes=True,
        projection=PROJECTION_FISHEYE,
        coverage_deg=180.0,
    )
    # eye_width=180, eye_height=100 -> shorter side is eye_pixel_height=99.0
    expected = (99.0 / 2.0) / math.radians(90.0)
    assert geom.fisheye_pixels_per_radian(True) == pytest.approx(expected)


def test_vr_c7_360_sbs_wraps_strictly_within_eye_no_cross_eye_bleed():
    # Left eye solid red (255, 0, 0), right eye solid blue (0, 0, 255)
    h, w = 90, 360
    img = torch.zeros((3, h, w), dtype=torch.uint8)
    img[0, :, :180] = 255  # left eye = red
    img[2, :, 180:] = 255  # right eye = blue

    geom = VRGeometry(
        frame_height=h,
        frame_width=w,
        both_eyes=True,
        coverage_deg=360.0,
    )
    assert geom.wraps_longitude is True

    e2p = E2P_Equirectangular(img)
    # Look straight at the left eye's ±180° wrap seam (eye center is -180°, so
    # local +180° is frame theta=0.0, and local -180° is frame theta=-360.0).
    crop_left = e2p.GetPerspective(
        FOV=90.0,
        THETA=0.0,
        PHI=0.0,
        height=32,
        width=32,
        geometry=geom,
        is_left_eye=True,
    )
    assert int(crop_left[2].max().item()) == 0, "Right eye blue bled into left eye!"
    assert int(crop_left[0].min().item()) == 255

    crop_right = e2p.GetPerspective(
        FOV=90.0,
        THETA=360.0,
        PHI=0.0,
        height=32,
        width=32,
        geometry=geom,
        is_left_eye=False,
    )
    assert int(crop_right[0].max().item()) == 0, "Left eye red bled into right eye!"
    assert int(crop_right[2].min().item()) == 255


def test_vr_c7_p2e_geometry_none_matches_explicit_geometry():
    h, w = 90, 180
    crop = torch.full((3, 32, 32), 200, dtype=torch.uint8)
    explicit_geom = VRGeometry(frame_height=h, frame_width=w)

    p2e_none = P2E_Perspective(
        crop, FOV=60.0, THETA=-90.0, PHI=0.0, geometry=None, is_left_eye=True
    )
    p2e_explicit = P2E_Perspective(
        crop, FOV=60.0, THETA=-90.0, PHI=0.0, geometry=explicit_geom, is_left_eye=True
    )

    out_none, mask_none = p2e_none.GetEquirec(h, w)
    out_exp, mask_exp = p2e_explicit.GetEquirec(h, w)
    assert torch.equal(mask_none, mask_exp)
    assert torch.equal(out_none, out_exp)


def test_vr_c7_calculate_theta_phi_accepts_5_element_bbox():
    img = np.zeros((90, 180, 3), dtype=np.uint8)
    ec = EquirectangularConverter(img, CPU)
    bbox5 = np.array([20.0, 30.0, 60.0, 60.0, 0.97], dtype=np.float32)
    theta5, phi5 = ec.calculate_theta_phi_from_bbox(bbox5)
    theta4, phi4 = ec.calculate_theta_phi_from_bbox(bbox5[:4])
    assert theta5 == pytest.approx(theta4)
    assert phi5 == pytest.approx(phi4)


# ---------------------------------------------------------------------------
# VR-F4b: Top-Bottom Stereo & compute_crop_equirect_rois
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eye_mode,expected_layout,expected_both",
    [
        (EYE_MODE_BOTH, STEREO_LAYOUT_SBS, True),
        (EYE_MODE_BOTH_SBS, STEREO_LAYOUT_SBS, True),
        (EYE_MODE_BOTH_TB, STEREO_LAYOUT_TB, True),
        (EYE_MODE_SINGLE, STEREO_LAYOUT_MONO, False),
    ],
)
def test_vr_f4b_from_control_maps_stereo_layouts(
    eye_mode, expected_layout, expected_both
):
    geom = VRGeometry.from_control(
        {"VR180EyeModeSelection": eye_mode}, frame_height=180, frame_width=360
    )
    assert geom.stereo_layout == expected_layout
    assert geom.both_eyes is expected_both


@pytest.mark.parametrize("projection", [PROJECTION_EQUIRECTANGULAR, PROJECTION_FISHEYE])
@pytest.mark.parametrize("is_left_eye", [True, False])
def test_vr_f4b_tb_pixel_ray_pixel_round_trip(projection, is_left_eye):
    h, w = 240, 120  # TB VR180: each eye is 120x120
    geom = VRGeometry(
        frame_height=h,
        frame_width=w,
        stereo_layout=STEREO_LAYOUT_TB,
        projection=projection,
        coverage_deg=180.0,
    )
    assert geom.eye_y_bounds(True) == (0.0, 119.0)
    assert geom.eye_y_bounds(False) == (120.0, 239.0)
    assert geom.eye_x_bounds(True) == (0.0, 119.0)
    assert geom.is_left_eye_pixel(60, 50) is True
    assert geom.is_left_eye_pixel(60, 180) is False

    pt, pp, p_eye = geom.partner_eye_angles(-90.0, 10.0, True)
    assert (pt, pp, p_eye) == (pytest.approx(90.0), pytest.approx(10.0), False)

    rays, valid = frame_pixel_rays(geom, is_left_eye, CPU)
    assert valid is not None
    x_px, y_px = rays_to_frame_pixels(rays, geom, is_left_eye)

    cols = torch.arange(w, dtype=torch.float32).unsqueeze(0).expand(h, w)
    rows = torch.arange(h, dtype=torch.float32).unsqueeze(1).expand(h, w)
    keep = valid.clone()
    if not geom.is_fisheye:
        y_min, y_max = geom.eye_y_bounds(is_left_eye)
        keep = keep & (rows > y_min + 1) & (rows < y_max - 1)

    assert bool(keep.any())
    assert torch.allclose(x_px[keep], cols[keep], atol=0.05)
    assert torch.allclose(y_px[keep], rows[keep], atol=0.05)


def test_vr_f4b_tb_stitch_isolates_top_and_bottom_eyes():
    h, w = 180, 90
    geom = VRGeometry(
        frame_height=h,
        frame_width=w,
        stereo_layout=STEREO_LAYOUT_TB,
        coverage_deg=180.0,
    )
    base = torch.zeros((3, h, w), dtype=torch.uint8)
    pc = PerspectiveConverter(base, CPU, geometry=geom)

    crop = torch.full((3, 32, 32), 220, dtype=torch.uint8)
    alpha = torch.ones((1, 32, 32), dtype=torch.float32)

    target_top = base.clone()
    pc.stitch_single_perspective(
        target_top,
        crop,
        theta=-90.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        persp_alpha_mask=alpha,
    )
    assert int(target_top[:, :90, :].max().item()) > 200
    assert int(target_top[:, 90:, :].sum().item()) == 0

    target_bot = base.clone()
    pc.stitch_single_perspective(
        target_bot,
        crop,
        theta=90.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=False,
        persp_alpha_mask=alpha,
    )
    assert int(target_bot[:, 90:, :].max().item()) > 200
    assert int(target_bot[:, :90, :].sum().item()) == 0


def test_vr_f4b_compute_crop_equirect_rois_wraps_in_360_mode():
    geom = VRGeometry(
        frame_height=180,
        frame_width=360,
        stereo_layout=STEREO_LAYOUT_MONO,
        coverage_deg=360.0,
    )
    # Centered crop: single tight ROI
    rois_center = geom.compute_crop_equirect_rois(
        fov_deg=60.0, theta_deg=0.0, phi_deg=0.0, is_left_eye=None, margin_px=4
    )
    assert len(rois_center) == 1
    y0, y1, x0, x1 = rois_center[0]
    assert (y1 - y0) < 120 and (x1 - x0) < 120

    # Seam-wrapping crop at theta=180°: splits into 2 ROIs (left edge + right edge)
    rois_wrap = geom.compute_crop_equirect_rois(
        fov_deg=60.0, theta_deg=180.0, phi_deg=0.0, is_left_eye=None, margin_px=4
    )
    assert len(rois_wrap) == 2
    assert rois_wrap[0][2] == 0
    assert rois_wrap[1][3] == 360


# ---------------------------------------------------------------------------
# VR-Q1: Face-mask RGBA P2E (no background halo, no multi-face overwrite)
# ---------------------------------------------------------------------------


def _make_circle_alpha(size: int, radius_frac: float = 0.25) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, size),
        torch.linspace(-1.0, 1.0, size),
        indexing="ij",
    )
    r = torch.sqrt(xx**2 + yy**2)
    return (r <= radius_frac).float().unsqueeze(0)


def test_vr_q1_face_mask_p2e_leaves_background_bit_identical():
    h, w = 180, 360
    geom = VRGeometry(frame_height=h, frame_width=w)
    # High-frequency checkerboard background to catch any blur halo
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    checker = (((yy + xx) % 2) * 200 + 20).to(torch.uint8)
    target = checker.unsqueeze(0).repeat(3, 1, 1).clone()
    original = target.clone()

    pc = PerspectiveConverter(target, CPU, geometry=geom)
    crop = torch.full((3, 64, 64), 250, dtype=torch.uint8)
    alpha = _make_circle_alpha(64, radius_frac=0.2)

    pc.stitch_single_perspective(
        target,
        crop,
        theta=-90.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        persp_alpha_mask=alpha,
    )

    # Center of left eye (y=90, x=90) must be swapped to ~250
    assert int(target[0, 90, 90].item()) >= 245

    # Pixels well inside the 60° crop frustum (~±30 px from (90, 90)) but
    # outside the 0.2-radius face mask (~±6 px) MUST be 100% untouched!
    assert torch.equal(target[:, 65:75, 65:75], original[:, 65:75, 65:75])
    assert torch.equal(target[:, 105:115, 105:115], original[:, 105:115, 105:115])
    # Right eye untouched
    assert torch.equal(target[:, :, 180:], original[:, :, 180:])


def test_vr_q1_two_nearby_faces_do_not_overwrite_each_other():
    h, w = 180, 360
    geom = VRGeometry(frame_height=h, frame_width=w)
    target = torch.zeros((3, h, w), dtype=torch.uint8)
    pc = PerspectiveConverter(target, CPU, geometry=geom)

    alpha = _make_circle_alpha(64, radius_frac=0.2)
    face1_crop = torch.zeros((3, 64, 64), dtype=torch.uint8)
    face1_crop[0] = 240  # Red face 1 at theta=-105°
    face2_crop = torch.zeros((3, 64, 64), dtype=torch.uint8)
    face2_crop[1] = 240  # Green face 2 at theta=-75° (crops overlap at fov=60°!)

    pc.stitch_single_perspective(
        target,
        face1_crop,
        theta=-105.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        persp_alpha_mask=alpha,
    )
    face1_center_before = target[:, 90, 75].clone()
    assert int(face1_center_before[0].item()) >= 235

    pc.stitch_single_perspective(
        target,
        face2_crop,
        theta=-75.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        persp_alpha_mask=alpha,
    )
    # Face 1 center must NOT be overwritten by Face 2's overlapping crop!
    assert torch.equal(target[:, 90, 75], face1_center_before)
    # Face 2 center must be green
    assert int(target[1, 90, 105].item()) >= 235


# ---------------------------------------------------------------------------
# VR-Q2: ROI-only P2E parity, unit grid cache, P2E LRU move_to_end
# ---------------------------------------------------------------------------


def test_vr_q2_get_equirec_roi_matches_full_frame_get_equirec():
    h, w = 120, 240
    geom = VRGeometry(frame_height=h, frame_width=w)
    torch.manual_seed(42)
    crop = torch.randint(10, 245, (3, 48, 48), dtype=torch.uint8)

    p2e = P2E_Perspective(
        crop, FOV=60.0, THETA=-90.0, PHI=15.0, geometry=geom, is_left_eye=True
    )
    full_rgb, full_mask = p2e.GetEquirec(h, w)
    roi_list = p2e.GetEquirecROI(h, w, geometry=geom, persp_alpha_mask=None)

    assert len(roi_list) == 1
    y0, y1, x0, x1, rgb_roi, alpha_roi = roi_list[0]
    # Tight ROI should be much smaller than full frame
    assert (y1 - y0) * (x1 - x0) < (h * w) // 2

    # Every True pixel in full_mask must lie inside the ROI
    roi_covered = torch.zeros_like(full_mask)
    roi_covered[:, y0:y1, x0:x1] = True
    assert bool((full_mask <= roi_covered).all())

    # RGB values inside mask match full GetEquirec exactly
    mask_slice = full_mask[0, y0:y1, x0:x1]
    assert torch.equal(alpha_roi[0] > 0.5, mask_slice)
    roi_u8 = rgb_roi.clamp(0.0, 255.0).round().byte()
    diff = (
        roi_u8[:, mask_slice].int() - full_rgb[:, y0:y1, x0:x1][:, mask_slice].int()
    ).abs()
    assert int(diff.max().item()) <= 1


def test_vr_q2_e2p_unit_grid_cache_100pct_hit_across_fovs():
    clear_persp_grid_cache()
    img = torch.zeros((3, 90, 180), dtype=torch.uint8)
    e2p = E2P_Equirectangular(img)
    for fov in (35.0, 50.0, 75.0, 90.0, 110.0):
        _ = e2p.GetPerspective(FOV=fov, THETA=-90.0, PHI=0.0, height=32, width=32)
    assert len(e2p_mod._PERSP_GRID_CACHE) == 1


def test_vr_q2_p2e_cache_promotes_on_hit():
    clear_p2e_caches()
    h, w = 60, 120
    geom = VRGeometry(frame_height=h, frame_width=w)
    crop = torch.zeros((3, 16, 16), dtype=torch.uint8)
    max_entries = p2e_mod._P2E_GRID_MASK_CACHE_MAX

    # Fill cache with max_entries distinct thetas
    thetas = [-120.0 + i * 10.0 for i in range(max_entries)]
    for t in thetas:
        P2E_Perspective(
            crop, FOV=50.0, THETA=t, PHI=0.0, geometry=geom, is_left_eye=True
        ).GetEquirec(h, w)

    # Touch the oldest entry (thetas[0]) so it becomes MRU
    P2E_Perspective(
        crop, FOV=50.0, THETA=thetas[0], PHI=0.0, geometry=geom, is_left_eye=True
    ).GetEquirec(h, w)

    # Insert one new entry -> should evict thetas[1], NOT thetas[0]
    P2E_Perspective(
        crop, FOV=50.0, THETA=-40.0, PHI=0.0, geometry=geom, is_left_eye=True
    ).GetEquirec(h, w)

    cached_thetas = [k[0] for k in p2e_mod._P2E_GRID_MASK_CACHE.keys()]
    assert thetas[0] in cached_thetas
    assert thetas[1] not in cached_thetas


# ---------------------------------------------------------------------------
# VR-Q3: Bicubic ringing clamping
# ---------------------------------------------------------------------------


def test_vr_q3_bicubic_ringing_is_clamped_in_e2p_and_p2e():
    h, w = 90, 180
    # Sharp 0 / 255 step edge that maximizes bicubic overshoot/undershoot
    img = torch.zeros((3, h, w), dtype=torch.uint8)
    img[:, :, 45:90] = 255

    e2p = E2P_Equirectangular(img)
    persp = e2p.GetPerspective(FOV=60.0, THETA=-90.0, PHI=0.0, height=48, width=48)
    assert persp.dtype == torch.uint8
    assert int(persp.min().item()) >= 0
    assert int(persp.max().item()) <= 255

    # Sharp step edge in perspective crop + sharp alpha edge for P2E ROI
    crop = torch.zeros((3, 48, 48), dtype=torch.uint8)
    crop[:, :, 24:] = 255
    alpha = torch.zeros((1, 48, 48), dtype=torch.float32)
    alpha[:, 12:36, 12:36] = 1.0

    geom = VRGeometry(frame_height=h, frame_width=w)
    p2e = P2E_Perspective(
        crop, FOV=60.0, THETA=-90.0, PHI=0.0, geometry=geom, is_left_eye=True
    )
    eq_u8, _ = p2e.GetEquirec(h, w)
    assert eq_u8.dtype == torch.uint8
    assert int(eq_u8.min().item()) >= 0
    assert int(eq_u8.max().item()) <= 255

    rois = p2e.GetEquirecROI(h, w, geometry=geom, persp_alpha_mask=alpha)
    assert rois
    for _y0, _y1, _x0, _x1, rgb_roi, alpha_roi in rois:
        assert float(rgb_roi.min().item()) >= 0.0
        assert float(rgb_roi.max().item()) <= 255.0
        assert float(alpha_roi.min().item()) >= 0.0
        assert float(alpha_roi.max().item()) <= 1.0
