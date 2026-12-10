"""
VR-EC-*, VR-PC-*, VR-SE-* tests for app.helpers.vr_utils

All tests run on CPU; no GPU required.
External Equirec2Perspec_vr / Perspec2Equirec_vr are imported as-is — the test
uses a small (90×180) equirectangular so they execute quickly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.helpers.vr_geometry import STEREO_LAYOUT_TB, VRGeometry
from app.helpers.vr_utils import (
    EquirectangularConverter,
    PerspectiveConverter,
)
from app.processors.external import Equirec2Perspec_vr as e2p_mod
from app.processors.external import Perspec2Equirec_vr as p2e_mod
from app.processors.external.Equirec2Perspec_vr import (
    Equirectangular as E2P_Equirectangular,
    clear_persp_cache,
    clear_persp_grid_cache,
)
from app.processors.external.Perspec2Equirec_vr import (
    Perspective as P2E_Perspective,
    clear_p2e_caches,
)

CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_equirect(h: int = 90, w: int = 180) -> np.ndarray:
    """Minimal gradient equirectangular image (HWC, uint8, RGB)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    img[:, :, 2] = np.tile(np.linspace(0, 255, h, dtype=np.uint8)[:, None], (1, w))
    return img


def make_crop_tensor(h: int = 64, w: int = 64) -> torch.Tensor:
    """Random uint8 CHW tensor to use as a processed crop."""
    return torch.randint(0, 256, (3, h, w), dtype=torch.uint8)


# ---------------------------------------------------------------------------
# VR-EC-* EquirectangularConverter
# ---------------------------------------------------------------------------


class TestEquirectangularConverter:
    @pytest.fixture(autouse=True)
    def converter(self):
        img = make_equirect(90, 180)
        self.ec = EquirectangularConverter(img, CPU)

    # VR-EC-01: constructor stores dimensions correctly
    def test_dimensions_stored(self):
        assert self.ec.height == 90
        assert self.ec.width == 180
        assert self.ec.channels == 3

    # VR-EC-01b: tensor has correct shape on CPU
    def test_tensor_shape(self):
        t = self.ec.equirect_tensor_cxhxw_rgb_uint8
        assert t.shape == (3, 90, 180)
        assert t.dtype == torch.uint8

    # VR-EC-04: center bbox → theta≈0, phi≈0
    def test_center_bbox_gives_near_zero_angles(self):
        # Center of a 90×180 image
        bbox = np.array([85.0, 40.0, 95.0, 50.0])  # center ~(90, 45) on 180×90
        theta, phi = self.ec.calculate_theta_phi_from_bbox(bbox)
        assert abs(theta) < 10.0  # roughly centred horizontally
        assert abs(phi) < 10.0  # roughly centred vertically

    # VR-EC-05: left-half bbox → negative theta
    def test_left_bbox_gives_negative_theta(self):
        bbox = np.array([10.0, 35.0, 50.0, 55.0])  # left quarter
        theta, _ = self.ec.calculate_theta_phi_from_bbox(bbox)
        assert theta < 0.0

    # VR-EC-06: right-half bbox → positive theta
    def test_right_bbox_gives_positive_theta(self):
        bbox = np.array([130.0, 35.0, 170.0, 55.0])  # right quarter
        theta, _ = self.ec.calculate_theta_phi_from_bbox(bbox)
        assert theta > 0.0

    # VR-EC-02: get_perspective_crop returns CHW tensor
    def test_get_perspective_crop_shape(self):
        crop = self.ec.get_perspective_crop(FOV=60, THETA=0, PHI=0, height=64, width=64)
        assert isinstance(crop, torch.Tensor)
        assert crop.ndim == 3
        assert crop.shape[0] == 3  # C=3

    # VR-EC-07: same params twice → identical tensors
    def test_get_perspective_crop_deterministic(self):
        c1 = self.ec.get_perspective_crop(FOV=60, THETA=0, PHI=0, height=64, width=64)
        c2 = self.ec.get_perspective_crop(FOV=60, THETA=0, PHI=0, height=64, width=64)
        assert torch.equal(c1, c2)


# ---------------------------------------------------------------------------
# VR-PC-* / VR-SE-* PerspectiveConverter
# ---------------------------------------------------------------------------


class TestPerspectiveConverter:
    @pytest.fixture(autouse=True)
    def converter(self):
        self.h, self.w = 90, 180
        img = make_equirect(self.h, self.w)
        self.pc = PerspectiveConverter(img, CPU)

    # VR-PC-01: stitch modifies target in-place (same storage)
    def test_stitch_modifies_in_place(self):
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        original_data_ptr = target.data_ptr()
        crop = make_crop_tensor()
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=0.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        assert target.data_ptr() == original_data_ptr

    # VR-PC-02: is_left_eye=True → right half unchanged
    def test_left_eye_leaves_right_half_unchanged(self):
        half = self.w // 2
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        right_half_before = target[:, :, half:].clone()
        crop = make_crop_tensor()
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=-90.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        # Right half must not have changed
        assert torch.equal(target[:, :, half:], right_half_before)

    # VR-PC-03: is_left_eye=False → left half unchanged
    def test_right_eye_leaves_left_half_unchanged(self):
        half = self.w // 2
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        left_half_before = target[:, :, :half].clone()
        crop = make_crop_tensor()
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=90.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=False,
        )
        assert torch.equal(target[:, :, :half], left_half_before)

    # VR-PC-05: None crop → early return, target unchanged
    def test_none_crop_early_return(self):
        target = torch.ones(3, self.h, self.w, dtype=torch.uint8) * 42
        target_before = target.clone()
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=None,
            theta=0.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        assert torch.equal(target, target_before)

    # VR-PC-06: empty crop tensor → early return, target unchanged
    def test_empty_crop_early_return(self):
        target = torch.ones(3, self.h, self.w, dtype=torch.uint8) * 42
        target_before = target.clone()
        empty_crop = torch.zeros(0, dtype=torch.uint8)
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=empty_crop,
            theta=0.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        assert torch.equal(target, target_before)

    # VR-PC-09: output dtype is uint8 after stitch
    def test_output_dtype_uint8(self):
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        crop = make_crop_tensor()
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=0.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        assert target.dtype == torch.uint8

    # VR-PC-10: values in [0, 255] after blending
    def test_no_value_overflow(self):
        target = torch.full((3, self.h, self.w), 200, dtype=torch.uint8)
        crop = make_crop_tensor()
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=0.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        assert target.min().item() >= 0
        assert target.max().item() <= 255

    # VR-PC-07: feathering returns float mask in [0, 1]
    def test_apply_feathering_range(self):
        mask = torch.zeros(1, self.h, self.w, dtype=torch.bool)
        mask[:, 20:70, 40:140] = True
        feathered = self.pc._apply_feathering(
            mask, feather_radius=5, erosion_kernel_size=5
        )
        assert feathered.dtype == torch.float32
        assert feathered.min().item() >= 0.0
        assert feathered.max().item() <= 1.0

    # VR-PC-11: blur cache reuse — same (k, σ) hits the cache
    def test_blur_cache_reuse(self):
        mask = torch.zeros(1, self.h, self.w, dtype=torch.bool)
        mask[:, 10:80, 20:160] = True
        _ = self.pc._apply_feathering(mask, feather_radius=5, erosion_kernel_size=5)
        cache_size_after_first = len(self.pc._blur_cache)
        _ = self.pc._apply_feathering(mask, feather_radius=5, erosion_kernel_size=5)
        assert len(self.pc._blur_cache) == cache_size_after_first  # no new entry


# ---------------------------------------------------------------------------
# VR-SE-* Single-Eye Mode — eye_region_mask construction
# ---------------------------------------------------------------------------


class TestEyeRegionMask:
    """
    Test the eye_region_mask logic directly by inspecting what
    stitch_single_perspective passes down, using a controlled crop that lands
    in a known region of the equirectangular.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.h, self.w = 90, 180
        img = make_equirect(self.h, self.w)
        self.pc = PerspectiveConverter(img, CPU)

    # VR-SE-01: is_left_eye=None → mask covers the full frame width
    def test_none_eye_mask_is_full_frame(self):
        """
        Verify by checking that pixels on BOTH halves can be modified when
        is_left_eye=None, unlike when is_left_eye=True (only left) or False (only right).
        We use a bright crop at theta=0 which lands near the centre seam.
        """
        half = self.w // 2

        # Full-frame mode
        target_full = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        crop = torch.full((3, 64, 64), 255, dtype=torch.uint8)
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target_full,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=0.0,
            phi=0.0,
            fov=90.0,
            is_left_eye=None,
        )

        # Left-eye-only mode
        target_left = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target_left,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=0.0,
            phi=0.0,
            fov=90.0,
            is_left_eye=True,
        )

        # Full-frame mode should produce non-zero pixels on the right half,
        # whereas left-eye-only mode must leave the right half zero.
        # (The crop at theta=0 straddles the seam, so full-frame bleeds right.)
        right_half_full = target_full[:, :, half:].float().sum().item()
        right_half_left = target_left[:, :, half:].float().sum().item()
        assert right_half_full > right_half_left, (
            "Full-frame mode should allow stitching into the right half; "
            "left-eye-only mode should not."
        )

    # VR-SE-02: is_left_eye=True → right half is protected (zero if target was zero)
    def test_true_eye_protects_right_half(self):
        half = self.w // 2
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        crop = torch.full((3, 64, 64), 200, dtype=torch.uint8)
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=-90.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=True,
        )
        # Right half must remain all-zero
        assert target[:, :, half:].sum().item() == 0

    # VR-SE-03: is_left_eye=False → left half is protected
    def test_false_eye_protects_left_half(self):
        half = self.w // 2
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        crop = torch.full((3, 64, 64), 200, dtype=torch.uint8)
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=90.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=False,
        )
        assert target[:, :, :half].sum().item() == 0

    # VR-SE-04: mask shape matches equirectangular dimensions
    def test_mask_shape_matches_equirect(self):
        """
        Indirectly verify by ensuring the target tensor is not resized by stitch.
        """
        target = torch.zeros(3, self.h, self.w, dtype=torch.uint8)
        crop = make_crop_tensor(32, 32)
        self.pc.stitch_single_perspective(
            target_equirect_torch_cxhxw_rgb_uint8=target,
            processed_crop_torch_cxhxw_rgb_uint8=crop,
            theta=0.0,
            phi=0.0,
            fov=60.0,
            is_left_eye=None,
        )
        assert target.shape == (3, self.h, self.w)

    # Q-IMP-03: small VR face erosion guard
    def test_small_mask_not_destroyed_by_erosion_k1(self):
        """Q-IMP-03: erosion_kernel_size=1 (no erosion) preserves a tiny mask region."""
        mask = torch.zeros(1, self.h, self.w, dtype=torch.bool)
        # 8×8 true region → mask_region_side ≈ 8 < 48 → guard should use _erosion_k=1
        mask[:, 40:48, 85:93] = True
        feathered = self.pc._apply_feathering(
            mask, feather_radius=5, erosion_kernel_size=1
        )
        assert feathered.max().item() > 0.0, (
            "Small mask was fully destroyed; erosion guard (erosion_kernel_size=1) not effective"
        )


# ---------------------------------------------------------------------------
# Stereo wrapping, Top-Bottom isolation, RGBA ROI P2E, caches & bicubic clamp
# ---------------------------------------------------------------------------


def _make_circle_alpha(size: int, radius_frac: float = 0.25) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, size),
        torch.linspace(-1.0, 1.0, size),
        indexing="ij",
    )
    r = torch.sqrt(xx**2 + yy**2)
    return (r <= radius_frac).float().unsqueeze(0)


def test_calculate_theta_phi_accepts_5_element_bbox():
    img = np.zeros((90, 180, 3), dtype=np.uint8)
    ec = EquirectangularConverter(img, CPU)
    bbox5 = np.array([20.0, 30.0, 60.0, 60.0, 0.97], dtype=np.float32)
    theta5, phi5 = ec.calculate_theta_phi_from_bbox(bbox5)
    theta4, phi4 = ec.calculate_theta_phi_from_bbox(bbox5[:4])
    assert theta5 == pytest.approx(theta4)
    assert phi5 == pytest.approx(phi4)


def test_360_sbs_wraps_strictly_within_eye_no_cross_eye_bleed():
    h, w = 90, 360
    img = torch.zeros((3, h, w), dtype=torch.uint8)
    img[0, :, :180] = 255
    img[2, :, 180:] = 255

    geom = VRGeometry(frame_height=h, frame_width=w, both_eyes=True, coverage_deg=360.0)
    assert geom.wraps_longitude is True

    e2p = E2P_Equirectangular(img)
    crop_left = e2p.GetPerspective(
        FOV=90.0,
        THETA=0.0,
        PHI=0.0,
        height=32,
        width=32,
        geometry=geom,
        is_left_eye=True,
    )
    assert int(crop_left[2].max().item()) == 0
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
    assert int(crop_right[0].max().item()) == 0
    assert int(crop_right[2].min().item()) == 255


def test_p2e_geometry_none_matches_explicit_geometry():
    h, w = 90, 180
    crop = torch.full((3, 32, 32), 200, dtype=torch.uint8)
    explicit_geom = VRGeometry(frame_height=h, frame_width=w)

    out_none, mask_none = P2E_Perspective(
        crop, FOV=60.0, THETA=-90.0, PHI=0.0, geometry=None, is_left_eye=True
    ).GetEquirec(h, w)
    out_exp, mask_exp = P2E_Perspective(
        crop, FOV=60.0, THETA=-90.0, PHI=0.0, geometry=explicit_geom, is_left_eye=True
    ).GetEquirec(h, w)
    assert torch.equal(mask_none, mask_exp)
    assert torch.equal(out_none, out_exp)


def test_tb_stitch_isolates_top_and_bottom_eyes():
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


def test_face_mask_p2e_leaves_background_bit_identical():
    h, w = 180, 360
    geom = VRGeometry(frame_height=h, frame_width=w)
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

    assert int(target[0, 90, 90].item()) >= 245
    assert torch.equal(target[:, 65:75, 65:75], original[:, 65:75, 65:75])
    assert torch.equal(target[:, 105:115, 105:115], original[:, 105:115, 105:115])
    assert torch.equal(target[:, :, 180:], original[:, :, 180:])


def test_two_nearby_faces_do_not_overwrite_each_other():
    h, w = 180, 360
    geom = VRGeometry(frame_height=h, frame_width=w)
    target = torch.zeros((3, h, w), dtype=torch.uint8)
    pc = PerspectiveConverter(target, CPU, geometry=geom)

    alpha = _make_circle_alpha(64, radius_frac=0.2)
    face1_crop = torch.zeros((3, 64, 64), dtype=torch.uint8)
    face1_crop[0] = 240
    face2_crop = torch.zeros((3, 64, 64), dtype=torch.uint8)
    face2_crop[1] = 240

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
    assert torch.equal(target[:, 90, 75], face1_center_before)
    assert int(target[1, 90, 105].item()) >= 235


def test_get_equirec_roi_matches_full_frame_get_equirec():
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
    assert (y1 - y0) * (x1 - x0) < (h * w) // 2

    roi_covered = torch.zeros_like(full_mask)
    roi_covered[:, y0:y1, x0:x1] = True
    assert bool((full_mask <= roi_covered).all())

    mask_slice = full_mask[0, y0:y1, x0:x1]
    assert torch.equal(alpha_roi[0] > 0.5, mask_slice)
    roi_u8 = rgb_roi.clamp(0.0, 255.0).round().byte()
    diff = (
        roi_u8[:, mask_slice].int() - full_rgb[:, y0:y1, x0:x1][:, mask_slice].int()
    ).abs()
    assert int(diff.max().item()) <= 1


def test_e2p_unit_grid_cache_reuses_entry_across_fovs():
    clear_persp_grid_cache()
    img = torch.zeros((3, 90, 180), dtype=torch.uint8)
    e2p = E2P_Equirectangular(img)
    for fov in (35.0, 50.0, 75.0, 90.0, 110.0):
        _ = e2p.GetPerspective(FOV=fov, THETA=-90.0, PHI=0.0, height=32, width=32)
    assert len(e2p_mod._PERSP_GRID_CACHE) == 1


def test_p2e_cache_promotes_on_hit():
    clear_p2e_caches()
    h, w = 60, 120
    geom = VRGeometry(frame_height=h, frame_width=w)
    crop = torch.zeros((3, 16, 16), dtype=torch.uint8)
    max_entries = p2e_mod._P2E_GRID_MASK_CACHE_MAX

    thetas = [-120.0 + i * 10.0 for i in range(max_entries)]
    for t in thetas:
        P2E_Perspective(
            crop, FOV=50.0, THETA=t, PHI=0.0, geometry=geom, is_left_eye=True
        ).GetEquirec(h, w)

    P2E_Perspective(
        crop, FOV=50.0, THETA=thetas[0], PHI=0.0, geometry=geom, is_left_eye=True
    ).GetEquirec(h, w)

    P2E_Perspective(
        crop, FOV=50.0, THETA=-40.0, PHI=0.0, geometry=geom, is_left_eye=True
    ).GetEquirec(h, w)

    cached_thetas = [k[0] for k in p2e_mod._P2E_GRID_MASK_CACHE.keys()]
    assert thetas[0] in cached_thetas
    assert thetas[1] not in cached_thetas


def test_bicubic_ringing_is_clamped_in_e2p_and_p2e():
    h, w = 90, 180
    img = torch.zeros((3, h, w), dtype=torch.uint8)
    img[:, :, 45:90] = 255

    e2p = E2P_Equirectangular(img)
    persp = e2p.GetPerspective(FOV=60.0, THETA=-90.0, PHI=0.0, height=48, width=48)
    assert persp.dtype == torch.uint8
    assert int(persp.min().item()) >= 0
    assert int(persp.max().item()) <= 255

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


def test_vr_caches_safe_on_cpu():
    clear_persp_cache()
    clear_p2e_caches()

    img = torch.zeros((3, 64, 128), dtype=torch.uint8)
    e2p = E2P_Equirectangular(img)
    crop1 = e2p.GetPerspective(90.0, -45.0, 0.0, 32, 32)
    crop2 = e2p.GetPerspective(90.0, -45.0, 0.0, 32, 32)
    assert crop1.shape == (3, 32, 32)
    assert crop2.shape == (3, 32, 32)
    assert len(e2p_mod._PERSP_GRID_CACHE) == 1
    assert len(next(iter(e2p_mod._PERSP_GRID_CACHE.values()))) == 3

    p2e = P2E_Perspective(crop1, 90.0, -45.0, 0.0)
    eq1, mask1 = p2e.GetEquirec(64, 128)
    eq2, mask2 = p2e.GetEquirec(64, 128)
    assert eq1.shape == (3, 64, 128)
    assert eq2.shape == (3, 64, 128)
    assert mask1.shape == (1, 64, 128)
    assert mask2.shape == (1, 64, 128)
    assert len(p2e_mod._P2E_GRID_MASK_CACHE) == 1
    assert len(next(iter(p2e_mod._P2E_GRID_MASK_CACHE.values()))) == 3


def test_vr_cache_byte_budget_evicts_while_keeping_at_least_one_entry(monkeypatch):
    clear_p2e_caches()
    monkeypatch.setattr(p2e_mod, "_FRAME_XYZ_GRID_CACHE_MAX_BYTES", 200)
    try:
        geom1 = VRGeometry(
            frame_width=16,
            frame_height=16,
            stereo_layout="sbs",
            projection="equirectangular",
            coverage_deg=180.0,
        )
        geom2 = VRGeometry(
            frame_width=24,
            frame_height=24,
            stereo_layout="sbs",
            projection="equirectangular",
            coverage_deg=180.0,
        )
        p2e_mod._get_frame_xyz_grid_cached(geom1, True)
        assert len(p2e_mod._FRAME_XYZ_GRID_CACHE) == 1
        p2e_mod._get_frame_xyz_grid_cached(geom2, True)
        assert list(p2e_mod._FRAME_XYZ_GRID_CACHE.keys()) == [(geom2, True)]
    finally:
        clear_p2e_caches()


# --- VR 8K ROI-sliced E2P, GPU-direct P2E, ROI-only stitch, and zero-copy converter tests ---
from unittest.mock import patch
import numpy as np
import pytest
import torch
from app.helpers.vr_geometry import VRGeometry
from app.helpers.vr_utils import EquirectangularConverter, PerspectiveConverter
from app.processors.external import Equirec2Perspec_vr as E2P
from app.processors.external import Perspec2Equirec_vr as P2E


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


@pytest.mark.parametrize(
    "projection,fov_sel,theta,phi",
    [
        ("Equirectangular", "180°", -90.0, 5.0),
        ("Fisheye (Equidistant)", "200°", -85.0, -10.0),
    ],
)
def test_e2p_roi_sliced_avoids_full_img_float_and_matches_full(
    projection, fov_sel, theta, phi
):
    frame = _make_textured_frame(512, 1024, seed=7)
    geom = VRGeometry.from_control(
        {
            "VR180EyeModeSelection": "Both Eyes (SBS)",
            "VR180ProjectionSelection": projection,
            "VR180FOVSelection": fov_sel,
        },
        frame_height=512,
        frame_width=1024,
    )

    e2p_roi = E2P.Equirectangular(frame)
    assert e2p_roi._img_float is None
    out_roi = e2p_roi.GetPerspective(
        FOV=45.0,
        THETA=theta,
        PHI=phi,
        height=128,
        width=128,
        geometry=geom,
        is_left_eye=True,
    )
    # ROI-sliced path must NOT materialize full-frame _img_float!
    assert e2p_roi._img_float is None

    # Force full-frame reference by pre-warming _img_float (3D C×H×W float32 in [0, 1])
    e2p_full = E2P.Equirectangular(frame)
    e2p_full._img_float = frame.float() * (1.0 / 255.0)
    out_full = e2p_full.GetPerspective(
        FOV=45.0,
        THETA=theta,
        PHI=phi,
        height=128,
        width=128,
        geometry=geom,
        is_left_eye=True,
    )

    assert out_roi.shape == out_full.shape == (3, 128, 128)
    assert out_roi.dtype == torch.uint8
    diff = (out_roi.int() - out_full.int()).abs().max().item()
    assert diff <= 1, f"ROI-sliced E2P differed from full-frame E2P by {diff} LSB"


def test_p2e_roi_gpu_direct_no_cpu_xyz_cache_and_matches_full():
    P2E.clear_p2e_caches()
    geom = VRGeometry.from_control(
        {
            "VR180EyeModeSelection": "Both Eyes (SBS)",
            "VR180ProjectionSelection": "Equirectangular",
            "VR180FOVSelection": "180°",
        },
        frame_height=256,
        frame_width=512,
    )
    crop = _make_textured_frame(128, 128, seed=13)
    p2e = P2E.Perspective(
        crop, FOV=50.0, THETA=-90.0, PHI=10.0, geometry=geom, is_left_eye=True
    )

    rois = p2e.GetEquirecROI(256, 512, margin_px=12)
    assert len(rois) == 1
    y0, y1, x0, x1, out_roi, mask_roi = rois[0]
    # GPU-direct ROI rays must NOT populate the legacy full-frame CPU XYZ cache
    assert len(P2E._FRAME_XYZ_GRID_CACHE) == 0

    full_img, full_mask = p2e.GetEquirec(256, 512)
    full_img_roi = full_img[:, y0:y1, x0:x1]
    full_mask_roi = full_mask[:, y0:y1, x0:x1]

    assert torch.allclose(mask_roi.float(), full_mask_roi.float(), atol=1e-5)
    valid = full_mask_roi.float() > 0.5
    assert valid.any()
    diff = (
        (out_roi[:, valid[0]].round().int() - full_img_roi[:, valid[0]].int())
        .abs()
        .max()
        .item()
    )
    assert diff <= 1, f"GetEquirecROI differed from GetEquirec by {diff} LSB"


@pytest.mark.parametrize("theta,phi", [(-90.0, 0.0), (-15.0, 10.0)])
def test_stitch_single_perspective_no_mask_uses_roi_only_and_matches_legacy(theta, phi):
    geom = VRGeometry.from_control(
        {
            "VR180EyeModeSelection": "Both Eyes (SBS)",
            "VR180ProjectionSelection": "Equirectangular",
            "VR180FOVSelection": "180°",
        },
        frame_height=256,
        frame_width=512,
    )
    base_frame = _make_textured_frame(256, 512, seed=21)
    crop = _make_textured_frame(128, 128, seed=99)

    pc = PerspectiveConverter(base_frame, device="cpu", geometry=geom)

    # New ROI-only path must never invoke full-frame GetEquirec
    target_roi = base_frame.clone()
    with patch.object(
        P2E.Perspective, "GetEquirec", side_effect=AssertionError("GetEquirec called!")
    ):
        pc.stitch_single_perspective(
            target_roi,
            crop,
            theta=theta,
            phi=phi,
            fov=50.0,
            is_left_eye=True,
            persp_alpha_mask=None,
        )

    # Opposite eye (right half x >= 256) must be strictly untouched
    assert torch.equal(target_roi[:, :, 256:], base_frame[:, :, 256:])

    # Compare against legacy full-frame GetEquirec + full-frame feathering + blend
    p2e_ref = P2E.Perspective(
        crop, FOV=50.0, THETA=theta, PHI=phi, geometry=geom, is_left_eye=True
    )
    eq_img_full, eq_mask_full = p2e_ref.GetEquirec(256, 512)
    feathered_full = pc._apply_feathering(
        eq_mask_full,
        feather_radius=12,
        blur_sigma_factor=0.5,
        erosion_kernel_size=25,
    )
    if geom.both_eyes:
        eye_mask = torch.zeros_like(feathered_full)
        eye_mask[:, :, :256] = 1.0
        feathered_full = feathered_full * eye_mask
    target_ref = (
        (
            eq_img_full.float() * feathered_full
            + base_frame.float() * (1.0 - feathered_full)
        )
        .clamp_(0, 255)
        .round_()
        .byte()
    )

    diff = (target_roi.int() - target_ref.int()).abs().max().item()
    assert diff <= 1, f"ROI-only stitch differed from full-frame stitch by {diff} LSB"


def test_equirect_converter_zero_copy_and_update_frame():
    frame_a = _make_textured_frame(128, 256, seed=1)
    frame_b = _make_textured_frame(128, 256, seed=2)
    geom = VRGeometry.from_control(
        {
            "VR180EyeModeSelection": "Both Eyes (SBS)",
            "VR180ProjectionSelection": "Equirectangular",
            "VR180FOVSelection": "180°",
        },
        frame_height=128,
        frame_width=256,
    )
    conv = EquirectangularConverter(
        frame_a, device="cpu", geometry=geom, copy_tensor=False
    )
    assert conv.equirect_tensor_cxhxw_rgb_uint8 is frame_a
    assert conv.e2p_instance._img_tensor_cxhxw_rgb_uint8 is frame_a

    # Simulate warmed float cache then zero-copy frame swap
    conv.e2p_instance._img_float = frame_a.unsqueeze(0).float()
    conv.update_frame(frame_b)
    assert conv.equirect_tensor_cxhxw_rgb_uint8 is frame_b
    assert conv.e2p_instance._img_tensor_cxhxw_rgb_uint8 is frame_b
    assert conv.e2p_instance._img_float is None
