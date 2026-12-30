"""
FM-* tests for face mask math and guard logic.
No ML models loaded; tests cover pure tensor/numpy operations.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


# ---------------------------------------------------------------------------
# FM-02: torch.zeros_like initialises mask to zero
# ---------------------------------------------------------------------------


def test_mask_initialises_to_zero():
    ref = torch.ones(1, 128, 128, dtype=torch.bool)
    mask = torch.zeros_like(ref)
    assert mask.sum().item() == 0
    assert mask.dtype == torch.bool


# ---------------------------------------------------------------------------
# FM-03: division-by-zero guard — denominator clamped to avoid NaN
# ---------------------------------------------------------------------------


def test_blend_no_nan_when_denominator_zero():
    """If denominator is 0 it must be clamped so no NaN appears in output."""
    weight_map = torch.zeros(1, 64, 64)  # denominator = 0 everywhere
    safe_denom = weight_map.clamp(min=1e-8)
    numerator = torch.rand(3, 64, 64)
    result = numerator / safe_denom
    assert torch.all(torch.isfinite(result)), "Division by near-zero produced inf/nan"


# ---------------------------------------------------------------------------
# FM-06: mask values stay in [0, 1] after feathering (Gaussian blur)
# ---------------------------------------------------------------------------


def test_feathered_mask_range():
    """After Gaussian blur a [0,1] mask should still be in [0,1]."""
    from torchvision import transforms

    mask = torch.zeros(1, 64, 64, dtype=torch.float32)
    mask[:, 16:48, 16:48] = 1.0
    gauss = transforms.GaussianBlur(kernel_size=11, sigma=3.0)
    feathered = gauss(mask)
    assert feathered.min().item() >= -1e-6  # numerical precision
    assert feathered.max().item() <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# FM-05: blending formula produces sensible output
# ---------------------------------------------------------------------------


def test_blend_formula_correctness():
    """target + (component - target) * mask should equal lerp(target, component, mask)."""
    H, W = 32, 32
    target = torch.full((3, H, W), 100.0)
    component = torch.full((3, H, W), 200.0)
    mask = torch.full((1, H, W), 0.5)

    # Explicit formula used in vr_utils
    diff = component - target
    blended = target + diff * mask

    expected = torch.full((3, H, W), 150.0)
    assert torch.allclose(blended, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# FM-01: initialisation — mask groups are dict-like (structural check)
# ---------------------------------------------------------------------------


def test_mask_groups_are_dict_compatible():
    """Simulate the group-dict init pattern used in FaceMasks.__init__."""
    mouth_groups: dict = {}
    fp_groups: dict = {}
    tex_groups: dict = {}

    # All should start empty
    assert len(mouth_groups) == 0
    assert len(fp_groups) == 0
    assert len(tex_groups) == 0


# ---------------------------------------------------------------------------
# FM-04: transform order — affine applied before mask blend
# ---------------------------------------------------------------------------


def test_affine_before_blend_ordering():
    """
    Demonstrate that (warp-then-blend) != (blend-then-warp) when BOTH the face
    and the background are spatially non-constant.

    result_correct[i] = 0.5*bg[i]         + 0.5*face[shift(i)]
    result_wrong[i]   = 0.5*bg[shift(i)]  + 0.5*face[shift(i)]

    They differ wherever bg[i] != bg[shift(i)], which holds for any non-constant bg.
    """
    # Non-constant background (spatial gradient — not uniform)
    background = torch.arange(0, 64, dtype=torch.float32).reshape(1, 8, 8) * 2.0
    # Non-constant face
    face = torch.arange(64, 128, dtype=torch.float32).reshape(1, 8, 8)
    mask = torch.ones_like(face) * 0.5
    shift = 3

    # Correct order: warp face, then blend into background
    shifted_face = torch.roll(face, shifts=shift, dims=-1)
    result_correct = background + (shifted_face - background) * mask

    # Wrong order: blend first, then warp the blended result (background moves too)
    blended_first = background + (face - background) * mask
    result_wrong = torch.roll(blended_first, shifts=shift, dims=-1)

    assert not torch.allclose(result_correct, result_wrong), (
        "warp-then-blend and blend-then-warp must differ when background is non-constant"
    )


# ---------------------------------------------------------------------------
# FM-08: Occluder / XSeg profile-collapse bypass
# ---------------------------------------------------------------------------


class MockModelsProcessor:
    def __init__(self):
        self.device = torch.device("cpu")
        self.models = {}


def _make_face_masks():
    from unittest.mock import MagicMock

    from app.processors.face_masks import FaceMasks

    return FaceMasks(MockModelsProcessor(), MagicMock())


def _occluder_returning(fill):
    """Build a run_occluder stub whose output keeps `fill` fraction of the crop."""

    rows = int(round(256 * fill))

    def _stub(img, output):
        output.zero_()
        output.view(256, 256)[:rows, :] = 1.0

    return _stub


def _xseg_returning(fill):
    rows = int(round(256 * fill))

    def _stub(img, output):
        output.zero_()
        output.view(256, 256)[:rows, :] = 1.0

    return _stub


PROFILE_YAW = 75.0
FRONTAL_YAW = 10.0
GUARD_ON = {"SegGuardEnableToggle": True}


def test_occluder_bypassed_on_profile_when_mask_collapses():
    """Extreme yaw + collapsed mask == model failure -> bypass when safeguard enabled."""
    fm = _make_face_masks()
    fm.run_occluder = _occluder_returning(0.02)

    mask = fm.apply_occlusion(
        torch.zeros((3, 256, 256)),
        amount=0,
        parameters=GUARD_ON,
        yaw_deg=PROFILE_YAW,
    )

    assert mask.shape == (1, 256, 256)
    assert mask.min().item() == 1.0, "bypass must return a fully clear mask"


def test_occluder_respected_when_frontal_face_is_heavily_occluded():
    """
    The regression guard: a hand covering most of a FRONTAL face produces the same
    low face ratio as a profile collapse, but it is a correct prediction. The
    occluder must be honoured, not bypassed.
    """
    fm = _make_face_masks()
    fm.run_occluder = _occluder_returning(0.02)

    mask = fm.apply_occlusion(
        torch.zeros((3, 256, 256)),
        amount=0,
        parameters=GUARD_ON,
        yaw_deg=FRONTAL_YAW,
    )

    assert mask.min().item() == 0.0, "occlusion must survive on a frontal face"
    # Tolerance covers row quantization in the stub (1 row == 1/256).
    assert abs(mask.mean().item() - 0.02) < 0.005


def test_occluder_respected_on_profile_when_mask_is_plausible():
    """Extreme yaw alone must not trigger a bypass if the mask looks sane."""
    fm = _make_face_masks()
    fm.run_occluder = _occluder_returning(0.25)

    mask = fm.apply_occlusion(
        torch.zeros((3, 256, 256)),
        amount=0,
        parameters=GUARD_ON,
        yaw_deg=PROFILE_YAW,
    )

    assert abs(mask.mean().item() - 0.25) < 1e-6


def test_occluder_not_bypassed_when_yaw_unknown():
    """Callers that cannot supply a head angle keep the model authoritative."""
    fm = _make_face_masks()
    fm.run_occluder = _occluder_returning(0.02)

    mask = fm.apply_occlusion(torch.zeros((3, 256, 256)), amount=0, parameters=GUARD_ON)

    assert mask.min().item() == 0.0


def test_xseg_rescued_on_profile_reinforces_inner_face_without_aliasing():
    """
    When XSeg collapses on an extreme profile and the safeguard is enabled, it
    reinforces the inner face oval (0 = Face at center) while keeping outer corners
    masked (1 = Background) so downstream stats masks do not sample background.
    The four results must not alias each other.
    """
    fm = _make_face_masks()
    fm.run_dfl_xseg = _xseg_returning(0.02)

    masks = fm.apply_dfl_xseg(
        torch.zeros((3, 256, 256)),
        amount=0,
        mouth=torch.zeros((1, 256, 256)),
        parameters=dict(GUARD_ON),
        yaw_deg=PROFILE_YAW,
    )

    assert len(masks) == 4
    for m in masks:
        assert m.shape == (1, 256, 256)
        # Center of face oval is rescued (0 = Face)
        assert m[0, 128, 128].item() == pytest.approx(0.0)
        # Outer corner stays background (1 = Background)
        assert m[0, 255, 255].item() == pytest.approx(1.0)

    # Aliasing check: mutating one must not disturb the others.
    orig_centers = [m[0, 128, 128].item() for m in masks[1:]]
    masks[0].add_(5.0)
    assert [m[0, 128, 128].item() for m in masks[1:]] == orig_centers


def test_xseg_respected_when_frontal_face_is_heavily_occluded():
    fm = _make_face_masks()
    fm.run_dfl_xseg = _xseg_returning(0.05)

    mask, _, _, _ = fm.apply_dfl_xseg(
        torch.zeros((3, 256, 256)),
        amount=0,
        mouth=torch.zeros((1, 256, 256)),
        parameters=dict(GUARD_ON),
        yaw_deg=FRONTAL_YAW,
    )

    # Inverted convention: the 95% non-face region must still be excluded (1 = BG).
    assert mask.max().item() == 1.0
    assert abs(mask.mean().item() - 0.95) < 0.005


def test_xseg_ratio_uses_binarized_area_not_soft_probability_mass():
    """
    The guard must measure thresholded AREA, not soft probability mass. A mask
    covering 15% of the crop at p=0.6 has a soft mean of 0.09 -- under the 0.10
    threshold, so a mean-based check would wrongly call it a collapse -- while its
    binarized area is 0.15 and correctly passes.
    """
    fm = _make_face_masks()

    def _soft(img, output):
        output.zero_()
        # 15% of the crop at p=0.6 -> soft mean 0.09 (would trip a mean-based
        # check) but thresholded area 0.15 (correctly passes).
        output.view(256, 256)[: int(256 * 0.15), :] = 0.6

    fm.run_dfl_xseg = _soft

    mask, _, _, _ = fm.apply_dfl_xseg(
        torch.zeros((3, 256, 256)),
        amount=0,
        mouth=torch.zeros((1, 256, 256)),
        parameters=dict(GUARD_ON),
        yaw_deg=PROFILE_YAW,
    )

    # Not bypassed: the center (row 128) was not filled by the top-15% stub and stays 1.0 (BG).
    assert mask[0, 128, 128].item() == 1.0


def test_clip_mask_is_not_silently_overridden():
    """ClipText is user-typed intent: a prompt matching almost the whole crop must still mask it."""
    fm = _make_face_masks()

    class _AlwaysMatchClip:
        def parameters(self):
            return iter(())

        def __call__(self, _x, prompts):
            return (torch.full((len(prompts), 1, 352, 352), 10.0, dtype=torch.float32),)

    fm.models_processor.clip_session = _AlwaysMatchClip()
    mask = fm.run_CLIPs(torch.zeros((3, 64, 64), dtype=torch.uint8), "face", 50)
    assert mask.shape == (1, 352, 352)
    assert float(mask.mean().item()) < 0.05


def test_soft_oval_mask_zero_radius_protection():
    """Zero radius or feather must not produce inf/NaN (0 * inf at the boundary)."""
    fm = _make_face_masks()

    mask = fm.soft_oval_mask(
        height=64, width=64, center=(32, 32), radius_x=0, radius_y=0
    )
    assert torch.isfinite(mask).all()

    mask_zero_feather = fm.soft_oval_mask(
        height=64, width=64, center=(32, 32), radius_x=10, radius_y=10, feather_radius=0
    )
    assert torch.isfinite(mask_zero_feather).all()


# ---------------------------------------------------------------------------
# FM-08b: UI-tunable profile-safeguard thresholds
# ---------------------------------------------------------------------------


def _occluder_mask(params, yaw=75.0, fill=0.02):
    """Run apply_occlusion with a collapsed mask and the given UI parameters."""
    fm = _make_face_masks()
    rows = int(round(256 * fill))

    def _stub(img, output):
        output.zero_()
        output.view(256, 256)[:rows, :] = 1.0

    fm.run_occluder = _stub
    merged = {"SegGuardEnableToggle": True}
    if params:
        merged.update(params)
    return fm.apply_occlusion(
        torch.zeros((3, 256, 256)), amount=0, parameters=merged, yaw_deg=yaw
    )


def test_seg_guard_defaults_match_module_constants():
    """
    Profile Safeguard is disabled by default so normal XSeg / Occluder masks are never
    overridden unless the user explicitly enables SegGuardEnableToggle.
    """
    from app.processors.face_masks import (
        _SEG_GUARD_MIN_ABS_YAW,
        _SEG_GUARD_MIN_FACE_RATIO,
        FaceMasks,
    )

    for params in (None, {}):
        enabled, min_yaw, min_ratio = FaceMasks._seg_guard_settings(params)
        assert enabled is False
        assert min_yaw == _SEG_GUARD_MIN_ABS_YAW == 60.0
        assert (
            min_ratio == pytest.approx(_SEG_GUARD_MIN_FACE_RATIO) == pytest.approx(0.10)
        )


def test_seg_guard_converts_ui_percentage_to_fraction():
    """The slider is a percentage; the mask mean it is compared against is 0..1."""
    from app.processors.face_masks import FaceMasks

    _, _, min_ratio = FaceMasks._seg_guard_settings({"SegGuardMinFaceRatioSlider": 45})
    assert min_ratio == pytest.approx(0.45)


def test_seg_guard_toggle_off_restores_unguarded_behaviour():
    """With the safeguard off, a collapsed mask must survive as-is."""
    mask = _occluder_mask({"SegGuardEnableToggle": False})
    assert mask.min().item() == 0.0, "occlusion must not be bypassed when off"


def test_seg_guard_min_face_area_zero_disables():
    """A mean can never be below 0, so 0% must behave as off."""
    mask = _occluder_mask({"SegGuardMinFaceRatioSlider": 0})
    assert mask.min().item() == 0.0


def test_seg_guard_respects_raised_min_angle():
    """At 75 deg of yaw, a 90 deg minimum must not fire."""
    assert _occluder_mask({"SegGuardMinYawSlider": 90}, yaw=75.0).min().item() == 0.0
    # ...but the same frame fires once the minimum drops below the actual angle.
    assert _occluder_mask({"SegGuardMinYawSlider": 30}, yaw=75.0).min().item() == 1.0


def test_seg_guard_respects_lowered_min_face_area():
    """
    A mask keeping 20% of the crop is a collapse at a 30% setting (softly blended > 0)
    but plausible at the 10% default, so the 10% setting must leave the occluder alone.
    """
    assert (
        _occluder_mask({"SegGuardMinFaceRatioSlider": 10}, fill=0.20).min().item()
        == 0.0
    )
    assert (
        _occluder_mask({"SegGuardMinFaceRatioSlider": 30}, fill=0.20).min().item() > 0.5
    )


def test_seg_guard_settings_are_exposed_in_the_ui():
    """Guard against a refactor quietly dropping the Profile Safeguard UI widgets."""
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    keys = {
        key
        for section in SWAPPER_LAYOUT_DATA.values()
        if isinstance(section, dict)
        for key in section
    }
    assert {
        "SegGuardEnableToggle",
        "SegGuardMinYawSlider",
        "SegGuardMinFaceRatioSlider",
    } <= keys


# ---------------------------------------------------------------------------
# FaceMasks: FaceParser, morphology, CLIPSeg, XSeg2, mouth restoration, caches
# ---------------------------------------------------------------------------


def _make_full_face_masks():
    import threading
    from unittest.mock import MagicMock

    from app.processors.face_masks import FaceMasks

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


def test_faceparser_resizes_non_512_and_teeth_helper_aligns():
    from unittest.mock import MagicMock

    fm, mp, _fw = _make_full_face_masks()
    mp.models["FaceParser"] = MagicMock()

    img_256 = torch.zeros((3, 256, 256), dtype=torch.uint8)
    labels = fm._faceparser_labels(img_256)
    assert labels.shape == (512, 512)
    assert "FaceParser" in fm.active_models

    labels_512 = torch.zeros((512, 512), dtype=torch.long)
    labels_512[200:240, 200:260] = 11
    bright_256 = torch.full((3, 256, 256), 220, dtype=torch.uint8)
    keep = fm._build_upper_teeth_keep_mask(labels_512, bright_256)
    assert keep is not None and keep.shape == (512, 512)


@pytest.mark.parametrize("mode", ["conv", "pool", "iter_pool"])
def test_dilate_binary_erosion_vs_dilation(mode):
    fm, _, _ = _make_full_face_masks()
    m = torch.zeros((32, 32), dtype=torch.float32)
    m[10:22, 10:22] = 1.0
    dilated = fm._dilate_binary(m, 2, mode=mode)
    eroded = fm._dilate_binary(m, -2, mode=mode)
    assert dilated.sum() > m.sum()
    assert eroded.sum() < m.sum()
    assert eroded[16, 16] == 1.0
    assert eroded[10, 10] == 0.0


def test_clip_session_published_only_after_full_init_and_empty_prompt_guard():
    from unittest.mock import patch

    fm, mp, _ = _make_full_face_masks()

    # Empty / whitespace CLIPText must return all-ones without loading CLIPSeg
    clip_mask = fm.run_CLIPs(torch.zeros((3, 64, 64), dtype=torch.uint8), "   ,  ", 0.5)
    assert clip_mask.shape == (1, 512, 512)
    assert float(clip_mask.min().item()) == 1.0
    assert mp.clip_session is None

    observed_during_to: list = []

    class _FakeClip:
        def __init__(self, **_kwargs):
            self.ready = False

        def eval(self):
            return self

        def load_state_dict(self, _state, strict=False):
            return self

        def to(self, _device):
            observed_during_to.append(mp.clip_session)
            self.ready = True
            return self

        def __call__(self, _x, prompts):
            return (torch.zeros((len(prompts), 1, 352, 352)),)

    with (
        patch("app.processors.face_masks.CLIPDensePredT", _FakeClip),
        patch("app.processors.face_masks.torch.load", return_value={}),
    ):
        fm.run_CLIPs(torch.zeros((3, 64, 64), dtype=torch.uint8), "face", 50)

    assert observed_during_to == [None]
    assert mp.clip_session is not None and mp.clip_session.ready is True


def test_apply_perceptual_diff_fallback_when_session_none():
    fm, mp, _ = _make_full_face_masks()
    mp.load_model.return_value = None
    swapped = torch.zeros((3, 256, 256), dtype=torch.uint8)
    orig = torch.zeros((3, 256, 256), dtype=torch.uint8)
    mask = torch.ones((1, 128, 128), dtype=torch.float32)

    res, diff = fm.apply_perceptual_diff_onnx(
        swapped, orig, mask, 0.1, 0.5, 0.0, 0.5, 1.0, "combo_relu3_3_relu3_1", False
    )
    assert res.shape == (1, 128, 128) and float(res.abs().max()) == 0.0
    assert diff.shape == (1, 128, 128) and float(diff.abs().max()) == 0.0


def test_caches_lru_bounded_unload_clears_and_clipped_restore_mouth():
    from collections import OrderedDict
    import numpy as np

    fm, _, _ = _make_full_face_masks()
    assert isinstance(fm._meshgrid_cache, OrderedDict)
    fm._meshgrid_cache_max_size = 3
    for s in range(10, 15):
        fm.soft_oval_mask(s, s, (s // 2, s // 2), 2, 2, device="cpu")
    assert len(fm._meshgrid_cache) == 3

    for r in range(1, 80):
        fm._get_circle_kernel(r, "cpu")
    assert len(fm._morph_kernels) == fm._morph_kernels_max_size

    fm._kernel_cache[("3x3", "cpu")] = torch.ones((1, 1, 3, 3))
    fm.unload_models()
    assert len(fm._meshgrid_cache) == 0
    assert fm._kernel_cache == {}
    assert fm._morph_kernels == {}

    # Off-screen mouth early-returns safely
    img = torch.zeros((3, 64, 64), dtype=torch.float32)
    kps = np.array([[0, 0], [0, 0], [0, 0], [-50, -50], [-40, -50]], dtype=np.float32)
    out = fm.restore_mouth(img, img.clone(), kps)
    assert out.shape == img.shape


def test_xseg2_mouth_overlay_feathered_lerp():
    fm, _, _ = _make_full_face_masks()

    def fake_run_dfl_xseg(_img, outpred):
        outpred.zero_()
        outpred[48:208, 48:208] = 1.0

    fm.run_dfl_xseg = fake_run_dfl_xseg  # type: ignore[method-assign]

    img = torch.zeros((3, 256, 256), dtype=torch.uint8)
    params = {"DFLXSeg2SizeSlider": 6, "XSeg2BlurSlider": 4}

    out_scalar, _, _, _ = fm.apply_dfl_xseg(img, amount=0, mouth=0, parameters=params)
    assert out_scalar.shape == (1, 256, 256)

    mouth = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    mouth[:, :, 96:160, 96:160] = 1.0
    out_tensor, _, _, _ = fm.apply_dfl_xseg(
        img, amount=0, mouth=mouth, parameters=params
    )
    assert out_tensor.shape == (1, 256, 256)
    assert torch.isfinite(out_tensor).all()


def test_enhance_and_align_original_mouth_coverage_gate_lip_cap_and_no_nan():
    fm, _, _ = _make_full_face_masks()

    labels_swap = torch.zeros((512, 512), dtype=torch.long)
    labels_swap[240:280, 200:312] = 11  # inner mouth
    labels_swap[220:240, 190:322] = 12  # upper lip
    labels_swap[280:300, 190:322] = 13  # lower lip

    labels_orig_empty = torch.zeros((512, 512), dtype=torch.long)
    labels_orig_empty[220:240, 190:322] = 12
    labels_orig_empty[280:300, 190:322] = 13

    img_swap = torch.full((3, 512, 512), -10.0, dtype=torch.float32)
    img_orig = torch.full((3, 512, 512), 180.0, dtype=torch.float32)

    out_layer_empty, out_mask_empty = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap,
        labels_orig_empty,
        labels_swap,
        {"RestoreTongueToggle": False},
    )
    assert out_layer_empty is None and out_mask_empty is None

    # Completely misaligned inner_orig -> coverage gate forces final_mask == 0 and finite
    labels_orig_misaligned = labels_orig_empty.clone()
    labels_orig_misaligned[10:30, 10:30] = 11
    out_layer, out_mask = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap,
        labels_orig_misaligned,
        labels_swap,
        {"RestoreTongueToggle": False},
    )
    assert out_layer is not None and out_mask is not None
    assert torch.isfinite(out_layer).all()
    assert torch.isfinite(out_mask).all()
    assert float(out_mask.max()) == 0.0

    # Well-aligned inner_orig -> 100% opaque across entire inner_swap (no swapped-teeth bleed),
    # single 1px optical lip AA rim, strict 0.0 beyond 1px onto the lip (zero lip thinning)
    out_layer2, out_mask2 = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap,
        labels_swap.clone(),
        labels_swap,
        {"RestoreTongueToggle": False},
    )
    assert out_layer2 is not None and out_mask2 is not None
    assert torch.isfinite(out_layer2).all()
    assert float(out_mask2[260, 256]) == pytest.approx(1.0, abs=1e-4)
    assert float(out_mask2[240, 256]) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < float(out_mask2[239, 256]) < 1.0
    assert float(out_mask2[238, 256]) == 0.0


def test_enhance_and_align_original_mouth_no_teeth_bleed_and_clean_cavity():
    fm, _, _ = _make_full_face_masks()

    # Thin smile (height 16px, width 120px) where old 31px blur leaked ~35% swapped teeth
    labels_swap = torch.zeros((512, 512), dtype=torch.long)
    labels_swap[250:266, 196:316] = 11  # inner mouth
    labels_swap[234:250, 186:326] = 12  # upper lip
    labels_swap[266:282, 186:326] = 13  # lower lip

    # Bright white fake swapped teeth (250) inside swap; distinct original teeth + dark corners
    img_swap = torch.full((3, 512, 512), 250.0, dtype=torch.float32)
    img_orig = torch.zeros((3, 512, 512), dtype=torch.float32)
    # Bright red original lips that must NOT bleed into overlay
    img_orig[0, 234:282, 186:326] = 240.0
    img_orig[1, 234:282, 186:326] = 10.0
    img_orig[2, 234:282, 186:326] = 10.0
    # Original inner mouth: dark corners (30, 18, 18) + warm white teeth in center
    img_orig[0, 250:266, 196:316] = 30.0
    img_orig[1, 250:266, 196:316] = 18.0
    img_orig[2, 250:266, 196:316] = 18.0
    img_orig[0, 250:262, 220:292] = 200.0
    img_orig[1, 250:262, 220:292] = 195.0
    img_orig[2, 250:262, 220:292] = 185.0

    # 1. Full coverage + very low gamma (0.15): NO cavity border ring at the lip perimeter
    out_layer, out_mask = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap,
        labels_swap.clone(),
        labels_swap,
        {
            "RestoreTongueToggle": False,
            "MouthOriginalCavityDarkenDecimalSlider": 0.15,
            "MouthOriginalLipBlurDecimalSlider": 0.0,
            "MouthOriginalLipShadowDecimalSlider": 0.0,
            "MouthParserStretchDecimalSlider": 1.05,
        },
    )
    assert out_layer is not None and out_mask is not None
    inner_mask = labels_swap == 11
    # Every single pixel inside inner_swap must be 100% opaque (0% swapped-teeth bleed)
    assert float(out_mask[inner_mask].min()) == pytest.approx(1.0, abs=1e-5)
    # With LipBlur=0, zero pixels outside inner_swap are modified
    assert float(out_mask[~inner_mask].max()) == 0.0
    # Top teeth edge (row 250, col 256) must preserve original teeth color (~200, 195, 185),
    # not bright-gamma cavity ring or original red lip
    top_edge_rgb = out_layer[:, 250, 256]
    assert float(top_edge_rgb[0]) == pytest.approx(200.0, abs=8.0)
    assert float(top_edge_rgb[1]) == pytest.approx(195.0, abs=8.0)
    assert float(top_edge_rgb[2]) == pytest.approx(185.0, abs=8.0)

    # 1b. With Lip Edge Blend = 1.0 & Lip Contact Shadow = 0.5:
    # - Lip thickness preserved (mask == 0 at row 248, 2px onto upper lip)
    # - Single monotonic optical blend across upper lip (red) -> teeth (no double line)
    # - Interior teeth sharpness (row 255) remains untouched
    img_swap_lips = img_swap.clone()
    img_swap_lips[0, 234:250, 186:326] = 190.0  # red swapped upper lip
    img_swap_lips[1, 234:250, 186:326] = 60.0
    img_swap_lips[2, 234:250, 186:326] = 60.0
    out_int, mask_int = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap_lips,
        labels_swap.clone(),
        labels_swap,
        {
            "RestoreTongueToggle": False,
            "MouthOriginalLipBlurDecimalSlider": 1.0,
            "MouthOriginalLipShadowDecimalSlider": 0.5,
            "MouthParserStretchDecimalSlider": 1.05,
        },
    )
    assert out_int is not None and mask_int is not None
    assert float(mask_int[248, 256]) == 0.0  # lip body 2px out is 100% untouched
    comp = img_swap_lips * (1.0 - mask_int) + out_int * mask_int
    # Green channel transitions monotonically from swapped red lip (60) -> shadowed teeth -> bright teeth (195)
    g_vals = [float(comp[1, r, 256]) for r in (248, 249, 250, 251, 255)]
    assert g_vals[0] == pytest.approx(60.0, abs=1e-3)
    assert g_vals[0] < g_vals[1] < g_vals[2] < g_vals[3] < g_vals[4]
    assert g_vals[4] == pytest.approx(195.0, abs=8.0)

    # 2. Genuine gap inside inner_swap (original opening much shorter than swapped opening)
    labels_orig_tall_gap = labels_swap.clone()
    labels_orig_tall_gap[258:266, 196:316] = (
        13  # lower lip starts higher -> 8px inner opening
    )
    labels_swap_tall = labels_swap.clone()
    labels_swap_tall[240:280, 196:316] = 11  # tall 40px swapped opening
    labels_swap_tall[224:240, 186:326] = 12
    labels_swap_tall[280:296, 186:326] = 13

    out_gap_layer, out_gap_mask = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap,
        labels_orig_tall_gap,
        labels_swap_tall,
        {
            "RestoreTongueToggle": False,
            "MouthOriginalCavityDarkenDecimalSlider": 1.30,
            "MouthParserStretchDecimalSlider": 1.00,
        },
    )
    assert out_gap_layer is not None and out_gap_mask is not None
    # Entire swapped cavity must be covered (no raw img_swap=250 peeking through!)
    assert float(out_gap_mask[labels_swap_tall == 11].min()) == pytest.approx(
        1.0, abs=1e-5
    )
    # Gap pixels near bottom of swapped cavity must stay dark (from orig dark corners,
    # NOT bright 250 swapped teeth and NOT red 240 original lips)
    gap_rgb = out_gap_layer[:, 276, 256]
    assert float(gap_rgb.max()) < 60.0


def test_enhance_and_align_original_mouth_statistical_anchor_stability():
    fm, _, _ = _make_full_face_masks()
    H, W = 512, 512

    # Original face: fixed upper lip (224..240) and upper teeth band (240..250)
    labels_orig = torch.zeros((H, W), dtype=torch.long)
    labels_orig[224:240, 196:316] = 12
    labels_orig[240:268, 200:312] = 11
    labels_orig[268:284, 196:316] = 13

    img_orig = torch.full((3, H, W), 24.0, dtype=torch.float32)
    # Smooth vertical teeth luminance gradient (10/px) so any vertical shift is directly measurable
    for r in range(240, 260):
        img_orig[:, r, 210:302] = 100.0 + (r - 240) * 6.0
    img_swap = torch.full((3, H, W), 250.0, dtype=torch.float32)

    params = {
        "RestoreTongueToggle": False,
        "MouthParserStretchDecimalSlider": 1.00,
        "MouthOriginalLipBlurDecimalSlider": 0.0,
        "MouthOriginalLipShadowDecimalSlider": 0.0,
    }

    # 1. Exact alignment on matching labels -> zero shift on teeth rows
    layer_base, mask_base = fm._enhance_and_align_original_mouth(
        img_orig, img_swap, labels_orig, labels_orig.clone(), params
    )
    assert layer_base is not None and mask_base is not None
    assert torch.allclose(
        layer_base[:, 242:258, 215:297], img_orig[:, 242:258, 215:297], atol=1e-3
    )

    # 2. Boundary jitter damping: 1px FaceParser jitter on the bottom row of upper lip
    # across the central 60% shifts 2D statistical anchor cy by ~0.53px (vs 1.0px full jump)
    labels_jitter = labels_orig.clone()
    labels_jitter[239, 220:292] = 11  # 1px bottom-edge flicker in central columns
    layer_jitter, _ = fm._enhance_and_align_original_mouth(
        img_orig, img_swap, labels_orig, labels_jitter, params
    )
    assert layer_jitter is not None
    # With 6.0 intensity/px gradient, < 4.0 proves damped sub-pixel shift (< 0.67px vs 1.0px edge jump)
    mean_shift_val = float(
        (layer_jitter[0, 245:255, 225:287] - layer_base[0, 245:255, 225:287])
        .abs()
        .mean()
    )
    assert mean_shift_val < 4.0

    # 3. Lower-jaw opening: upper lip stays fixed, inner opening widens downward
    labels_swap_closed = labels_orig.clone()
    labels_swap_closed[240:284, 196:316] = 0
    labels_swap_closed[240:256, 200:312] = 11  # 16px opening
    labels_swap_closed[256:272, 196:316] = 13

    labels_swap_wide = labels_orig.clone()
    labels_swap_wide[240:284, 196:316] = 0
    labels_swap_wide[240:284, 200:312] = 11  # 44px opening
    labels_swap_wide[284:300, 196:316] = 13

    layer_closed, _ = fm._enhance_and_align_original_mouth(
        img_orig, img_swap, labels_orig, labels_swap_closed, params
    )
    layer_wide, _ = fm._enhance_and_align_original_mouth(
        img_orig, img_swap, labels_orig, labels_swap_wide, params
    )
    assert layer_closed is not None and layer_wide is not None
    # Upper teeth stay rigidly anchored (within < 0.5px) across 28px of jaw movement
    jaw_diff = float(
        (layer_wide[0, 242:254, 225:287] - layer_closed[0, 242:254, 225:287])
        .abs()
        .mean()
    )
    assert jaw_diff < 2.5


def test_enhance_and_align_original_mouth_ignores_xseg_and_occluder_carving():
    from unittest.mock import MagicMock

    fm, _, _ = _make_full_face_masks()
    H, W = 512, 512

    labels = torch.zeros((H, W), dtype=torch.long)
    labels[224:240, 196:316] = 12  # upper lip
    labels[240:280, 200:312] = 11  # open mouth with tongue
    labels[280:296, 196:316] = 13  # lower lip

    img_orig = torch.full((3, H, W), 25.0, dtype=torch.float32)
    img_orig[0, 240:280, 200:312] = 190.0
    img_orig[1, 240:280, 200:312] = 110.0
    img_orig[2, 240:280, 200:312] = 115.0
    img_swap = torch.full((3, H, W), 40.0, dtype=torch.float32)

    fm.apply_dfl_xseg = MagicMock(side_effect=AssertionError("XSeg should not run"))
    fm.apply_occlusion = MagicMock(
        side_effect=AssertionError("Occluder should not run")
    )

    out_layer, out_mask = fm._enhance_and_align_original_mouth(
        img_orig,
        img_swap,
        labels.clone(),
        labels,
        {
            "DFLXSegEnableToggle": True,
            "DFLXSegSizeSlider": 3,
            "OccluderEnableToggle": True,
            "MouthOriginalCavityDarkenDecimalSlider": 5.00,
            "MouthOriginalLipShadowDecimalSlider": 0.0,
            "MouthOriginalLipBlurDecimalSlider": 0.0,
            "MouthParserStretchDecimalSlider": 1.00,
        },
    )
    assert out_layer is not None and out_mask is not None
    # Tongue stays intact with real pink color (190, 110, 115), never carved into dark cavity
    assert float(out_layer[0, 260, 256]) == pytest.approx(190.0, abs=3.0)
    assert float(out_layer[1, 260, 256]) == pytest.approx(110.0, abs=3.0)


def test_enhance_and_align_original_mouth_restore_tongue_no_cavity_halo():
    fm, _, _ = _make_full_face_masks()
    H, W = 512, 512

    # Swapped mouth: normal open mouth y in [240..272]
    labels_swap = torch.zeros((H, W), dtype=torch.long)
    labels_swap[224:240, 196:316] = 12  # upper lip
    labels_swap[240:272, 200:312] = 11  # inner mouth
    labels_swap[272:288, 196:316] = 13  # lower lip

    # Original mouth: tongue protruding far down over lower lip onto chin (y up to 315)
    labels_orig = labels_swap.clone()
    labels_orig[272:315, 232:280] = (
        11  # outstretched tongue spilling below y_swap_bottom=287
    )

    # Distinct skin tone (180, 140, 120) on chin, pink tongue (200, 100, 110), dark cavity corner (15)
    img_orig = torch.zeros((3, H, W), dtype=torch.float32)
    img_orig[0] = 180.0
    img_orig[1] = 140.0
    img_orig[2] = 120.0
    img_orig[0, 240:315, 232:280] = 200.0
    img_orig[1, 240:315, 232:280] = 100.0
    img_orig[2, 240:315, 232:280] = 110.0
    # Dark inner corners so cavity_rgb is very dark (~15)
    img_orig[:, 240:272, 200:228] = 15.0
    img_orig[:, 240:272, 284:312] = 15.0

    img_swap = torch.zeros((3, H, W), dtype=torch.float32)
    img_swap[0] = 180.0
    img_swap[1] = 140.0
    img_swap[2] = 120.0

    params_low = {
        "RestoreTongueToggle": True,
        "TongueBlurDecimalSlider": 0.40,
        "MouthParserStretchDecimalSlider": 1.00,
        "MouthOriginalCavityDarkenDecimalSlider": 0.10,  # extreme light cavity gamma
    }
    params_high = {
        **params_low,
        "MouthOriginalCavityDarkenDecimalSlider": 5.00,  # extreme dark cavity gamma
    }

    layer_low, mask_low = fm._enhance_and_align_original_mouth(
        img_orig, img_swap, labels_orig, labels_swap, params_low
    )
    layer_high, mask_high = fm._enhance_and_align_original_mouth(
        img_orig, img_swap, labels_orig, labels_swap, params_high
    )
    assert layer_low is not None and mask_low is not None
    assert layer_high is not None and mask_high is not None

    comp_low = img_swap * (1.0 - mask_low) + layer_low * mask_low
    comp_high = img_swap * (1.0 - mask_high) + layer_high * mask_high

    # In the feathered tongue halo on the chin (y=318, x=256, well outside inner_swap),
    # mask must be active (0 < alpha < 1) AND cavity gamma must have ZERO effect!
    assert 0.05 < float(mask_low[318, 256]) < 0.95
    assert torch.allclose(comp_low[:, 318, 256], comp_high[:, 318, 256], atol=1e-4)
    # Composite must stay strictly between chin skin (180,140,120) and tongue (200,100,110) — no dark/white halo!
    assert 175.0 <= float(comp_high[0, 318, 256]) <= 205.0
    assert 95.0 <= float(comp_high[1, 318, 256]) <= 145.0


def test_mouth_fit_align_ui_controls_registered():
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    section = SWAPPER_LAYOUT_DATA["Original Face Parsers"]
    assert "MouthOriginalContourFitToggle" not in section
    assert "MouthOriginalContourFitStrengthDecimalSlider" not in section
    assert "MouthOriginalLipFeatherSlider" not in section
    assert "MouthOriginalRespectObstaclesToggle" not in section
    assert "MouthOriginalLipBlurDecimalSlider" in section
    assert section["MouthOriginalLipBlurDecimalSlider"]["default"] == "0.70"
    assert "MouthOriginalLipShadowDecimalSlider" in section
    assert section["MouthOriginalLipShadowDecimalSlider"]["default"] == "0.10"


def test_clipseg_batch1_visual_forward_broadcasts_across_prompts():
    from types import SimpleNamespace
    from app.processors.external.clipseg import CLIPDensePredT

    class _StubClipSeg(CLIPDensePredT):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.extract_layers = (3, 6, 9)
            self.cond_layer = 0
            self.rev_activations = False
            self.reduce_cond = None
            self.n_tokens = None
            self.upsample_proj = None
            self.model = SimpleNamespace(positional_embedding=torch.zeros(1))
            self.reduces = torch.nn.ModuleList(
                [torch.nn.Linear(8, 4) for _ in range(3)]
            )
            self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
            self.extra_blocks = torch.nn.ModuleList([])
            self.film_mul = torch.nn.Linear(4, 4)
            self.film_add = torch.nn.Linear(4, 4)
            self.trans_conv = torch.nn.ConvTranspose2d(4, 1, kernel_size=2, stride=2)
            self.visual_batches: list[int] = []
            self.visual_skips: list[bool] = []

        def get_cond_vec(self, _conditional, batch_size):
            return torch.ones((batch_size, 4), dtype=torch.float32)

        def visual_forward(
            self, x_inp, extract_layers=(), skip=False, mask=None, with_aff=False
        ):
            self.visual_batches.append(int(x_inp.shape[0]))
            self.visual_skips.append(bool(skip))
            assert with_aff is False
            acts = [
                torch.ones((5, x_inp.shape[0], 8), dtype=torch.float32)
                for _ in extract_layers
            ]
            return None, acts, []

    stub = _StubClipSeg()
    inp = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    (preds,) = stub(inp, ["glasses", "hat", "hand"])
    assert stub.visual_batches == [1]
    assert stub.visual_skips == [True]
    assert tuple(preds.shape) == (3, 1, 4, 4)


def test_background_parser_slider_modes_and_labels_orig_export():
    from unittest.mock import MagicMock

    masks, _, _ = _make_full_face_masks()
    masks.models_processor.device = torch.device("cpu")

    fake_labels_orig = torch.ones((512, 512), dtype=torch.int64)
    fake_labels_orig[:128, :] = 0
    fake_labels_orig[128:256, :] = 17
    fake_labels_orig[384:, :] = 14

    fake_labels_swap = fake_labels_orig.clone()
    fake_labels_swap[256:266, :] = 17
    fake_labels_swap[374:384, :] = 14

    img = torch.zeros((3, 512, 512), dtype=torch.float32)

    def _run(params):
        masks._faceparser_labels = MagicMock(
            side_effect=[fake_labels_swap, fake_labels_orig]
        )
        return masks.process_masks_and_masks(img, img, params, {})

    # 1. BackgroundParserSlider == 0 is a no-op and still exports labels_orig
    out_off = _run(
        {
            "FaceParserEnableToggle": True,
            "BackgroundParserSlider": 0,
            "BackgroundBlurParserSlider": 5,
            "FaceParserSlider": 0,
        }
    )
    assert float(out_off["FaceParser_mask"].min().item()) == 1.0
    assert "labels_orig" in out_off

    # 2. Positive (+10) grows swapped face silhouette outward while keeping orig hair/neck excluded
    m_grow = _run(
        {
            "FaceParserEnableToggle": True,
            "BackgroundParserSlider": 10,
            "BackgroundBlurParserSlider": 0,
            "FaceBlurParserSlider": 10,
            "FaceParserSlider": 0,
        }
    )["FaceParser_mask"]
    assert float(m_grow[0, 10, 256].item()) == 0.0
    assert float(m_grow[0, 150, 256].item()) == 0.0
    assert float(m_grow[0, 480, 256].item()) == 0.0
    assert float(m_grow[0, 320, 256].item()) == 1.0
    assert float(m_grow[0, 260, 256].item()) == 1.0
    assert float(m_grow[0, 378, 256].item()) == 1.0
    assert float(m_grow[0, 250, 256].item()) == 0.0
    assert float(m_grow[0, 390, 256].item()) == 0.0

    # 3. Negative (-10) shrinks swapped face silhouette inward
    m_shrink = _run(
        {
            "FaceParserEnableToggle": True,
            "BackgroundParserSlider": -10,
            "BackgroundBlurParserSlider": 0,
            "FaceParserSlider": 0,
        }
    )["FaceParser_mask"]
    assert float(m_shrink[0, 270, 256].item()) == 0.0
    assert float(m_shrink[0, 320, 256].item()) == 1.0
    assert float(m_shrink[0, 370, 256].item()) == 0.0
    assert float(m_grow.sum().item()) > float(m_shrink.sum().item())

    # 4. BackgroundBlurParserSlider softens the background contour
    m_blur = _run(
        {
            "FaceParserEnableToggle": True,
            "BackgroundParserSlider": 5,
            "BackgroundBlurParserSlider": 5,
            "FaceBlurParserSlider": 0,
            "FaceParserSlider": 0,
        }
    )["FaceParser_mask"]
    edge_val = float(m_blur[0, 261, 256].item())
    assert 0.0 < edge_val < 1.0


# ---------------------------------------------------------------------------
# P0 Coverage: cliplib ResidualAttentionBlock & SimpleTokenizer thread safety
# ---------------------------------------------------------------------------


def test_cliplib_residual_attention_block_concurrent_attention_thread_safety():
    import threading
    from app.processors.external.cliplib.model import ResidualAttentionBlock

    torch.manual_seed(0)
    mask = torch.triu(
        torch.full((6, 6), float("-inf"), dtype=torch.float32), diagonal=1
    )
    block = ResidualAttentionBlock(d_model=8, n_head=2, attn_mask=mask)
    block.eval()

    x = torch.randn(6, 2, 8, dtype=torch.float32)
    with torch.no_grad():
        expected = block.attention(x)

    errors: list[Exception] = []
    outputs: list[torch.Tensor] = []
    barrier = threading.Barrier(6)

    def _worker():
        try:
            barrier.wait(timeout=5)
            for _ in range(10):
                with torch.no_grad():
                    out = block.attention(x)
                outputs.append(out)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert len(outputs) == 60
    assert block.attn_mask is mask
    for out in outputs:
        assert torch.allclose(out, expected, atol=1e-6)


def test_cliplib_simple_tokenizer_bpe_concurrent_cache_lock_safety():
    import threading
    from app.processors.external.cliplib.simple_tokenizer import SimpleTokenizer

    tok = SimpleTokenizer.__new__(SimpleTokenizer)
    tok._cache_lock = threading.Lock()
    tok.cache = {}
    tok.bpe_ranks = {
        ("f", "a"): 0,
        ("fa", "c"): 1,
        ("fac", "e</w>"): 2,
        ("m", "a"): 3,
        ("ma", "s"): 4,
        ("mas", "k</w>"): 5,
    }

    words = ["face", "mask", "faces", "masking", "x", "fmask"]
    serial = {w: tok.bpe(w) for w in words}
    tok.cache.clear()

    errors: list[Exception] = []
    results: list[tuple[str, str]] = []
    barrier = threading.Barrier(6)

    def _worker():
        try:
            barrier.wait(timeout=5)
            for _ in range(20):
                for w in words:
                    results.append((w, tok.bpe(w)))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert len(results) == 6 * 20 * len(words)
    for w, res in results:
        assert res == serial[w]


# ---------------------------------------------------------------------------
# P1 Coverage: restore_eyes, get_mouth_overlay & _seg_guard_weight
# ---------------------------------------------------------------------------


def test_restore_eyes_blends_eye_regions_and_preserves_corners():
    from types import SimpleNamespace
    import numpy as np
    from app.processors.face_masks import FaceMasks

    fm = FaceMasks(SimpleNamespace(device="cpu", device_type="cpu"), SimpleNamespace())  # type: ignore[arg-type]
    img_orig = torch.full((3, 256, 256), 200.0, dtype=torch.float32)
    img_swap = torch.full((3, 256, 256), 40.0, dtype=torch.float32)
    kpss = np.array([[80.0, 100.0], [176.0, 100.0]], dtype=np.float32)

    out = fm.restore_eyes(
        img_orig,
        img_swap.clone(),
        kpss,
        blend_alpha=0.0,
        feather_radius=4,
        size_factor=4.0,
    )
    # Eye centers pulled toward original (200), corners remain swapped (40)
    assert float(out[0, 100, 80].item()) > 150.0
    assert float(out[0, 100, 176].item()) > 150.0
    assert float(out[0, 5, 5].item()) == pytest.approx(40.0)


def test_get_mouth_overlay_routes_by_toggle():
    from unittest.mock import MagicMock
    from app.processors.face_masks import FaceMasks

    fm = FaceMasks.__new__(FaceMasks)
    dummy_labels = torch.zeros((256, 256), dtype=torch.long)
    fm._faceparser_labels = MagicMock(return_value=dummy_labels)
    fm._enhance_and_align_original_mouth = MagicMock(return_value=("orig_m", "orig_k"))
    fm._enhance_and_align_swapped_mouth = MagicMock(return_value=("swap_m", "swap_k"))

    swap = torch.zeros((3, 512, 512), dtype=torch.uint8)
    orig = torch.zeros((3, 512, 512), dtype=torch.uint8)

    assert fm.get_mouth_overlay(swap, orig, {"MouthParserStretchToggle": False}) is None

    res_swap = fm.get_mouth_overlay(
        swap,
        orig,
        {"MouthParserStretchToggle": True, "MouthParserStretchOriginalToggle": False},
    )
    assert res_swap == ("swap_m", "swap_k")
    fm._enhance_and_align_swapped_mouth.assert_called_once()

    res_orig = fm.get_mouth_overlay(
        swap,
        orig,
        {"MouthParserStretchToggle": True, "MouthParserStretchOriginalToggle": True},
    )
    assert res_orig == ("orig_m", "orig_k")
    fm._enhance_and_align_original_mouth.assert_called_once()


def test_seg_guard_weight_thresholds_and_smooth_ramp():
    from app.processors.face_masks import FaceMasks

    params_on = {
        "SegGuardEnableToggle": True,
        "SegGuardMinYawSlider": 45,
        "SegGuardMinFaceRatioSlider": 10,
    }
    params_off = {**params_on, "SegGuardEnableToggle": False}

    tiny_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
    tiny_mask[:, :4, :4] = 1.0  # area ratio ~0.0039 < 0.10
    healthy_mask = torch.ones((1, 64, 64), dtype=torch.float32)

    assert FaceMasks._seg_guard_weight(tiny_mask, 70.0, "XSeg", params_off) == 0.0
    assert FaceMasks._seg_guard_weight(tiny_mask, None, "XSeg", params_on) == 0.0
    assert FaceMasks._seg_guard_weight(tiny_mask, 20.0, "XSeg", params_on) == 0.0
    assert FaceMasks._seg_guard_weight(healthy_mask, 75.0, "XSeg", params_on) == 0.0

    w_degraded = FaceMasks._seg_guard_weight(tiny_mask, 70.0, "XSeg", params_on)
    assert 0.5 < w_degraded <= 1.0
    assert FaceMasks._seg_model_degraded(tiny_mask, 70.0, "XSeg", params_on) is True


# --- Conditional mouth_debug regression test ---


def test_face_masks_skips_mouth_debug_when_toggle_off():
    from app.processors.face_masks import FaceMasks

    fm = FaceMasks(SimpleNamespace(device="cpu"), SimpleNamespace())
    fm._faceparser_labels = lambda _img: torch.full((512, 512), 11, dtype=torch.long)

    crop = torch.zeros((3, 512, 512), dtype=torch.uint8)
    base_params = {
        "FaceParserEnableToggle": True,
        "MouthParserSlider": 5,
        "UpperLipParserSlider": 0,
        "LowerLipParserSlider": 0,
        "AutoMouthShowDebugOutlineToggle": False,
    }
    res_off = fm.process_masks_and_masks(crop, crop, base_params, {})
    assert "mouth_debug" not in res_off

    on_params = dict(base_params, AutoMouthShowDebugOutlineToggle=True)
    res_on = fm.process_masks_and_masks(crop, crop, on_params, {})
    assert "mouth_debug" in res_on


def test_faceparser_symmetrically_dilates_and_erodes_orig_mask_m2():
    from unittest.mock import MagicMock
    from app.processors.face_masks import FaceMasks

    fm = FaceMasks(SimpleNamespace(device="cpu"), SimpleNamespace())
    crop = torch.zeros((3, 512, 512), dtype=torch.uint8)

    # Identical swap and orig masks with hair (class 17) in rows 100..200
    labels = torch.ones((512, 512), dtype=torch.long)
    labels[100:200, 100:200] = 17
    fm._faceparser_labels = MagicMock(side_effect=[labels.clone(), labels.clone()])

    # Negative HairParserSlider (-5) must erode BOTH m1 and m2 (row 102 is no longer excluded)
    res_erode = fm.process_masks_and_masks(
        crop,
        crop,
        {"FaceParserEnableToggle": True, "HairParserSlider": -5},
        {},
    )
    assert float(res_erode["FaceParser_mask"][0, 102, 150].item()) == 1.0
    assert float(res_erode["FaceParser_mask"][0, 150, 150].item()) == 0.0

    # Positive HairParserSlider (+5) on orig-only hair must dilate m2 outward (row 97 excluded)
    labels_swap_no_hair = torch.ones((512, 512), dtype=torch.long)
    fm._faceparser_labels = MagicMock(side_effect=[labels_swap_no_hair, labels.clone()])
    res_dilate = fm.process_masks_and_masks(
        crop,
        crop,
        {"FaceParserEnableToggle": True, "HairParserSlider": 5},
        {},
    )
    assert float(res_dilate["FaceParser_mask"][0, 97, 150].item()) == 0.0

    # BackgroundParserSlider (+10) when swap == orig must erode bg_m2 too (grow face outward)
    bg_labels = torch.ones((512, 512), dtype=torch.long)
    bg_labels[:200, :] = 0
    fm._faceparser_labels = MagicMock(
        side_effect=[bg_labels.clone(), bg_labels.clone()]
    )
    res_bg = fm.process_masks_and_masks(
        crop,
        crop,
        {"FaceParserEnableToggle": True, "BackgroundParserSlider": 10},
        {},
    )
    assert float(res_bg["FaceParser_mask"][0, 195, 256].item()) == 1.0


def test_texture_exclude_mask_blend_and_pass_order():
    from unittest.mock import MagicMock
    from app.processors.face_masks import FaceMasks

    fm = FaceMasks(SimpleNamespace(device="cpu"), SimpleNamespace())
    crop = torch.zeros((3, 512, 512), dtype=torch.uint8)
    labels = torch.ones((512, 512), dtype=torch.long)
    labels[100:130, 100:130] = 4  # left eye
    labels[120:150, 120:150] = 10  # nose (overlapping)

    fm._faceparser_labels = MagicMock(side_effect=[labels.clone(), labels.clone()])
    res = fm.process_masks_and_masks(
        crop,
        crop,
        {
            "TransferTextureEnableToggle": True,
            "ExcludeMaskEnableToggle": True,
            "FaceParserTextureSlider": 10,
            "EyeParserTextureSlider": 2,
            "NoseParserTextureSlider": -2,
            "FaceParserBlendTextureSlider": 50,  # even out-of-range positive must not pollute bg
        },
        {},
    )
    tex_mask = res["texture_mask"]
    # Outside eye/nose (background class 0): never polluted
    assert (
        float(tex_mask[0, 10, 10].item()) == 0.0
    )  # FaceParserTextureSlider=10 -> tex=1 -> comb=0
    # Subtracted nose region (d < 0 runs after d > 0) must stay re-included (comb == 1.0)
    assert float(tex_mask[0, 125, 125].item()) == 1.0


def test_xseg_confidence_threshold_blocks_low_confidence_bleed_and_preserves_legacy_10():
    fm = _make_face_masks()

    def _stub_xseg(_img, output):
        output.zero_()
        output.view(256, 256)[20:100, 60:196] = 0.90  # real visible forehead/eye
        output.view(256, 256)[110:150, 60:196] = (
            0.45  # borderline eyebrow / shoulder edge
        )
        output.view(256, 256)[160:220, 60:196] = 0.30  # low-confidence bleed

    fm.run_dfl_xseg = _stub_xseg  # type: ignore[method-assign]
    img = torch.zeros((3, 256, 256), dtype=torch.uint8)

    # Default threshold (10%): preserves legacy soft probabilities without eroding eyebrows
    mask_default, _, _, _ = fm.apply_dfl_xseg(img, amount=0, mouth=0, parameters={})
    assert float(mask_default[0, 60, 128].item()) == pytest.approx(0.10, abs=1e-4)
    assert float(mask_default[0, 130, 128].item()) == pytest.approx(0.55, abs=1e-4)
    assert float(mask_default[0, 190, 128].item()) == pytest.approx(0.70, abs=1e-4)

    # Monotonicity check: raising threshold 10% -> 11% -> 35% -> 55% must NEVER
    # increase face probability (inverted mask must monotonically stay >= previous).
    probs = torch.linspace(0.0, 1.0, 201)
    prev_out = fm.apply_xseg_confidence_threshold(probs, 10.0)
    assert torch.all(prev_out <= probs + 1e-6)
    for thr in (11.0, 20.0, 35.0, 55.0):
        cur_out = fm.apply_xseg_confidence_threshold(probs, thr)
        assert torch.all(cur_out <= prev_out + 1e-6), f"Non-monotonic jump at {thr}%"
        assert torch.all(cur_out <= probs + 1e-6)
        prev_out = cur_out

    # Threshold 35%: 0.30 shoulder bleed is 100% blocked (inverted == 1.0), 0.90 stays 0.10
    mask_35, _, _, _ = fm.apply_dfl_xseg(
        img, amount=0, mouth=0, parameters={"DFLXSegThresholdSlider": 35}
    )
    assert float(mask_35[0, 60, 128].item()) == pytest.approx(0.10, abs=1e-4)
    assert float(mask_35[0, 190, 128].item()) == pytest.approx(1.0)

    # Raised threshold (55%): 0.45 borderline patch is also blocked (== 1.0)
    mask_strict, _, _, _ = fm.apply_dfl_xseg(
        img, amount=0, mouth=0, parameters={"DFLXSegThresholdSlider": 55}
    )
    assert float(mask_strict[0, 60, 128].item()) == pytest.approx(0.10, abs=1e-4)
    assert float(mask_strict[0, 130, 128].item()) == pytest.approx(1.0)
    assert float(mask_strict[0, 190, 128].item()) == pytest.approx(1.0)


def test_faceparser_blend_does_not_defeat_occlusions_and_semantic_gate_precedence():
    from unittest.mock import MagicMock

    masks, _, _ = _make_full_face_masks()
    masks.models_processor.device = torch.device("cpu")
    img = torch.zeros((3, 512, 512), dtype=torch.float32)

    labels_orig = torch.zeros((512, 512), dtype=torch.int64)
    labels_orig[64:256, 128:384] = 1  # visible face skin
    labels_orig[100:130, 160:220] = 2  # left eyebrow
    labels_swap = labels_orig.clone()
    labels_swap[256:420, 128:384] = 1  # hallucinated skin over occluding shoulder

    # 1. FaceParserBlendSlider=40 lifts excluded eyebrow (0.4), but occluded shoulder stays 0.0
    masks._faceparser_labels = MagicMock(side_effect=[labels_swap, labels_orig])
    res = masks.process_masks_and_masks(
        img,
        img,
        {
            "FaceParserEnableToggle": True,
            "FaceParserRespectOcclusionsToggle": True,
            "LeftEyebrowParserSlider": 1,
            "FaceBlurParserSlider": 0,
            "BackgroundBlurParserSlider": 0,
            "FaceParserBlendSlider": 40,
        },
        {},
    )
    fp_mask = res["FaceParser_mask"]
    assert float(fp_mask[0, 115, 190].item()) == pytest.approx(0.40, abs=0.05)
    assert float(fp_mask[0, 320, 256].item()) < 0.05

    # 2. When SemanticOcclusionGateToggle is also active (with XSeg), FaceParser skips its
    # fixed-2px occlusion gate so SemanticOcclusionGate takes precedence without double-gating.
    masks._faceparser_labels = MagicMock(side_effect=[labels_swap, labels_orig])
    res_prec = masks.process_masks_and_masks(
        img,
        img,
        {
            "FaceParserEnableToggle": True,
            "FaceParserRespectOcclusionsToggle": True,
            "DFLXSegEnableToggle": True,
            "SemanticOcclusionGateToggle": True,
            "BackgroundParserSlider": 0,
        },
        {},
    )
    assert float(res_prec["FaceParser_mask"][0, 320, 256].item()) == pytest.approx(1.0)

    # 3. Reusing cached labels_orig avoids a second original-face FaceParser call
    masks._faceparser_labels = MagicMock(return_value=labels_swap)
    res_cached = masks.process_masks_and_masks(
        img,
        img,
        {"FaceParserEnableToggle": True, "FaceParserRespectOcclusionsToggle": True},
        {},
        labels_orig=labels_orig,
    )
    masks._faceparser_labels.assert_called_once()
    assert float(res_cached["FaceParser_mask"][0, 320, 256].item()) < 0.05

    # 4. BgExcludeEnableToggle applies BGExcludeBlurAmountSlider even when BackgroundParserTextureSlider == 0
    fm = _make_face_masks()
    fm.run_dfl_xseg = _xseg_returning(0.50)
    _, _, calc_dill_blurred, _ = fm.apply_dfl_xseg(
        torch.zeros((3, 256, 256)),
        amount=0,
        mouth=0,
        parameters={
            "BgExcludeEnableToggle": True,
            "BackgroundParserTextureSlider": 0,
            "BGExcludeBlurAmountSlider": 6,
        },
    )
    # Boundary row 128 should have soft intermediate value (not hard 0/1)
    assert 0.05 < float(calc_dill_blurred[0, 128, 128].item()) < 0.95


def test_faceparser_respect_original_occlusions_blocks_swapped_hallucinations():
    from unittest.mock import MagicMock

    masks, _, _ = _make_full_face_masks()
    masks.models_processor.device = torch.device("cpu")
    img = torch.zeros((3, 512, 512), dtype=torch.float32)

    # Original image: top half visible face skin (1), bottom half occluding shoulder (0 = BG)
    labels_orig = torch.zeros((512, 512), dtype=torch.int64)
    labels_orig[64:256, 128:384] = 1

    # Swapped image hallucinates face skin (1) + nose (10) onto the bottom half shoulder
    labels_swap = labels_orig.clone()
    labels_swap[256:420, 128:384] = 1
    labels_swap[290:360, 220:290] = 10

    def _run(params):
        masks._faceparser_labels = MagicMock(side_effect=[labels_swap, labels_orig])
        return masks.process_masks_and_masks(img, img, params, {})["FaceParser_mask"]

    # Toggle OFF + BackgroundParserSlider=0 -> legacy no-op (bottom half stays 1.0)
    m_off = _run(
        {
            "FaceParserEnableToggle": True,
            "FaceParserRespectOcclusionsToggle": False,
            "BackgroundParserSlider": 0,
        }
    )
    assert float(m_off[0, 320, 256].item()) == pytest.approx(1.0)

    # Toggle ON -> original shoulder/BG in bottom half is blocked (0.0) even with
    # BackgroundParserSlider == 0 or positive (+10), while visible top face stays 1.0
    for bg_val in (0, 10):
        m_on = _run(
            {
                "FaceParserEnableToggle": True,
                "FaceParserRespectOcclusionsToggle": True,
                "BackgroundParserSlider": bg_val,
                "BackgroundBlurParserSlider": 0,
            }
        )
        assert float(m_on[0, 160, 256].item()) > 0.95
        assert float(m_on[0, 320, 256].item()) < 0.05

    # Collapse guard: if labels_orig has < 2% face pixels, gate is safely skipped
    empty_orig = torch.zeros((512, 512), dtype=torch.int64)
    masks._faceparser_labels = MagicMock(side_effect=[labels_swap, empty_orig])
    m_collapsed = masks.process_masks_and_masks(
        img,
        img,
        {
            "FaceParserEnableToggle": True,
            "FaceParserRespectOcclusionsToggle": True,
            "BackgroundParserSlider": 0,
        },
        {},
    )["FaceParser_mask"]
    assert float(m_collapsed[0, 160, 256].item()) == pytest.approx(1.0)


def test_semantic_occlusion_gate_reuses_labels_and_blocks_skin_occluder():
    from unittest.mock import MagicMock

    masks, _, _ = _make_full_face_masks()
    masks.models_processor.device = torch.device("cpu")

    # Original labels: top visible face (1), bottom occluding shoulder (0) & neck/hair (14/17)
    labels_orig = torch.zeros((512, 512), dtype=torch.int64)
    labels_orig[64:256, 128:384] = 1
    labels_orig[256:350, 128:384] = 0
    labels_orig[350:450, 128:384] = 14

    masks._faceparser_labels = MagicMock(return_value=labels_orig)
    swap_mask = torch.ones((1, 512, 512), dtype=torch.float32)
    orig_512 = torch.zeros((3, 512, 512), dtype=torch.uint8)

    # Passing precomputed labels_orig reuses them without running FaceParser again
    gated_mask, returned_labels = masks.apply_semantic_occlusion_gate(
        swap_mask,
        orig_512,
        {"OccluderXSegBlurSlider": 4},
        control={"DilatationTypeSelection": "conv"},
        labels_orig=labels_orig,
    )
    masks._faceparser_labels.assert_not_called()
    assert returned_labels is labels_orig
    assert float(gated_mask[0, 160, 256].item()) > 0.95
    assert float(gated_mask[0, 310, 256].item()) < 0.05
    assert float(gated_mask[0, 400, 256].item()) < 0.05

    # When labels_orig is None, computes it once and returns it for downstream reuse
    gated_mask2, computed_labels = masks.apply_semantic_occlusion_gate(
        swap_mask, orig_512, {"OccluderXSegBlurSlider": 2}, labels_orig=None
    )
    masks._faceparser_labels.assert_called_once()
    assert computed_labels is labels_orig
    assert float(gated_mask2[0, 310, 256].item()) < 0.05

    # SemanticOcclusionGateSizeSlider grows (+10) and shrinks (-10) the visible-face gate
    gated_grow, _ = masks.apply_semantic_occlusion_gate(
        swap_mask,
        orig_512,
        {"OccluderXSegBlurSlider": 0, "SemanticOcclusionGateSizeSlider": 10},
        labels_orig=labels_orig,
    )
    gated_shrink, _ = masks.apply_semantic_occlusion_gate(
        swap_mask,
        orig_512,
        {"OccluderXSegBlurSlider": 0, "SemanticOcclusionGateSizeSlider": -10},
        labels_orig=labels_orig,
    )
    assert float(gated_grow.sum().item()) > float(gated_mask.sum().item())
    assert float(gated_shrink.sum().item()) < float(gated_mask.sum().item())
    # Shrunk gate still keeps center of visible face intact while pulling border inward
    assert float(gated_shrink[0, 160, 256].item()) > 0.95
    assert float(gated_shrink[0, 250, 256].item()) < 0.05
