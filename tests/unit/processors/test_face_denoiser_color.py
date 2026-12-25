"""Unit tests for FaceDenoiser post-decode clamping and local LAB color correction."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch

from app.processors.face_denoiser import FaceDenoiser
from app.processors.utils import faceutil


def _make_synthetic_face_512() -> tuple[torch.Tensor, slice, slice]:
    """Build a 512x512 RGB uint8 face with warm skin, highlights, lips, and white sclera."""
    img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    # Midtone warm skin background
    img[0, :, :] = 205
    img[1, :, :] = 155
    img[2, :, :] = 130

    # Forehead / cheek bright skin highlight
    img[0, 40:180, 120:392] = 240
    img[1, 40:180, 120:392] = 195
    img[2, 40:180, 120:392] = 170

    # Shadowed lower jaw skin
    img[0, 390:490, 100:412] = 140
    img[1, 390:490, 100:412] = 95
    img[2, 390:490, 100:412] = 75

    # Lips
    img[0, 330:370, 200:312] = 185
    img[1, 330:370, 200:312] = 100
    img[2, 330:370, 200:312] = 95

    # Left & right eye sclera (neutral white patches)
    eye_y = slice(215, 245)
    left_eye_x = slice(145, 205)
    right_eye_x = slice(307, 367)
    for ex in (left_eye_x, right_eye_x):
        img[0, eye_y, ex] = 230
        img[1, eye_y, ex] = 228
        img[2, eye_y, ex] = 226

    return img, eye_y, left_eye_x


def _build_mock_denoiser(
    *,
    vae_rgb_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hotspot_yx: tuple[int, int] | None = None,
) -> FaceDenoiser:
    """Create a FaceDenoiser backed by a mock passthrough VAE/UNet on CPU."""
    stored_input: dict[str, torch.Tensor] = {}

    class _MockModelsProcessor:
        def __init__(self) -> None:
            self.device = "cpu"
            self.model_lock = threading.RLock()
            self.main_window = SimpleNamespace(
                fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV"
            )
            self.models = {
                "RefLDM_UNET_EXTERNAL_KV": object(),
                "RefLDMVAEEncoder": object(),
                "RefLDMVAEDecoder": object(),
            }

        def load_model(self, name: str) -> object:
            return self.models[name]

    class _MockFunctionWorker:
        def run_vae_encoder(
            self, img_bchw: torch.Tensor, out_latent: torch.Tensor
        ) -> bool:
            stored_input["img"] = img_bchw.clone()
            out_latent.zero_()
            return True

        def run_ref_ldm_unet(
            self,
            *,
            x_noisy_plus_lq_latent: torch.Tensor,
            timesteps_tensor: torch.Tensor,
            is_ref_flag_tensor: torch.Tensor,
            use_reference_exclusive_path_globally_tensor: torch.Tensor,
            kv_tensor_map: dict | None,
            output_unet_tensor: torch.Tensor,
            prepared_kv_tensors: dict | None = None,
        ) -> bool:
            output_unet_tensor.zero_()
            return True

        def run_vae_decoder(self, latent: torch.Tensor, out_img: torch.Tensor) -> bool:
            decoded = stored_input["img"].clone()
            for c, bias in enumerate(vae_rgb_bias):
                if bias != 0.0:
                    decoded[:, c] = decoded[:, c] + bias
            if hotspot_yx is not None:
                hy, hx = hotspot_yx
                decoded[:, :, hy, hx] = 3.0
            out_img.copy_(decoded)
            return True

    return FaceDenoiser(_MockModelsProcessor(), _MockFunctionWorker())  # type: ignore[arg-type]


def test_local_lab_color_correction_is_idempotent_and_protects_eye_sclera():
    face, eye_y, eye_x = _make_synthetic_face_512()

    # Exact identity over 3 passes
    cur = face.clone()
    for _ in range(3):
        cur = faceutil.apply_local_lab_color_correction(face, cur, blend_amount=100.0)
    assert torch.equal(cur, face)

    # Global red/warm tint on target (simulating VAE color bias)
    tinted = face.float()
    tinted[0] = (tinted[0] + 18.0).clamp(0.0, 255.0)
    tinted[1] = (tinted[1] - 6.0).clamp(0.0, 255.0)
    tinted[2] = (tinted[2] - 6.0).clamp(0.0, 255.0)

    corrected = faceutil.apply_local_lab_color_correction(
        face, tinted, blend_amount=100.0
    )
    assert corrected.dtype == torch.float32

    # Eye sclera center stays neutral white (no reddish shift)
    sclera_center = corrected[:, 226:234, 165:185].mean(dim=(1, 2))
    orig_sclera = face[:, 226:234, 165:185].float().mean(dim=(1, 2))
    assert float(abs(sclera_center[0] - sclera_center[1])) < 4.0
    assert float(torch.abs(sclera_center - orig_sclera).max()) < 3.0

    # Skin midtone stays anchored to original warm skin
    skin_after = corrected[:, 270:300, 180:330].mean(dim=(1, 2))
    skin_orig = face[:, 270:300, 180:330].float().mean(dim=(1, 2))
    assert float(torch.abs(skin_after - skin_orig).max()) < 2.5


def test_local_lab_color_correction_preserves_high_freq_detail_and_ignores_black_padding():
    face, _, _ = _make_synthetic_face_512()
    # Add pure-black warp padding along top-left border
    face[:, :40, :40] = 0

    target = face.float()
    # High-frequency fine luminance detail in skin center (2px alternating pattern)
    yy = torch.arange(512).view(512, 1)
    xx = torch.arange(512).view(1, 512)
    hf_pattern = (((yy + xx) % 2).float() * 2.0 - 1.0) * 10.0  # +/- 10 intensity
    target[:, 260:310, 220:290] = (
        target[:, 260:310, 220:290] + hf_pattern[260:310, 220:290]
    ).clamp(0.0, 255.0)

    # Hallucinated bright magenta in the black padded corner
    target[0, :40, :40] = 250.0
    target[1, :40, :40] = 10.0
    target[2, :40, :40] = 250.0

    out = faceutil.apply_local_lab_color_correction(face, target, blend_amount=100.0)

    # High-frequency contrast in skin center must be retained
    patch_std = float(out[0, 265:305, 225:285].std().item())
    assert patch_std > 7.0

    # Valid face right next to the padded corner must NOT receive magenta bleed
    adjacent_valid = out[:, 45:65, 45:65].mean(dim=(1, 2))
    orig_adjacent = face[:, 45:65, 45:65].float().mean(dim=(1, 2))
    assert float(torch.abs(adjacent_valid - orig_adjacent).max()) < 3.0


def test_local_lab_color_correction_handles_degenerate_and_all_black_inputs():
    black = torch.zeros((3, 64, 64), dtype=torch.uint8)
    out_black = faceutil.apply_local_lab_color_correction(black, black, 100.0)
    assert out_black.dtype == torch.uint8
    assert torch.isfinite(out_black.float()).all()
    assert int(out_black.max().item()) == 0

    tiny_s = torch.full((3, 2, 2), 120, dtype=torch.uint8)
    tiny_t = torch.full((3, 2, 2), 140.0, dtype=torch.float32)
    out_tiny = faceutil.apply_local_lab_color_correction(tiny_s, tiny_t, 100.0)
    assert out_tiny.shape == (3, 2, 2)
    assert torch.isfinite(out_tiny).all()


def test_denoiser_three_passes_no_red_eye_shift_and_preserves_highlights():
    face, eye_y, eye_x = _make_synthetic_face_512()
    # Skin-only mask excluding eyes/lips (matches Pass 3 mask_autocolor_end behavior)
    skin_only_mask = torch.ones((1, 512, 512), dtype=torch.float32)
    skin_only_mask[:, eye_y, eye_x] = 0.0
    skin_only_mask[:, eye_y, 307:367] = 0.0
    skin_only_mask[:, 330:370, 200:312] = 0.0

    denoiser = _build_mock_denoiser()
    cur = face.clone()
    for _ in range(3):
        cur = denoiser.apply_denoiser_unet(
            cur,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=True,
            color_mask=skin_only_mask,
        )

    # Eye sclera must NOT shift red across 3 passes
    sclera_before = face[:, 226:234, 165:185].float().mean(dim=(1, 2))
    sclera_after = cur[:, 226:234, 165:185].float().mean(dim=(1, 2))
    rg_diff_before = float(sclera_before[0] - sclera_before[1])
    rg_diff_after = float(sclera_after[0] - sclera_after[1])
    assert abs(rg_diff_after - rg_diff_before) <= 1.0
    assert float(torch.abs(sclera_after - sclera_before).max()) <= 1.0

    # Bright skin highlights must NOT be crushed (regression guard against tanh_())
    hi_before = face[:, 80:140, 180:330].float().mean(dim=(1, 2))
    hi_after = cur[:, 80:140, 180:330].float().mean(dim=(1, 2))
    assert float(torch.abs(hi_after - hi_before).max()) <= 1.0


def test_denoiser_cancels_vae_red_tint_and_neutralizes_cavity_hotspots():
    face, eye_y, eye_x = _make_synthetic_face_512()
    # Dark nostril/cavity patch where VAE blows out to +3.0
    face[:, 290:296, 250:256] = 15

    denoiser = _build_mock_denoiser(
        vae_rgb_bias=(0.10, -0.05, -0.05),
        hotspot_yx=(293, 253),
    )

    cur = face.clone()
    for _ in range(3):
        cur = denoiser.apply_denoiser_unet(
            cur,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=True,
            color_mask=None,
        )

    # Red VAE bias must be neutralized in both eyes and skin across all 3 passes
    sclera_before = face[:, 226:234, 165:185].float().mean(dim=(1, 2))
    sclera_after = cur[:, 226:234, 165:185].float().mean(dim=(1, 2))
    assert (
        float(
            abs(
                (sclera_after[0] - sclera_after[1])
                - (sclera_before[0] - sclera_before[1])
            )
        )
        < 3.0
    )

    skin_before = face[:, 270:285, 180:230].float().mean(dim=(1, 2))
    skin_after = cur[:, 270:285, 180:230].float().mean(dim=(1, 2))
    assert float(torch.abs(skin_after - skin_before).max()) < 4.0

    # Hot-spot pixel in dark cavity must remain dark (neutralized back to input)
    assert int(cur[:, 293, 253].max().item()) < 50


def test_denoiser_preserves_local_iris_and_lip_color_shift_while_cancelling_global_tint():
    """Widened denoiser LAB sigmas (10/40) keep local likeness shading/color while still
    cancelling global VAE red/green shifts."""
    face, eye_y, eye_x = _make_synthetic_face_512()

    class _LocalFeatureMockDenoiser:
        def __init__(self) -> None:
            self.stored_input: torch.Tensor | None = None

        def build(self) -> FaceDenoiser:
            outer = self

            class _MP:
                def __init__(self) -> None:
                    self.device = "cpu"
                    self.model_lock = threading.RLock()
                    self.main_window = SimpleNamespace(
                        fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV"
                    )
                    self.models = {
                        "RefLDM_UNET_EXTERNAL_KV": object(),
                        "RefLDMVAEEncoder": object(),
                        "RefLDMVAEDecoder": object(),
                    }

                def load_model(self, name: str) -> object:
                    return self.models[name]

            class _FW:
                def run_vae_encoder(
                    self, img_bchw: torch.Tensor, out_latent: torch.Tensor
                ) -> bool:
                    outer.stored_input = img_bchw.clone()
                    out_latent.zero_()
                    return True

                def run_ref_ldm_unet(
                    self, *, output_unet_tensor: torch.Tensor, **_kw
                ) -> bool:
                    output_unet_tensor.zero_()
                    return True

                def run_vae_decoder(
                    self, latent: torch.Tensor, out_img: torch.Tensor
                ) -> bool:
                    assert outer.stored_input is not None
                    decoded = outer.stored_input.clone()
                    # Global VAE red tint
                    decoded[:, 0] += 0.10
                    decoded[:, 1] -= 0.05
                    decoded[:, 2] -= 0.05
                    # Local ~14px dark-blue iris restored by denoiser inside left eye
                    decoded[:, 0, 223:237, 168:182] -= 0.45
                    decoded[:, 1, 223:237, 168:182] -= 0.20
                    decoded[:, 2, 223:237, 168:182] += 0.10
                    out_img.copy_(decoded)
                    return True

            return FaceDenoiser(_MP(), _FW())  # type: ignore[arg-type]

    denoiser = _LocalFeatureMockDenoiser().build()
    out = denoiser.apply_denoiser_unet(
        face,
        reference_kv_map=None,
        use_reference_exclusive_path=False,
        denoiser_mode="Single Step (Fast)",
        denoiser_single_step_t=1,
        enable_color_correction=True,
        color_mask=None,
    )

    # Global red tint on midtone skin is cancelled
    skin_before = face[:, 270:290, 180:230].float().mean(dim=(1, 2))
    skin_after = out[:, 270:290, 180:230].float().mean(dim=(1, 2))
    assert float(torch.abs(skin_after - skin_before).max()) < 4.5

    # Local ~14px blue iris chroma shift survives (B > R strongly preserved vs old 6.0 baseline ~26.5)
    iris_after = out[:, 226:234, 171:179].float().mean(dim=(1, 2))
    assert float(iris_after[2] - iris_after[0]) > 35.0


def test_denoiser_ffhq_alignment_border_padding_and_skips_identity(monkeypatch):
    """Non-FFHQ blend_dst warps into FFHQ with border padding (no black strips) and
    inverse-warps with validity mask; FFHQ blend_dst skips warps entirely."""
    from unittest.mock import patch
    import kornia.geometry.transform as kgm
    from app.processors.models_data import FFHQ_KPS

    captured_vae_in: list[torch.Tensor] = []

    class _MP:
        def __init__(self) -> None:
            self.device = "cpu"
            self.model_lock = threading.RLock()
            self.FFHQ_kps = FFHQ_KPS
            self.main_window = SimpleNamespace(
                fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV"
            )
            self.models = {
                "RefLDM_UNET_EXTERNAL_KV": object(),
                "RefLDMVAEEncoder": object(),
                "RefLDMVAEDecoder": object(),
            }

        def load_model(self, name: str) -> object:
            return self.models[name]

    class _FW:
        def __init__(self) -> None:
            self.last_in: torch.Tensor | None = None

        def run_vae_encoder(
            self, img_bchw: torch.Tensor, out_latent: torch.Tensor
        ) -> bool:
            self.last_in = img_bchw.clone()
            captured_vae_in.append(img_bchw.clone())
            out_latent.zero_()
            return True

        def run_ref_ldm_unet(self, *, output_unet_tensor: torch.Tensor, **_kw) -> bool:
            output_unet_tensor.zero_()
            return True

        def run_vae_decoder(self, latent: torch.Tensor, out_img: torch.Tensor) -> bool:
            assert self.last_in is not None
            out_img.copy_(self.last_in)
            return True

    denoiser = FaceDenoiser(_MP(), _FW())  # type: ignore[arg-type]
    uniform_face = torch.full((3, 512, 512), 160, dtype=torch.uint8)
    inswapper_dst = faceutil.get_arcface_template(512, "inswapper128")[0]

    # 1. Non-FFHQ inswapper128 blend_dst -> border-padded forward & inverse warps via warp_affine_fast (never kgm)
    with (
        patch.object(
            faceutil, "warp_affine_fast", wraps=faceutil.warp_affine_fast
        ) as spy_warp_ins,
        patch.object(kgm, "warp_affine", wraps=kgm.warp_affine) as spy_kgm_ins,
    ):
        out = denoiser.apply_denoiser_unet(
            uniform_face,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=False,
            blend_dst=inswapper_dst,
        )
        assert spy_warp_ins.call_count >= 2
        assert spy_kgm_ins.call_count == 0
    assert len(captured_vae_in) == 1
    # VAE input must contain no black (-1.0) zero-padded pixels
    assert float(captured_vae_in[0].min().item()) > 0.1
    # Output must have no black bottom/side edges
    assert int(out.min().item()) >= 150

    # 2. FFHQ blend_dst at 512x512 -> skips warp_affine_fast completely
    with (
        patch.object(
            faceutil, "warp_affine_fast", wraps=faceutil.warp_affine_fast
        ) as spy_warp,
        patch.object(kgm, "warp_affine", wraps=kgm.warp_affine) as spy_kgm,
    ):
        out_id = denoiser.apply_denoiser_unet(
            uniform_face,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=False,
            blend_dst=FFHQ_KPS,
        )
        assert spy_warp.call_count == 0
        assert spy_kgm.call_count == 0
        assert int(out_id.min().item()) >= 155


def test_local_lab_color_correction_valid_mask_blocks_border_stripe_bleed():
    """Passing valid_mask to apply_local_lab_color_correction excludes non-black
    replicated border stripes so wide luma_sigma=40 does not bleed stripe tints inward."""
    face, _, _ = _make_synthetic_face_512()
    # Simulate a bright saturated green border-replicated stripe across top 60 px
    src = face.clone()
    src[0, :60, :] = 10
    src[1, :60, :] = 245
    src[2, :60, :] = 10
    # Target (VAE output) is warm neutral skin everywhere
    target = face.float()

    valid_mask = torch.ones((1, 512, 512), dtype=torch.float32)
    valid_mask[:, :60, :] = 0.0

    out_masked = faceutil.apply_local_lab_color_correction(
        src, target, 100.0, chroma_sigma=10.0, luma_sigma=40.0, valid_mask=valid_mask
    )
    out_unmasked = faceutil.apply_local_lab_color_correction(
        src, target, 100.0, chroma_sigma=10.0, luma_sigma=40.0, valid_mask=None
    )

    # Adjacent forehead region (rows 62..85) must stay true to original skin with valid_mask
    forehead_orig = face[:, 62:85, 160:350].float().mean(dim=(1, 2))
    forehead_masked = out_masked[:, 62:85, 160:350].mean(dim=(1, 2))
    forehead_unmasked = out_unmasked[:, 62:85, 160:350].mean(dim=(1, 2))
    assert float(torch.abs(forehead_masked - forehead_orig).max()) < 2.0
    # Without valid_mask, the bright green border stripe bleeds strongly into green channel
    assert float(forehead_unmasked[1] - forehead_orig[1]) > 15.0


def test_denoiser_post_unwarp_sharpening_grain_profile_guard_and_feathered_mask():
    """Denoiser skips distorted profile blend_dst, avoids warping color_mask, applies
    sharpening/micro-grain in crop space after unwarp, and feathers valid_mask smoothly."""
    from unittest.mock import patch
    import kornia.geometry.transform as kgm
    from app.processors.models_data import FFHQ_KPS

    denoiser = _build_mock_denoiser()
    denoiser.models_processor.FFHQ_kps = FFHQ_KPS.copy()

    # 1. Profile template src1 has high residual error -> skips FFHQ warp entirely
    gh_src1 = faceutil.src1.copy() * (512.0 / 112.0)
    face = torch.full((3, 512, 512), 150, dtype=torch.uint8)
    with (
        patch.object(
            faceutil, "warp_affine_fast", wraps=faceutil.warp_affine_fast
        ) as spy_warp,
        patch.object(kgm, "warp_affine", wraps=kgm.warp_affine) as spy_kgm,
    ):
        out_prof = denoiser.apply_denoiser_unet(
            face,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=False,
            blend_dst=gh_src1,
        )
        assert spy_warp.call_count == 0
        assert spy_kgm.call_count == 0
        assert int(out_prof.min().item()) >= 148

    # 2. Non-FFHQ inswapper128 + color_mask + micro_grain: color_mask is NOT warped,
    #    and grain appears strictly inside crop-space color_mask without caller mutation.
    inswapper_dst = faceutil.get_arcface_template(512, "inswapper128")[0]
    crop_mask = torch.zeros((1, 512, 512), dtype=torch.float32)
    crop_mask[:, 150:360, 150:360] = 1.0
    crop_mask_ref = crop_mask.clone()

    with (
        patch.object(
            faceutil, "warp_affine_fast", wraps=faceutil.warp_affine_fast
        ) as spy_warp_grain,
        patch.object(kgm, "warp_affine", wraps=kgm.warp_affine) as spy_kgm_grain,
    ):
        out_grain = denoiser.apply_denoiser_unet(
            face,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=False,
            color_mask=crop_mask,
            micro_grain_strength=0.8,
            blend_dst=inswapper_dst,
        )
        # 3 warps total: forward image, inverse image, inverse valid_mask (no color_mask warp)
        assert spy_warp_grain.call_count == 3
        assert spy_kgm_grain.call_count == 0

    # 2b. With enable_color_correction=True: lazy fwd_valid_mask adds the 4th warp_affine_fast
    with (
        patch.object(
            faceutil, "warp_affine_fast", wraps=faceutil.warp_affine_fast
        ) as spy_warp_cc,
        patch.object(kgm, "warp_affine", wraps=kgm.warp_affine) as spy_kgm_cc,
    ):
        denoiser.apply_denoiser_unet(
            face,
            reference_kv_map=None,
            use_reference_exclusive_path=False,
            denoiser_mode="Single Step (Fast)",
            denoiser_single_step_t=1,
            enable_color_correction=True,
            blend_dst=inswapper_dst,
        )
        assert spy_warp_cc.call_count == 4
        assert spy_kgm_cc.call_count == 0

    assert torch.equal(crop_mask, crop_mask_ref)
    # Grain inside crop_mask has noticeable variance; outside mask stays uniform 150
    assert float(out_grain[:, 180:330, 180:330].float().std().item()) > 1.5
    assert float(out_grain[:, 20:100, 20:100].float().std().item()) < 0.01

    # 3. build_feathered_warp_valid_mask has exact 0.0 outside boundary, smooth ramp, 1.0 interior
    tform = faceutil.estimate_safe_ffhq_similarity(inswapper_dst, FFHQ_KPS)
    assert tform is not None
    m_inv = torch.from_numpy(tform.inverse.params[0:2]).float().unsqueeze(0)
    vm = faceutil.build_feathered_warp_valid_mask(512, 512, m_inv, (512, 512))
    assert vm.shape == (1, 512, 512)
    # Interior is 1.0
    assert float(vm[0, 256, 256].item()) == 1.0
    # Smooth vertical transition along center column (no hard 1-px step > 0.35)
    col = vm[0, :, 256]
    max_step = float(torch.abs(col[1:] - col[:-1]).max().item())
    assert max_step < 0.35
    # Verify exact 0.0 outside boundary on a scaled-in crop (e.g., AlphaFace frontal)
    af_frontal = faceutil.src3.copy() * 4.0
    af_frontal[:, 0] += 32.0
    tform_af = faceutil.estimate_safe_ffhq_similarity(af_frontal, FFHQ_KPS)
    assert tform_af is not None
    m_inv_af = torch.from_numpy(tform_af.inverse.params[0:2]).float().unsqueeze(0)
    vm_af = faceutil.build_feathered_warp_valid_mask(512, 512, m_inv_af, (512, 512))
    assert float(vm_af[0, 511, 256].item()) == 0.0
    col_af = vm_af[0, :, 256]
    assert float(torch.abs(col_af[1:] - col_af[:-1]).max().item()) < 0.35
