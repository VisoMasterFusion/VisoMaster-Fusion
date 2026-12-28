"""Unit tests for PipelineProcessor, FrameWorker, StandardProcessor, FrameEdits, FaceEditors, and FrameEnhancers."""

from __future__ import annotations

from collections import OrderedDict
import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from skimage import transform as trans
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

from app.helpers.miscellaneous import ParametersDict
from app.processors.face_editors import FaceEditors
from app.processors.frame_edits import FrameEdits
from app.processors.frame_enhancers import FrameEnhancers
from app.processors.utils import faceutil
from app.processors.workers.frame_worker import FrameWorker
from app.processors.workers.frame_worker_pipeline import PipelineProcessor
from app.processors.workers.frame_worker_standard import StandardProcessor
from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA


# ---------------------------------------------------------------------------
# Shared PipelineProcessor helpers
# ---------------------------------------------------------------------------


def _default_swapper_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for section in SWAPPER_LAYOUT_DATA.values():
        if not isinstance(section, dict):
            continue
        for key, spec in section.items():
            if not isinstance(spec, dict) or "default" not in spec:
                continue
            val = spec["default"]
            if isinstance(val, str):
                if "DecimalSlider" in key:
                    try:
                        val = float(val)
                    except ValueError:
                        pass
                elif "Slider" in key:
                    try:
                        val = int(float(val))
                    except ValueError:
                        pass
            params[key] = val
    params.setdefault("SwapModelSelection", "Inswapper128")
    params.setdefault("DFMModelSelection", "")
    params.setdefault("FaceRestorerEnableToggle", False)
    params.setdefault("FaceRestorerEnable2Toggle", False)
    params.setdefault("FaceEditorEnableToggle", False)
    params.setdefault("FaceExpressionEnableBothToggle", False)
    params.setdefault("OccluderEnableToggle", False)
    params.setdefault("DFLXSegEnableToggle", False)
    params.setdefault("FaceParserEnableToggle", False)
    params.setdefault("BordermaskEnableToggle", False)
    params.setdefault("TransferTextureEnableToggle", False)
    params.setdefault("DifferencingEnableToggle", False)
    params.setdefault("AutoColorEnableToggle", False)
    params.setdefault("EndingColorTransferEnableToggle", False)
    params.setdefault("ColorEnableToggle", False)
    params.setdefault("StrengthEnableToggle", False)
    params.setdefault("OverallMaskBlendAmountSlider", 0)
    params.setdefault("OccluderXSegBlurSlider", 0)
    params.setdefault("ColorNoiseDecimalSlider", 0.0)
    params.setdefault("FaceAdjEnableToggle", False)
    params.setdefault("FaceScaleAmountSlider", 0)
    params.update(overrides)
    return params


def _make_pipeline_and_worker(
    orig_512: torch.Tensor,
    swap_512: torch.Tensor | None = None,
) -> tuple[PipelineProcessor, MagicMock]:
    worker = MagicMock()
    worker.is_view_face_compare = False
    worker.is_view_face_mask = False
    worker.local_control_state_from_feeder = {"edit_enabled": False}
    worker.function_worker.get_mouth_overlay.return_value = None
    worker.models_processor = MagicMock()
    worker.models_processor.device = torch.device("cpu")

    worker.t512_mask = v2.Resize(
        (512, 512), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
    )
    worker.t256_near = v2.Resize(
        (256, 256), interpolation=v2.InterpolationMode.NEAREST, antialias=False
    )
    worker.t128_mask = v2.Resize(
        (128, 128), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
    )

    identity_tform = trans.SimilarityTransform(matrix=np.eye(3, dtype=np.float32))
    worker.get_face_similarity_tform.return_value = identity_tform

    orig_384 = v2.functional.resize(orig_512, [384, 384], antialias=True)
    orig_256 = v2.functional.resize(orig_512, [256, 256], antialias=True)
    orig_128 = v2.functional.resize(orig_512, [128, 128], antialias=True)
    worker.get_transformed_and_scaled_faces.return_value = (
        orig_512.clone(),
        orig_384,
        orig_256,
        orig_128,
    )
    worker.get_border_mask.return_value = (
        torch.ones((1, 512, 512), dtype=torch.float32),
        torch.ones((1, 512, 512), dtype=torch.float32),
    )

    pipeline = PipelineProcessor(worker)
    cast(Any, pipeline).get_dynamic_side_mask = MagicMock(
        return_value=torch.ones((1, 512, 512), dtype=torch.float32)
    )

    if swap_512 is None:
        swap_512 = orig_512.clone()

    def _fake_swapped(input_face_affined, *_args, **_kwargs):
        prev = input_face_affined.float() / 255.0
        return swap_512.float().clone(), prev.permute(1, 2, 0)

    cast(Any, pipeline).get_swapped_and_prev_face = MagicMock(side_effect=_fake_swapped)
    return pipeline, worker


def _sample_kps_5() -> np.ndarray:
    return np.array(
        [[200, 200], [312, 200], [256, 256], [210, 320], [302, 320]],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# PipelineProcessor.swap_core: FaceScale mask coverage, VR diagnostics, Gamma
# ---------------------------------------------------------------------------


def test_non_alphaface_shrink_runs_masks_on_unscaled_original_face():
    orig_512 = torch.full((3, 512, 512), 180, dtype=torch.uint8)
    orig_512[:, 156:356, 156:356] = 60
    pipeline, worker = _make_pipeline_and_worker(orig_512)

    captured_swapper_orig: list[torch.Tensor] = []
    captured_occ_input: list[torch.Tensor] = []
    captured_xseg_input: list[torch.Tensor] = []

    def _spy_latents(original_faces, *_args, **_kwargs):
        captured_swapper_orig.append(original_faces[0].clone())
        return original_faces[0], None, 4, torch.zeros((1, 512))

    def _spy_occlusion(img_256, *_args, **_kwargs):
        captured_occ_input.append(img_256.clone())
        return torch.ones((1, 256, 256), dtype=torch.float32)

    def _spy_xseg(img_256, *_args, **_kwargs):
        captured_xseg_input.append(img_256.clone())
        zeros = torch.zeros((1, 256, 256), dtype=torch.float32)
        return zeros, zeros.clone(), zeros.clone(), zeros.clone()

    pipeline.get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=_spy_latents
    )
    worker.function_worker.apply_occlusion.side_effect = _spy_occlusion
    worker.function_worker.apply_dfl_xseg.side_effect = _spy_xseg

    params = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceAdjEnableToggle=True,
        FaceScaleAmountSlider=-10,
        OccluderEnableToggle=True,
        DFLXSegEnableToggle=True,
    )
    img = torch.full((3, 512, 512), 40, dtype=torch.uint8)

    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=True,
    )

    assert len(captured_swapper_orig) == 1
    assert len(captured_occ_input) == 1
    assert len(captured_xseg_input) == 1
    # Replicate-padded border avoids black border poisoning
    assert int(captured_swapper_orig[0][0, 0, 0].item()) == 180
    assert (
        float(captured_swapper_orig[0][:, 156:356, 156:356].float().mean().item())
        > 65.0
    )
    # Occluder and XSeg receive the unscaled original face
    assert int(captured_occ_input[0][0, 0, 0].item()) == 180
    assert int(captured_xseg_input[0][0, 0, 0].item()) == 180
    assert (
        abs(
            float(captured_occ_input[0][:, 80:176, 80:176].float().mean().item()) - 60.0
        )
        <= 1.0
    )
    assert (
        abs(
            float(captured_xseg_input[0][:, 80:176, 80:176].float().mean().item())
            - 60.0
        )
        <= 1.0
    )


def test_non_alphaface_enlarge_runs_masks_on_scaled_original_face():
    orig_512 = torch.zeros((3, 512, 512), dtype=torch.uint8)
    orig_512[:, 156:356, 156:356] = 255
    pipeline, worker = _make_pipeline_and_worker(orig_512)

    captured_xseg_input: list[torch.Tensor] = []

    def _spy_xseg(img_256, *_args, **_kwargs):
        captured_xseg_input.append(img_256.clone())
        zeros = torch.zeros((1, 256, 256), dtype=torch.float32)
        return zeros, zeros.clone(), zeros.clone(), zeros.clone()

    pipeline.get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker.function_worker.apply_dfl_xseg.side_effect = _spy_xseg

    params = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceAdjEnableToggle=True,
        FaceScaleAmountSlider=10,
        DFLXSegEnableToggle=True,
    )
    img = torch.zeros((3, 512, 512), dtype=torch.uint8)

    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=True,
    )

    assert len(captured_xseg_input) == 1
    unscaled_256 = worker.t256_near(orig_512)
    assert int(captured_xseg_input[0][0].sum().item()) > int(
        unscaled_256[0].sum().item()
    )


def test_alphaface_standard_shrink_keeps_unscaled_mask_and_fills_void():
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 512),
        torch.linspace(-1.0, 1.0, 512),
        indexing="ij",
    )
    rr = torch.sqrt(xx**2 + yy**2)
    swap_512 = (
        torch.where(
            rr <= 0.30,
            torch.full_like(rr, 200.0),
            torch.full_like(rr, 120.0),
        )
        .unsqueeze(0)
        .repeat(3, 1, 1)
    )

    orig_512 = torch.full((3, 512, 512), 40, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512, swap_512=swap_512)

    pipeline.get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )

    yy_256, xx_256 = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 256),
        torch.linspace(-1.0, 1.0, 256),
        indexing="ij",
    )
    rr_256 = torch.sqrt(xx_256**2 + yy_256**2)
    xseg_inv = (rr_256 > 0.30).float().unsqueeze(0)
    worker.function_worker.apply_dfl_xseg.return_value = (
        xseg_inv,
        xseg_inv.clone(),
        xseg_inv.clone(),
        xseg_inv.clone(),
    )

    params = _default_swapper_params(
        SwapModelSelection="AlphaFace",
        FaceAdjEnableToggle=True,
        FaceScaleAmountSlider=-10,
        DFLXSegEnableToggle=True,
        OverallMaskBlendAmountSlider=0,
        OccluderXSegBlurSlider=0,
        BordermaskEnableToggle=False,
    )
    img = torch.full((3, 512, 512), 40, dtype=torch.uint8)

    out_img, _, _ = pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=False,
    )

    assert int(out_img[0, 256, 256].item()) == 200
    void_val = int(out_img[0, 256, 256 + 73].item())
    assert 116 <= void_val <= 124, f"Expected ~120 void fill, got {void_val}"
    assert int(out_img[0, 256, 256 + 100].item()) == 40


@pytest.mark.parametrize("is_perspective_crop", [False, True])
def test_non_alphaface_shrink_with_transfer_texture_and_differencing(
    is_perspective_crop: bool,
):
    orig_512 = torch.full((3, 512, 512), 180, dtype=torch.uint8)
    orig_512[:, 156:356, 156:356] = 60
    pipeline, worker = _make_pipeline_and_worker(orig_512)

    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker.function_worker.apply_vgg_mask_simple.return_value = (
        torch.full((1, 512, 512), 0.5, dtype=torch.float32),
        torch.full((1, 128, 128), 0.5, dtype=torch.float32),
    )

    captured_grad_orig: list[torch.Tensor] = []
    real_gradient_magnitude = pipeline.gradient_magnitude

    def _spy_gradient_magnitude(image, *args, **kwargs):
        captured_grad_orig.append(image.clone())
        return real_gradient_magnitude(image, *args, **kwargs)

    pipeline.gradient_magnitude = _spy_gradient_magnitude  # type: ignore[method-assign]

    captured_diff_orig: list[torch.Tensor] = []

    def _spy_perceptual_diff(_swapped_face, original_face, *_args, **_kwargs):
        captured_diff_orig.append(original_face.clone())
        half = torch.full((1, 128, 128), 0.5, dtype=torch.float32)
        return half, half.clone()

    worker.function_worker.apply_perceptual_diff_onnx.side_effect = _spy_perceptual_diff

    params = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceAdjEnableToggle=True,
        FaceScaleAmountSlider=-5,
        TransferTextureEnableToggle=True,
        ExcludeOriginalVGGMaskEnableToggle=True,
        ExcludeVGGMaskEnableToggle=False,
        ExcludeMaskEnableToggle=False,
        TextureUpperLimitSlider=100,
        VGGMaskThresholdSlider=50,
        TextureBlendAmountSlider=0,
        FaceParserBlurTextureSlider=0,
        TransferTextureModeEnableToggle=False,
        TransferTextureClaheEnableToggle=False,
        TransferTextureClipLimitDecimalSlider=2.0,
        TransferTextureAlphaClaheDecimalSlider=0.5,
        TransferTexturePreGammaDecimalSlider=1.0,
        TransferTexturePreContrastDecimalSlider=1.0,
        TransferTextureBlendAmountSlider=50,
        DifferencingEnableToggle=True,
        DifferencingLowerLimitThreshSlider=10,
        DifferencingUpperLimitThreshSlider=80,
        DifferencingMiddleLimitValueSlider=50,
        DifferencingUpperLimitValueSlider=100,
        DifferencingBlendAmountSlider=0,
        EndingColorTransferEnableToggle=True,
        EndingColorTransferTypeSelection="Reinhard Transfer",
        EndingColorBlendAmountSlider=50,
    )
    img = torch.full((3, 512, 512), 40, dtype=torch.uint8)

    out_first, out_second, _ = pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=is_perspective_crop,
    )

    assert out_first.shape == (3, 512, 512)
    assert torch.isfinite(out_first.float()).all()
    if is_perspective_crop:
        assert out_second.shape == (1, 512, 512)
        assert torch.isfinite(out_second.float()).all()
    else:
        assert out_first.dtype == torch.uint8
    assert len(captured_grad_orig) == 1
    assert len(captured_diff_orig) == 1
    assert torch.equal(captured_grad_orig[0], orig_512)
    assert torch.equal(captured_diff_orig[0], orig_512)


def test_swap_core_perspective_crop_mask_selection_debug_outline_and_color_ema_reuse():
    orig_512 = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    swap_512 = torch.full((3, 512, 512), 100.0, dtype=torch.float32)
    pipeline, worker = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    worker.is_view_face_mask = True

    pipeline.get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )

    # Provide a mouth_debug mask box so AutoMouthShowDebugOutlineToggle draws a green outline
    mouth_debug = torch.zeros((1, 512, 512), dtype=torch.float32)
    mouth_debug[:, 240:272, 240:272] = 1.0
    worker.function_worker.process_masks_and_masks.return_value = {
        "FaceParser_mask": torch.ones((1, 512, 512), dtype=torch.float32),
        "mouth_debug": mouth_debug,
    }
    diff_val = torch.full((1, 128, 128), 0.25, dtype=torch.float32)
    worker.function_worker.apply_perceptual_diff_onnx.return_value = (
        diff_val,
        diff_val.clone(),
    )

    t_e = np.ones(512, dtype=np.float32)
    img = torch.full((3, 512, 512), 100, dtype=torch.uint8)

    # 1. First eye establishes _color_stats_ema, draws green debug contour, and returns diff diagnostic mask
    params_left = _default_swapper_params(
        FaceParserEnableToggle=True,
        AutoMouthShowDebugOutlineToggle=True,
        DifferencingEnableToggle=True,
        MaskShowSelection="diff",
        AutoColorEnableToggle=True,
        AutoColorTransferTypeSelection="Reinhard Transfer",
        _vr_reuse_color_stats_ema=False,
    )
    swap_l, swap_mask_l, diag_mask_l = pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_left,
        control={},
        is_perspective_crop=True,
    )
    # Green outline [0, 255, 0] painted along the mouth_debug boundary (e.g. row 240, col 256)
    assert float(swap_l[0, 240, 256]) == 0.0
    assert float(swap_l[1, 240, 256]) == 255.0
    assert float(swap_l[2, 240, 256]) == 0.0
    # Diagnostic diff mask is separated into 3rd return (resized to 512x512, distinct from swap_mask)
    assert diag_mask_l is not None and diag_mask_l.shape == (1, 512, 512)
    assert 0.0 < float(diag_mask_l.mean().item()) < 1.0
    assert swap_mask_l.shape == (1, 512, 512)
    assert not torch.allclose(diag_mask_l, swap_mask_l)

    ema_key = t_e.tobytes()
    assert ema_key in pipeline._vr_last_color_stats_ema
    saved_mean = pipeline._vr_last_color_stats_ema[ema_key][0].clone()

    # 2. Partner eye with a brighter original_face and _vr_reuse_color_stats_ema=True must NOT overwrite Left-eye snapshot
    bright_512 = torch.full((3, 512, 512), 220, dtype=torch.uint8)
    worker.get_transformed_and_scaled_faces.return_value = (
        bright_512,
        v2.functional.resize(bright_512, [384, 384], antialias=True),
        v2.functional.resize(bright_512, [256, 256], antialias=True),
        v2.functional.resize(bright_512, [128, 128], antialias=True),
    )
    params_right = dict(params_left)
    params_right["_vr_reuse_color_stats_ema"] = True
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_right,
        control={},
        is_perspective_crop=True,
    )
    torch.testing.assert_close(
        pipeline._vr_last_color_stats_ema[ema_key][0], saved_mean
    )


def test_swap_core_color_gamma_normalized_for_float255_and_matches_uint8():
    orig_512 = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    t_e = np.ones(512, dtype=np.float32)

    def _run_gamma(swap_tensor: torch.Tensor, gamma: float) -> torch.Tensor:
        pipeline, _worker = _make_pipeline_and_worker(orig_512, swap_512=swap_tensor)
        cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
            side_effect=lambda original_faces, *_a, **_kw: (
                original_faces[0],
                None,
                4,
                torch.zeros((1, 512)),
            )
        )
        cast(Any, pipeline).get_swapped_and_prev_face = MagicMock(
            return_value=(
                swap_tensor.clone(),
                torch.full((512, 512, 3), 0.5, dtype=torch.float32),
            )
        )
        params = _default_swapper_params(
            ColorEnableToggle=True,
            ColorGammaDecimalSlider=gamma,
            ColorRedSlider=0,
            ColorGreenSlider=0,
            ColorBlueSlider=0,
            ColorBrightnessDecimalSlider=1.0,
            ColorContrastDecimalSlider=1.0,
            ColorSaturationDecimalSlider=1.0,
            ColorSharpnessDecimalSlider=1.0,
            ColorHueDecimalSlider=0.0,
        )
        swap_out, _, _ = pipeline.swap_core(
            img,
            _sample_kps_5(),
            s_e=t_e,
            t_e=t_e,
            parameters=params,
            control={},
            is_perspective_crop=True,
        )
        return swap_out

    mid_f = torch.full((3, 512, 512), 128.0, dtype=torch.float32)
    mid_u8 = torch.full((3, 512, 512), 128, dtype=torch.uint8)

    dark_f = _run_gamma(mid_f, 1.5)
    dark_u8 = _run_gamma(mid_u8, 1.5)
    bright_f = _run_gamma(mid_f, 0.5)

    # gamma > 1 must darken (< 128); gamma < 1 must brighten (> 128)
    assert float(dark_f.float().mean()) < 100.0
    assert float(bright_f.float().mean()) > 170.0
    torch.testing.assert_close(dark_f.float(), dark_u8.float(), atol=1.0, rtol=1e-3)


def test_gabor_filter_bank_preserves_rgb_channel_separation():
    pp = PipelineProcessor.__new__(PipelineProcessor)
    pp._gabor_kernels_cache = OrderedDict()
    pp._gabor_kernels_expanded_cache = OrderedDict()

    img = torch.zeros((3, 32, 32), dtype=torch.float32)
    img[0, :, 16:] = 1.0
    thetas = torch.linspace(0, float(np.pi), 9)[:-1]

    mag = pp.apply_gabor_filter_torch(
        img,
        kernel_size=5,
        sigma=1.5,
        lambd=4.0,
        gamma=0.5,
        psi=0.0,
        theta_values=thetas,
    )
    assert mag.shape == (3, 32, 32)
    assert float(mag[0].max().item()) > 0.1
    assert float(mag[1].abs().max().item()) == 0.0
    assert float(mag[2].abs().max().item()) == 0.0


def test_dfm_missing_model_dark_uint8_and_itex_prev_face_handling():
    mp = SimpleNamespace(
        device=torch.device("cpu"),
        device_type="cpu",
        load_dfm_model=lambda _name: None,
        dfm_inference_lock=threading.Lock(),
    )
    fw = SimpleNamespace(manage_dfm_swapper_model_state=lambda _m: None)
    worker = SimpleNamespace(
        models_processor=mp,
        function_worker=fw,
        t512=lambda x: x,
        GHOSTFACE_MODELS=frozenset(),
    )
    pp = PipelineProcessor.__new__(PipelineProcessor)
    pp.worker = cast(Any, worker)

    f512 = torch.full((3, 64, 64), 100, dtype=torch.uint8)
    affined, dfm_inst, _dim, _latent = pp.get_affined_face_dim_and_swapping_latents(
        (f512, f512, f512, f512),
        "DeepFaceLive (DFM)",
        "missing.dfm",
        None,
        None,
        {},
        False,
        None,
    )
    assert dfm_inst is None
    assert affined is None

    # Dark uint8 DFM output (pixel value 1) must NOT blow out to 255
    dark_u8_celeb = torch.ones((64, 64, 3), dtype=torch.uint8)
    fake_dfm = SimpleNamespace(
        get_input_res=lambda: (64, 64),
        convert=lambda *_a, **_k: (dark_u8_celeb, None, None),
    )
    params = {
        "PreSwapSharpnessDecimalSlider": 1.0,
        "DFMAmpMorphSlider": 75,
        "DFMRCTColorToggle": False,
        "DFMMaskToggle": False,
    }
    in_f = torch.full((64, 64, 3), 0.5, dtype=torch.float32)
    swap_dark, _ = pp.get_swapped_and_prev_face(
        torch.zeros((64, 64, 3), dtype=torch.float32),
        in_f,
        f512,
        [],
        1,
        4,
        "DeepFaceLive (DFM)",
        fake_dfm,
        params,
    )
    assert float(swap_dark.max().item()) <= 2.0

    # itex == 0 short-circuits without calling convert; itex == 1 preserves prev_face
    dfm_mock = MagicMock()
    dfm_mock.get_input_res.return_value = (64, 64)
    dfm_mock.convert.return_value = (
        torch.full((64, 64, 3), 200.0, dtype=torch.float32),
        None,
        None,
    )
    _swap0, prev0 = pp.get_swapped_and_prev_face(
        torch.zeros((64, 64, 3)),
        in_f,
        f512,
        [],
        0,
        4,
        "DeepFaceLive (DFM)",
        dfm_mock,
        params,
    )
    assert dfm_mock.convert.call_count == 0
    assert torch.allclose(prev0, in_f)

    swap1, prev1 = pp.get_swapped_and_prev_face(
        torch.zeros((64, 64, 3)),
        in_f,
        f512,
        [],
        1,
        4,
        "DeepFaceLive (DFM)",
        dfm_mock,
        params,
    )
    assert dfm_mock.convert.call_count == 1
    assert torch.allclose(prev1, in_f)
    assert float(swap1.mean().item()) > 190.0


# ---------------------------------------------------------------------------
# FrameWorker & StandardProcessor
# ---------------------------------------------------------------------------


def test_bicubic_warp_clamps_before_uint8_cast():
    img = torch.zeros((3, 64, 64), dtype=torch.uint8)
    img[:, :, 32:] = 255
    kps = np.array([[20, 20], [44, 20], [32, 32], [22, 44], [42, 44]], dtype=np.float32)

    fw = FrameWorker.__new__(FrameWorker)
    fw.t256 = lambda x: x
    fw.t384 = lambda x: x
    fw.t128 = lambda x: x
    tform = fw.get_face_similarity_tform("Inswapper128", kps)
    out_512, _, _, _ = fw.get_transformed_and_scaled_faces(
        tform, img, interp_mode="bicubic", only_256=True
    )
    assert out_512.dtype == torch.uint8
    assert int(out_512[:, 256, 20].max()) < 30

    std = StandardProcessor(fw)
    crop = std.get_cropped_face_using_kps(
        img, kps, {"SwapModelSelection": "Inswapper128"}, interp_mode="bicubic"
    )
    assert crop.dtype == torch.uint8
    assert int(crop[:, 256, 20].max()) < 30


def test_process_standard_frame_runs_under_no_grad():
    grad_states: list[bool] = []
    fw = SimpleNamespace(
        local_control_state_from_feeder={"swap_enabled": False, "edit_enabled": False},
        main_window=SimpleNamespace(
            swapfacesButton=SimpleNamespace(isChecked=lambda: False),
            editFacesButton=SimpleNamespace(isChecked=lambda: False),
            target_faces={},
        ),
        video_processor=SimpleNamespace(state_lock=threading.Lock()),
        lock=threading.Lock(),
        is_view_face_compare=False,
        is_view_face_mask=False,
    )
    proc = StandardProcessor(cast(Any, fw))
    orig_img = torch.zeros((3, 512, 512), dtype=torch.uint8)

    class _StopProbe(Exception):
        pass

    with torch.enable_grad():
        assert torch.is_grad_enabled() is True

        class _ProbeControl(dict):
            def __getitem__(self, key):
                grad_states.append(torch.is_grad_enabled())
                if key == "ManualRotationEnableToggle":
                    raise _StopProbe()
                return super().__getitem__(key)

            def get(self, key, default=None):
                grad_states.append(torch.is_grad_enabled())
                return super().get(key, default)

        with pytest.raises(_StopProbe):
            proc.process_standard_frame(
                orig_img,
                _ProbeControl({"swap_enabled": False, "edit_enabled": False}),
                threading.Event(),
            )
        assert torch.is_grad_enabled() is True
    assert grad_states and all(state is False for state in grad_states)


def test_find_best_target_match_temporal_rescue_isolates_parameters_dict():
    pd_f1 = ParametersDict(
        {"SimilarityThresholdSlider": 75}, {"SimilarityThresholdSlider": 60}
    )
    pd_f2 = ParametersDict(
        {"SimilarityThresholdSlider": 80}, {"SimilarityThresholdSlider": 60}
    )
    seen_thresholds: list[tuple[float, float]] = []

    def fake_match(_emb, _fw, _faces, params, _defaults, _model):
        seen_thresholds.append(
            (
                params["f1"]["SimilarityThresholdSlider"],
                params["f2"]["SimilarityThresholdSlider"],
            )
        )
        return None, None, 0.0

    fw = FrameWorker.__new__(FrameWorker)
    fw.lock = threading.Lock()
    fw.function_worker = MagicMock()
    fw.main_window = SimpleNamespace(
        target_faces={},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 60}),
    )
    fw.parameters = {"f1": pd_f1, "f2": pd_f2}

    with patch(
        "app.processors.workers.frame_worker.find_best_target_match",
        side_effect=fake_match,
    ):
        # 1. Without rescued_target_id, NO target's threshold is wiped to 0.0
        fw._find_best_target_match(
            np.ones(4, dtype=np.float32),
            {"RecognitionModelSelection": "Inswapper128ArcFace"},
            is_sequentially_tracked=True,
            target_faces_snapshot={},
        )
        # 2. With rescued_target_id="f1", ONLY f1 drops to 0.0 while f2 stays at 80
        fw._find_best_target_match(
            np.ones(4, dtype=np.float32),
            {"RecognitionModelSelection": "Inswapper128ArcFace"},
            is_sequentially_tracked=True,
            target_faces_snapshot={},
            rescued_target_id="f1",
        )

    assert seen_thresholds == [(75, 80), (0.0, 80)]
    assert pd_f1["SimilarityThresholdSlider"] == 75
    assert pd_f2["SimilarityThresholdSlider"] == 80


def test_standard_processor_oom_handler_shrinks_arena_and_throttles_toast():
    fw = MagicMock()
    mw = SimpleNamespace(
        display_toast_signal=MagicMock(),
        _last_cuda_oom_toast_ts=0.0,
    )
    worker = SimpleNamespace(function_worker=fw, main_window=mw)
    proc = StandardProcessor(cast(Any, worker))

    oom_exc = RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
    proc._handle_swap_core_exception(oom_exc, "frame 1")
    proc._handle_swap_core_exception(oom_exc, "frame 2")

    assert fw.request_ort_arena_shrink.call_count == 2
    assert mw.display_toast_signal.emit.call_count == 1
    title, _body, level = mw.display_toast_signal.emit.call_args.args
    assert "Out of Memory" in title
    assert level == "warning"

    fw.reset_mock()
    mw.display_toast_signal.reset_mock()
    proc._handle_swap_core_exception(ValueError("unrelated shape error"), "frame 3")
    fw.request_ort_arena_shrink.assert_not_called()
    mw.display_toast_signal.emit.assert_not_called()


# ---------------------------------------------------------------------------
# FrameEdits & FaceEditors
# ---------------------------------------------------------------------------


def test_frame_edits_swap_edit_face_core_uses_control_mean_eyes_and_wh_bbox():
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
    assert call_kw["use_mean_eyes"] is True
    np.testing.assert_allclose(call_kw["bbox"], [0, 0, 256, 128])


def test_frame_edits_set_transforms_atomic_and_blur_halo_inset():
    mp = SimpleNamespace(device=torch.device("cpu"), device_type="cpu")

    def _lp_motion(_img, _etype="Human-Face"):
        return {
            "kp": torch.zeros((1, 21, 3), dtype=torch.float32),
            "exp": torch.zeros((1, 21, 3), dtype=torch.float32),
            "pitch": torch.zeros((1, 1), dtype=torch.float32),
            "yaw": torch.zeros((1, 1), dtype=torch.float32),
            "roll": torch.zeros((1, 1), dtype=torch.float32),
            "t": torch.zeros((1, 3), dtype=torch.float32),
            "scale": torch.ones((1, 1), dtype=torch.float32),
        }

    lmk_203 = np.ones((203, 2), dtype=np.float32) * 32.0
    fw = SimpleNamespace(
        run_detect_landmark=MagicMock(return_value=(None, lmk_203, None)),
        lp_motion_extractor=MagicMock(side_effect=_lp_motion),
        lp_appearance_feature_extractor=MagicMock(
            return_value=torch.zeros((1, 32, 16, 64, 64), dtype=torch.float32)
        ),
        lp_stitching=MagicMock(side_effect=lambda _xs, xd, _et: xd),
        lp_warp_decode=MagicMock(
            return_value=torch.ones((1, 3, 64, 64), dtype=torch.float32)
        ),
    )
    fe = FrameEdits(cast(Any, mp), cast(Any, fw))

    # 1. set_transforms updates atomically and handles None t256_face fallback
    custom_resize = v2.Resize(
        (256, 256), interpolation=v2.InterpolationMode.BICUBIC, antialias=False
    )
    fe.set_transforms(custom_resize, v2.InterpolationMode.BICUBIC)
    t256, interp = fe._get_transforms()
    assert t256 is custom_resize
    assert interp == v2.InterpolationMode.BICUBIC

    fe.set_transforms(None, v2.InterpolationMode.BILINEAR)
    t256_fallback, interp_fallback = fe._get_transforms()
    assert isinstance(t256_fallback, v2.Resize)
    assert interp_fallback == v2.InterpolationMode.BILINEAR

    # 2. FaceEditorBlurAmountSlider insets & zeroes the 2px border before warping so
    #    background edge pixels stay at 200 (never pick up a black 0 halo).
    from app.ui.widgets.face_editor_layout_data import FACE_EDITOR_LAYOUT_DATA

    params: dict[str, Any] = {}
    for section in FACE_EDITOR_LAYOUT_DATA.values():
        if not isinstance(section, dict):
            continue
        for key, spec in section.items():
            if not isinstance(spec, dict) or "default" not in spec:
                continue
            val = spec["default"]
            if isinstance(val, str):
                if "DecimalSlider" in key:
                    try:
                        val = float(val)
                    except ValueError:
                        pass
                elif "Slider" in key:
                    try:
                        val = int(float(val))
                    except ValueError:
                        pass
            params[key] = val
    params.update(
        {
            "FaceEditorEnableToggle": True,
            "FaceEditorTypeSelection": "Human-Face",
            "FaceEditorBlurAmountSlider": 6,
            "FaceEditorCropScaleDecimalSlider": 2.3,
            "FaceEditorVYRatioDecimalSlider": -0.125,
        }
    )
    img = torch.full((3, 64, 64), 200, dtype=torch.uint8)
    identity_m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    with patch.object(
        faceutil,
        "warp_face_by_face_landmark_x",
        return_value=(torch.full((3, 64, 64), 200.0), identity_m, identity_m),
    ):
        edited = fe.swap_edit_face_core(img, img, params, {})

    assert edited.dtype == torch.uint8
    # Center reflects decoded face (~255); 2px border remains pure background (200), no dark halo
    assert int(edited[0, 32, 32].item()) >= 250
    assert int(edited[0, 0, 32].item()) == 200
    assert int(edited[0, 63, 32].item()) == 200
    assert int(edited.min().item()) >= 198


def test_frame_edits_guards_non_203_driving_kps():
    fe = FrameEdits.__new__(FrameEdits)
    fe.function_worker = MagicMock()
    fe.function_worker.run_detect_landmark.return_value = (
        np.empty((0, 2)),
        np.empty((0, 2)),
        None,
    )
    fe.interpolation_expression_faceeditor_back = None
    fe.t256_face = MagicMock()

    driving = torch.zeros((3, 512, 512), dtype=torch.uint8)
    target = torch.full((3, 512, 512), 42, dtype=torch.uint8)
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


def _make_expression_restorer_fixture(
    *,
    c_s_lip: float = 0.25,
    c_d_lip: float = 0.40,
    c_s_eyes: tuple[float, float] = (0.35, 0.35),
    c_d_eyes: tuple[float, float] = (0.12, 0.20),
):
    mp = SimpleNamespace(device=torch.device("cpu"), device_type="cpu", gpu_id=0)

    def _lp_motion(_img, _etype="Human-Face"):
        return {
            "kp": torch.zeros((1, 21, 3), dtype=torch.float32),
            "exp": torch.zeros((1, 21, 3), dtype=torch.float32),
            "pitch": torch.zeros((1, 1), dtype=torch.float32),
            "yaw": torch.zeros((1, 1), dtype=torch.float32),
            "roll": torch.zeros((1, 1), dtype=torch.float32),
            "t": torch.zeros((1, 3), dtype=torch.float32),
            "scale": torch.ones((1, 1), dtype=torch.float32),
        }

    eye_calls: list[torch.Tensor] = []
    lip_calls: list[tuple[torch.Tensor, str]] = []

    def _lp_retarget_eye(_x_s, ratio, _etype="Human-Face"):
        eye_calls.append(ratio.detach().clone())
        return torch.zeros((1, 21, 3), dtype=torch.float32)

    def _lp_retarget_lip(_x_s, ratio, _etype="Human-Face"):
        lip_calls.append((ratio.detach().clone(), _etype))
        return torch.zeros((1, 21, 3), dtype=torch.float32)

    lmk_203_driving = np.ones((203, 2), dtype=np.float32) * 100.0
    lmk_203_source = np.ones((203, 2), dtype=np.float32) * 200.0

    fw = SimpleNamespace(
        face_editors=SimpleNamespace(
            lp_lip_array=np.zeros((1, 21, 3), dtype=np.float32)
        ),
        run_detect_landmark=MagicMock(return_value=(None, lmk_203_source, None)),
        lp_motion_extractor=MagicMock(side_effect=_lp_motion),
        lp_appearance_feature_extractor=MagicMock(
            return_value=torch.zeros((1, 32, 16, 64, 64), dtype=torch.float32)
        ),
        lp_stitch=MagicMock(return_value=torch.zeros((1, 65), dtype=torch.float32)),
        lp_retarget_eye=MagicMock(side_effect=_lp_retarget_eye),
        lp_retarget_lip=MagicMock(side_effect=_lp_retarget_lip),
        lp_warp_decode=MagicMock(
            return_value=torch.zeros((1, 3, 512, 512), dtype=torch.float32)
        ),
    )

    fe = FrameEdits(cast(Any, mp), cast(Any, fw))
    cast(Any, fe)._apply_kornia_warp = MagicMock(
        side_effect=lambda tensor, _m, dsize: torch.zeros(
            (tensor.shape[0], dsize[0], dsize[1]), dtype=tensor.dtype
        )
    )

    def _fake_lip_close_ratio(lmk_batch):
        if float(lmk_batch[0, 0, 0]) == 100.0:
            return np.array([[c_d_lip]], dtype=np.float32)
        return np.array([[c_s_lip]], dtype=np.float32)

    def _fake_eye_close_ratio(lmk_batch):
        if float(lmk_batch[0, 0, 0]) == 100.0:
            return np.array([[c_d_eyes[0], c_d_eyes[1]]], dtype=np.float32)
        return np.array([[c_s_eyes[0], c_s_eyes[1]]], dtype=np.float32)

    def _fake_warp(_img, _lmk, **_kwargs):
        return (
            torch.zeros((3, 512, 512), dtype=torch.float32),
            np.eye(2, 3, dtype=np.float32),
            np.eye(2, 3, dtype=np.float32),
        )

    return (
        fe,
        lmk_203_driving,
        eye_calls,
        lip_calls,
        _fake_lip_close_ratio,
        _fake_eye_close_ratio,
        _fake_warp,
    )


def test_eye_retargeting_bias_offsets_only_target_column():
    (
        fe,
        driving_kps,
        eye_calls,
        _lip_calls,
        fake_lip_ratio,
        fake_eye_ratio,
        fake_warp,
    ) = _make_expression_restorer_fixture(c_s_eyes=(0.35, 0.35), c_d_eyes=(0.12, 0.20))
    img = torch.zeros((3, 512, 512), dtype=torch.float32)
    params = {
        "FaceExpressionModeSelection": "Advanced",
        "FaceExpressionEyesToggle": True,
        "FaceExpressionRetargetingEyesBothEnableToggle": True,
        "FaceExpressionRetargetingEyesMultiplierBothDecimalSlider": 1.0,
        "FaceExpressionRetargetingEyesBiasBothDecimalSlider": -0.15,
        "FaceExpressionNormalizeEyesBothEnableToggle": False,
        "FaceExpressionLipsToggle": False,
    }
    with (
        patch.object(faceutil, "warp_face_by_face_landmark_x", side_effect=fake_warp),
        patch.object(faceutil, "calc_eye_close_ratio", side_effect=fake_eye_ratio),
        patch.object(faceutil, "calc_lip_close_ratio", side_effect=fake_lip_ratio),
    ):
        fe.apply_face_expression_restorer(
            img, img, params, control={}, driving_kps=driving_kps
        )

    assert len(eye_calls) == 2
    left_in, right_in = eye_calls
    assert pytest.approx(float(left_in[0, 0]), abs=1e-5) == 0.35
    assert pytest.approx(float(left_in[0, 1]), abs=1e-5) == 0.35
    assert pytest.approx(float(right_in[0, 0]), abs=1e-5) == 0.35
    assert pytest.approx(float(right_in[0, 1]), abs=1e-5) == 0.35
    assert pytest.approx(float(left_in[0, 2]), abs=1e-5) == 0.0
    assert pytest.approx(float(right_in[0, 2]), abs=1e-5) == 0.05


def test_simple_mode_normalize_lips_targets_zero_not_driving():
    (
        fe,
        driving_kps,
        _eye_calls,
        lip_calls,
        fake_lip_ratio,
        fake_eye_ratio,
        fake_warp,
    ) = _make_expression_restorer_fixture(c_s_lip=0.25, c_d_lip=0.40)
    img = torch.zeros((3, 512, 512), dtype=torch.float32)
    params = {
        "FaceExpressionModeSelection": "Simple",
        "FaceExpressionAnimationRegionSelection": "lips",
        "FaceExpressionNormalizeLipsEnableToggle": True,
        "FaceExpressionNormalizeLipsThresholdDecimalSlider": 0.03,
    }
    with (
        patch.object(faceutil, "warp_face_by_face_landmark_x", side_effect=fake_warp),
        patch.object(faceutil, "calc_eye_close_ratio", side_effect=fake_eye_ratio),
        patch.object(faceutil, "calc_lip_close_ratio", side_effect=fake_lip_ratio),
    ):
        fe.apply_face_expression_restorer(
            img, img, params, control={}, driving_kps=driving_kps
        )

    assert len(lip_calls) == 1
    ratio, etype = lip_calls[0]
    assert etype == "Human-Face"
    assert pytest.approx(float(ratio[0, 0]), abs=1e-5) == 0.25
    assert pytest.approx(float(ratio[0, 1]), abs=1e-5) == 0.0


def test_advanced_mode_normalize_lips_does_not_skip_retarget_when_source_closed():
    (
        fe,
        driving_kps,
        _eye_calls,
        lip_calls,
        fake_lip_ratio,
        fake_eye_ratio,
        fake_warp,
    ) = _make_expression_restorer_fixture(c_s_lip=0.01, c_d_lip=0.45)
    img = torch.zeros((3, 512, 512), dtype=torch.float32)
    params = {
        "FaceExpressionModeSelection": "Advanced",
        "FaceExpressionEyesToggle": False,
        "FaceExpressionLipsToggle": True,
        "FaceExpressionRelativeLipsToggle": True,
        "FaceExpressionRetargetingLipsBothEnableToggle": True,
        "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider": 1.0,
        "FaceExpressionNormalizeLipsBothEnableToggle": True,
        "FaceExpressionNormalizeLipsThresholdBothDecimalSlider": 0.03,
    }
    with (
        patch.object(faceutil, "warp_face_by_face_landmark_x", side_effect=fake_warp),
        patch.object(faceutil, "calc_eye_close_ratio", side_effect=fake_eye_ratio),
        patch.object(faceutil, "calc_lip_close_ratio", side_effect=fake_lip_ratio),
    ):
        fe.apply_face_expression_restorer(
            img, img, params, control={}, driving_kps=driving_kps
        )

    assert len(lip_calls) == 1
    ratio, _ = lip_calls[0]
    assert pytest.approx(float(ratio[0, 0]), abs=1e-5) == 0.01
    assert pytest.approx(float(ratio[0, 1]), abs=1e-5) == 0.45


def test_advanced_mode_normalize_lips_relative_and_retarget_both_open():
    (
        fe,
        driving_kps,
        _eye_calls,
        lip_calls,
        fake_lip_ratio,
        fake_eye_ratio,
        fake_warp,
    ) = _make_expression_restorer_fixture(c_s_lip=0.25, c_d_lip=0.45)
    img = torch.zeros((3, 512, 512), dtype=torch.float32)
    params = {
        "FaceExpressionModeSelection": "Advanced",
        "FaceExpressionEyesToggle": False,
        "FaceExpressionLipsToggle": True,
        "FaceExpressionRelativeLipsToggle": True,
        "FaceExpressionRetargetingLipsBothEnableToggle": True,
        "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider": 1.0,
        "FaceExpressionNormalizeLipsBothEnableToggle": True,
        "FaceExpressionNormalizeLipsThresholdBothDecimalSlider": 0.03,
    }
    with (
        patch.object(faceutil, "warp_face_by_face_landmark_x", side_effect=fake_warp),
        patch.object(faceutil, "calc_eye_close_ratio", side_effect=fake_eye_ratio),
        patch.object(faceutil, "calc_lip_close_ratio", side_effect=fake_lip_ratio),
    ):
        fe.apply_face_expression_restorer(
            img, img, params, control={}, driving_kps=driving_kps
        )

    assert len(lip_calls) == 2
    norm_ratio, _ = lip_calls[0]
    retarget_ratio, _ = lip_calls[1]
    assert pytest.approx(float(norm_ratio[0, 0]), abs=1e-5) == 0.25
    assert pytest.approx(float(norm_ratio[0, 1]), abs=1e-5) == 0.0
    assert pytest.approx(float(retarget_ratio[0, 0]), abs=1e-5) == 0.25
    assert pytest.approx(float(retarget_ratio[0, 1]), abs=1e-5) == 0.45


def test_advanced_mode_normalize_lips_skips_double_norm_in_pure_absolute_retarget():
    (
        fe,
        driving_kps,
        _eye_calls,
        lip_calls,
        fake_lip_ratio,
        fake_eye_ratio,
        fake_warp,
    ) = _make_expression_restorer_fixture(c_s_lip=0.25, c_d_lip=0.45)
    img = torch.zeros((3, 512, 512), dtype=torch.float32)
    params = {
        "FaceExpressionModeSelection": "Advanced",
        "FaceExpressionEyesToggle": False,
        "FaceExpressionLipsToggle": True,
        "FaceExpressionRelativeLipsToggle": False,
        "FaceExpressionRetargetingLipsBothEnableToggle": True,
        "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider": 1.0,
        "FaceExpressionNormalizeLipsBothEnableToggle": True,
        "FaceExpressionNormalizeLipsThresholdBothDecimalSlider": 0.03,
    }
    with (
        patch.object(faceutil, "warp_face_by_face_landmark_x", side_effect=fake_warp),
        patch.object(faceutil, "calc_eye_close_ratio", side_effect=fake_eye_ratio),
        patch.object(faceutil, "calc_lip_close_ratio", side_effect=fake_lip_ratio),
    ):
        fe.apply_face_expression_restorer(
            img, img, params, control={}, driving_kps=driving_kps
        )

    assert len(lip_calls) == 1
    retarget_ratio, _ = lip_calls[0]
    assert pytest.approx(float(retarget_ratio[0, 0]), abs=1e-5) == 0.25
    assert pytest.approx(float(retarget_ratio[0, 1]), abs=1e-5) == 0.45


def test_frame_edits_shaping_lru_and_unload_models_clear_caches():
    fe = FrameEdits(cast(Any, SimpleNamespace(device="cpu")), MagicMock())
    kps = np.array([[10, 10], [20, 10], [15, 15], [12, 20], [18, 20]], dtype=np.float32)
    params = {"FaceShapingEnableToggle": True}
    for s in range(12):
        h = 32 + s * 2
        fe.apply_face_shaping_gpu(
            torch.zeros((3, h, h), dtype=torch.float32), kps, params
        )
    assert len(fe._shaping_cache) == fe._shaping_cache_max_size

    fe._recast_feather_masks[(10, "cpu")] = torch.ones((1, 512, 512))
    fe._recast_base_warp_masks["cpu"] = torch.ones((1, 512, 512))
    fe._cached_lp_lip_tensor["cpu"] = torch.zeros(1)
    fe.unload_models()
    assert fe._recast_feather_masks == {}
    assert fe._recast_base_warp_masks == {}
    assert fe._shaping_cache == {}
    assert fe._cached_lp_lip_tensor == {}


def test_face_editors_uses_rlock_and_releases_lock_before_unload_model():
    mp = MagicMock()
    mp.device = "cpu"
    mp.load_model.return_value = None
    with patch.object(FaceEditors, "load_lip_array", side_effect=FileNotFoundError()):
        fe = FaceEditors(mp, MagicMock())
    assert isinstance(fe.editor_lock, type(threading.RLock()))
    fe.current_face_editor_type = "Human-Face"
    with fe.editor_lock:
        fe.unload_models()
    assert fe.current_face_editor_type is None

    # Verify non-reentrant lock is released before calling models_processor.unload_model
    fe_lock_free: list[bool] = []
    fe2 = FaceEditors.__new__(FaceEditors)
    fe2.editor_lock = threading.Lock()
    fe2.editor_models = {"Human-Face": ["LivePortraitMotionExtractor"]}
    fe2.current_face_editor_type = "Human-Face"
    fe2.models_processor = cast(
        Any,
        SimpleNamespace(
            models={},
            unload_model=lambda _name: (
                fe_lock_free.append(fe2.editor_lock.acquire(blocking=False)),
                fe2.editor_lock.release() if fe_lock_free[-1] else None,
            ),
        ),
    )
    fe2.unload_models()
    assert fe_lock_free == [True]


# ---------------------------------------------------------------------------
# FrameEnhancers
# ---------------------------------------------------------------------------


def test_frame_enhancer_zeroes_output_on_channel_mismatch():
    mp = MagicMock()
    mp.model_lock = threading.Lock()
    mp.models = {}
    mp.load_model.return_value = None
    fe = FrameEnhancers(mp, MagicMock())

    img = torch.ones((1, 3, 16, 16), dtype=torch.float32)
    out = torch.full((1, 2, 16, 16), 99.0, dtype=torch.float32)
    fe._run_enhancer_model("DDColor", img, out)
    assert float(out.abs().max()) == 0.0


def test_frame_enhancers_unpadded_output_and_alpha_fast_paths():
    mp = SimpleNamespace(device=torch.device("cpu"), device_type="cpu")
    fe = FrameEnhancers(cast(Any, mp), cast(Any, SimpleNamespace()))

    tile_calls = 0

    def fake_x2(_inp_tile, out_tile):
        nonlocal tile_calls
        tile_calls += 1
        out_tile.fill_(0.5)

    fe.run_realesrganx2 = fake_x2  # type: ignore[method-assign]

    # Non-multiple of tile_size -> output must be exact unpadded (height*2, width*2)
    src = torch.full((1, 3, 20, 30), 0.25, dtype=torch.float32)
    out = fe.run_enhance_frame_tile_process(
        src, "RealEsrgan-x2-Plus", tile_size=16, scale=2
    )
    assert tuple(out.shape) == (1, 3, 40, 60)
    assert tile_calls == 4
    assert torch.allclose(out, torch.full_like(out, 0.5))

    # alpha == 0.0 skips enhancer entirely
    tile_calls = 0
    img_u8 = torch.full((3, 10, 12), 100, dtype=torch.uint8)
    res0 = fe.enhance_core(
        img_u8,
        {
            "FrameEnhancerTypeSelection": "RealEsrgan-x2-Plus",
            "FrameEnhancerBlendSlider": 0,
        },
    )
    assert tile_calls == 0
    assert tuple(res0.shape) == (3, 20, 24)
    assert res0.dtype == torch.uint8

    # alpha == 100.0 returns full enhanced output without extra blend pass
    res100 = fe.enhance_core(
        img_u8,
        {
            "FrameEnhancerTypeSelection": "RealEsrgan-x2-Plus",
            "FrameEnhancerBlendSlider": 100,
        },
    )
    assert tuple(res100.shape) == (3, 20, 24)
    assert int(res100[0, 0, 0]) == 127


# ---------------------------------------------------------------------------
# P1 Coverage: FaceEditors lifecycle/makeup & FrameEdits PerformRecast fallback
# ---------------------------------------------------------------------------


def test_face_editors_manage_models_and_makeup_blend_clamping():
    import threading
    from app.processors.face_editors import FaceEditors

    unloaded: list[str] = []
    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        unload_model=lambda name: unloaded.append(name),
    )
    fe = FaceEditors.__new__(FaceEditors)
    fe.models_processor = mp
    fe.editor_lock = threading.RLock()
    fe.current_face_editor_type = None
    fe.editor_models = {
        "Human-Face": ["LP_Human_A", "LP_Human_B"],
        "Animal-Face": ["LP_Animal_A"],
    }

    fe._manage_editor_models("Human-Face")
    assert fe.current_face_editor_type == "Human-Face"
    assert unloaded == []

    # Same editor type is a no-op
    fe._manage_editor_models("Human-Face")
    assert unloaded == []

    # Switching editor type unloads previous group
    fe._manage_editor_models("Animal-Face")
    assert fe.current_face_editor_type == "Animal-Face"
    assert unloaded == ["LP_Human_A", "LP_Human_B"]

    # apply_face_makeup clamps blend_factor outside [0, 1] cleanly
    seen_blends: list[float] = []
    orig_masked = fe.face_parser_makeup_direct_rgb_masked

    def _spy_masked(*, img, mask, color, blend_factor):
        seen_blends.append(blend_factor)
        return orig_masked(img=img, mask=mask, color=color, blend_factor=blend_factor)

    fe.face_parser_makeup_direct_rgb_masked = _spy_masked  # type: ignore[method-assign]
    labels = torch.ones((256, 256), dtype=torch.long)  # class 1 = skin
    fe._get_faceparser_labels_via_facemasks = lambda _img: labels  # type: ignore[method-assign]

    img = torch.full((3, 512, 512), 120, dtype=torch.uint8)
    out_img, combined_mask = fe.apply_face_makeup(
        img,
        {
            "FaceMakeupEnableToggle": True,
            "FaceMakeupRedSlider": 220,
            "FaceMakeupGreenSlider": 40,
            "FaceMakeupBlueSlider": 40,
            "FaceMakeupBlendAmountDecimalSlider": 2.5,
            "HairMakeupEnableToggle": False,
            "EyeBrowsMakeupEnableToggle": False,
            "LipsMakeupEnableToggle": False,
        },
    )
    assert seen_blends == [1.0]
    assert out_img.dtype == torch.uint8 and tuple(out_img.shape) == (3, 512, 512)
    assert tuple(combined_mask.shape) == (1, 512, 512)


def test_frame_edits_apply_perform_recast_falls_back_on_runtime_error():
    from app.processors.frame_edits import FrameEdits

    edits = FrameEdits.__new__(FrameEdits)
    edits.models_processor = SimpleNamespace(device_type="cpu", gpu_id=0)
    edits.function_worker = SimpleNamespace(
        perform_recast_prewarm=MagicMock(
            side_effect=RuntimeError("PerformRecast model missing")
        )
    )

    driving = torch.full((3, 64, 64), 100, dtype=torch.uint8)
    target = torch.full((3, 64, 64), 180, dtype=torch.uint8)
    res = edits.apply_perform_recast(driving, target, {}, {})
    assert res.dtype == torch.float32
    torch.testing.assert_close(res, target.to(dtype=torch.float32))


# --- Pipeline hot-path, border mask cache, separable blur, and shared EMA tests ---


def _make_minimal_pipeline() -> PipelineProcessor:
    worker = MagicMock()
    worker.models_processor = SimpleNamespace(device=torch.device("cpu"))
    return PipelineProcessor(worker)


def test_face_restorer_auto_and_sharpness_equivalence():
    pipeline = _make_minimal_pipeline()
    torch.manual_seed(42)
    orig_face = torch.rand((3, 128, 128), dtype=torch.float32) * 255.0
    swap_orig = v2.functional.gaussian_blur(
        orig_face, kernel_size=[5, 5], sigma=[1.5, 1.5]
    )
    # Sharper restored image
    swap_restored = (orig_face * 1.15).clamp(0.0, 255.0)
    mask = torch.ones((1, 128, 128), dtype=torch.float32)

    # Reference sharpness_score with separate kernels
    gray = (orig_face / 255.0).mean(dim=0, keepdim=True).unsqueeze(0)
    L_ref = F.conv2d(gray, pipeline.kernel_lap, padding=1).squeeze()
    Gx_ref = F.conv2d(gray, pipeline.kernel_sobel_x, padding=1).squeeze()
    Gy_ref = F.conv2d(gray, pipeline.kernel_sobel_y, padding=1).squeeze()
    var_ref = (L_ref.pow(2).mean() - L_ref.mean().pow(2)).clamp(min=0.0)
    tten_ref = ((Gx_ref.pow(2) + Gy_ref.pow(2)).sqrt() > 0.05).float().mean()
    comb_ref = 0.5 * var_ref + 0.5 * tten_ref

    scores = pipeline.sharpness_score(orig_face)
    assert abs(float(scores["combined"].item()) - float(comb_ref.item())) < 1e-6

    # face_restorer_auto scalar and alpha-map modes
    alpha_val, blur_val = pipeline.face_restorer_auto(
        orig_face, swap_orig, swap_restored, 1.0, 0.0, 1.0, False, mask, False
    )
    assert isinstance(alpha_val, float) and 0.0 <= alpha_val <= 1.0
    assert blur_val == 0

    alpha_map, blur_val2 = pipeline.face_restorer_auto(
        orig_face, swap_orig, swap_restored, 1.0, 0.0, 1.0, False, mask, True, 0.5, 5
    )
    assert isinstance(alpha_map, torch.Tensor)
    assert alpha_map.shape == (1, 128, 128)
    assert float(alpha_map.min().item()) >= 0.0 and float(alpha_map.max().item()) <= 1.0
    assert blur_val2 == 0

    # Trigger blur fallback (original much softer than swap_orig)
    very_soft_orig = v2.functional.gaussian_blur(
        orig_face, kernel_size=[15, 15], sigma=[4.0, 4.0]
    )
    alpha_fb, blur_fb = pipeline.face_restorer_auto(
        very_soft_orig, orig_face, swap_restored, 1.0, 0.0, 1.0, False, mask, False
    )
    assert alpha_fb == 0.0 and blur_fb >= 0


def test_border_mask_cache_returns_isolated_clones_and_dynamic_side_mask():
    pipeline = _make_minimal_pipeline()
    params = {
        "BordermaskEnableToggle": True,
        "BorderTopSlider": 10,
        "BorderBottomSlider": 12,
        "BorderLeftSlider": 8,
        "BorderRightSlider": 9,
        "TopBorderBlurSlider": 4,
        "BottomBorderBlurSlider": 4,
        "LeftBorderBlurSlider": 4,
        "RightBorderBlurSlider": 4,
    }
    bm1, bmc1 = pipeline.get_border_mask(params)
    assert len(pipeline._border_mask_cache) == 1
    bm1.zero_()
    bm2, bmc2 = pipeline.get_border_mask(params)
    assert float(bm2.max().item()) > 0.9
    assert torch.equal(bmc1, bmc2)

    # get_dynamic_side_mask left-looking branch (yaw_deg < 0)
    side_params = {
        "ProfileAngleMaskEnableToggle": True,
        "ProfileAngleMaskThresholdSlider": 20,
        "ProfileAngleMaskStrengthSlider": 100,
    }
    kps = np.array([[40, 40], [80, 40], [60, 60], [45, 85], [75, 85]], dtype=np.float32)
    mask_left = pipeline.get_dynamic_side_mask(
        -45.0, 0.0, 128, 128, torch.device("cpu"), side_params, kps, None
    )
    assert mask_left.shape == (1, 128, 128)
    assert float(mask_left[0, 0, 0].item()) == pytest.approx(1.0)
    assert float(mask_left[0, 0, -1].item()) < 0.6


def test_fix_drift_and_texture_separable_matches_dense_2d():
    pipeline = _make_minimal_pipeline()
    torch.manual_seed(11)
    first = torch.rand((3, 128, 128), dtype=torch.float32)
    curr = torch.roll(first, shifts=(2, -1), dims=(1, 2))
    out = pipeline._fix_drift_and_texture(curr, first)
    assert out.shape == curr.shape
    assert torch.isfinite(out).all()
    cache_entry = next(iter(pipeline._drift_cache.values()))
    assert "blob_kernel_h" in cache_entry and "blob_kernel_v" in cache_entry


def test_autocolor_does_not_share_cross_frame_ema_or_lag_scene_cuts():
    shared_mp = SimpleNamespace(device=torch.device("cpu"))
    w1 = MagicMock(models_processor=shared_mp)
    w2 = MagicMock(models_processor=shared_mp)
    p1 = PipelineProcessor(w1)
    p2 = PipelineProcessor(w2)
    assert not hasattr(p1, "_color_stats_ema")
    assert not hasattr(p2, "_color_stats_ema")
    assert p1._vr_last_color_stats_ema is not p2._vr_last_color_stats_ema


def test_swap_core_audit_pipeline_regressions_c2_c3_m2_m4_c4_r3():

    # Build distinct orig_512 (value 200) and swap (value 60) with pure-black interior pixels
    orig_512 = torch.full((3, 512, 512), 200, dtype=torch.uint8)
    swap_512 = torch.full((3, 512, 512), 60, dtype=torch.uint8)
    swap_512[:, 250:260, 250:260] = 0  # pure-black pupils/shadow inside face

    pipeline, worker = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    worker.local_control_state_from_feeder = {"edit_enabled": True}
    worker.t256 = v2.Resize(
        (256, 256), interpolation=v2.InterpolationMode.BILINEAR, antialias=True
    )
    # Mark t256_near so we can prove XSeg does NOT call it for the RGB image
    worker.t256_near = MagicMock(
        side_effect=AssertionError("XSeg must not use t256_near on RGB crop")
    )

    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    cast(Any, pipeline).get_swapped_and_prev_face = MagicMock(
        return_value=(swap_512.clone(), torch.zeros((512, 512, 3), dtype=torch.float32))
    )

    occ_seen_orig = []

    def _fake_occ(
        face_256, amount, parameters=None, original_face_512=None, yaw_deg=None
    ):
        occ_seen_orig.append(original_face_512)
        m = torch.zeros((1, 256, 256), dtype=torch.float32)
        m[:, 64:192, 64:192] = 1.0
        return m

    worker.function_worker.apply_occlusion.side_effect = _fake_occ

    xseg_seen_inputs = []

    def _fake_xseg(
        img_256, amount, mouth, parameters, inner_mouth_mask=None, yaw_deg=None
    ):
        xseg_seen_inputs.append(img_256)
        m = torch.ones((1, 256, 256), dtype=torch.float32)
        m[:, 48:208, 48:208] = 0.0  # 0=face, 1=bg
        return m, m.clone(), m.clone(), m.clone()

    worker.function_worker.apply_dfl_xseg.side_effect = _fake_xseg

    # Restorer 1 returns bright 220; with 50% blend, FaceParser must see ~140 (blended), not 220
    worker.function_worker.apply_facerestorer.side_effect = lambda img_in, *_a, **_kw: (
        torch.full_like(img_in, 220)
    )
    fp_seen_swap = []

    def _fake_fp(swap_in, orig_in, params, ctrl):
        fp_seen_swap.append(swap_in.clone())
        return {"FaceParser_mask": torch.ones((1, 512, 512), dtype=torch.float32)}

    worker.function_worker.process_masks_and_masks.side_effect = _fake_fp

    denoiser_seen_masks = []

    def _spy_denoiser(
        img_in,
        ctrl,
        pass_name,
        kv_map,
        color_mask=None,
        blend_mask=None,
        blend_dst=None,
    ):
        denoiser_seen_masks.append((pass_name, color_mask.clone(), blend_mask.clone()))
        return img_in

    pipeline._apply_denoiser_pass = _spy_denoiser  # type: ignore[method-assign]

    params = _default_swapper_params(
        OccluderEnableToggle=True,
        DFLXSegEnableToggle=True,
        FaceParserEnableToggle=True,
        FaceRestorerEnableToggle=True,
        FaceRestorerBlendSlider=50,
        FaceRestorerDetTypeSelection="Reference",
        FaceRestorerTypeSelection="GFPGAN-v1.4",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceFidelityWeightDecimalSlider=0.5,
        ColorEnableToggle=True,
        ColorRedSlider=40,
        ColorGreenSlider=0,
        ColorBlueSlider=0,
        ColorGammaDecimalSlider=1.0,
        ColorBrightnessDecimalSlider=1.0,
        ColorContrastDecimalSlider=1.0,
        ColorSaturationDecimalSlider=1.0,
        ColorSharpnessDecimalSlider=1.0,
        ColorHueDecimalSlider=0.0,
        FaceShapingEnableToggle=True,
        FaceShapingPreSwapToggle=False,
        FaceEditorBeforeTypeSelection="Beginning",
    )
    worker.function_worker.apply_face_shaping_gpu.side_effect = lambda s, *_a, **_kw: s

    t_e = np.ones(512, dtype=np.float32)
    img = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    swap_out, _, _ = pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params,
        control={
            "DetectorScoreSlider": 50,
            "DenoiserUNetEnableBeforeRestorersToggle": True,
        },
        is_perspective_crop=True,
    )

    # C4: Before denoiser ran Occluder + XSeg ONCE (cached, no duplicate calls) and got masked regions
    assert worker.function_worker.apply_occlusion.call_count == 1
    assert worker.function_worker.apply_dfl_xseg.call_count == 1
    assert len(denoiser_seen_masks) == 1
    assert float(denoiser_seen_masks[0][1].mean().item()) < 0.9
    assert float(denoiser_seen_masks[0][2].mean().item()) < 0.9

    # M4a: Occluder received original_face_512 (200), NOT swapped/restored face
    assert occ_seen_orig and float(
        occ_seen_orig[0].float().mean().item()
    ) == pytest.approx(200.0)

    # M2: XSeg received bilinear 256x256 crop without calling t256_near
    assert len(xseg_seen_inputs) == 1 and xseg_seen_inputs[0].shape == (3, 256, 256)

    # M4b: FaceParser received 50%-blended Restorer 1 output (~140 on non-black pixels, not 220)
    assert fp_seen_swap and 130.0 < float(fp_seen_swap[0][0, 100, 100].item()) < 150.0

    # R3: FaceShaping ran before Restorer 1 -> redetect_reference=True passed
    assert (
        worker.function_worker.apply_facerestorer.call_args.kwargs.get(
            "redetect_reference"
        )
        is True
    )

    # C3: Pure-black [0,0,0] pixels inside face also got ColorRedSlider=+40 (no dark-pixel hole)
    assert (
        float(swap_out[0, 255, 255].item()) > float(swap_out[1, 255, 255].item()) + 30.0
    )


def test_find_best_target_match_uses_default_params_snapshot():
    worker = object.__new__(FrameWorker)
    worker.lock = threading.Lock()
    state_lock = MagicMock()
    state_lock.__enter__ = MagicMock(return_value=None)
    state_lock.__exit__ = MagicMock(return_value=False)
    worker.video_processor = SimpleNamespace(state_lock=state_lock)
    worker.main_window = SimpleNamespace(
        target_faces={},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 60}),
    )
    worker.parameters = {}
    worker.function_worker = MagicMock()

    snap_defaults = {"SimilarityThresholdSlider": 60}
    target, params, score = worker._find_best_target_match(
        np.ones(512, dtype=np.float32),
        {
            "RecognitionModelSelection": "Inswapper128ArcFace",
            "SimilarityTypeSelection": "Opal",
        },
        target_faces_snapshot={},
        default_params_snapshot=snap_defaults,
    )
    assert target is None and params is None and score == -1.0
    # Neither target_faces nor default_parameters needed vp_state_lock when snapshots were passed
    assert state_lock.__enter__.call_count == 0


def test_neighbor_face_exclusion_mask_and_immutable_source_crop_and_z_order():
    from app.processors.workers.frame_worker_pipeline import (
        build_neighbor_face_exclusion_mask,
    )

    own_kps = _sample_kps_5()  # centered at (256, 256)
    neighbor_kps = own_kps + np.array(
        [180.0, 0.0], dtype=np.float32
    )  # centered at (436, 256)
    identity_tform = trans.SimilarityTransform(matrix=np.eye(3, dtype=np.float32))

    shield = build_neighbor_face_exclusion_mask(
        own_kps, [neighbor_kps], identity_tform, mask_size=512, device="cpu"
    )
    assert shield.shape == (1, 512, 512)
    # Own face center stays fully intact (~1.0); neighbor face center is blocked (~0.0)
    assert float(shield[0, 256, 256].item()) > 0.99
    assert float(shield[0, 256, 436].item()) < 0.05

    # swap_core reads aligned crops from source_img_for_crop instead of mutated img
    orig_512 = torch.full((3, 512, 512), 180, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512)
    seen_crop_sources: list[torch.Tensor] = []

    def _spy_get_faces(tform, src_img, **_kw):
        seen_crop_sources.append(src_img)
        return (
            orig_512.clone(),
            v2.functional.resize(orig_512, [384, 384], antialias=True),
            v2.functional.resize(orig_512, [256, 256], antialias=True),
            v2.functional.resize(orig_512, [128, 128], antialias=True),
        )

    worker.get_transformed_and_scaled_faces.side_effect = _spy_get_faces
    pipeline.get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    mutated_canvas = torch.full((3, 512, 512), 10, dtype=torch.uint8)
    clean_source = torch.full((3, 512, 512), 200, dtype=torch.uint8)
    pipeline.swap_core(
        mutated_canvas,
        own_kps,
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=_default_swapper_params(),
        control={},
        is_perspective_crop=True,
        source_img_for_crop=clean_source,
        neighbor_faces_kps5=[neighbor_kps],
    )
    assert len(seen_crop_sources) == 1 and seen_crop_sources[0] is clean_source

    # Deterministic back-to-front z-order sorts smaller bbox area before larger foreground bbox
    small_face = {
        "bbox": np.array([10.0, 10.0, 60.0, 60.0], dtype=np.float32),
        "track_id": 2,
    }
    large_face = {
        "bbox": np.array([10.0, 10.0, 210.0, 210.0], dtype=np.float32),
        "track_id": 1,
    }
    sorted_jobs = StandardProcessor._sort_swap_jobs_back_to_front(
        [(large_face, "big", {}), (small_face, "small", {})]
    )
    assert [job[1] for job in sorted_jobs] == ["small", "big"]


def test_neighbor_face_exclusion_mask_respects_scale_depth_and_locality():
    from app.processors.workers.frame_worker_pipeline import (
        build_neighbor_face_exclusion_mask,
    )

    identity_tform = trans.SimilarityTransform(matrix=np.eye(3, dtype=np.float32))
    # Canonical 512px ArcFace face centered around (256, 306), scale ~180px
    own_kps = np.array(
        [
            [176.0, 236.0],
            [336.0, 236.0],
            [256.0, 316.0],
            [196.0, 416.0],
            [316.0, 416.0],
        ],
        dtype=np.float32,
    )
    own_centered = own_kps - np.array([256.0, 306.0], dtype=np.float32)

    # Scenario A: Foreground large face + smaller background neighbor tucked behind left cheek
    small_bg_neighbor = own_centered * 0.55 + np.array([45.0, 330.0], dtype=np.float32)
    shield_fg = build_neighbor_face_exclusion_mask(
        own_kps, [small_bg_neighbor], identity_tform, mask_size=512, device="cpu"
    )
    # Foreground face's own left eye, left cheek, and upper-left forehead must stay uncut
    assert float(shield_fg[0, 240, 165].item()) > 0.95
    assert float(shield_fg[0, 300, 135].item()) > 0.95
    assert float(shield_fg[0, 150, 150].item()) > 0.95
    # Exposed background neighbor's center is still protected from mask bleed
    assert float(shield_fg[0, 330, 45].item()) < 0.10

    # Scenario B: Background small face + larger foreground neighbor in bottom-right corner
    # (foreground center at (560, 520) puts its left eye at ~(420, 398) inside the crop corner)
    large_fg_neighbor = own_centered * 1.75 + np.array([560.0, 520.0], dtype=np.float32)
    shield_bg = build_neighbor_face_exclusion_mask(
        own_kps, [large_fg_neighbor], identity_tform, mask_size=512, device="cpu"
    )
    # Foreground neighbor's eye/cheek region inside the bottom-right corner is cleanly blocked
    assert float(shield_bg[0, 420, 440].item()) < 0.10
    # Background face's visible center and upper-left forehead stay intact
    assert float(shield_bg[0, 280, 256].item()) > 0.95
    assert float(shield_bg[0, 160, 180].item()) > 0.95

    # Scenario C: Equal-size neighbor near lower-right jaw does not diagonally slice upper forehead
    offset_equal_neighbor = own_centered + np.array([450.0, 390.0], dtype=np.float32)
    shield_eq = build_neighbor_face_exclusion_mask(
        own_kps, [offset_equal_neighbor], identity_tform, mask_size=512, device="cpu"
    )
    assert float(shield_eq[0, 150, 340].item()) > 0.90
    assert float(shield_eq[0, 390, 450].item()) < 0.05


def test_mask_lifecycle_audit_fixes_semantic_gate_xseg_texture_border_and_face_editor():
    """Verify C-1, H-1, H-3, H-4, M-1, M-3, and L-1 mask lifecycle fixes in swap_core."""
    orig_512 = torch.full((3, 512, 512), 160, dtype=torch.uint8)
    swap_512 = torch.full((3, 512, 512), 80, dtype=torch.uint8)
    t_e = np.ones(512, dtype=np.float32)
    img = torch.full((3, 512, 512), 160, dtype=torch.uint8)

    # --- 1. C-1a: DFLXSeg=ON, SemanticOcclusionGate=OFF must preserve XSeg calc_mask ---
    pipeline, worker = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    xseg_inv = torch.ones((1, 256, 256), dtype=torch.float32)
    xseg_inv[:, 64:192, 64:192] = 0.0  # 0=face, 1=bg (25% area)
    worker.function_worker.apply_dfl_xseg.return_value = (
        xseg_inv.clone(),
        xseg_inv.clone(),
        xseg_inv.clone(),
        xseg_inv.clone(),
    )
    captured_diff_mask: list[torch.Tensor] = []

    def _spy_diff(_swap, _orig, m_128, *_a, **_kw):
        captured_diff_mask.append(m_128.clone())
        z = torch.full((1, 128, 128), 0.5, dtype=torch.float32)
        return z, z.clone()

    worker.function_worker.apply_perceptual_diff_onnx.side_effect = _spy_diff
    params_xseg_no_gate = _default_swapper_params(
        DFLXSegEnableToggle=True,
        SemanticOcclusionGateToggle=False,
        DifferencingEnableToggle=True,
        DifferencingLowerLimitThreshSlider=20,
        DifferencingUpperLimitThreshSlider=60,
        DifferencingMiddleLimitValueSlider=50,
        DifferencingUpperLimitValueSlider=100,
        DifferencingBlendAmountSlider=0,
    )
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_xseg_no_gate,
        control={},
        is_perspective_crop=True,
    )
    assert len(captured_diff_mask) == 1
    # Must match XSeg core (~0.25), NOT all-ones (1.0)
    assert 0.20 < float(captured_diff_mask[0].mean().item()) < 0.35

    # --- 2. C-1b + M-3: Occluder=ON, DFLXSeg=OFF, SemanticOcclusionGate=ON must not crash ---
    pipeline2, worker2 = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    cast(Any, pipeline2).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    occ_mask = torch.zeros((1, 256, 256), dtype=torch.float32)
    occ_mask[:, 32:224, 32:224] = 1.0  # 1=face
    worker2.function_worker.apply_occlusion.return_value = occ_mask
    sem_gate = torch.zeros((1, 512, 512), dtype=torch.float32)
    sem_gate[:, 128:384, 128:384] = 1.0
    worker2.function_worker.compute_semantic_occlusion_gate.return_value = (
        sem_gate,
        torch.ones((512, 512), dtype=torch.long),
    )
    captured_occ_gate_mask: list[torch.Tensor] = []

    def _spy_diff2(_swap, _orig, m_128, *_a, **_kw):
        captured_occ_gate_mask.append(m_128.clone())
        z = torch.full((1, 128, 128), 0.5, dtype=torch.float32)
        return z, z.clone()

    worker2.function_worker.apply_perceptual_diff_onnx.side_effect = _spy_diff2
    params_occ_gate = _default_swapper_params(
        OccluderEnableToggle=True,
        DFLXSegEnableToggle=False,
        SemanticOcclusionGateToggle=True,
        DifferencingEnableToggle=True,
        DifferencingLowerLimitThreshSlider=20,
        DifferencingUpperLimitThreshSlider=60,
        DifferencingMiddleLimitValueSlider=50,
        DifferencingUpperLimitValueSlider=100,
        DifferencingBlendAmountSlider=0,
    )
    _, out_mask_occ, _ = pipeline2.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_occ_gate,
        control={},
        is_perspective_crop=True,
    )
    assert float(out_mask_occ[0, 256, 256].item()) > 0.95
    assert float(out_mask_occ[0, 40, 40].item()) < 0.05
    assert len(captured_occ_gate_mask) == 1
    assert 0.20 < float(captured_occ_gate_mask[0].mean().item()) < 0.35

    # --- 3. TransferTexture preserves soft VGG * (1 - feature_mask) blending & no hard top border cutoff ---
    pipeline3, worker3 = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    worker3.is_view_face_mask = True
    cast(Any, pipeline3).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    # texture_exclude_512: 1=skin (keep texture), 0=eyebrow (exclude texture)
    tex_exclude = torch.ones((1, 512, 512), dtype=torch.float32)
    tex_exclude[:, 150:180, 150:250] = 0.0  # eyebrow excluded
    worker3.function_worker.process_masks_and_masks.return_value = {
        "texture_mask": tex_exclude,
    }
    # VGG mask: 0.7 on eyebrow [150:180], 0.1 elsewhere
    vgg_512 = torch.full((1, 512, 512), 0.1, dtype=torch.float32)
    vgg_512[:, 150:180, 150:250] = 0.7
    worker3.function_worker.apply_vgg_mask_simple.return_value = (
        vgg_512,
        torch.full((1, 128, 128), 0.1, dtype=torch.float32),
    )
    params_tex = _default_swapper_params(
        BordermaskEnableToggle=True,
        BorderTopSlider=20,
        TopBorderBlurSlider=8,
        TransferTextureEnableToggle=True,
        ExcludeOriginalVGGMaskEnableToggle=True,
        ExcludeVGGMaskEnableToggle=True,
        ExcludeMaskEnableToggle=True,
        TextureUpperLimitSlider=100,
        VGGMaskThresholdSlider=50,
        TextureBlendAmountSlider=0,
        FaceParserBlurTextureSlider=0,
        TransferTextureModeEnableToggle=False,
        TransferTextureClaheEnableToggle=False,
        TransferTextureClipLimitDecimalSlider=2.0,
        TransferTextureAlphaClaheDecimalSlider=0.5,
        TransferTexturePreGammaDecimalSlider=1.0,
        TransferTexturePreContrastDecimalSlider=1.0,
        TransferTextureBlendAmountSlider=100,
        MaskShowSelection="texture",
    )
    _, _, tex_view = pipeline3.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_tex,
        control={},
        is_perspective_crop=True,
    )
    assert tex_view is not None
    # Eyebrow modulated smoothly by VGG (1 - 0.7 = 0.3) rather than hard binary block
    assert float(tex_view[0, 165, 200].item()) == pytest.approx(0.3, abs=1e-4)
    # Top forehead inside BorderTopSlider=20 (row 20 < 20*4=80) must NOT be hard-cut off
    assert float(tex_view[0, 20, 256].item()) == pytest.approx(1.0, abs=1e-4)

    # --- 4. H-3 + L-1: Occluder=OFF + XSeg=ON must not blur FaceParser; FaceParserEnd runs once ---
    pipeline4, worker4 = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    cast(Any, pipeline4).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    hard_fp = torch.ones((1, 512, 512), dtype=torch.float32)
    hard_fp[:, 200:260, 200:260] = 0.0  # crisp sharp hole
    worker4.function_worker.process_masks_and_masks.return_value = {
        "FaceParser_mask": hard_fp.clone(),
    }
    xseg_all_face = torch.zeros((1, 256, 256), dtype=torch.float32)
    worker4.function_worker.apply_dfl_xseg.return_value = (
        xseg_all_face.clone(),
        xseg_all_face.clone(),
        xseg_all_face.clone(),
        xseg_all_face.clone(),
    )
    params_h3 = _default_swapper_params(
        BordermaskEnableToggle=False,
        OccluderEnableToggle=False,
        DFLXSegEnableToggle=True,
        OccluderXSegBlurSlider=10,
        FaceParserEnableToggle=True,
        FaceParserEndToggle=False,
    )
    _, out_mask_h3, _ = pipeline4.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_h3,
        control={},
        is_perspective_crop=True,
    )
    # Sharp boundary at row 199 (1.0) and row 200 (0.0) must NOT be blurred by OccluderXSegBlurSlider
    assert float(out_mask_h3[0, 199, 230].item()) == pytest.approx(1.0)
    assert float(out_mask_h3[0, 200, 230].item()) == pytest.approx(0.0)

    # FaceParserEndToggle=True must call process_masks_and_masks only ONCE (at end)
    worker4.function_worker.process_masks_and_masks.reset_mock()
    params_end = dict(params_h3, FaceParserEndToggle=True)
    pipeline4.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_end,
        control={},
        is_perspective_crop=True,
    )
    assert worker4.function_worker.process_masks_and_masks.call_count == 1

    # --- 5. H-4: FinalBorderBlendEnableToggle blurs along BorderMask seam even without XSeg ---
    checker_swap = torch.zeros((3, 512, 512), dtype=torch.float32)
    checker_swap[:, :, ::2] = 240.0  # high-frequency vertical stripes
    pipeline5, worker5 = _make_pipeline_and_worker(orig_512, swap_512=checker_swap)
    cast(Any, pipeline5).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    params_seam = _default_swapper_params(
        BordermaskEnableToggle=True,
        BorderTopSlider=16,
        BorderBottomSlider=16,
        BorderLeftSlider=16,
        BorderRightSlider=16,
        TopBorderBlurSlider=4,
        BottomBorderBlurSlider=4,
        LeftBorderBlurSlider=4,
        RightBorderBlurSlider=4,
        FinalBorderBlendEnableToggle=True,
        FinalBorderBlendAmountSlider=5,
    )
    swap_seamed, _, _ = pipeline5.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_seam,
        control={},
        is_perspective_crop=True,
    )
    # Center stays crisp (240 vs 0); border seam around row 64 (16*4) is visibly softened
    center_contrast = float(abs(swap_seamed[0, 256, 256] - swap_seamed[0, 256, 257]))
    seam_contrast = float(abs(swap_seamed[0, 64, 256] - swap_seamed[0, 64, 257]))
    assert center_contrast > 200.0
    assert seam_contrast < center_contrast * 0.5

    # --- 6. M-1: FaceEditor preserves SemanticGate, does not square border_mask, View Mask shows real mask ---
    pipeline6, worker6 = _make_pipeline_and_worker(orig_512, swap_512=swap_512)
    worker6.local_control_state_from_feeder = {"edit_enabled": True}
    worker6.is_view_face_mask = True
    cast(Any, pipeline6).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker6.function_worker.swap_edit_face_core.side_effect = lambda s, *_a, **_kw: s
    worker6.function_worker.apply_dfl_xseg.return_value = (
        xseg_all_face.clone(),
        xseg_all_face.clone(),
        xseg_all_face.clone(),
        xseg_all_face.clone(),
    )
    worker6.function_worker.compute_semantic_occlusion_gate.return_value = (
        sem_gate.clone(),
        torch.ones((512, 512), dtype=torch.long),
    )
    params_editor = _default_swapper_params(
        BordermaskEnableToggle=True,
        BorderTopSlider=10,
        BorderBottomSlider=10,
        BorderLeftSlider=10,
        BorderRightSlider=10,
        TopBorderBlurSlider=8,
        BottomBorderBlurSlider=8,
        LeftBorderBlurSlider=8,
        RightBorderBlurSlider=8,
        DFLXSegEnableToggle=True,
        SemanticOcclusionGateToggle=True,
        FaceEditorEnableToggle=True,
        FaceEditorBeforeTypeSelection="After First Restorer",
        MaskShowSelection="swap_mask",
    )
    _, out_mask_ed, diag_mask_ed = pipeline6.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params_editor,
        control={},
        is_perspective_crop=True,
    )
    # Semantic occlusion gate survived FaceEditor mask switch (outside [128:384] is 0.0)
    assert float(out_mask_ed[0, 60, 256].item()) < 0.05
    assert float(out_mask_ed[0, 256, 256].item()) > 0.95
    # View Face Mask shows the actual swap_mask rather than an all-ones override
    assert diag_mask_ed is not None
    assert torch.allclose(diag_mask_ed, out_mask_ed)


def test_swap_core_propagates_scaled_and_pose_aware_blend_dst():
    """swap_core must transform blend_dst by scale_matrix under FaceScaleAmountSlider != 0
    and carry the pose-specific template (not frontal dst[2]) for GhostFace/AlphaFace."""
    orig_512 = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512)
    worker.get_face_similarity_tform = FrameWorker.get_face_similarity_tform.__get__(
        worker, FrameWorker
    )
    worker.get_swapper_canonical_template = (
        FrameWorker.get_swapper_canonical_template.__get__(worker, FrameWorker)
    )
    worker.INSWAPPER_TEMPLATE_MODELS = FrameWorker.INSWAPPER_TEMPLATE_MODELS
    worker.GHOSTFACE_MODELS = FrameWorker.GHOSTFACE_MODELS
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )

    captured_blend_dsts: list[np.ndarray | None] = []

    def _capture_restorer(img_in, *_args, **kwargs):
        captured_blend_dsts.append(kwargs.get("blend_dst"))
        return img_in

    worker.function_worker.apply_facerestorer.side_effect = _capture_restorer

    # 1) Non-AlphaFace swapper with FaceScaleAmountSlider = -20 (scale = 0.80)
    params_scaled = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceAdjEnableToggle=True,
        FaceScaleAmountSlider=-20,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Blend",
        FaceRestorerTypeSelection="GFPGAN-v1.4",
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
    )
    ctrl = {"DetectorScoreSlider": 50}
    img = torch.full((3, 512, 512), 120, dtype=torch.uint8)
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_scaled,
        control=ctrl,
        is_perspective_crop=True,
    )
    assert len(captured_blend_dsts) == 1
    got_scaled = captured_blend_dsts[0]
    assert got_scaled is not None
    base_inswapper = np.squeeze(faceutil.get_arcface_template(512, mode="inswapper128"))
    expected_scaled = (base_inswapper - 256.0) * 0.80 + 256.0
    assert np.allclose(got_scaled, expected_scaled, atol=1e-3)

    # 2) Pose-aware GhostFace-v3 on a left-profile face must pass src1 (pose_idx=0), not frontal src3
    captured_blend_dsts.clear()
    left_profile_kps = faceutil.src1.copy() * 4.0 + np.array(
        [30.0, 20.0], dtype=np.float32
    )
    params_profile = _default_swapper_params(
        SwapModelSelection="GhostFace-v3",
        FaceAdjEnableToggle=False,
        FaceScaleAmountSlider=0,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Blend",
        FaceRestorerTypeSelection="GFPGAN-v1.4",
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
    )
    pipeline.swap_core(
        img,
        left_profile_kps,
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_profile,
        control=ctrl,
        is_perspective_crop=True,
    )
    assert len(captured_blend_dsts) == 1
    got_profile = captured_blend_dsts[0]
    assert got_profile is not None
    expected_gh_src1 = faceutil.src1.copy() * (512.0 / 112.0)
    assert np.allclose(got_profile, expected_gh_src1, atol=1e-3)


def test_frame_edits_forwards_use_mean_eyes_to_warp():
    models_processor = SimpleNamespace(device=torch.device("cpu"), device_type="cpu")
    worker = MagicMock()
    worker.device = torch.device("cpu")
    worker.interpolation_liveportrait = v2.InterpolationMode.BILINEAR
    edits = FrameEdits(models_processor, worker)  # type: ignore[arg-type]

    img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    lmk203 = np.zeros((203, 2), dtype=np.float32)
    lmk203[[0, 12]] = [[170.0, 210.0], [210.0, 210.0]]
    lmk203[[24, 36]] = [[302.0, 210.0], [342.0, 210.0]]
    lmk203[48] = [216.0, 350.0]
    lmk203[66] = [296.0, 350.0]

    # 1. swap_edit_face_core_makeup forwards LandmarkMeanEyesToggle=True
    seen_makeup_mean_eyes: list[bool] = []

    def _fake_warp(image, pts, **kwargs):
        seen_makeup_mean_eyes.append(bool(kwargs.get("use_mean_eyes", False)))
        raise RuntimeError("stop-after-makeup-warp-check")

    makeup_params = {
        "FaceMakeupEnableToggle": True,
        "HairMakeupEnableToggle": False,
        "EyeBrowsMakeupEnableToggle": False,
        "LipsMakeupEnableToggle": False,
        "FaceEditorCropScaleDecimalSlider": 1.5,
        "FaceEditorVYRatioDecimalSlider": -0.1,
    }
    with (
        patch(
            "app.processors.frame_edits.faceutil.warp_face_by_face_landmark_x",
            side_effect=_fake_warp,
        ),
        pytest.raises(RuntimeError, match="stop-after-makeup-warp-check"),
    ):
        edits.swap_edit_face_core_makeup(
            img,
            lmk203,
            makeup_params,
            {"LandmarkMeanEyesToggle": True},
        )
    assert seen_makeup_mean_eyes == [True]

    # 2. swap_edit_face_core forwards LandmarkMeanEyesToggle=True
    seen_edit_mean_eyes: list[bool] = []

    def _fake_warp_edit(image, pts, **kwargs):
        seen_edit_mean_eyes.append(bool(kwargs.get("use_mean_eyes", False)))
        raise RuntimeError("stop-after-warp-check")

    worker.run_detect_landmark.return_value = (
        np.zeros((5, 2), dtype=np.float32),
        lmk203,
        [],
    )
    edit_params = _default_swapper_params(
        FaceEditorEnableToggle=True,
        FaceEditorTypeSelection="Human-Face",
        FaceEditorCropScaleDecimalSlider=1.5,
        FaceEditorVYRatioDecimalSlider=-0.1,
        HeadPitchSlider=1.0,
    )
    with (
        patch(
            "app.processors.frame_edits.faceutil.warp_face_by_face_landmark_x",
            side_effect=_fake_warp_edit,
        ),
        pytest.raises(RuntimeError, match="stop-after-warp-check"),
    ):
        edits.swap_edit_face_core(
            img,
            img,
            edit_params,
            {"LandmarkMeanEyesToggle": True, "FaceEditorEnableToggle": True},
        )
    assert seen_edit_mean_eyes == [True]


def test_perform_recast_symmetric_target_203_and_crop_scale():
    """apply_perform_recast reads RecastCropScaleDecimalSlider (default 1.5) and
    uses target_kps with from_points=True for symmetric target 203 detection."""
    mp = SimpleNamespace(device="cpu", device_type="cpu")
    worker = MagicMock()
    lmk203 = np.tile(np.array([[256.0, 256.0]], dtype=np.float32), (203, 1))
    lmk203[:, 0] += np.linspace(-60.0, 60.0, 203, dtype=np.float32)
    lmk203[:, 1] += np.linspace(-60.0, 60.0, 203, dtype=np.float32)
    kps5 = _sample_kps_5()

    detect_calls: list[dict] = []

    def _fake_detect(img, bbox, det_kpss, **kwargs):
        detect_calls.append({"det_kpss": det_kpss, **kwargs})
        return kps5, lmk203, []

    worker.run_detect_landmark.side_effect = _fake_detect
    worker.perform_recast_motion.return_value = {"exp": torch.zeros((1, 49, 3))}
    worker.perform_recast_build_source_info.return_value = {
        "x_s": torch.zeros((1, 49, 3))
    }
    worker.perform_recast_extract_appearance.return_value = torch.zeros(
        (1, 32, 16, 64, 64)
    )
    worker.perform_recast_compose_driven_keypoints.return_value = torch.zeros(
        (1, 49, 3)
    )
    worker.perform_recast_warp_decode.return_value = torch.full(
        (3, 512, 512), 140.0, dtype=torch.float32
    )

    edits = FrameEdits(cast(Any, mp), cast(Any, worker))
    img = torch.full((3, 512, 512), 140, dtype=torch.uint8)
    seen_scales: list[float] = []

    orig_warp = faceutil.warp_face_by_face_landmark_x

    def _spy_warp(*args, **kwargs):
        seen_scales.append(float(kwargs["scale"]))
        return orig_warp(*args, **kwargs)

    params = {
        "RecastModeSelection": "Replacement",
        "RecastCropScaleDecimalSlider": 1.5,
        "FaceExpressionCropScaleBothDecimalSlider": 2.3,
        "FaceExpressionVYRatioBothDecimalSlider": -0.125,
    }
    with patch(
        "app.processors.frame_edits.faceutil.warp_face_by_face_landmark_x",
        side_effect=_spy_warp,
    ):
        edits.apply_perform_recast(
            img,
            img,
            params,
            {"LandmarkMeanEyesToggle": False},
            driving_kps=lmk203,
            target_kps=kps5,
        )

    # Target 203 detection used from_points=True with kps5 (symmetric with driving)
    assert len(detect_calls) == 1
    assert detect_calls[0]["from_points"] is True
    assert detect_calls[0]["detect_mode"] == "203"
    assert np.allclose(detect_calls[0]["det_kpss"], kps5)
    # Both driving and target warps used RecastCropScaleDecimalSlider (1.5), not 2.3
    assert seen_scales == [1.5, 1.5]

    # When from_points=True returns a non-empty non-203 array (e.g. 5 pts), target
    # detection must retry with from_points=False instead of bailing out early.
    detect_calls.clear()
    seen_scales.clear()

    def _fake_detect_short_then_203(img, bbox, det_kpss, **kwargs):
        detect_calls.append({"det_kpss": det_kpss, **kwargs})
        if kwargs.get("from_points"):
            return kps5, kps5, []
        return kps5, lmk203, []

    worker.run_detect_landmark.side_effect = _fake_detect_short_then_203
    with patch(
        "app.processors.frame_edits.faceutil.warp_face_by_face_landmark_x",
        side_effect=_spy_warp,
    ):
        edits.apply_perform_recast(
            img,
            img,
            params,
            {"LandmarkMeanEyesToggle": False},
            driving_kps=lmk203,
            target_kps=kps5,
        )
    assert len(detect_calls) == 2
    assert detect_calls[0]["from_points"] is True
    assert detect_calls[1]["from_points"] is False
    assert seen_scales == [1.5, 1.5]


def test_detect_face_landmark_203_from_points_uses_inswapper128():
    """FaceLandmark203 with 5-pt from_points=True must warp with inswapper128 (not
    arcface128) so the chin is not clipped at the bottom of the 224x224 crop."""
    from app.processors.face_landmark_detectors import FaceLandmarkDetectors

    mp = SimpleNamespace(device="cpu", device_type="cpu")
    det = FaceLandmarkDetectors(cast(Any, mp), cast(Any, MagicMock()))
    seen_modes: list[str] = []

    orig_warp5 = faceutil.warp_face_by_face_landmark_5

    def _spy_warp5(*args, **kwargs):
        seen_modes.append(str(kwargs.get("mode")))
        return orig_warp5(*args, **kwargs)

    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    kps5 = _sample_kps_5()
    bbox = np.array([100.0, 100.0, 412.0, 412.0], dtype=np.float32)

    with (
        patch.object(faceutil, "warp_face_by_face_landmark_5", side_effect=_spy_warp5),
        patch.object(
            det,
            "_run_onnx_binding",
            return_value=[
                np.zeros((1,), dtype=np.float32),
                np.zeros((1,), dtype=np.float32),
                np.full((1, 406), 0.5, dtype=np.float32),
            ],
        ),
    ):
        det.detect_face_landmark_203(img, bbox, kps5, from_points=True)

    assert seen_modes == ["inswapper128"]


def test_recast_triggers_restorer_redetect_reference():
    """HIGH-2: PerformRecast warps eyes/eyelids/brows/lips/jaw, so swap_core MUST set
    geometry_modified=True / geometry_version+=1 and trigger redetect_reference=True."""
    img = torch.full((3, 512, 512), 120, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(img)
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker.function_worker.apply_facerestorer.side_effect = lambda s, *_a, **_kw: (
        s.clone()
    )
    recast_kwargs: list[dict] = []

    def _fake_recast(orig, sw, params, ctrl, **kwargs):
        recast_kwargs.append(dict(kwargs))
        return sw.clone()

    worker.function_worker.apply_perform_recast.side_effect = _fake_recast

    params = _default_swapper_params(
        FaceExpressionEnableBothToggle=True,
        FaceExpressionModeSelection="Recast",
        FaceExpressionBeforeTypeSelection="Beginning",
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Reference",
        FaceRestorerTypeSelection="OSDFace",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
    )
    t_e = np.ones(512, dtype=np.float32)

    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=t_e,
        t_e=t_e,
        parameters=params,
        control={"DetectorScoreSlider": 50},
        is_perspective_crop=True,
    )

    assert len(recast_kwargs) == 1
    assert recast_kwargs[0].get("target_kps") is not None
    assert (
        worker.function_worker.apply_facerestorer.call_args.kwargs.get(
            "redetect_reference"
        )
        is True
    )


def test_requires_203_does_not_overwrite_kps5_when_landmark_toggle_off():
    """When LandmarkDetectToggle=False (or DetectFromPointsToggle=False), auxiliary
    requires_203 extraction must NOT overwrite RetinaFace's 5-point kpss_5."""
    orig_kps5 = _sample_kps_5()
    shifted_203_5 = orig_kps5 + np.array([[4.0, -3.0]], dtype=np.float32)
    lmk203 = np.tile(np.array([[256.0, 256.0]], dtype=np.float32), (203, 1))
    bboxes = np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32)
    kpss_5_arr = orig_kps5.reshape(1, 5, 2).copy()

    class _StopAfterDetect(Exception):
        pass

    fw = SimpleNamespace(
        local_control_state_from_feeder={"swap_enabled": True, "edit_enabled": False},
        main_window=SimpleNamespace(
            swapfacesButton=SimpleNamespace(isChecked=lambda: True),
            editFacesButton=SimpleNamespace(isChecked=lambda: False),
            target_faces={"t1": object()},
            default_parameters=SimpleNamespace(data={}),
        ),
        video_processor=SimpleNamespace(state_lock=threading.Lock()),
        lock=threading.Lock(),
        parameters={"t1": {"FaceExpressionEnableBothToggle": True}},
        is_single_frame=True,
        precomputed_bboxes=None,
        _MIN_FACE_PIXELS=16,
        is_view_face_compare=False,
        is_view_face_mask=False,
        function_worker=MagicMock(),
    )
    fw.function_worker.run_detect.return_value = (
        bboxes,
        kpss_5_arr,
        kpss_5_arr.copy(),
    )
    fw.function_worker.run_detect_landmark.return_value = (shifted_203_5, lmk203, [])
    fw.function_worker.run_recognize_direct.side_effect = _StopAfterDetect()

    proc = StandardProcessor(cast(Any, fw))
    orig_img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    control = {
        "ManualRotationEnableToggle": False,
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
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "SimilarityTypeSelection": "Opal",
    }

    with pytest.raises(_StopAfterDetect):
        proc.process_standard_frame(orig_img, control, threading.Event())

    # 203 landmarks ran for expression restorer, but kpss_5 stayed RetinaFace's original
    fw.function_worker.run_detect_landmark.assert_called_once()
    assert np.allclose(kpss_5_arr[0], orig_kps5)


def test_face_restorer_auto_masks_sharpness_by_swap_mask():
    """face_restorer_auto must compute sharpness strictly inside swap_mask so sharp
    unmasked background/hair does not push scalar alpha upward on a smooth face."""
    pipeline, _ = _make_pipeline_and_worker(
        torch.full((3, 512, 512), 140, dtype=torch.uint8)
    )

    # Centered face mask (256x256 interior of 512x512)
    swap_mask = torch.zeros((1, 512, 512), dtype=torch.float32)
    swap_mask[:, 128:384, 128:384] = 1.0

    yy = torch.arange(512).view(512, 1)
    xx = torch.arange(512).view(1, 512)
    checker = (((yy + xx) % 2).float() * 180.0 + 30.0).expand(3, 512, 512)

    # Original target frame: smooth skin INSIDE mask, high-contrast hair/background OUTSIDE
    orig_face = checker.clone()
    orig_face[:, 128:384, 128:384] = 140.0

    # Unrestored swap: smooth everywhere
    swap_orig = torch.full((3, 512, 512), 140.0, dtype=torch.float32)
    # Restored swap: sharp inside the face, smooth outside
    swap_restored = swap_orig.clone()
    swap_restored[:, 140:372, 140:372] = checker[:, 140:372, 140:372]

    # With swap_mask: target interior is smooth -> auto-restorer picks near-0 alpha
    alpha_masked, _ = pipeline.face_restorer_auto(
        orig_face,
        swap_orig,
        swap_restored,
        1.0,
        0.0,
        1.0,
        False,
        swap_mask,
    )
    # Without swap_mask (None): outer checkerboard inflates target sharpness -> much higher alpha
    alpha_unmasked, _ = pipeline.face_restorer_auto(
        orig_face,
        swap_orig,
        swap_restored,
        1.0,
        0.0,
        1.0,
        False,
        None,
    )
    assert alpha_masked < 0.15
    assert alpha_unmasked > alpha_masked + 0.4


def test_gpu_step3_203_does_not_reuse_step2_when_from_points_false():
    """When LandmarkDetectToggle=True, LandmarkDetectModelSelection='203',
    DetectFromPointsToggle=False, and requires_203=True, GPU Step 3 must NOT reuse
    Step 2's from_points=True 203 landmarks and must fall through to bbox-mode 203."""
    orig_kps5 = _sample_kps_5()
    lmk203_pts = np.full((203, 2), 200.0, dtype=np.float32)
    lmk203_bbox = np.full((203, 2), 260.0, dtype=np.float32)
    bboxes = np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32)
    kpss_5_arr = orig_kps5.reshape(1, 5, 2).copy()

    class _StopAfterDetect(Exception):
        pass

    seen_lm_calls: list[dict] = []

    def _fake_lm(img, bbox, kps5, **kwargs):
        seen_lm_calls.append(dict(kwargs))
        if kwargs.get("from_points"):
            return orig_kps5.copy(), lmk203_pts.copy(), [0.9]
        return orig_kps5.copy(), lmk203_bbox.copy(), [0.9]

    fw = SimpleNamespace(
        local_control_state_from_feeder={"swap_enabled": True, "edit_enabled": False},
        main_window=SimpleNamespace(
            swapfacesButton=SimpleNamespace(isChecked=lambda: True),
            editFacesButton=SimpleNamespace(isChecked=lambda: False),
            target_faces={"t1": object()},
            default_parameters=SimpleNamespace(data={}),
        ),
        video_processor=SimpleNamespace(state_lock=threading.Lock()),
        lock=threading.Lock(),
        parameters={"t1": {"FaceExpressionEnableBothToggle": True}},
        is_single_frame=True,
        precomputed_bboxes=None,
        _MIN_FACE_PIXELS=16,
        is_view_face_compare=False,
        is_view_face_mask=False,
        function_worker=MagicMock(),
    )
    # Step 1 returns no dense landmarks -> has_valid_dense_kpss=False
    fw.function_worker.run_detect.return_value = (
        bboxes,
        kpss_5_arr,
        np.empty((0,), dtype=np.float32),
    )
    fw.function_worker.run_detect_landmark.side_effect = _fake_lm
    fw.function_worker.run_recognize_direct.side_effect = _StopAfterDetect()

    proc = StandardProcessor(cast(Any, fw))
    orig_img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    control = {
        "ManualRotationEnableToggle": False,
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "MaxFacesToDetectSlider": 5,
        "LandmarkDetectToggle": True,
        "LandmarkDetectModelSelection": "203",
        "DetectFromPointsToggle": False,
        "LandmarkDetectScoreSlider": 50,
        "LandmarkMeanEyesToggle": False,
        "AutoRotationToggle": False,
        "ShowAllDetectedFacesBBoxToggle": False,
        "ShowByteTrackBBoxToggle": False,
        "RecognitionModelSelection": "Inswapper128ArcFace",
        "SimilarityTypeSelection": "Opal",
    }

    with pytest.raises(_StopAfterDetect):
        proc.process_standard_frame(orig_img, control, threading.Event())

    # Step 2 ran 203 with from_points=True, then Step 3 fell through to from_points=False
    assert len(seen_lm_calls) == 2
    assert seen_lm_calls[0]["from_points"] is True
    assert seen_lm_calls[1]["from_points"] is False


def test_face_restorer_auto_erodes_mask_and_handles_mismatched_shapes():
    """face_restorer_auto erodes swap_mask by 1 px so outside-mask edges adjacent to
    the mask boundary never leak into sharpness, and aligns mismatched orig/swap sizes."""
    pipeline, _ = _make_pipeline_and_worker(
        torch.full((3, 512, 512), 140, dtype=torch.uint8)
    )

    # Small interior mask (32x32 inside 64x64) where boundary pixels are 1 px from high contrast
    swap_mask = torch.zeros((1, 64, 64), dtype=torch.float32)
    swap_mask[:, 16:48, 16:48] = 1.0

    # Place a sharp 255/0 wall immediately outside the mask boundary (row/col 15 and 48)
    orig_face = torch.full((3, 64, 64), 140.0, dtype=torch.float32)
    orig_face[:, :16, :] = 255.0
    orig_face[:, 48:, :] = 0.0
    orig_face[:, :, :16] = 255.0
    orig_face[:, :, 48:] = 0.0

    swap_orig = torch.full((3, 64, 64), 140.0, dtype=torch.float32)
    yy = torch.arange(64).view(64, 1)
    xx = torch.arange(64).view(1, 64)
    checker = (((yy + xx) % 2).float() * 140.0 + 70.0).expand(3, 64, 64)
    swap_restored = swap_orig.clone()
    swap_restored[:, 18:46, 18:46] = checker[:, 18:46, 18:46]

    alpha_val, _ = pipeline.face_restorer_auto(
        orig_face, swap_orig, swap_restored, 1.0, 0.0, 1.0, False, swap_mask
    )
    # With 1-px erosion, the 140->255/0 boundary wall does NOT inflate orig_face sharpness
    assert alpha_val < 0.15

    # Mismatched resolutions: orig_face 512x512 vs swap_orig/swap 256x256
    orig_512 = torch.full((3, 512, 512), 140.0, dtype=torch.float32)
    orig_512[:, :100, :] = 255.0
    swap_256 = torch.full((3, 256, 256), 140.0, dtype=torch.float32)
    mask_512 = torch.zeros((1, 512, 512), dtype=torch.float32)
    mask_512[:, 128:384, 128:384] = 1.0
    alpha_mm, blur_mm = pipeline.face_restorer_auto(
        orig_512, swap_256, swap_256, 1.0, 0.0, 1.0, False, mask_512
    )
    assert isinstance(alpha_mm, float) and 0.0 <= alpha_mm <= 1.0
    assert blur_mm == 0


def test_denoiser_blend_dst_profile_fallback_and_geometry_redetect():
    """_apply_denoiser_pass falls back from foreshortened profile src1 to frontal
    template, and swap_core re-detects 5-pt landmarks for denoiser after FaceEditor."""
    from app.processors.models_data import FFHQ_KPS

    orig_512 = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512)
    worker.models_processor.FFHQ_kps = FFHQ_KPS.copy()
    worker.get_face_similarity_tform = FrameWorker.get_face_similarity_tform.__get__(
        worker, FrameWorker
    )
    worker.get_swapper_canonical_template = (
        FrameWorker.get_swapper_canonical_template.__get__(worker, FrameWorker)
    )
    worker.INSWAPPER_TEMPLATE_MODELS = FrameWorker.INSWAPPER_TEMPLATE_MODELS
    worker.GHOSTFACE_MODELS = FrameWorker.GHOSTFACE_MODELS

    captured_denoiser_dsts: list[np.ndarray | None] = []

    def _capture_denoiser(img_in, **kwargs):
        captured_denoiser_dsts.append(kwargs.get("blend_dst"))
        return img_in

    worker.function_worker.apply_denoiser_unet.side_effect = _capture_denoiser

    # 1. Direct _apply_denoiser_pass with profile src1 + frontal src3 fallback -> uses src3
    gh_src1 = faceutil.src1.copy() * (512.0 / 112.0)
    gh_src3 = faceutil.src3.copy() * (512.0 / 112.0)
    pipeline._apply_denoiser_pass(
        orig_512,
        {"UseReferenceExclusivePathToggle": False},
        "Before",
        None,
        blend_dst=gh_src1,
        fallback_blend_dst=gh_src3,
    )
    assert len(captured_denoiser_dsts) == 1
    assert captured_denoiser_dsts[0] is not None
    assert np.allclose(captured_denoiser_dsts[0], gh_src3, atol=1e-4)

    # 2. swap_core with FaceEditor (Beginning) + Before denoiser -> re-detects kps_5 once
    captured_denoiser_dsts.clear()
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker.function_worker.swap_edit_face_core.side_effect = lambda s, *_a, **_kw: s
    shifted_kps = FFHQ_KPS.copy() + np.array([[6.0, -4.0]], dtype=np.float32)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
        np.array([shifted_kps], dtype=np.float32),
        None,
    )
    worker.local_control_state_from_feeder = {
        "swap_enabled": True,
        "edit_enabled": True,
    }

    params = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceEditorEnableToggle=True,
        FaceEditorBeforeTypeSelection="Beginning",
        FaceRestorerEnableToggle=False,
        FaceRestorerEnable2Toggle=False,
    )
    ctrl = {
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "DenoiserUNetEnableBeforeRestorersToggle": True,
        "DenoiserAfterFirstRestorerToggle": True,
        "UseReferenceExclusivePathToggle": False,
    }
    pipeline.swap_core(
        orig_512,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control=ctrl,
        is_perspective_crop=True,
    )
    # Two denoiser passes ran with no geometry edit between them -> run_detect called once
    assert worker.function_worker.run_detect.call_count == 1
    assert len(captured_denoiser_dsts) == 2
    assert captured_denoiser_dsts[0] is not None
    assert np.allclose(captured_denoiser_dsts[0], shifted_kps, atol=1e-4)
    assert captured_denoiser_dsts[1] is not None
    assert np.allclose(captured_denoiser_dsts[1], shifted_kps, atol=1e-4)

    # 3. Non-512 swap crop (e.g. 384x384 with FaceShaping Beginning): re-detected
    #    landmarks in 384 space are rescaled accurately to 512x512 coordinates.
    captured_denoiser_dsts.clear()
    worker.function_worker.run_detect.reset_mock()
    swap_384 = torch.full((3, 384, 384), 128.0, dtype=torch.float32)
    cast(Any, pipeline).get_swapped_and_prev_face = MagicMock(
        side_effect=lambda inp, *_a, **_kw: (
            swap_384.clone(),
            (inp.float() / 255.0).permute(1, 2, 0),
        )
    )
    cast(Any, pipeline).get_dynamic_side_mask = MagicMock(
        return_value=torch.ones((1, 384, 384), dtype=torch.float32)
    )
    worker.function_worker.apply_face_shaping_gpu.side_effect = lambda s, *_a, **_kw: s
    shifted_kps_384 = (shifted_kps + 0.5) * (384.0 / 512.0) - 0.5
    worker.function_worker.run_detect.return_value = (
        np.array([[75.0, 75.0, 309.0, 309.0]], dtype=np.float32),
        np.array([shifted_kps_384], dtype=np.float32),
        None,
    )
    params_384 = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceEditorEnableToggle=False,
        FaceShapingEnableToggle=True,
        FaceShapingPreSwapToggle=False,
        FaceEditorBeforeTypeSelection="Beginning",
        FaceRestorerEnableToggle=False,
        FaceRestorerEnable2Toggle=False,
    )
    pipeline.swap_core(
        orig_512,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_384,
        control=ctrl,
        is_perspective_crop=True,
    )
    assert worker.function_worker.run_detect.call_count == 1
    assert worker.function_worker.run_detect.call_args.args[0].shape == (3, 384, 384)
    assert len(captured_denoiser_dsts) == 2
    assert captured_denoiser_dsts[0] is not None
    assert np.allclose(captured_denoiser_dsts[0], shifted_kps, atol=1e-3)
    assert captured_denoiser_dsts[1] is not None
    assert np.allclose(captured_denoiser_dsts[1], shifted_kps, atol=1e-3)


def test_frame_edits_uses_target_kps_from_points_first_with_bbox_fallback():
    """apply_face_expression_restorer and swap_edit_face_core try from_points=True
    with target_kps first and fall back cleanly to from_points=False when empty."""
    from app.processors.frame_edits import FrameEdits

    mp = SimpleNamespace(device="cpu", device_type="cpu")
    worker = MagicMock()
    # Non-degenerate 203-point face layout across [160..350, 160..350]
    angles = np.linspace(0.0, 2.0 * np.pi, 203, endpoint=False, dtype=np.float32)
    lmk203 = np.stack(
        [256.0 + 90.0 * np.cos(angles), 256.0 + 95.0 * np.sin(angles)], axis=-1
    ).astype(np.float32)
    kps5 = _sample_kps_5()

    # Make first call (from_points=True) return empty, second call (from_points=False) succeed.
    seen_calls: list[dict] = []

    def _fake_lmk(img, bbox, det_kpss, **kwargs):
        seen_calls.append(
            {"from_points": kwargs.get("from_points"), "det_kpss": det_kpss}
        )
        if kwargs.get("from_points"):
            return [], [], []
        return kps5, lmk203, []

    worker.run_detect_landmark.side_effect = _fake_lmk
    worker.lp_motion_extractor.return_value = {
        "pitch": torch.zeros((1, 1)),
        "yaw": torch.zeros((1, 1)),
        "roll": torch.zeros((1, 1)),
        "t": torch.zeros((1, 3)),
        "exp": torch.zeros((1, 21, 3)),
        "scale": torch.ones((1, 1)),
        "kp": torch.zeros((1, 21, 3)),
    }
    worker.lp_appearance_feature_extractor.return_value = torch.zeros(
        (1, 32, 16, 64, 64)
    )
    worker.lp_stitching.return_value = torch.zeros((1, 21, 3))
    worker.lp_warp_decode.return_value = torch.zeros((1, 3, 512, 512))

    edits = FrameEdits(cast(Any, mp), cast(Any, worker))
    img = torch.full((3, 512, 512), 120, dtype=torch.uint8)

    class _StopAfterDetect(Exception):
        pass

    params = {
        "FaceEditorEnableToggle": True,
        "FaceEditorCropScaleDecimalSlider": 2.3,
        "FaceEditorVYRatioDecimalSlider": -0.125,
        "FaceEditorTypeSelection": "Human-Face",
        "FaceExpressionModeSelection": "Simple",
        "FaceExpressionCropScaleBothDecimalSlider": 2.3,
        "FaceExpressionVYRatioBothDecimalSlider": -0.125,
        "FaceExpressionMicroExpressionBoostDecimalSlider": 0.5,
    }
    worker.lp_motion_extractor.side_effect = _StopAfterDetect()
    with pytest.raises(_StopAfterDetect):
        edits.swap_edit_face_core(
            img, img, params, {"LandmarkMeanEyesToggle": False}, target_kps=kps5
        )
    assert [c["from_points"] for c in seen_calls] == [True, False]
    assert np.allclose(seen_calls[0]["det_kpss"], kps5)

    # Also verify apply_face_expression_restorer tries from_points=True first with bbox fallback
    seen_calls.clear()
    worker.lp_motion_extractor.side_effect = [
        {
            "pitch": torch.zeros((1, 1)),
            "yaw": torch.zeros((1, 1)),
            "roll": torch.zeros((1, 1)),
            "t": torch.zeros((1, 3)),
            "exp": torch.zeros((1, 21, 3)),
            "scale": torch.ones((1, 1)),
            "kp": torch.zeros((1, 21, 3)),
        },
        _StopAfterDetect(),
    ]
    with pytest.raises(_StopAfterDetect):
        edits.apply_face_expression_restorer(
            img,
            img,
            params,
            {"LandmarkMeanEyesToggle": False},
            driving_kps=lmk203,
            target_kps=kps5,
        )
    assert [c["from_points"] for c in seen_calls] == [True, False]
    assert np.allclose(seen_calls[0]["det_kpss"], kps5)


def test_shared_geometry_version_redetect_cache_across_denoiser_and_restorers():
    """After a geometry edit, Denoiser + Restorer 1 (2 passes) + Restorer 2 (2 passes)
    share ONE geometry_version-keyed 5-pt run_detect call."""
    from app.processors.models_data import FFHQ_KPS

    orig_512 = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512)
    worker.models_processor.FFHQ_kps = FFHQ_KPS.copy()
    worker.local_control_state_from_feeder = {"edit_enabled": True}
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    cast(Any, pipeline)._apply_denoiser_pass = MagicMock(
        side_effect=lambda sw, *_a, **_kw: sw
    )
    worker.function_worker.apply_face_shaping_gpu.side_effect = lambda sw, *_a, **_kw: (
        sw
    )
    shifted_kps = _sample_kps_5() + np.array([[6.0, -4.0]], dtype=np.float32)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
        np.array([shifted_kps], dtype=np.float32),
        None,
    )

    restorer_calls: list[dict] = []

    def _spy_restorer(sw, *args, **kwargs):
        restorer_calls.append(dict(kwargs))
        # Verify cached_redetected_kps skips run_detect inside FaceRestorers
        if (
            kwargs.get("redetect_reference")
            and kwargs.get("cached_redetected_kps") is None
        ):
            worker.function_worker.run_detect(sw)
        return sw.clone()

    worker.function_worker.apply_facerestorer.side_effect = _spy_restorer

    params = _default_swapper_params(
        FaceShapingEnableToggle=True,
        FaceShapingPreSwapToggle=False,
        FaceEditorBeforeTypeSelection="Beginning",
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Reference",
        FaceRestorerTypeSelection="GFPGAN-v1.4",
        FaceRestorerPassSlider=2,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
        FaceRestorerEnable2Toggle=True,
        FaceRestorerEnable2EndToggle=False,
        FaceRestorerDetType2Selection="Reference",
        FaceRestorerType2Selection="GFPGAN-v1.4",
        FaceRestorerPass2Slider=2,
        FaceRestorerAutoEnable2Toggle=False,
        FaceRestorerBlend2Slider=100,
        FaceFidelityWeight2DecimalSlider=0.5,
    )
    ctrl = {
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "DenoiserUNetEnableBeforeRestorersToggle": True,
        "DenoiserAfterFirstRestorerToggle": True,
        "DenoiserAfterRestorersToggle": True,
    }
    pipeline.swap_core(
        orig_512,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control=ctrl,
        is_perspective_crop=True,
    )
    # 3 Denoiser passes + 2 Restorer 1 passes + 2 Restorer 2 passes => STILL only 1 run_detect!
    assert worker.function_worker.apply_face_shaping_gpu.call_count == 1
    assert worker.function_worker.run_detect.call_count == 1
    assert len(restorer_calls) == 4
    assert all(c.get("redetect_reference") is True for c in restorer_calls)
    assert all(
        np.allclose(c.get("cached_redetected_kps"), shifted_kps) for c in restorer_calls
    )


def test_raw_kps5_anchors_yaw_and_restore_eyes_under_landmark_position_adj():
    """swap_core uses unadjusted raw_kps_5 for calc_face_yaw_pitch and RestoreEyes."""
    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(img)
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    seen_yaw_kps: list[np.ndarray] = []
    orig_calc_yaw = faceutil.calc_face_yaw_pitch

    def _spy_yaw(k5):
        seen_yaw_kps.append(np.asarray(k5, dtype=np.float32).copy())
        return orig_calc_yaw(k5)

    seen_restore_eyes_kps: list[np.ndarray] = []

    def _spy_restore_eyes(orig_m, swap_m, dst_kps5, *_a, **_kw):
        seen_restore_eyes_kps.append(np.asarray(dst_kps5, dtype=np.float32).copy())
        return swap_m

    worker.function_worker.restore_eyes.side_effect = _spy_restore_eyes

    raw_kps = _sample_kps_5()
    adjusted_kps = raw_kps.copy()
    adjusted_kps[0, 0] += 18.0  # simulated user eye offset

    params = _default_swapper_params(
        RestoreEyesEnableToggle=True,
        RestoreEyesBlendAmountSlider=50,
        RestoreEyesFeatherBlendSlider=5,
        RestoreEyesSizeFactorDecimalSlider=3.0,
        RestoreXEyesRadiusFactorDecimalSlider=1.0,
        RestoreYEyesRadiusFactorDecimalSlider=1.0,
        RestoreXEyesOffsetSlider=0,
        RestoreYEyesOffsetSlider=0,
        RestoreEyesSpacingOffsetSlider=0,
    )
    with patch.object(faceutil, "calc_face_yaw_pitch", side_effect=_spy_yaw):
        pipeline.swap_core(
            img,
            adjusted_kps,
            s_e=np.ones(512, dtype=np.float32),
            t_e=np.ones(512, dtype=np.float32),
            parameters=params,
            control={"DetectorScoreSlider": 50},
            raw_kps_5=raw_kps,
        )

    assert len(seen_yaw_kps) == 1
    assert np.allclose(seen_yaw_kps[0], raw_kps)
    assert len(seen_restore_eyes_kps) == 1
    # Must reflect raw_kps transformed by tform_original (not shifted adjusted_kps)
    tform_adj = worker.get_face_similarity_tform(
        params["SwapModelSelection"], adjusted_kps
    )
    expected_dst = (
        np.hstack([raw_kps, np.ones((5, 1), dtype=np.float32)]) @ tform_adj.params[:2].T
    )
    assert np.allclose(seen_restore_eyes_kps[0], expected_dst, atol=1e-4)


def test_kps_203_fallback_and_negative_cache_skips_repeat_detect():
    """swap_core restores len(kps)==203 fallback for driving_kps when kps_203=None,
    and after a geometry edit when _resolve_post_edit_kps_5 returns None, negative
    cache passes redetect_attempted=True so FaceRestorers never retries run_detect."""
    orig_512 = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512)
    worker.local_control_state_from_feeder = {"edit_enabled": True}
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker.function_worker.apply_face_expression_restorer.side_effect = (
        lambda _orig, sw, *_a, **_kw: sw
    )
    # Simulate detection returning no face (negative cache case)
    worker.function_worker.run_detect.return_value = (
        np.empty((0, 4), dtype=np.float32),
        np.empty((0, 5, 2), dtype=np.float32),
        None,
    )
    restorer_kwargs: list[dict] = []

    def _spy_restorer(sw, *args, **kwargs):
        restorer_kwargs.append(dict(kwargs))
        return sw.clone()

    worker.function_worker.apply_facerestorer.side_effect = _spy_restorer

    params = _default_swapper_params(
        FaceExpressionEnableBothToggle=True,
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceExpressionModeSelection="Simple",
        FaceExpressionBeforeTypeSelection="Beginning",
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Reference",
        FaceRestorerTypeSelection="GFPGAN-v1.4",
        FaceRestorerPassSlider=2,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
        FaceRestorerEnable2Toggle=True,
        FaceRestorerEnable2EndToggle=False,
        FaceRestorerDetType2Selection="Reference",
        FaceRestorerType2Selection="GFPGAN-v1.4",
        FaceRestorerPass2Slider=2,
        FaceRestorerAutoEnable2Toggle=False,
        FaceRestorerBlend2Slider=100,
        FaceFidelityWeight2DecimalSlider=0.5,
    )
    ctrl = {"DetectorModelSelection": "RetinaFace", "DetectorScoreSlider": 50}
    kps_203_primary = np.full((203, 2), 200.0, dtype=np.float32)

    pipeline.swap_core(
        orig_512,
        _sample_kps_5(),
        kps=kps_203_primary,
        kps_203=None,
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control=ctrl,
        is_perspective_crop=True,
    )
    # 1. LivePortrait Expression ran and received driving_kps from len(kps)==203 fallback!
    assert worker.function_worker.apply_face_expression_restorer.call_count == 1
    expr_kw = worker.function_worker.apply_face_expression_restorer.call_args.kwargs
    assert expr_kw.get("driving_kps") is not None
    assert expr_kw["driving_kps"].shape == (203, 2)
    # 2. Expression marked geometry_modified=True -> _resolve_post_edit_kps_5 ran ONCE
    assert worker.function_worker.run_detect.call_count == 1
    # 3. Negative cache: all 4 restorer calls preserve redetect_reference=True AND set redetect_attempted=True
    assert len(restorer_kwargs) == 4
    assert all(
        k.get("redetect_reference") is True and k.get("redetect_attempted") is True
        for k in restorer_kwargs
    )

    # 4. Verify FaceRestorers.apply_facerestorer honors redetect_attempted=True (0 extra run_detect calls)
    from app.processors.face_restorers import FaceRestorers
    from app.processors.models_data import FFHQ_KPS

    fr = FaceRestorers.__new__(FaceRestorers)
    fr.models_processor = SimpleNamespace(
        device=torch.device("cpu"),
        arcface_dst=np.zeros((5, 2), dtype=np.float32),
        FFHQ_kps=FFHQ_KPS.copy(),
        main_window=SimpleNamespace(control={"DetectorModelSelection": "RetinaFace"}),
    )
    fr.function_worker = MagicMock()
    fr.model_map = {"GFPGAN-v1.4": "GFPGANv14"}
    fr._set_active_model = lambda *_a, **_kw: None
    fr.run_GFPGAN = lambda *_a, **_kw: True  # type: ignore[method-assign]
    fr.apply_facerestorer(
        orig_512.float(),
        "Reference",
        "GFPGAN-v1.4",
        100.0,
        0.5,
        50.0,
        target_kps=_sample_kps_5(),
        redetect_reference=True,
        cached_redetected_kps=None,
        redetect_attempted=True,
    )
    assert fr.function_worker.run_detect.call_count == 0


def test_collect_nearby_neighbor_kps5_includes_unmatched_partner_without_duplicates():
    from app.processors.workers.frame_worker_standard import StandardProcessor

    k5_a = _sample_kps_5()
    k5_b = k5_a + np.array([[60.0, 0.0]], dtype=np.float32)
    fface_a = {
        "bbox": np.array([100.0, 100.0, 260.0, 260.0], dtype=np.float32),
        "kps_5": k5_a,
        "raw_kps_5_for_neighbors": k5_a.copy(),
    }
    extra_bboxes = np.array(
        [
            [100.0, 100.0, 260.0, 260.0],  # self (must skip)
            [160.0, 100.0, 320.0, 260.0],  # unmatched embracing partner (must include)
            [600.0, 600.0, 720.0, 720.0],  # distant bystander (must skip)
        ],
        dtype=np.float32,
    )
    extra_kpss = np.stack([k5_a, k5_b, k5_a + 400.0], axis=0)
    neighbors = StandardProcessor._collect_nearby_neighbor_kps5(
        fface_a,
        [fface_a],
        shift_xy=(-10.0, -5.0),
        extra_all_bboxes=extra_bboxes,
        extra_all_kpss_5=extra_kpss,
    )
    assert len(neighbors) == 1
    assert np.allclose(neighbors[0], k5_b + np.array([[-10.0, -5.0]], dtype=np.float32))


def test_perform_recast_increments_geometry_version_and_iris_runs_post_swap():
    """HIGH-1 & HIGH-2: PerformRecast marks geometry_modified/geometry_version so
    downstream Reference restorer re-detects, and IrisColor never passes stale pre-swap
    target 478 landmarks into iris_color.apply()."""
    from unittest.mock import patch

    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(img)
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    worker.function_worker.apply_perform_recast = MagicMock(
        side_effect=lambda _drv, sw, *_a, **_kw: sw.clone()
    )
    shifted_kps = _sample_kps_5() + np.array([[5.0, -3.0]], dtype=np.float32)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
        np.array([shifted_kps], dtype=np.float32),
        None,
    )
    restorer_calls: list[dict] = []
    worker.function_worker.apply_facerestorer.side_effect = lambda sw, *a, **kw: (
        restorer_calls.append(dict(kw)),
        sw.clone(),
    )[1]

    iris_calls: list[dict] = []

    def _fake_iris_apply(rgb, params, w, **kw):
        iris_calls.append(dict(kw))
        return rgb

    params = _default_swapper_params(
        FaceExpressionEnableBothToggle=True,
        FaceExpressionModeSelection="Recast",
        FaceExpressionBeforeTypeSelection="Beginning",
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Reference",
        FaceRestorerTypeSelection="GFPGAN-v1.4",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
        IrisColorEnableToggle=True,
    )
    ctrl = {
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
    }
    pre_swap_478 = np.full((478, 2), 200.0, dtype=np.float32)
    with patch("app.processors.iris_color.apply", side_effect=_fake_iris_apply):
        pipeline.swap_core(
            img,
            _sample_kps_5(),
            kps=pre_swap_478,
            s_e=np.ones(512, dtype=np.float32),
            t_e=np.ones(512, dtype=np.float32),
            parameters=params,
            control=ctrl,
            is_perspective_crop=True,
        )

    assert worker.function_worker.apply_perform_recast.call_count == 1
    assert len(restorer_calls) == 1
    assert restorer_calls[0].get("redetect_reference") is True
    assert np.allclose(restorer_calls[0].get("cached_redetected_kps"), shifted_kps)
    # HIGH-1: IrisColor must run post-swap without pre-swap kps_478_crop shortcut
    assert len(iris_calls) == 1
    assert iris_calls[0].get("kps_478_crop") is None


def test_collect_nearby_neighbor_kps5_deduplicates_shifted_4k_neighbor_by_bbox_iou():
    """M10a: extra_all_bboxes matching an already-collected neighbor by bbox IoU >= 0.70
    must be deduplicated even when refined/smoothed centroid shifted by >5 px."""
    from app.processors.workers.frame_worker_standard import StandardProcessor

    k5_a = _sample_kps_5()
    k5_b_refined = k5_a + np.array([[220.0, 0.0]], dtype=np.float32)
    # Coarse Step 1 centroid shifted by 12 px on a large 300px 4K face
    k5_b_coarse = k5_b_refined + np.array([[12.0, -8.0]], dtype=np.float32)
    fface_a = {
        "bbox": np.array([50.0, 50.0, 350.0, 350.0], dtype=np.float32),
        "kps_5": k5_a,
        "raw_kps_5_for_neighbors": k5_a.copy(),
    }
    fface_b = {
        "bbox": np.array([270.0, 50.0, 570.0, 350.0], dtype=np.float32),
        "kps_5": k5_b_refined,
        "raw_kps_5_for_neighbors": k5_b_refined.copy(),
    }
    extra_bboxes = np.array(
        [
            [50.0, 50.0, 350.0, 350.0],
            [
                274.0,
                52.0,
                572.0,
                352.0,
            ],  # same face B (IoU > 0.95), shifted >5px centroid
        ],
        dtype=np.float32,
    )
    extra_kpss = np.stack([k5_a, k5_b_coarse], axis=0)
    neighbors = StandardProcessor._collect_nearby_neighbor_kps5(
        fface_a,
        [fface_a, fface_b],
        extra_all_bboxes=extra_bboxes,
        extra_all_kpss_5=extra_kpss,
    )
    assert len(neighbors) == 1
    assert np.allclose(neighbors[0], k5_b_refined)


def test_recast_with_denoiser_and_original_restorer_skips_retinaface_redetect():
    """PerformRecast preserves head pose/scale/translation, so DenoiserAfterFirst +
    Original restorer must NOT trigger per-frame run_detect; adding FaceShaping still does."""
    from app.processors.models_data import FFHQ_KPS

    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(img)
    worker.models_processor.FFHQ_kps = FFHQ_KPS.copy()
    worker.local_control_state_from_feeder = {"edit_enabled": True}
    cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=lambda original_faces, *_a, **_kw: (
            original_faces[0],
            None,
            4,
            torch.zeros((1, 512)),
        )
    )
    cast(Any, pipeline)._apply_denoiser_pass = MagicMock(
        side_effect=lambda sw, *_a, **_kw: sw
    )
    worker.function_worker.apply_facerestorer.side_effect = lambda sw, *_a, **_kw: (
        sw.clone()
    )
    worker.function_worker.apply_perform_recast = MagicMock(
        side_effect=lambda _drv, sw, *_a, **_kw: sw.clone()
    )
    worker.function_worker.apply_face_shaping_gpu.side_effect = (
        lambda sw, *_a, **_kw: sw
    )
    shifted_kps = _sample_kps_5() + np.array([[5.0, -3.0]], dtype=np.float32)
    worker.function_worker.run_detect.return_value = (
        np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
        np.array([shifted_kps], dtype=np.float32),
        None,
    )

    params = _default_swapper_params(
        FaceExpressionEnableBothToggle=True,
        FaceExpressionModeSelection="Recast",
        FaceExpressionBeforeTypeSelection="After First Restorer",
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Original",
        FaceRestorerTypeSelection="OSDFace",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
    )
    ctrl = {
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "DenoiserUNetEnableBeforeRestorersToggle": True,
        "DenoiserAfterFirstRestorerToggle": True,
    }
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control=ctrl,
        is_perspective_crop=True,
    )
    assert worker.function_worker.apply_perform_recast.call_count == 1
    assert cast(Any, pipeline)._apply_denoiser_pass.call_count == 2
    assert worker.function_worker.run_detect.call_count == 0

    # Adding a global geometry edit (FaceShaping) MUST still re-detect once for Denoiser
    params_shaped = dict(params)
    params_shaped["FaceShapingEnableToggle"] = True
    params_shaped["FaceShapingPreSwapToggle"] = False
    params_shaped["FaceEditorBeforeTypeSelection"] = "After First Restorer"
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_shaped,
        control=ctrl,
        is_perspective_crop=True,
    )
    assert worker.function_worker.run_detect.call_count == 1


def test_recast_reference_restorer_liveportrait_and_preswap_shaping_kps():
    """Verify:
    1. Recast + Reference restorer still re-detects once (include_recast=True).
    2. LivePortrait (non-Recast) + Denoiser + Original restorer still re-detects once.
    3. Pre-Swap Shaping + Recast + FaceEditor re-detects once for Pre-Swap Shaping,
       skips redundant Denoiser re-detect after Recast, and preserves post-shaping
       landmarks in _effective_crop_kps_5() for FaceEditor after Recast."""
    from app.processors.models_data import FFHQ_KPS

    def _setup():
        img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
        pipeline, worker = _make_pipeline_and_worker(img)
        worker.models_processor.FFHQ_kps = FFHQ_KPS.copy()
        worker.local_control_state_from_feeder = {"edit_enabled": True}
        cast(Any, pipeline).get_affined_face_dim_and_swapping_latents = MagicMock(
            side_effect=lambda original_faces, *_a, **_kw: (
                original_faces[0],
                None,
                4,
                torch.zeros((1, 512)),
            )
        )
        cast(Any, pipeline)._apply_denoiser_pass = MagicMock(
            side_effect=lambda sw, *_a, **_kw: sw
        )
        worker.function_worker.apply_facerestorer.side_effect = (
            lambda sw, *_a, **_kw: sw.clone()
        )
        worker.function_worker.apply_perform_recast = MagicMock(
            side_effect=lambda _drv, sw, *_a, **_kw: sw.clone()
        )
        worker.function_worker.apply_face_expression_restorer = MagicMock(
            side_effect=lambda _drv, sw, *_a, **_kw: sw.clone()
        )
        worker.function_worker.apply_face_shaping_gpu.side_effect = (
            lambda sw, *_a, **_kw: sw
        )
        captured_editor_kps: list[np.ndarray] = []

        def _fake_editor(sw, *_a, target_kps=None, **_kw):
            if target_kps is not None:
                captured_editor_kps.append(np.asarray(target_kps, dtype=np.float32).copy())
            return sw

        worker.function_worker.swap_edit_face_core.side_effect = _fake_editor
        shifted_kps = _sample_kps_5() + np.array([[6.0, -4.0]], dtype=np.float32)
        worker.function_worker.run_detect.return_value = (
            np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
            np.array([shifted_kps], dtype=np.float32),
            None,
        )
        return img, pipeline, worker, shifted_kps, captured_editor_kps

    base_ctrl = {
        "DetectorModelSelection": "RetinaFace",
        "DetectorScoreSlider": 50,
        "DenoiserUNetEnableBeforeRestorersToggle": True,
        "DenoiserAfterFirstRestorerToggle": True,
    }

    # 1. Recast (Beginning) + Reference restorer MUST re-detect once (include_recast=True)
    img, pipeline, worker, _, _ = _setup()
    params_recast_ref = _default_swapper_params(
        FaceExpressionEnableBothToggle=True,
        FaceExpressionModeSelection="Recast",
        FaceExpressionBeforeTypeSelection="Beginning",
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Reference",
        FaceRestorerTypeSelection="OSDFace",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
    )
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_recast_ref,
        control=base_ctrl,
        is_perspective_crop=True,
    )
    assert worker.function_worker.apply_perform_recast.call_count == 1
    assert worker.function_worker.run_detect.call_count == 1

    # 2. LivePortrait (Simple) + Denoiser + Original restorer MUST re-detect once
    img, pipeline, worker, _, _ = _setup()
    params_lp = _default_swapper_params(
        FaceExpressionEnableBothToggle=True,
        FaceExpressionModeSelection="Simple",
        FaceExpressionBeforeTypeSelection="After First Restorer",
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Original",
        FaceRestorerTypeSelection="OSDFace",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
    )
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_lp,
        control=base_ctrl,
        is_perspective_crop=True,
    )
    assert worker.function_worker.apply_face_expression_restorer.call_count == 1
    assert worker.function_worker.run_detect.call_count == 1

    # 3. Pre-Swap Shaping -> Before Denoiser (re-detects once) -> Recast (After First) ->
    #    After-First Denoiser (skips redundant re-detect) -> FaceEditor (After Second):
    #    run_detect stays 1, and FaceEditor still receives post-shaping kps across Recast
    img, pipeline, worker, shifted_kps, captured_editor_kps = _setup()
    params_preshape_recast = _default_swapper_params(
        FaceShapingEnableToggle=True,
        FaceShapingPreSwapToggle=True,
        FaceExpressionEnableBothToggle=True,
        FaceExpressionModeSelection="Recast",
        FaceExpressionBeforeTypeSelection="After First Restorer",
        FaceExpressionLipsToggle=False,
        FaceExpressionEyesToggle=False,
        FaceExpressionBrowsToggle=False,
        FaceExpressionGeneralToggle=False,
        FaceEditorEnableToggle=True,
        FaceEditorBeforeTypeSelection="After Second Restorer",
        FaceRestorerEnableToggle=True,
        FaceRestorerDetTypeSelection="Original",
        FaceRestorerTypeSelection="OSDFace",
        FaceRestorerPassSlider=1,
        FaceRestorerAutoEnableToggle=False,
        FaceRestorerBlendSlider=100,
        FaceFidelityWeightDecimalSlider=0.5,
    )
    pipeline.swap_core(
        img,
        _sample_kps_5(),
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params_preshape_recast,
        control=base_ctrl,
        is_perspective_crop=True,
    )
    assert worker.function_worker.apply_perform_recast.call_count == 1
    assert worker.function_worker.run_detect.call_count == 1
    assert len(captured_editor_kps) == 1
    np.testing.assert_allclose(captured_editor_kps[0], shifted_kps)
