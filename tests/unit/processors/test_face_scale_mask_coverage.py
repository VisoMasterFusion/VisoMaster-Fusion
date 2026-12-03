"""Regression tests for FaceScaleAmountSlider mask coverage when shrinking/enlarging.

Verifies that:
1. Non-AlphaFace swappers with FaceScaleAmountSlider < 0 scale the swapper canvas
   down while running Occluder and DFL XSeg on the unscaled original face so
   swap_mask covers 100% of the original head contour (erasing the original outline
   underneath instead of exposing it).
2. Non-AlphaFace swappers with FaceScaleAmountSlider > 0 keep masks on the scaled
   (enlarged) face so the mask grows with the enlarged head.
3. AlphaFace in Standard mode with FaceScaleAmountSlider < 0 shrinks the unmasked
   swapped face while keeping swap_mask at 100% unscaled paste-back bounds so
   surrounding hair/neck/background fills the void and erases the original contour.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
from skimage import transform as trans
import torch
from torchvision.transforms import v2

from app.processors.workers.frame_worker_pipeline import PipelineProcessor
from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA


def _default_swapper_params(**overrides) -> dict:
    params: dict = {}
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

    worker.t512_mask = v2.Resize((512, 512), interpolation=v2.InterpolationMode.BILINEAR, antialias=False)
    worker.t256_near = v2.Resize((256, 256), interpolation=v2.InterpolationMode.NEAREST, antialias=False)
    worker.t128_mask = v2.Resize((128, 128), interpolation=v2.InterpolationMode.BILINEAR, antialias=False)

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
    pipeline.get_dynamic_side_mask = MagicMock(
        return_value=torch.ones((1, 512, 512), dtype=torch.float32)
    )

    if swap_512 is None:
        swap_512 = orig_512.clone()

    def _fake_swapped(input_face_affined, *_args, **_kwargs):
        prev = input_face_affined.float() / 255.0
        return swap_512.float().clone(), prev.permute(1, 2, 0)

    pipeline.get_swapped_and_prev_face = MagicMock(side_effect=_fake_swapped)
    return pipeline, worker


def test_non_alphaface_shrink_runs_masks_on_unscaled_original_face():
    orig_512 = torch.full((3, 512, 512), 180, dtype=torch.uint8)
    pipeline, worker = _make_pipeline_and_worker(orig_512)

    captured_swapper_orig = []
    captured_occ_input = []
    captured_xseg_input = []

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
    kps_5 = np.array(
        [[200, 200], [312, 200], [256, 256], [210, 320], [302, 320]],
        dtype=np.float32,
    )
    img = torch.full((3, 512, 512), 40, dtype=torch.uint8)

    pipeline.swap_core(
        img,
        kps_5,
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=True,
    )

    assert len(captured_swapper_orig) == 1
    assert len(captured_occ_input) == 1
    assert len(captured_xseg_input) == 1

    # Swapper received the shrunk/padded canvas (black 0 padding at corner (0, 0))
    assert int(captured_swapper_orig[0][0, 0, 0].item()) == 0
    # Occluder and DFL XSeg received the UNSCALED original face (180 at corner (0, 0))
    assert int(captured_occ_input[0][0, 0, 0].item()) == 180
    assert int(captured_xseg_input[0][0, 0, 0].item()) == 180


def test_non_alphaface_enlarge_runs_masks_on_scaled_original_face():
    # Centered white square on black background so enlargement strictly increases foreground sum
    orig_512 = torch.zeros((3, 512, 512), dtype=torch.uint8)
    orig_512[:, 156:356, 156:356] = 255
    pipeline, worker = _make_pipeline_and_worker(orig_512)

    captured_xseg_input = []

    def _spy_latents(original_faces, *_args, **_kwargs):
        return original_faces[0], None, 4, torch.zeros((1, 512))

    def _spy_xseg(img_256, *_args, **_kwargs):
        captured_xseg_input.append(img_256.clone())
        zeros = torch.zeros((1, 256, 256), dtype=torch.float32)
        return zeros, zeros.clone(), zeros.clone(), zeros.clone()

    pipeline.get_affined_face_dim_and_swapping_latents = MagicMock(
        side_effect=_spy_latents
    )
    worker.function_worker.apply_dfl_xseg.side_effect = _spy_xseg

    params = _default_swapper_params(
        SwapModelSelection="Inswapper128",
        FaceAdjEnableToggle=True,
        FaceScaleAmountSlider=10,
        DFLXSegEnableToggle=True,
    )
    kps_5 = np.array(
        [[200, 200], [312, 200], [256, 256], [210, 320], [302, 320]],
        dtype=np.float32,
    )
    img = torch.zeros((3, 512, 512), dtype=torch.uint8)

    pipeline.swap_core(
        img,
        kps_5,
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=True,
    )

    assert len(captured_xseg_input) == 1
    unscaled_256 = worker.t256_near(orig_512)
    # Enlarging by +10% must give XSeg a strictly larger foreground area than unscaled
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
    # Swapped face = 200 inside r <= 0.30, surrounding hair/background = 120 outside
    swap_512 = torch.where(
        rr <= 0.30,
        torch.full_like(rr, 200.0),
        torch.full_like(rr, 120.0),
    ).unsqueeze(0).repeat(3, 1, 1)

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

    # XSeg returns inverted mask: 0.0 inside original face (r <= 0.30), 1.0 outside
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
        FaceScaleAmountSlider=-10,  # scale = 0.90 -> shrunk face edge at r = 0.27
        DFLXSegEnableToggle=True,
        OverallMaskBlendAmountSlider=0,
        OccluderXSegBlurSlider=0,
        BordermaskEnableToggle=False,
    )
    kps_5 = np.array(
        [[200, 200], [312, 200], [256, 256], [210, 320], [302, 320]],
        dtype=np.float32,
    )
    img = torch.full((3, 512, 512), 40, dtype=torch.uint8)

    out_img, _, _ = pipeline.swap_core(
        img,
        kps_5,
        s_e=np.ones(512, dtype=np.float32),
        t_e=np.ones(512, dtype=np.float32),
        parameters=params,
        control={},
        is_perspective_crop=False,
    )

    # Center (r=0): shrunk swapped face (200)
    assert int(out_img[0, 256, 256].item()) == 200
    # Void ring (x=256+73 -> r≈0.285, outside shrunk 0.27 but inside unscaled 0.30):
    # filled by pulled-in hair/background (120), NOT exposed original contour (40)!
    void_val = int(out_img[0, 256, 256 + 73].item())
    assert 116 <= void_val <= 124, f"Expected ~120 void fill, got {void_val}"
    # Outside original contour (x=256+100 -> r≈0.39 > 0.30): original background (40) untouched
    assert int(out_img[0, 256, 256 + 100].item()) == 40
