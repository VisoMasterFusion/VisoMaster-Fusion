"""Unit tests for Full Restore Start Timestep and Timestep Schedule methods."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import torch

from app.processors.face_denoiser import (
    DENOISER_SCHEDULE_OPTIONS,
    FaceDenoiser,
)
from app.processors.workers.frame_worker_pipeline import PipelineProcessor
from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA


def _build_recording_denoiser(lq_fill: float = 2.0):
    recorded_steps: list[dict] = []

    class _MockMP:
        def __init__(self) -> None:
            self.device = "cpu"
            self.device_type = "cpu"
            self.binding_device_id = 0
            self.model_lock = threading.RLock()
            self.main_window = SimpleNamespace(
                fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV"
            )
            self.models = {
                "RefLDM_UNET_EXTERNAL_KV": object(),
                "RefLDMVAEEncoder": object(),
                "RefLDMVAEDecoder": object(),
            }

        def load_model(self, name: str):
            return self.models[name]

    mp = _MockMP()

    class _MockFW:
        def __init__(self) -> None:
            self.face_restorers = None

        def run_vae_encoder(
            self, img_bchw: torch.Tensor, out_latent: torch.Tensor
        ) -> bool:
            out_latent.fill_(lq_fill)
            return True

        def run_ref_ldm_unet(
            self,
            *,
            x_noisy_plus_lq_latent: torch.Tensor,
            timesteps_tensor: torch.Tensor,
            output_unet_tensor: torch.Tensor,
            **kwargs,
        ) -> bool:
            t_val = int(timesteps_tensor.item())
            xt = x_noisy_plus_lq_latent[:, :8].clone()
            recorded_steps.append({"t": t_val, "xt_mean": float(xt.mean().item())})
            output_unet_tensor.zero_()
            return True

        def run_vae_decoder(self, latent: torch.Tensor, out_img: torch.Tensor) -> bool:
            out_img.zero_()
            return True

    denoiser = FaceDenoiser(mp, _MockFW())  # type: ignore[arg-type]
    return denoiser, recorded_steps


def test_make_schedule_timesteps_all_methods_properties():
    denoiser, _ = _build_recording_denoiser()
    ac = denoiser.alphas_cumprod_np

    # Default matches legacy DDIM uniform and DPM++ 2M log-SNR
    ddim_default = FaceDenoiser.make_schedule_timesteps(
        "Default", 10, ac, t_start=900, use_dpm2m=False
    )
    ddim_legacy = FaceDenoiser.make_ddim_timesteps(
        "uniform", 10, len(ac), verbose=False
    )
    assert np.array_equal(ddim_default, ddim_legacy)

    dpm_default = FaceDenoiser.make_schedule_timesteps(
        "Default", 8, ac, t_start=900, use_dpm2m=True
    )
    dpm_legacy = FaceDenoiser.make_dpm_timesteps(8, ac, t_start=900)
    assert np.array_equal(dpm_default, dpm_legacy)

    # Trailing anchors strictly to t_start (999 -> [99, 199, ..., 999])
    trailing_999 = FaceDenoiser.make_schedule_timesteps(
        "Trailing", 10, ac, t_start=999, use_dpm2m=False
    )
    assert trailing_999.tolist() == [99, 199, 299, 399, 499, 599, 699, 799, 899, 999]

    trailing_500 = FaceDenoiser.make_schedule_timesteps(
        "Trailing", 8, ac, t_start=500, use_dpm2m=True
    )
    assert trailing_500[-1] == 500
    assert trailing_500[0] > 1

    # Karras and Quad anchor to [1, t_start] and place more weight on low timesteps than Uniform
    uni_10 = FaceDenoiser.make_schedule_timesteps(
        "Uniform", 10, ac, t_start=900, use_dpm2m=True
    )
    karras_10 = FaceDenoiser.make_schedule_timesteps(
        "Karras", 10, ac, t_start=900, use_dpm2m=True
    )
    quad_10 = FaceDenoiser.make_schedule_timesteps(
        "Quad", 10, ac, t_start=900, use_dpm2m=True
    )
    assert len(karras_10) == 10 and karras_10[0] == 1 and karras_10[-1] == 900
    assert len(quad_10) == 10 and quad_10[0] == 1 and quad_10[-1] == 900
    assert float(karras_10.mean()) < float(uni_10.mean())
    assert float(quad_10.mean()) < float(uni_10.mean())

    # Every supported schedule is strictly ascending, unique, and within [0, t_start]
    for sched in DENOISER_SCHEDULE_OPTIONS:
        for use_dpm in (False, True):
            for t_start in (450, 900, 999):
                ts = FaceDenoiser.make_schedule_timesteps(
                    sched, 8, ac, t_start=t_start, use_dpm2m=use_dpm
                )
                assert ts.ndim == 1 and len(ts) >= 2
                assert bool(np.all(ts[1:] > ts[:-1]))
                assert int(ts[0]) >= 0 and int(ts[-1]) <= t_start

    # Unknown schedule falls back cleanly to Default
    unknown = FaceDenoiser.make_schedule_timesteps(
        "NotARealSchedule", 8, ac, t_start=900, use_dpm2m=True
    )
    assert np.array_equal(unknown, dpm_default)


def test_apply_denoiser_unet_respects_schedule_cache_and_t_start():
    kv = {
        "input_blocks.4.1.attention": {
            "k": torch.zeros(2, 4, 8),
            "v": torch.zeros(2, 4, 8),
        }
    }
    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    denoiser, steps = _build_recording_denoiser(lq_fill=2.0)

    # Run every schedule on the SAME denoiser instance in both DPM++ 2M and DDIM
    for mode in ("Full Restore (DPM++ 2M)", "Full Restore (DDIM)"):
        seen_by_sched: dict[str, list[int]] = {}
        for sched in ("Uniform", "Trailing", "Log-SNR", "Karras", "Quad"):
            steps.clear()
            out = denoiser.apply_denoiser_unet(
                img,
                reference_kv_map=kv,
                use_reference_exclusive_path=True,
                denoiser_mode=mode,
                denoiser_ddim_steps=8,
                denoiser_cfg_scale=1.0,
                coarse_grain_reduction=0.0,
                enable_color_correction=False,
                denoiser_full_restore_t_start=900,
                denoiser_schedule=sched,
            )
            assert out.shape == img.shape
            ts = [s["t"] for s in steps]
            assert ts == sorted(ts, reverse=True)
            seen_by_sched[sched] = ts

        # Schedules must be genuinely distinct (no cache-key collision)
        assert seen_by_sched["Uniform"] != seen_by_sched["Trailing"]
        assert seen_by_sched["Uniform"] != seen_by_sched["Karras"]
        assert seen_by_sched["Karras"] != seen_by_sched["Log-SNR"]
        assert seen_by_sched["Quad"] != seen_by_sched["Trailing"]

    # Custom t_start=450 uses SDEdit initialization anchored to LQ latent
    steps.clear()
    denoiser.apply_denoiser_unet(
        img,
        reference_kv_map=kv,
        use_reference_exclusive_path=True,
        denoiser_mode="Full Restore (DPM++ 2M)",
        denoiser_ddim_steps=6,
        denoiser_cfg_scale=1.0,
        coarse_grain_reduction=0.0,
        enable_color_correction=False,
        denoiser_full_restore_t_start=450,
        denoiser_schedule="Karras",
    )
    assert steps[0]["t"] == 450 and steps[-1]["t"] == 1
    expected_mean = math.sqrt(float(denoiser.alphas_cumprod_np[450])) * 2.0
    assert abs(steps[0]["xt_mean"] - expected_mean) < 0.08


def test_pipeline_forwards_t_start_and_schedule_and_ui_layout_matches():
    captured: dict = {}

    class _MockFW:
        def apply_denoiser_unet(self, img, **kwargs):
            captured.update(kwargs)
            return img

    worker = SimpleNamespace(
        function_worker=_MockFW(),
        models_processor=SimpleNamespace(FFHQ_kps=None),
    )
    pipeline = PipelineProcessor(worker)  # type: ignore[arg-type]
    img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    control = {
        "UseReferenceExclusivePathToggle": True,
        "DenoiserBaseSeedSlider": 220,
        "DenoiserModeSelectionAfterFirst": "Full Restore (DPM++ 2M)",
        "DenoiserDDIMStepsSliderAfterFirst": 8,
        "DenoiserFullRestoreStartTimestepSliderAfterFirst": 650,
        "DenoiserScheduleSelectionAfterFirst": "Karras",
        "DenoiserCFGScaleDecimalSliderAfterFirst": 1.5,
    }
    pipeline._apply_denoiser_pass(
        img, control, "AfterFirst", kv_map={"layer": {"k": torch.zeros(1)}}
    )
    assert captured["denoiser_full_restore_t_start"] == 650
    assert captured["denoiser_schedule"] == "Karras"

    # UI layout verification
    den = DENOISER_LAYOUT_DATA["ReF-LDM Denoiser"]
    assert "KVFaceOnlyExtractionToggle" not in den
    for suffix in ("Before", "AfterFirst", "After"):
        t_spec = den[f"DenoiserFullRestoreStartTimestepSlider{suffix}"]
        assert int(t_spec["min_value"]) == 50
        assert int(t_spec["max_value"]) == 999
        assert int(t_spec["default"]) == 900
        assert int(t_spec["step"]) == 10

        s_spec = den[f"DenoiserScheduleSelection{suffix}"]
        assert tuple(s_spec["options"]) == DENOISER_SCHEDULE_OPTIONS
        assert s_spec["default"] == "Default"
