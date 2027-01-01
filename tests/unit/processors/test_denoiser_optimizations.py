"""Unit tests for ReF-LDM denoiser optimizations:
- Resolution-aware bipartite K/V token merging (ToMe)
- DPM-Solver++ (2M) sampler accuracy and step count
- Limited-interval CFG unconditional call skipping
- Pre-bound IOBinding reuse across Full Restore loops (with reload fallback)
- UI layout metadata and target-face KV state invalidation
"""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import torch

from app.processors.face_denoiser import FaceDenoiser
from app.processors.face_restorers import FaceRestorers
from app.processors.utils.kv_token_merge import (
    build_merged_kv_map,
    merge_kv_tokens_bipartite,
)
from app.processors.workers.frame_worker_pipeline import ensure_target_face_kv_map
from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA


def test_merge_kv_tokens_bipartite_exact_target_and_duplicate_preservation():
    torch.manual_seed(42)
    # Construct 12x tokens made of 4 distinct clusters with near-duplicates + 1 outlier
    h, d = 4, 8
    base_k = torch.randn(h, d, 16)
    base_v = torch.randn(h, d, 16)
    k_in = torch.cat(
        [base_k + 1e-4 * torch.randn_like(base_k) for _ in range(6)], dim=-1
    )
    v_in = torch.cat(
        [base_v + 1e-4 * torch.randn_like(base_v) for _ in range(6)], dim=-1
    )
    # Inject a strongly unique token at index 0
    unique_k = torch.full((h, d, 1), 10.0)
    unique_k[0, 0, 0] = -10.0
    unique_v = torch.full((h, d, 1), 7.5)
    k_in[:, :, 0:1] = unique_k
    v_in[:, :, 0:1] = unique_v

    k_out, v_out = merge_kv_tokens_bipartite(
        k_in, v_in, target_tokens=24, chunk_size=16
    )
    assert k_out.shape == (h, d, 24)
    assert v_out.shape == (h, d, 24)
    assert torch.isfinite(k_out).all()
    assert torch.isfinite(v_out).all()

    # The unique outlier token must survive virtually intact
    diffs = (k_out - unique_k).abs().amax(dim=(0, 1))
    best_idx = int(diffs.argmin().item())
    assert float(diffs[best_idx].item()) < 1e-3
    assert torch.allclose(v_out[:, :, best_idx : best_idx + 1], unique_v, atol=1e-3)


def test_build_merged_kv_map_compresses_only_high_res_layers():
    torch.manual_seed(7)
    sources = [
        {
            "input_blocks.4.1.attention": {
                "k": torch.randn(2, 4, 1024),
                "v": torch.randn(2, 4, 1024),
            },
            "input_blocks.7.1.attention": {
                "k": torch.randn(2, 4, 256),
                "v": torch.randn(2, 4, 256),
            },
            "middle_block.1.attention": {
                "k": torch.randn(4, 4, 64),
                "v": torch.randn(4, 4, 64),
            },
        }
        for _ in range(6)
    ]

    merged = build_merged_kv_map(
        sources,
        target_device="cpu",
        average_kv_maps=False,
        token_merge_enabled=True,
        token_merge_max_sources=2,
    )

    # High-res 32x32 compressed from 6*1024 -> 2*1024
    assert merged["input_blocks.4.1.attention"]["k"].shape == (2, 4, 2048)
    assert merged["input_blocks.4.1.attention"]["v"].shape == (2, 4, 2048)
    # Mid-res 16x16 and low-res 8x8 keep all 6 concatenated sources untouched
    assert merged["input_blocks.7.1.attention"]["k"].shape == (2, 4, 6 * 256)
    assert merged["middle_block.1.attention"]["k"].shape == (4, 4, 6 * 64)


def _build_recording_denoiser(
    *,
    target_x0_latent: torch.Tensor | None = None,
    use_real_face_restorers: bool = False,
):
    """Build a CPU FaceDenoiser that records UNet calls, timesteps, and IOBinding reuse."""
    call_log: list[dict] = []
    final_decoded_latent: list[torch.Tensor] = []

    class _FakeIOBinding:
        def __init__(self) -> None:
            self.inputs: dict[str, tuple] = {}
            self.outputs: dict[str, tuple] = {}
            self.bind_input_calls = 0

        def bind_input(self, **kwargs) -> None:
            self.inputs[kwargs["name"]] = (kwargs["shape"], kwargs["buffer_ptr"])
            self.bind_input_calls += 1

        def bind_output(self, **kwargs) -> None:
            self.outputs[kwargs["name"]] = (kwargs["shape"], kwargs["buffer_ptr"])

        def clear_binding_inputs(self) -> None:
            self.inputs.clear()

        def clear_binding_outputs(self) -> None:
            self.outputs.clear()

    class _FakeSession:
        def __init__(self) -> None:
            self.io_binding_creations = 0
            self.run_calls = 0

        def get_inputs(self):
            return [
                SimpleNamespace(
                    name="input_blocks_4_1_attention_k_ext", shape=[1, 2, 4, 1]
                ),
                SimpleNamespace(
                    name="input_blocks_4_1_attention_v_ext", shape=[1, 2, 4, 1]
                ),
            ]

        def io_binding(self) -> _FakeIOBinding:
            self.io_binding_creations += 1
            return _FakeIOBinding()

    fake_unet_session = _FakeSession()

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
                "RefLDM_UNET_EXTERNAL_KV": fake_unet_session,
                "RefLDMVAEEncoder": object(),
                "RefLDMVAEDecoder": object(),
            }

        def load_model(self, name: str):
            return self.models[name]

        def check_and_clear_pending_build(self, name: str) -> bool:
            return False

    mp = _MockMP()

    class _MockFW:
        def __init__(self) -> None:
            self.face_restorers: FaceRestorers | None = (
                FaceRestorers(mp, self)  # type: ignore[arg-type]
                if use_real_face_restorers
                else None
            )

        def run_ort_with_iobinding(self, session, io_binding) -> None:
            session.run_calls += 1

        def run_vae_encoder(
            self, img_bchw: torch.Tensor, out_latent: torch.Tensor
        ) -> bool:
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
            prebound_io_binding=None,
            prebound_session=None,
        ) -> bool:
            t_val = int(timesteps_tensor.item())
            is_cond = bool(use_reference_exclusive_path_globally_tensor.item())
            call_log.append(
                {
                    "t": t_val,
                    "is_cond": is_cond,
                    "used_prebound": prebound_io_binding is not None,
                }
            )
            if use_real_face_restorers and self.face_restorers is not None:
                self.face_restorers.run_ref_ldm_unet(
                    x_noisy_plus_lq_latent=x_noisy_plus_lq_latent,
                    timesteps_tensor=timesteps_tensor,
                    is_ref_flag_tensor=is_ref_flag_tensor,
                    use_reference_exclusive_path_globally_tensor=use_reference_exclusive_path_globally_tensor,
                    kv_tensor_map=kv_tensor_map,
                    output_unet_tensor=output_unet_tensor,
                    prepared_kv_tensors=prepared_kv_tensors,
                    prebound_io_binding=prebound_io_binding,
                    prebound_session=prebound_session,
                )
            if target_x0_latent is not None:
                # Exact analytical noise eps = (x_t - sqrt(a_t) * x0) / sqrt(1 - a_t)
                a_bar = float(denoiser.alphas_cumprod_np[t_val])
                sqrt_a = math.sqrt(a_bar)
                sqrt_1ma = math.sqrt(max(1e-8, 1.0 - a_bar))
                xt = x_noisy_plus_lq_latent[:, :8]
                eps = (xt - sqrt_a * target_x0_latent) / sqrt_1ma
                output_unet_tensor.copy_(eps)
            else:
                output_unet_tensor.zero_()
            return True

        def run_vae_decoder(self, latent: torch.Tensor, out_img: torch.Tensor) -> bool:
            final_decoded_latent.append(latent.clone())
            out_img.zero_()
            return True

    fw = _MockFW()
    denoiser = FaceDenoiser(mp, fw)  # type: ignore[arg-type]
    return denoiser, fake_unet_session, call_log, final_decoded_latent


def test_dpm_solver_2m_converges_to_exact_x0_in_6_steps():
    target_x0 = torch.full((1, 8, 64, 64), 0.75, dtype=torch.float32)
    denoiser, _, call_log, decoded = _build_recording_denoiser(
        target_x0_latent=target_x0
    )
    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    kv = {
        "input_blocks.4.1.attention": {
            "k": torch.zeros(2, 4, 8),
            "v": torch.zeros(2, 4, 8),
        }
    }

    out = denoiser.apply_denoiser_unet(
        img,
        reference_kv_map=kv,
        use_reference_exclusive_path=True,
        denoiser_mode="Full Restore (DPM++ 2M)",
        denoiser_ddim_steps=6,
        denoiser_cfg_scale=1.0,
        enable_color_correction=False,
    )

    assert out.shape == (3, 512, 512)
    assert len(call_log) == 6
    # Strictly descending log-SNR uniform timesteps from 900 down to 1
    ts = [c["t"] for c in call_log]
    assert ts[0] == 900 and ts[-1] == 1
    assert ts == sorted(ts, reverse=True)
    # Exact ODE reconstruction of constant x0 latent
    assert len(decoded) == 1
    assert torch.allclose(decoded[0], target_x0, atol=1e-3)


def test_dpm_solver_2m_log_snr_schedule_has_uniform_step_ratios():
    denoiser, _, _, _ = _build_recording_denoiser()
    ac = np.clip(denoiser.alphas_cumprod_np, 1e-8, 1.0 - 1e-8)
    lambdas = 0.5 * (np.log(ac) - np.log(1.0 - ac))
    for n_steps in (5, 6, 7, 10):
        asc = denoiser.make_dpm_timesteps(n_steps, denoiser.alphas_cumprod_np)
        desc = np.flip(asc)
        assert len(desc) == n_steps
        h = np.diff(lambdas[desc])
        assert (h > 0).all()
        inv_2r = [0.5 * float(h[k]) / float(h[k - 1]) for k in range(1, len(h))]
        # Every log-SNR step ratio must remain near 0.5 (no overshoot near t=0)
        assert all(0.45 <= val <= 0.55 for val in inv_2r)


def test_limited_interval_cfg_skips_late_unconditional_passes():
    denoiser, _, call_log_full, _ = _build_recording_denoiser()
    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    kv = {
        "input_blocks.4.1.attention": {
            "k": torch.zeros(2, 4, 8),
            "v": torch.zeros(2, 4, 8),
        }
    }

    # Baseline full CFG over 10 steps -> 10 cond + 10 uncond = 20 UNet calls
    denoiser.apply_denoiser_unet(
        img,
        reference_kv_map=kv,
        use_reference_exclusive_path=True,
        denoiser_mode="Full Restore (DPM++ 2M)",
        denoiser_ddim_steps=10,
        denoiser_cfg_scale=1.2,
        enable_color_correction=False,
        limited_cfg_enabled=False,
    )
    assert sum(1 for c in call_log_full if c["is_cond"]) == 10
    assert sum(1 for c in call_log_full if not c["is_cond"]) == 10

    # Limited-interval CFG at 0.60 over 10 steps -> 10 cond + 6 uncond = 16 calls
    denoiser2, _, call_log_lim, _ = _build_recording_denoiser()
    denoiser2.apply_denoiser_unet(
        img,
        reference_kv_map=kv,
        use_reference_exclusive_path=True,
        denoiser_mode="Full Restore (DPM++ 2M)",
        denoiser_ddim_steps=10,
        denoiser_cfg_scale=1.2,
        enable_color_correction=False,
        limited_cfg_enabled=True,
        cfg_interval_end=0.60,
    )
    assert sum(1 for c in call_log_lim if c["is_cond"]) == 10
    assert sum(1 for c in call_log_lim if not c["is_cond"]) == 6


def test_prebound_iobinding_reused_once_per_pass_for_cond_and_uncond():
    denoiser, fake_session, call_log, _ = _build_recording_denoiser(
        use_real_face_restorers=True
    )
    img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    kv = {
        "input_blocks.4.1.attention": {
            "k": torch.zeros(2, 4, 8),
            "v": torch.zeros(2, 4, 8),
        }
    }

    denoiser.apply_denoiser_unet(
        img,
        reference_kv_map=kv,
        use_reference_exclusive_path=True,
        denoiser_mode="Full Restore (DDIM)",
        denoiser_ddim_steps=10,
        denoiser_cfg_scale=1.2,
        enable_color_correction=False,
        limited_cfg_enabled=True,
        cfg_interval_end=0.60,
    )

    # 10 cond + 6 uncond = 16 ORT runs, but ONLY 2 IOBinding creations (cond + uncond)!
    assert fake_session.run_calls == 16
    assert fake_session.io_binding_creations == 2
    assert all(c["used_prebound"] for c in call_log)


def test_ensure_target_face_kv_map_rebuilds_when_token_merge_changes():
    recalc_calls: list[dict] = []
    target_face = SimpleNamespace(
        assigned_kv_map={"layer": {"k": torch.zeros(1), "v": torch.zeros(1)}},
        _kv_state=({"layer": {"k": torch.zeros(1), "v": torch.zeros(1)}}, False),
        _assigned_kv_average_mode=False,
        _assigned_kv_merge_sig=(False, False, 3),
        assigned_input_faces={"f1": object()},
        assigned_merged_embeddings={},
        main_window=None,
    )

    def _recalc(control_override=None):
        recalc_calls.append(dict(control_override or {}))
        avg_flag = bool(control_override.get("AverageKVToggle", True))
        new_sig = (
            avg_flag,
            bool(control_override.get("KVTokenMergeToggle", False)),
            int(control_override.get("KVTokenMergeMaxSourcesSlider", 3)),
        )
        target_face._assigned_kv_average_mode = avg_flag
        target_face._assigned_kv_merge_sig = new_sig
        target_face._kv_state = (target_face.assigned_kv_map, avg_flag)

    target_face.calculate_assigned_input_embedding = _recalc
    worker = SimpleNamespace(
        function_worker=None, models_processor=None, main_window=None
    )

    base_control = {
        "DenoiserUNetEnableBeforeRestorersToggle": True,
        "AverageKVToggle": False,
        "KVTokenMergeToggle": False,
        "KVTokenMergeMaxSourcesSlider": 3,
    }
    # Matches existing signature -> no rebuild
    ensure_target_face_kv_map(worker, target_face, base_control)
    assert len(recalc_calls) == 0

    # Enabling token merge -> triggers rebuild
    ensure_target_face_kv_map(
        worker, target_face, {**base_control, "KVTokenMergeToggle": True}
    )
    assert len(recalc_calls) == 1

    # Changing budget 3 -> 4 -> triggers rebuild
    ensure_target_face_kv_map(
        worker,
        target_face,
        {**base_control, "KVTokenMergeToggle": True, "KVTokenMergeMaxSourcesSlider": 4},
    )
    assert len(recalc_calls) == 2


def test_denoiser_layout_exposes_new_optimization_controls():
    section = DENOISER_LAYOUT_DATA["ReF-LDM Denoiser"]
    assert "KVTokenMergeToggle" in section
    assert section["KVTokenMergeToggle"]["parentToggle"] == "AverageKVToggle"
    assert section["KVTokenMergeToggle"]["requiredToggleValue"] is False
    assert "KVTokenMergeMaxSourcesSlider" in section
    assert "DenoiserLimitedCFGToggle" in section
    assert "DenoiserCFGIntervalEndDecimalSlider" in section
    for suffix in ("Before", "AfterFirst", "After"):
        opts = section[f"DenoiserModeSelection{suffix}"]["options"]
        assert "Full Restore (DPM++ 2M)" in opts


def test_full_restore_enqueues_each_frame_contiguously_across_3_threads():
    """Verify 3 concurrent worker threads do not interleave UNet steps round-robin."""
    import time

    step_owners: list[int] = []
    owners_lock = threading.Lock()
    barrier = threading.Barrier(3)

    denoiser, _, _, _ = _build_recording_denoiser()
    orig_run = denoiser.function_worker.run_ref_ldm_unet

    def _tracked_run(**kwargs):
        tid = threading.get_ident()
        time.sleep(0.002)
        with owners_lock:
            step_owners.append(tid)
        return orig_run(**kwargs)

    denoiser.function_worker.run_ref_ldm_unet = _tracked_run
    kv = {
        "input_blocks.4.1.attention": {
            "k": torch.zeros(2, 4, 8),
            "v": torch.zeros(2, 4, 8),
        }
    }

    def _worker():
        img = torch.full((3, 512, 512), 128, dtype=torch.uint8)
        barrier.wait()
        denoiser.apply_denoiser_unet(
            img,
            reference_kv_map=kv,
            use_reference_exclusive_path=True,
            denoiser_mode="Full Restore (DPM++ 2M)",
            denoiser_ddim_steps=5,
            denoiser_cfg_scale=1.0,
            enable_color_correction=False,
        )

    threads = [threading.Thread(target=_worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(step_owners) == 15
    # Must form 3 contiguous runs of 5 steps (no round-robin interleaving)
    runs = [step_owners[0:5], step_owners[5:10], step_owners[10:15]]
    assert all(len(set(run)) == 1 for run in runs)
    assert len({run[0] for run in runs}) == 3


def test_prepare_input_face_pil_512_ffhq_fullres_and_fallback(tmp_path):
    """K/V prep extracts full-res FFHQ 512x512 from media_path when available and falls
    back cleanly to FFHQ-aligned cropped_face when media_path is missing."""
    import cv2
    from app.processors.models_data import FFHQ_KPS
    from app.ui.widgets.widget_components import prepare_input_face_pil_512_ffhq

    # Build a 1024x1024 RGB image with sharp high-frequency checkerboard inside the face
    full_img = np.full((1024, 1024, 3), 120, dtype=np.uint8)
    yy, xx = np.indices((1024, 1024))
    checker = (((yy // 2) + (xx // 2)) % 2).astype(np.uint8) * 100 + 80
    full_img[:, :, 0] = checker
    full_img[:, :, 1] = checker
    full_img[:, :, 2] = checker
    img_path = tmp_path / "source_face.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(full_img, cv2.COLOR_RGB2BGR))

    # Flat uniform 112x112 thumbnail (std == 0) to prove we used the full-res source
    flat_crop = np.full((112, 112, 3), 150, dtype=np.uint8)
    btn = SimpleNamespace(
        media_path=str(img_path),
        cropped_face=flat_crop,
        embedding_store={"kps_5": FFHQ_KPS.astype(np.float32) * 2.0},
    )

    pil_full = prepare_input_face_pil_512_ffhq(btn)
    arr_full = np.asarray(pil_full)
    assert arr_full.shape == (512, 512, 3)
    # Must preserve high-frequency checkerboard variance from the 1024x1024 file
    assert float(arr_full[128:384, 128:384].std()) > 20.0

    # Fallback when media_path does not exist: align cropped_face with border padding
    btn_missing = SimpleNamespace(
        media_path=str(tmp_path / "does_not_exist.png"),
        cropped_face=flat_crop,
        embedding_store={},
    )
    pil_fallback = prepare_input_face_pil_512_ffhq(btn_missing)
    arr_fallback = np.asarray(pil_fallback)
    assert arr_fallback.shape == (512, 512, 3)
    # Border-replicated uniform 150 image has no black zero-padded corners
    assert int(arr_fallback.min()) >= 145


def test_prepare_input_face_pil_512_ffhq_vr180_bounds_and_inter_area_predownscale(
    tmp_path, monkeypatch
):
    """prepare_input_face_pil_512_ffhq resolves VR180 bbox-only detectors to RetinaFace,
    rejects out-of-bounds cached kps_5, and pre-downscales with cv2.INTER_AREA when scale < 0.5."""
    from unittest.mock import patch
    import cv2
    from app.processors.models_data import FFHQ_KPS
    from app.ui.widgets.widget_components import prepare_input_face_pil_512_ffhq

    # 1. VR180 detector mode + out-of-bounds cached kps_5 triggers RetinaFace re-detect
    img_path = tmp_path / "vr_test.png"
    cv2.imwrite(str(img_path), np.full((512, 512, 3), 130, dtype=np.uint8))

    seen_detect_modes: list[str] = []

    def _fake_detect(_img, detect_mode, *_a, **_kw):
        seen_detect_modes.append(detect_mode)
        return (
            np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
            np.array([FFHQ_KPS.copy()], dtype=np.float32),
            None,
        )

    mw = SimpleNamespace(
        control={"DetectorModelSelection": "Yolov12 VR180", "DetectorScoreSlider": 50},
        function_worker=SimpleNamespace(run_detect=_fake_detect),
        models_processor=SimpleNamespace(device="cpu"),
    )
    # Out-of-bounds cached kps_5 (from a larger image before resize)
    oob_kps = FFHQ_KPS.copy() * 4.0
    btn = SimpleNamespace(
        media_path=str(img_path),
        cropped_face=np.full((112, 112, 3), 90, dtype=np.uint8),
        embedding_store={"kps_5": oob_kps},
    )
    pil_vr = prepare_input_face_pil_512_ffhq(btn, mw)
    assert pil_vr.size == (512, 512)
    assert seen_detect_modes == ["RetinaFace"]
    assert np.allclose(btn.embedding_store["kps_5"], FFHQ_KPS, atol=1e-4)

    # 2. Out-of-bounds kps_5 with no main_window falls back cleanly to cropped_face
    btn_oob_no_mw = SimpleNamespace(
        media_path=str(img_path),
        cropped_face=np.full((112, 112, 3), 210, dtype=np.uint8),
        embedding_store={"kps_5": oob_kps},
    )
    pil_fb = prepare_input_face_pil_512_ffhq(btn_oob_no_mw, None)
    assert abs(float(np.asarray(pil_fb).mean()) - 210.0) < 5.0

    # 3. High-res photo (scale = 0.25 < 0.5) calls cv2.resize(..., INTER_AREA) before warpAffine
    hi_path = tmp_path / "hi_res.png"
    cv2.imwrite(str(hi_path), np.full((2048, 2048, 3), 140, dtype=np.uint8))
    btn_hi = SimpleNamespace(
        media_path=str(hi_path),
        cropped_face=np.full((112, 112, 3), 90, dtype=np.uint8),
        embedding_store={"kps_5": FFHQ_KPS.copy() * 4.0},
    )
    resize_interps: list[int] = []
    warp_flags: list[int] = []
    orig_resize = cv2.resize
    orig_warp = cv2.warpAffine

    def _spy_resize(*args, **kwargs):
        interp = kwargs.get("interpolation", args[2] if len(args) > 2 else None)
        resize_interps.append(int(interp))
        return orig_resize(*args, **kwargs)

    def _spy_warp(*args, **kwargs):
        warp_flags.append(int(kwargs.get("flags", cv2.INTER_LINEAR)))
        return orig_warp(*args, **kwargs)

    with (
        patch.object(cv2, "resize", side_effect=_spy_resize),
        patch.object(cv2, "warpAffine", side_effect=_spy_warp),
    ):
        pil_hi = prepare_input_face_pil_512_ffhq(btn_hi, None)
    assert pil_hi.size == (512, 512)
    assert cv2.INTER_AREA in resize_interps
    assert warp_flags == [cv2.INTER_CUBIC]


def test_ref_ldm_unet_iobinding_supports_v3_without_bool_flags_and_matches_kv_shapes():
    """v0.0.3 UNet omits legacy bool flags and resolves dynamic KV shapes to 1-source sizes."""

    class _RecordingIOBinding:
        def __init__(self) -> None:
            self.bound_inputs: dict[str, tuple[int, ...]] = {}
            self.immutable: list[str] = []

        def bind_input(self, **kwargs) -> None:
            self.bound_inputs[kwargs["name"]] = tuple(kwargs["shape"])

        def bind_output(self, **kwargs) -> None:
            pass

        def mark_immutable(self, name: str, _tensor) -> None:
            self.immutable.append(name)

    class _V3UnetSession:
        def get_inputs(self):
            return [
                SimpleNamespace(name="x_noisy_plus_lq_latent", shape=[1, 16, 64, 64]),
                SimpleNamespace(name="timesteps", shape=[1]),
                SimpleNamespace(
                    name="input_blocks_4_1_attention_k_ext",
                    shape=[1, 10, 32, "kv_len_32"],
                ),
                SimpleNamespace(
                    name="input_blocks_4_1_attention_v_ext",
                    shape=[1, 10, 32, "kv_len_32"],
                ),
                SimpleNamespace(
                    name="middle_block_1_attention_k_ext",
                    shape=[1, 20, 32, "kv_len_8"],
                ),
                SimpleNamespace(
                    name="middle_block_1_attention_v_ext",
                    shape=[1, 20, 32, "kv_len_8"],
                ),
            ]

        def io_binding(self):
            return _RecordingIOBinding()

    mp = SimpleNamespace(device="cpu", device_type="cpu", binding_device_id=0)
    fr = FaceRestorers(mp, None)  # type: ignore[arg-type]
    sess = _V3UnetSession()

    # Empty prepared_kv_tensors (unconditional CFG pass) must use 1024 / 64 shapes
    # so cond and uncond share the exact same CUDA graph shape key.
    io, _ka = fr.build_ref_ldm_unet_iobinding(
        sess,
        x_noisy_plus_lq_latent=torch.zeros(1, 16, 64, 64),
        timesteps_tensor=torch.zeros(1, dtype=torch.int64),
        is_ref_flag_tensor=torch.zeros(1, dtype=torch.bool),
        use_reference_exclusive_path_globally_tensor=torch.zeros(1, dtype=torch.bool),
        prepared_kv_tensors={},
        output_unet_tensor=torch.zeros(1, 8, 64, 64),
    )
    assert "is_ref_flag_input" not in io.bound_inputs
    assert "use_reference_exclusive_path_globally_input" not in io.bound_inputs
    assert io.bound_inputs["input_blocks_4_1_attention_k_ext"] == (1, 10, 32, 1024)
    assert io.bound_inputs["middle_block_1_attention_k_ext"] == (1, 20, 32, 64)
    assert len(io.immutable) == 4
