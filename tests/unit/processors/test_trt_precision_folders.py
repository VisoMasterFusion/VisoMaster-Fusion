"""Unit tests for separated engine-fp16 / engine-fp32 TensorRT cache folders."""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from app.helpers.trt_engine_versioning import (
    ACTION_INCOMPATIBLE,
    ACTION_MIGRATE_AND_TAG,
    COMPAT_OUTDATED,
    COMPAT_UNTAGGED,
    TrtRuntimeEnv,
    read_ctx_metadata,
)
from app.helpers.trt_precision_preferences import (
    PRECISION_BF16,
    PRECISION_FP16,
    PRECISION_FP32,
    TrtPrecisionPreferences,
)
from app.processors.models_processor import ModelsProcessor


def _make_ftrt_bytes(
    major: int = 10, minor: int = 16, patch: int = 1, build: int = 11
) -> bytes:
    header = bytearray(32)
    header[0:4] = b"ftrt"
    header[8] = 2
    header[24] = major
    header[25] = minor
    header[26] = patch
    header[27] = build
    header[28:32] = b"qtrt"
    return bytes(header)


def _versioned_engine_name(mp: ModelsProcessor, model_name: str, suffix: str) -> str:
    return f"{mp.get_trt_engine_cache_prefix(model_name)}_{suffix}"


def _make_mp(tmp_path) -> ModelsProcessor:
    cache_root = tmp_path / "tensorrt-engines"
    cache_root.mkdir(parents=True, exist_ok=True)
    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.gpu_id = 0
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.provider_name = "TensorRT"
    mp.providers = [
        ("TensorrtExecutionProvider", {"device_id": 0}),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    mp.trt_ep_options = {
        "device_id": 0,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_root),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_root),
    }
    mp.model_lock = threading.RLock()
    mp.models = {}
    mp.models_path = {}
    mp.models_pending_build = set()
    mp.trt_shared_context_sessions = set()
    mp.force_unload_in_progress = False
    mp.deferred_unloads = {}
    mp._models_loading = set()
    mp._loaded_model_precisions = {}
    mp._last_probe_error_lines = {}
    mp._last_probe_failure_diagnostics = {}
    mp._build_cancel_event = threading.Event()
    mp._trt_build_session_count = 0
    mp._batch_build_callbacks = None
    mp.precision_preferences = TrtPrecisionPreferences(
        str(tmp_path / "trt_precision_preferences.json")
    )
    mp.main_window = cast(
        Any,
        SimpleNamespace(
            control={},
            video_processor=SimpleNamespace(processing=False, current_frame_number=0),
            model_loading_signal=MagicMock(),
            model_loaded_signal=MagicMock(),
        ),
    )
    return mp


def test_fp16_and_fp32_caches_coexist_without_overwriting(tmp_path):
    mp = _make_mp(tmp_path)
    onnx_file = tmp_path / "alphaface.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["AlphaFace"] = None
    mp.models_path["AlphaFace"] = str(onnx_file)

    fp16_dir = tmp_path / "tensorrt-engines" / "engine-fp16"
    fp32_dir = tmp_path / "tensorrt-engines" / "engine-fp32"
    fp16_dir.mkdir(parents=True)
    fp32_dir.mkdir(parents=True)

    eng_16 = _versioned_engine_name(mp, "AlphaFace", "111_0_fp16_sm120.engine")
    eng_32 = _versioned_engine_name(mp, "AlphaFace", "111_0_sm120.engine")
    (fp16_dir / "AlphaFace_ctx.onnx").write_bytes(eng_16.encode("utf-8"))
    (fp16_dir / eng_16).write_bytes(b"fp16-engine")
    (fp32_dir / "AlphaFace_ctx.onnx").write_bytes(eng_32.encode("utf-8"))
    (fp32_dir / eng_32).write_bytes(b"fp32-engine")

    # Default is FP16 -> resolves engine-fp16
    state, ctx, eng_dir = mp._resolve_valid_tensorrt_cache("AlphaFace", str(onnx_file))
    assert state == "EXPLICIT"
    assert ctx == str(fp16_dir / "AlphaFace_ctx.onnx")
    assert eng_dir == str(fp16_dir)

    # Switch preference to FP32 -> resolves engine-fp32 while keeping FP16 untouched
    mp.precision_preferences.set_model_precision("AlphaFace", PRECISION_FP32)
    state32, ctx32, eng_dir32 = mp._resolve_valid_tensorrt_cache(
        "AlphaFace", str(onnx_file)
    )
    assert state32 == "EXPLICIT"
    assert ctx32 == str(fp32_dir / "AlphaFace_ctx.onnx")
    assert eng_dir32 == str(fp32_dir)

    status = mp.get_model_engine_cache_status("AlphaFace")
    assert status["preferred_precision"] == PRECISION_FP32
    assert status["fp16_engine_ready"] is True
    assert status["fp32_engine_ready"] is True
    assert status["preferred_engine_ready"] is True
    assert status["fp16_cache_location"] == "engine-fp16"
    assert status["fp32_cache_location"] == "engine-fp32"

    # Deleting ONLY FP32 leaves FP16 completely intact
    assert mp.delete_model_engine_cache("AlphaFace", precision=PRECISION_FP32) is True
    assert not (fp32_dir / eng_32).exists()
    assert (fp16_dir / eng_16).exists()
    assert (fp16_dir / "AlphaFace_ctx.onnx").exists()


def test_legacy_untagged_cache_requires_migration_then_becomes_ready(
    tmp_path, monkeypatch
):
    env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    monkeypatch.setattr(
        "app.processors.models_processor.get_current_trt_runtime_env",
        lambda _gpu_id=0: env,
    )
    mp = _make_mp(tmp_path)
    cache_root = tmp_path / "tensorrt-engines"
    nested = cache_root / "tensorrt-engines"
    nested.mkdir(parents=True)

    onnx_file = tmp_path / "faceparser_resnet34.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["FaceParser"] = None
    mp.models_path["FaceParser"] = str(onnx_file)

    eng_16 = "FaceParser_555_0_fp16_sm120.engine"
    (cache_root / "FaceParser_ctx.onnx").write_bytes(eng_16.encode("utf-8"))
    (nested / eng_16).write_bytes(_make_ftrt_bytes(10, 16, 1, 11))

    # Strict version matching flags untagged legacy engine until migrated/tagged
    status = mp.get_model_engine_cache_status("FaceParser")
    assert status["fp16_engine_ready"] is False
    assert status["fp16_compat_status"] == COMPAT_UNTAGGED
    assert status["fp16_cache_location"] == "legacy"
    assert status["fp16_has_any_cache"] is True
    assert status["fp32_engine_ready"] is False

    # Audit classifies it as migratable; migrating moves + tags into engine-fp16/
    audit = mp.scan_tensorrt_engine_cache()
    assert len(audit.legacy_entries) == 1
    assert audit.legacy_entries[0].action == ACTION_MIGRATE_AND_TAG
    report = mp.migrate_legacy_and_untagged_engines(
        audit.legacy_entries, mode="migrate_and_tag"
    )
    assert report.errors == []
    assert len(report.migrated) == 1
    assert report.removed_empty_legacy_dir is True

    post_status = mp.get_model_engine_cache_status("FaceParser")
    assert post_status["fp16_engine_ready"] is True
    assert post_status["fp16_cache_location"] == "engine-fp16"


def test_clean_tensorrt_cache_with_dot_path_never_touches_cwd(tmp_path, monkeypatch):
    # Create a stray .engine file in a fake CWD and ensure cleaning a precision
    # subfolder with trt_engine_cache_path="." NEVER deletes anything in CWD.
    monkeypatch.chdir(tmp_path)
    stray_cwd_engine = tmp_path / "FaceParser_999_0_fp16_sm120.engine"
    stray_cwd_engine.write_bytes(b"must-survive")

    fp16_dir = tmp_path / "tensorrt-engines" / "engine-fp16"
    fp16_dir.mkdir(parents=True)
    target_ctx = fp16_dir / "FaceParser_ctx.onnx"
    target_eng = fp16_dir / "FaceParser_999_0_fp16_sm120.engine"
    target_ctx.write_bytes(target_eng.name.encode("utf-8"))
    target_eng.write_bytes(b"delete-me")

    mp = _make_mp(tmp_path)
    mp._clean_tensorrt_cache(
        "model_assets/faceparser_resnet34.onnx",
        {
            "trt_engine_cache_path": ".",
            "trt_ep_context_file_path": os.path.join(
                "tensorrt-engines", "engine-fp16", "FaceParser_ctx.onnx"
            ),
            "trt_engine_cache_prefix": "FaceParser",
        },
    )

    assert not target_ctx.exists()
    assert not target_eng.exists()
    assert stray_cwd_engine.exists()


def test_unload_models_with_changed_precision_only_unloads_mismatched(tmp_path):
    mp = _make_mp(tmp_path)
    s_alpha = object()
    s_parser = object()
    mp.models["AlphaFace"] = s_alpha
    mp.models["FaceParser"] = s_parser
    mp._loaded_model_precisions = {
        "AlphaFace": PRECISION_FP16,
        "FaceParser": PRECISION_FP16,
    }

    # Change ONLY AlphaFace to FP32
    mp.precision_preferences.set_model_precision("AlphaFace", PRECISION_FP32)
    unloaded = mp.unload_models_with_changed_precision()

    assert unloaded == ["AlphaFace"]
    assert mp.models["AlphaFace"] is None
    assert "AlphaFace" not in mp._loaded_model_precisions
    assert mp.models["FaceParser"] is s_parser


def test_detector_dynamic_profile_options_cover_512_and_640():
    from app.processors.models_data import trt_dynamic_shape_models

    for model_name in ("RetinaFace", "SCRFD2.5g"):
        assert model_name in trt_dynamic_shape_models
        opts = ModelsProcessor.get_trt_dynamic_profile_options(model_name)
        assert opts == {
            "trt_profile_min_shapes": "input.1:1x3x512x512",
            "trt_profile_opt_shapes": "input.1:1x3x640x640",
            "trt_profile_max_shapes": "input.1:1x3x640x640",
        }


def test_refldm_dynamic_profile_options_cover_all_33_dynamic_inputs():
    assert ModelsProcessor.get_trt_dynamic_profile_options("YoloFace8n") == {}
    assert ModelsProcessor.get_trt_dynamic_profile_options("Inswapper128") == {}

    opts = ModelsProcessor.get_trt_dynamic_profile_options("RefLDM_UNET_EXTERNAL_KV")
    assert set(opts.keys()) == {
        "trt_profile_min_shapes",
        "trt_profile_opt_shapes",
        "trt_profile_max_shapes",
    }

    min_entries = dict(
        item.split(":", 1) for item in opts["trt_profile_min_shapes"].split(",")
    )
    opt_entries = dict(
        item.split(":", 1) for item in opts["trt_profile_opt_shapes"].split(",")
    )
    max_entries = dict(
        item.split(":", 1) for item in opts["trt_profile_max_shapes"].split(",")
    )

    # 1 latent input + 32 external K/V inputs (16 attention layers x {k_ext, v_ext})
    assert len(min_entries) == 33
    assert len(opt_entries) == 33
    assert len(max_entries) == 33

    assert min_entries["x_noisy_plus_lq_latent"] == "1x16x64x64"
    assert opt_entries["x_noisy_plus_lq_latent"] == "1x16x64x64"
    assert max_entries["x_noisy_plus_lq_latent"] == "1x16x64x64"

    max_src = ModelsProcessor.REFLDM_KV_MAX_PROFILE_SOURCES
    # ds=2 (10 heads, 1024 tokens)
    assert min_entries["input_blocks_4_1_attention_k_ext"] == "1x10x32x1"
    assert opt_entries["input_blocks_4_1_attention_k_ext"] == "1x10x32x1024"
    assert (
        max_entries["input_blocks_4_1_attention_k_ext"] == f"1x10x32x{1024 * max_src}"
    )
    # ds=4 (10 heads, 256 tokens)
    assert min_entries["output_blocks_3_1_attention_v_ext"] == "1x10x32x1"
    assert opt_entries["output_blocks_3_1_attention_v_ext"] == "1x10x32x256"
    assert (
        max_entries["output_blocks_3_1_attention_v_ext"] == f"1x10x32x{256 * max_src}"
    )
    # ds=8 (20 heads, 64 tokens)
    assert min_entries["input_blocks_10_1_attention_k_ext"] == "1x20x32x1"
    assert opt_entries["input_blocks_10_1_attention_k_ext"] == "1x20x32x64"
    assert max_entries["input_blocks_10_1_attention_k_ext"] == f"1x20x32x{64 * max_src}"


@pytest.mark.parametrize(
    ("model_name", "onnx_filename"),
    [
        ("RefLDM_UNET_EXTERNAL_KV", "ref_ldm_unet_external_kv.onnx"),
        ("RetinaFace", "det_10g.onnx"),
        ("SCRFD2.5g", "scrfd_2.5g_bnkps.onnx"),
    ],
)
def test_dynamic_shape_model_skips_direct_ep_context_load_and_sets_profile_only_on_build(
    tmp_path,
    model_name,
    onnx_filename,
):
    from unittest.mock import patch

    onnx_file = tmp_path / onnx_filename
    onnx_file.write_bytes(b"onnx")

    fp16_dir = tmp_path / "tensorrt-engines" / "engine-fp16"
    fp16_dir.mkdir(parents=True)
    ctx_file = fp16_dir / f"{model_name}_ctx.onnx"

    mp_hit = _make_mp(tmp_path)
    eng_file = fp16_dir / _versioned_engine_name(
        mp_hit, model_name, "123_0_fp16_sm120.engine"
    )

    # --- Case 1: Cache HIT (existing engine) ---
    # Even with TrtContextMemorySharingToggle=False and _is_ep_context_safe_for_direct_load=True,
    # RefLDM_UNET_EXTERNAL_KV MUST load onnx_path (not *_ctx.onnx) and MUST NOT pass
    # trt_profile_*_shapes so ORT can reuse/expand existing profiles freely.
    ctx_file.write_bytes(eng_file.name.encode("utf-8"))
    eng_file.write_bytes(b"fp16-engine")

    mp_hit.provider_name = "TensorRT-Engine"
    mp_hit.models[model_name] = None
    mp_hit.models_path[model_name] = str(onnx_file)
    mp_hit._ensure_trt_ready_onnx = lambda _n, p: p
    mp_hit._is_ep_context_safe_for_direct_load = lambda *_a: True

    captured_hit: list[tuple[str, list]] = []

    def _fake_session_hit(path, sess_options=None, providers=None):
        captured_hit.append((path, providers))
        return object()

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            side_effect=_fake_session_hit,
        ),
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess = mp_hit.load_model(model_name)

    assert sess is not None
    assert len(captured_hit) == 1
    loaded_path, providers_hit = captured_hit[0]
    assert loaded_path == str(onnx_file)
    trt_opts_hit = dict(providers_hit[0][1])
    assert "trt_profile_min_shapes" not in trt_opts_hit
    assert "trt_profile_opt_shapes" not in trt_opts_hit
    assert "trt_profile_max_shapes" not in trt_opts_hit

    # --- Case 2: Cache MISS (fresh build) ---
    # Must pass trt_profile_*_shapes to the build probe, then strip them once cached
    # before creating the live InferenceSession (which still loads onnx_path).
    ctx_file.unlink()
    eng_file.unlink()

    mp_miss = _make_mp(tmp_path)
    mp_miss.provider_name = "TensorRT-Engine"
    mp_miss.models[model_name] = None
    mp_miss.models_path[model_name] = str(onnx_file)
    mp_miss._ensure_trt_ready_onnx = lambda _n, p: p
    mp_miss._is_ep_context_safe_for_direct_load = lambda *_a: True
    mp_miss._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: 30.0,
        record=lambda _n, _s: None,
    )
    mp_miss.build_dialog_show = MagicMock()
    mp_miss.build_dialog_stage = MagicMock()
    mp_miss.build_dialog_hide = MagicMock()

    probe_trt_opts_snapshot: list[dict[str, Any]] = []
    captured_miss: list[tuple[str, list]] = []

    def _fake_probe(_onnx_path, _providers, trt_opts, _so, _name, timeout_seconds=900):
        probe_trt_opts_snapshot.append(dict(trt_opts))
        ctx_file.write_bytes(eng_file.name.encode("utf-8"))
        eng_file.write_bytes(b"built-fp16-engine")
        return 0

    def _fake_session_miss(path, sess_options=None, providers=None):
        captured_miss.append((path, providers))
        return object()

    mp_miss._run_build_probe = _fake_probe

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            side_effect=_fake_session_miss,
        ),
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess_miss = mp_miss.load_model(model_name)

    assert sess_miss is not None
    assert len(probe_trt_opts_snapshot) == 1
    assert "trt_profile_min_shapes" in probe_trt_opts_snapshot[0]
    assert "trt_profile_opt_shapes" in probe_trt_opts_snapshot[0]
    assert "trt_profile_max_shapes" in probe_trt_opts_snapshot[0]

    assert len(captured_miss) == 1
    loaded_path_miss, providers_miss = captured_miss[0]
    assert loaded_path_miss == str(onnx_file)
    trt_opts_live = dict(providers_miss[0][1])
    assert "trt_profile_min_shapes" not in trt_opts_live
    assert "trt_profile_opt_shapes" not in trt_opts_live
    assert "trt_profile_max_shapes" not in trt_opts_live


def test_engine_matches_precision_for_fp16_bf16_fp32_and_legacy_bool():
    assert (
        ModelsProcessor._engine_matches_precision(
            "M_1_0_fp16_sm120.engine", PRECISION_FP16
        )
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision(
            "M_1_0_fp16_sm120.engine", PRECISION_BF16
        )
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision(
            "M_1_0_fp16_sm120.engine", PRECISION_FP32
        )
        is False
    )

    assert (
        ModelsProcessor._engine_matches_precision(
            "M_1_0_bf16_sm120.engine", PRECISION_BF16
        )
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision(
            "M_1_0_bf16_sm120.engine", PRECISION_FP16
        )
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision(
            "M_1_0_bf16_sm120.engine", PRECISION_FP32
        )
        is False
    )

    assert (
        ModelsProcessor._engine_matches_precision("M_1_0_sm120.engine", PRECISION_FP32)
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("M_1_0_sm120.engine", PRECISION_FP16)
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision("M_1_0_sm120.engine", PRECISION_BF16)
        is False
    )

    # Legacy bool compatibility
    assert (
        ModelsProcessor._engine_matches_precision("M_1_0_fp16_sm120.engine", True)
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("M_1_0_sm120.engine", False) is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("M_1_0_bf16_sm120.engine", False)
        is False
    )


def test_three_precision_folders_coexist_with_bf16(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    mp = _make_mp(tmp_path)
    onnx_file = tmp_path / "alphaface.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["AlphaFace"] = None
    mp.models_path["AlphaFace"] = str(onnx_file)

    fp16_dir = tmp_path / "tensorrt-engines" / "engine-fp16"
    bf16_dir = tmp_path / "tensorrt-engines" / "engine-bf16"
    fp32_dir = tmp_path / "tensorrt-engines" / "engine-fp32"
    fp16_dir.mkdir(parents=True)
    bf16_dir.mkdir(parents=True)
    fp32_dir.mkdir(parents=True)

    eng_16 = _versioned_engine_name(mp, "AlphaFace", "111_0_fp16_sm120.engine")
    eng_bf16 = _versioned_engine_name(mp, "AlphaFace", "111_0_bf16_sm120.engine")
    eng_32 = _versioned_engine_name(mp, "AlphaFace", "111_0_sm120.engine")
    (fp16_dir / "AlphaFace_ctx.onnx").write_bytes(eng_16.encode("utf-8"))
    (fp16_dir / eng_16).write_bytes(b"fp16")
    (bf16_dir / "AlphaFace_ctx.onnx").write_bytes(eng_bf16.encode("utf-8"))
    (bf16_dir / eng_bf16).write_bytes(b"bf16")
    (fp32_dir / "AlphaFace_ctx.onnx").write_bytes(eng_32.encode("utf-8"))
    (fp32_dir / eng_32).write_bytes(b"fp32")

    mp.precision_preferences.set_model_precision("AlphaFace", PRECISION_BF16)
    state, ctx, eng_dir = mp._resolve_valid_tensorrt_cache("AlphaFace", str(onnx_file))
    assert state == "EXPLICIT"
    assert ctx == str(bf16_dir / "AlphaFace_ctx.onnx")
    assert eng_dir == str(bf16_dir)

    status = mp.get_model_engine_cache_status("AlphaFace")
    assert status["preferred_precision"] == PRECISION_BF16
    assert status["fp16_whitelisted"] is True
    assert status["bf16_whitelisted"] is True
    assert status["strict_fp32"] is False
    assert status["fp16_engine_ready"] is True
    assert status["bf16_engine_ready"] is True
    assert status["fp32_engine_ready"] is True
    assert status["preferred_engine_ready"] is True
    assert status["bf16_cache_location"] == "engine-bf16"

    # Deleting ONLY BF16 leaves FP16 and FP32 intact.
    assert mp.delete_model_engine_cache("AlphaFace", precision=PRECISION_BF16) is True
    assert not (bf16_dir / eng_bf16).exists()
    assert (fp16_dir / eng_16).exists()
    assert (fp32_dir / eng_32).exists()


def test_load_model_applies_opt_level_bf16_retries_and_clears_timing_cache_before_each_retry(
    tmp_path, monkeypatch
):
    from unittest.mock import patch

    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    monkeypatch.setattr("app.processors.models_processor.time.sleep", lambda _s: None)

    mp = _make_mp(tmp_path)
    mp.provider_name = "TensorRT-Engine"
    onnx_file = tmp_path / "GFPGANv1.4.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["GFPGANv1.4"] = None
    mp.models_path["GFPGANv1.4"] = str(onnx_file)
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: 20.0,
        record=lambda _n, _s: None,
    )
    mp.build_dialog_show = MagicMock()
    mp.build_dialog_stage = MagicMock()
    mp.build_dialog_log = MagicMock()
    mp.build_dialog_hide = MagicMock()

    # Configure GFPGANv1.4 to BF16, manual opt_level=1, max_retries=3.
    mp.precision_preferences.set_model_precision("GFPGANv1.4", PRECISION_BF16)
    mp.precision_preferences.set_model_opt_level("GFPGANv1.4", 1)
    mp.precision_preferences.set_probe_max_retries(3)

    cache_root = tmp_path / "tensorrt-engines"
    timing_file = cache_root / "TensorrtExecutionProvider_TRTKernel_sm120.timing"
    unrelated_engine = cache_root / "KeepMe_1_0_sm120.engine"
    timing_file.write_bytes(b"stale-timing-data")
    unrelated_engine.write_bytes(b"keep-engine")

    probe_calls: list[dict[str, Any]] = []
    timing_exists_at_attempt: list[bool] = []

    def _failing_probe(
        _onnx_path, _providers, trt_opts, _so, name, timeout_seconds=900
    ):
        probe_calls.append(dict(trt_opts))
        timing_exists_at_attempt.append(timing_file.exists())
        # Simulate TensorRT writing/updating a timing cache file during the failed build.
        timing_file.write_bytes(f"attempt-{len(probe_calls)}-timing".encode("utf-8"))
        mp._last_probe_error_lines[name] = [
            "[E:onnxruntime:, trt.cc] synthetic tactic crash"
        ]
        return 3221225477

    mp._run_build_probe = _failing_probe

    with (
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess = mp.load_model("GFPGANv1.4")

    assert sess is None
    # Exactly 3 attempts, NO automatic opt_level step-down (all attempts kept opt_level=1).
    assert len(probe_calls) == 3
    assert [c["trt_builder_optimization_level"] for c in probe_calls] == [1, 1, 1]
    assert all(c.get("trt_bf16_enable") is True for c in probe_calls)
    assert all(c.get("trt_fp16_enable") is False for c in probe_calls)
    assert all(
        "engine-bf16" in str(c.get("trt_ep_context_file_path", "")) for c in probe_calls
    )

    # Pre-existing timing cache was present on attempt 1, then wiped BEFORE
    # attempts 2 and 3 (even though each failed attempt wrote a new timing file),
    # and also wiped after the final failed attempt.
    assert timing_exists_at_attempt == [True, False, False]
    assert not timing_file.exists()
    assert unrelated_engine.exists()

    diag = mp.get_last_probe_failure_diagnosis("GFPGANv1.4")
    assert "0xC0000005" in diag
    assert "BF16" in diag
    assert "opt_level=1" in diag
    assert "synthetic tactic crash" in diag
    assert "cleared the shared tensorrt timing cache" in diag.lower()


def test_load_model_retry_succeeds_after_clearing_stale_timing_cache(
    tmp_path, monkeypatch
):
    from unittest.mock import patch

    monkeypatch.setattr("app.processors.models_processor.time.sleep", lambda _s: None)

    mp = _make_mp(tmp_path)
    mp.provider_name = "TensorRT-Engine"
    onnx_file = tmp_path / "GFPGANv1.4.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["GFPGANv1.4"] = None
    mp.models_path["GFPGANv1.4"] = str(onnx_file)
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: 20.0,
        record=lambda _n, _s: None,
    )
    mp.build_dialog_show = MagicMock()
    mp.build_dialog_stage = MagicMock()
    mp.build_dialog_log = MagicMock()
    mp.build_dialog_hide = MagicMock()
    mp.precision_preferences.set_model_precision("GFPGANv1.4", PRECISION_FP32)
    mp.precision_preferences.set_probe_max_retries(3)

    cache_root = tmp_path / "tensorrt-engines"
    timing_file = cache_root / "TensorrtExecutionProvider_cache_sm120.timing"
    timing_file.write_bytes(b"bad-tactic-timings")

    timing_present_on_attempt: list[bool] = []

    def _probe_succeeds_without_stale_timing(
        _onnx_path, _providers, _trt_opts, _so, _name, timeout_seconds=900
    ):
        has_stale = timing_file.exists()
        timing_present_on_attempt.append(has_stale)
        if has_stale:
            return 3221225477
        fp32_dir = cache_root / "engine-fp32"
        fp32_dir.mkdir(parents=True, exist_ok=True)
        eng = _versioned_engine_name(mp, "GFPGANv1.4", "1_0_sm120.engine")
        (fp32_dir / "GFPGANv1.4_ctx.onnx").write_bytes(eng.encode("utf-8"))
        (fp32_dir / eng).write_bytes(b"fresh-fp32-engine")
        return 0

    mp._run_build_probe = _probe_succeeds_without_stale_timing
    fake_session = object()

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            return_value=fake_session,
        ),
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess = mp.load_model("GFPGANv1.4")

    assert sess is fake_session
    assert timing_present_on_attempt == [True, False]
    assert not timing_file.exists()


def test_load_model_omits_trt_bf16_enable_when_fp32_or_fp16(tmp_path):
    from unittest.mock import patch

    mp = _make_mp(tmp_path)
    mp.provider_name = "TensorRT-Engine"
    onnx_file = tmp_path / "GFPGANv1.4.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["GFPGANv1.4"] = None
    mp.models_path["GFPGANv1.4"] = str(onnx_file)
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: 20.0,
        record=lambda _n, _s: None,
    )
    mp.build_dialog_show = MagicMock()
    mp.build_dialog_stage = MagicMock()
    mp.build_dialog_log = MagicMock()
    mp.build_dialog_hide = MagicMock()
    mp.precision_preferences.set_model_precision("GFPGANv1.4", PRECISION_FP32)
    mp.precision_preferences.set_probe_max_retries(1)

    seen_opts: list[dict[str, Any]] = []

    def _probe(_onnx_path, _providers, trt_opts, _so, _name, timeout_seconds=900):
        seen_opts.append(dict(trt_opts))
        fp32_dir = tmp_path / "tensorrt-engines" / "engine-fp32"
        fp32_dir.mkdir(parents=True, exist_ok=True)
        eng = _versioned_engine_name(mp, "GFPGANv1.4", "1_0_sm120.engine")
        (fp32_dir / "GFPGANv1.4_ctx.onnx").write_bytes(eng.encode("utf-8"))
        (fp32_dir / eng).write_bytes(b"fp32")
        return 0

    mp._run_build_probe = _probe

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            return_value=object(),
        ),
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess = mp.load_model("GFPGANv1.4")

    assert sess is not None
    assert len(seen_opts) == 1
    assert "trt_bf16_enable" not in seen_opts[0]
    assert seen_opts[0]["trt_fp16_enable"] is False


def test_strict_ort_mismatch_triggers_probe_cleans_stale_and_shows_rebuild_reason(
    tmp_path, monkeypatch
):
    from unittest.mock import patch

    cur_env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    monkeypatch.setattr(
        "app.processors.models_processor.get_current_trt_runtime_env",
        lambda _gpu_id=0: cur_env,
    )

    mp = _make_mp(tmp_path)
    mp.provider_name = "TensorRT-Engine"
    onnx_file = tmp_path / "alphaface.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["AlphaFace"] = None
    mp.models_path["AlphaFace"] = str(onnx_file)
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: 10.0,
        record=lambda _n, _s: None,
    )
    mp.build_dialog_show = MagicMock()
    mp.build_dialog_stage = MagicMock()
    mp.build_dialog_log = MagicMock()
    mp.build_dialog_hide = MagicMock()

    fp16_dir = tmp_path / "tensorrt-engines" / "engine-fp16"
    fp16_dir.mkdir(parents=True)
    stale_eng = "AlphaFace_ort1.31.0_trt10.16.1.11_111_0_fp16_sm120.engine"
    (fp16_dir / "AlphaFace_ctx.onnx").write_bytes(stale_eng.encode("utf-8"))
    (fp16_dir / stale_eng).write_bytes(_make_ftrt_bytes(10, 16, 1, 11))

    # Shared timing cache should NOT be cleared for ORT-only mismatch
    timing_file = (
        tmp_path / "tensorrt-engines" / "TensorrtExecutionProvider_cache_sm120.timing"
    )
    timing_file.write_bytes(b"timing")

    status = mp.get_model_engine_cache_status("AlphaFace")
    assert status["fp16_engine_ready"] is False
    assert status["fp16_compat_status"] == COMPAT_OUTDATED
    assert "ORT 1.31.0 → 1.32.0" in status["fp16_compat_reason"]

    probe_opts_seen: list[dict[str, Any]] = []
    stale_existed_during_probe: list[bool] = []

    def _probe(_onnx_path, _providers, trt_opts, _so, _name, timeout_seconds=900):
        probe_opts_seen.append(dict(trt_opts))
        stale_existed_during_probe.append((fp16_dir / stale_eng).exists())
        new_eng = f"{trt_opts['trt_engine_cache_prefix']}_111_0_fp16_sm120.engine"
        (fp16_dir / "AlphaFace_ctx.onnx").write_bytes(new_eng.encode("utf-8"))
        (fp16_dir / new_eng).write_bytes(_make_ftrt_bytes(10, 16, 1, 11))
        return 0

    mp._run_build_probe = _probe

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            return_value=object(),
        ),
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess = mp.load_model("AlphaFace")

    assert sess is not None
    assert len(probe_opts_seen) == 1
    assert (
        probe_opts_seen[0]["trt_engine_cache_prefix"]
        == "AlphaFace_ort1.32.0_trt10.16.1.11"
    )
    # Stale ORT 1.31.0 engine was cleaned BEFORE probing!
    assert stale_existed_during_probe == [False]
    assert timing_file.exists()

    # Option B rebuild dialog showed exact reason!
    mp.build_dialog_show.emit.assert_called_once()
    title, label = mp.build_dialog_show.emit.call_args[0][:2]
    assert "Rebuilding" in title
    assert "ORT 1.31.0 → 1.32.0" in label


def test_trt_header_and_sm_mismatch_clear_timing_cache_and_stamp_ctx_metadata(
    tmp_path, monkeypatch
):
    from unittest.mock import patch
    import onnx
    from onnx import TensorProto, helper

    cur_env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    monkeypatch.setattr(
        "app.processors.models_processor.get_current_trt_runtime_env",
        lambda _gpu_id=0: cur_env,
    )

    mp = _make_mp(tmp_path)
    mp.provider_name = "TensorRT-Engine"
    onnx_file = tmp_path / "alphaface.onnx"
    onnx_file.write_bytes(b"onnx")
    mp.models["AlphaFace"] = None
    mp.models_path["AlphaFace"] = str(onnx_file)
    mp.precision_preferences.set_model_opt_level("AlphaFace", 2)
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: 10.0,
        record=lambda _n, _s: None,
    )
    mp.build_dialog_show = MagicMock()
    mp.build_dialog_stage = MagicMock()
    mp.build_dialog_log = MagicMock()
    mp.build_dialog_hide = MagicMock()

    fp16_dir = tmp_path / "tensorrt-engines" / "engine-fp16"
    fp16_dir.mkdir(parents=True)
    # Untagged file with OLD TRT 10.15.0.1 binary header + wrong sm89
    stale_eng = "AlphaFace_111_0_fp16_sm89.engine"
    (fp16_dir / "AlphaFace_ctx.onnx").write_bytes(stale_eng.encode("utf-8"))
    (fp16_dir / stale_eng).write_bytes(_make_ftrt_bytes(10, 15, 0, 1))

    timing_file = (
        tmp_path / "tensorrt-engines" / "TensorrtExecutionProvider_cache_sm89.timing"
    )
    timing_file.write_bytes(b"stale-timing")

    def _probe(_onnx_path, _providers, trt_opts, _so, _name, timeout_seconds=900):
        new_eng = f"{trt_opts['trt_engine_cache_prefix']}_111_0_fp16_sm120.engine"
        # Write a real ONNX EPContext model so metadata stamping is exercised end-to-end
        inp = helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, 64, 64])
        out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 64, 64])
        node = helper.make_node(
            "EPContext",
            inputs=["in"],
            outputs=["out"],
            domain="com.microsoft",
            ep_cache_context=os.path.join(".", new_eng),
        )
        model = helper.make_model(
            helper.make_graph([node], "g", [inp], [out]),
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft", 1),
            ],
        )
        onnx.save(model, str(fp16_dir / "AlphaFace_ctx.onnx"))
        (fp16_dir / new_eng).write_bytes(_make_ftrt_bytes(10, 16, 1, 11))
        return 0

    mp._run_build_probe = _probe

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            return_value=object(),
        ),
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        sess = mp.load_model("AlphaFace")

    assert sess is not None
    # Timing cache was cleared automatically due to TRT/SM mismatch!
    assert not timing_file.exists()
    # Option B dialog mentioned TRT & GPU mismatch
    label = mp.build_dialog_show.emit.call_args[0][1]
    assert "TRT 10.15.0.1 → 10.16.1.11" in label
    assert "GPU sm_89 → sm_120" in label

    # Metadata stamped onto *_ctx.onnx
    meta = read_ctx_metadata(str(fp16_dir / "AlphaFace_ctx.onnx"))
    assert meta["vmf_ort_version"] == "1.32.0"
    assert meta["vmf_trt_version"] == "10.16.1.11"
    assert meta["vmf_gpu_sm"] == "sm120"
    assert meta["vmf_opt_level"] == "2"


def test_scan_rejects_disallowed_legacy_fp16_and_delete_removes_outdated(
    tmp_path, monkeypatch
):
    cur_env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    monkeypatch.setattr(
        "app.processors.models_processor.get_current_trt_runtime_env",
        lambda _gpu_id=0: cur_env,
    )
    mp = _make_mp(tmp_path)
    cache_root = tmp_path / "tensorrt-engines"
    nested = cache_root / "tensorrt-engines"
    nested.mkdir(parents=True)

    # Inswapper128 is NOT on fp16_safe_models_list (unsafe in FP16)
    ins_onnx = tmp_path / "inswapper_128.fp16.onnx"
    ins_onnx.write_bytes(b"onnx")
    mp.models["Inswapper128"] = None
    mp.models_path["Inswapper128"] = str(ins_onnx)

    ins_eng = "Inswapper128_999_0_fp16_sm120.engine"
    (cache_root / "Inswapper128_ctx.onnx").write_bytes(ins_eng.encode("utf-8"))
    (nested / ins_eng).write_bytes(_make_ftrt_bytes(10, 16, 1, 11))

    # AlphaFace has an outdated engine in engine-fp16
    af_onnx = tmp_path / "alphaface.onnx"
    af_onnx.write_bytes(b"onnx")
    mp.models["AlphaFace"] = None
    mp.models_path["AlphaFace"] = str(af_onnx)
    fp16_dir = cache_root / "engine-fp16"
    fp16_dir.mkdir(parents=True)
    old_af_eng = "AlphaFace_ort1.30.0_trt10.15.0.1_111_0_fp16_sm120.engine"
    (fp16_dir / "AlphaFace_ctx.onnx").write_bytes(old_af_eng.encode("utf-8"))
    (fp16_dir / old_af_eng).write_bytes(_make_ftrt_bytes(10, 15, 0, 1))

    audit = mp.scan_tensorrt_engine_cache()
    assert len(audit.legacy_entries) == 1
    assert audit.legacy_entries[0].model_name == "Inswapper128"
    assert audit.legacy_entries[0].action == ACTION_INCOMPATIBLE
    assert "disallowed" in audit.legacy_entries[0].reason.lower()

    assert len(audit.outdated_entries) == 1
    assert audit.outdated_entries[0].model_name == "AlphaFace"

    # delete_model_engine_cache must delete outdated cache cleanly too
    assert mp.delete_model_engine_cache("AlphaFace", precision=PRECISION_FP16) is True
    assert not (fp16_dir / old_af_eng).exists()
    assert not (fp16_dir / "AlphaFace_ctx.onnx").exists()
