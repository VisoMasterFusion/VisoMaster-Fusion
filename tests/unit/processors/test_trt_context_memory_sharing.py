"""Unit tests for TensorRT hybrid context memory sharing toggle behavior."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from app.processors.models_data import (
    trt_context_memory_sharing_models,
    trt_dynamic_shape_models,
)
from app.processors.models_processor import ModelsProcessor

_ISOLATED_DEFAULT_TRT_CACHE = os.path.join(
    tempfile.gettempdir(), "vmf_test_isolated_trt_cache"
)


def _make_processor(
    *,
    provider_name: str = "TensorRT",
    control: dict | None = None,
    cache_dir: str | Path | None = None,
) -> ModelsProcessor:
    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.provider_name = provider_name
    mp.providers = [
        ("TensorrtExecutionProvider", {"device_id": 0}),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    mp.trt_ep_options = {
        "device_id": 0,
        "trt_engine_cache_path": (
            str(cache_dir) if cache_dir is not None else _ISOLATED_DEFAULT_TRT_CACHE
        ),
    }
    mp.model_lock = threading.RLock()
    mp.models = {}
    mp.models_path = {}
    mp.models_pending_build = set()
    mp.trt_shared_context_sessions = set()
    mp.force_unload_in_progress = False
    mp.deferred_unloads = {}
    mp._models_loading = set()
    mp.main_window = cast(
        Any,
        SimpleNamespace(
            control={} if control is None else dict(control),
            video_processor=SimpleNamespace(processing=False, current_frame_number=0),
        ),
    )
    return mp


def test_is_trt_context_memory_sharing_enabled_reads_control_with_false_default():
    mp = _make_processor(control={})
    assert mp.is_trt_context_memory_sharing_enabled() is False

    mp.main_window.control["TrtContextMemorySharingToggle"] = True
    assert mp.is_trt_context_memory_sharing_enabled() is True

    mp.main_window.control["TrtContextMemorySharingToggle"] = False
    assert mp.is_trt_context_memory_sharing_enabled() is False

    mp.main_window = SimpleNamespace(control=None)
    assert mp.is_trt_context_memory_sharing_enabled() is False


def test_unload_mismatched_heavy_trt_models_when_disabling_and_enabling():
    heavy_model = trt_context_memory_sharing_models[0]
    light_model = "RetinaFace"

    heavy_session = object()
    light_session = object()

    mp = _make_processor(
        provider_name="TensorRT",
        control={"KeepModelsAliveToggle": True, "TrtContextMemorySharingToggle": True},
    )
    mp.models[heavy_model] = heavy_session
    mp.models[light_model] = light_session
    mp.trt_shared_context_sessions.add(id(heavy_session))

    assert mp.has_mismatched_trt_shared_context_models(True) is False
    assert mp.has_mismatched_trt_shared_context_models(False) is True

    # Disabling sharing must force-unload the shared heavy model even with KeepModelsAliveToggle=True,
    # while leaving lightweight models untouched.
    unloaded = mp.unload_mismatched_trt_shared_context_models(False)
    assert unloaded == [heavy_model]
    assert mp.models[heavy_model] is None
    assert id(heavy_session) not in mp.trt_shared_context_sessions
    assert mp.models[light_model] is light_session
    assert mp.force_unload_in_progress is False

    # Re-load heavy model without shared context, then re-enable sharing -> mismatched again.
    private_heavy_session = object()
    mp.models[heavy_model] = private_heavy_session
    assert mp.has_mismatched_trt_shared_context_models(False) is False
    assert mp.has_mismatched_trt_shared_context_models(True) is True

    unloaded_on_enable = mp.unload_mismatched_trt_shared_context_models(True)
    assert unloaded_on_enable == [heavy_model]
    assert mp.models[heavy_model] is None


def test_unload_mismatched_is_noop_on_non_tensorrt_provider():
    heavy_model = trt_context_memory_sharing_models[0]
    heavy_session = object()

    mp = _make_processor(provider_name="CUDA")
    mp.models[heavy_model] = heavy_session

    assert mp.has_mismatched_trt_shared_context_models(True) is False
    assert mp.has_mismatched_trt_shared_context_models(False) is False
    assert mp.unload_mismatched_trt_shared_context_models(False) == []
    assert mp.models[heavy_model] is heavy_session


def test_load_model_respects_trt_context_memory_sharing_toggle(tmp_path):
    heavy_model = "FaceParser"
    assert heavy_model in trt_context_memory_sharing_models

    captured_providers: list = []

    def fake_inference_session(path, sess_options=None, providers=None):
        captured_providers.append(providers)
        return object()

    for toggle_value in (True, False):
        captured_providers.clear()
        mp = _make_processor(
            provider_name="TensorRT",
            control={"TrtContextMemorySharingToggle": toggle_value},
            cache_dir=tmp_path / "tensorrt-engines",
        )
        mp.models[heavy_model] = None
        mp.models_path[heavy_model] = "dummy_face_parser.onnx"
        mp.main_window.model_loading_signal = MagicMock()
        mp.main_window.model_loaded_signal = MagicMock()
        mp._ensure_trt_ready_onnx = lambda _name, p: p
        mp._check_tensorrt_cache_state = lambda _name, _p: "EXPLICIT"

        with (
            patch(
                "app.processors.models_processor.onnxruntime.InferenceSession",
                side_effect=fake_inference_session,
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
            session = mp.load_model(heavy_model)

        assert session is not None
        trt_opts = dict(captured_providers[0][0][1])
        assert trt_opts["trt_context_memory_sharing_enable"] is toggle_value
        assert (id(session) in mp.trt_shared_context_sessions) is toggle_value


def test_load_model_skips_direct_ep_context_when_trt_context_memory_sharing_enabled(
    tmp_path,
):
    """ORT EPContext (*_ctx.onnx) fails enqueueV3 with setDeviceMemory(nullptr) when
    trt_context_memory_sharing_enable=True; heavy models must load onnx_path directly
    while non-sharing loads still use the fast EPContext path."""
    heavy_model = "RefLDMVAEEncoder"
    light_model = "Inswapper128ArcFace"
    dynamic_model = "RetinaFace"
    assert heavy_model in trt_context_memory_sharing_models
    assert light_model not in trt_context_memory_sharing_models
    assert light_model not in trt_dynamic_shape_models
    assert dynamic_model in trt_dynamic_shape_models

    onnx_file = tmp_path / "model.onnx"
    ctx_file = tmp_path / "model_ctx.onnx"
    onnx_file.write_bytes(b"onnx")
    ctx_file.write_bytes(b"ctx")

    cases = [
        # (model_name, toggle_enabled, expected_load_path, expected_sharing)
        (heavy_model, True, str(onnx_file), True),
        (heavy_model, False, str(ctx_file), False),
        (light_model, True, str(ctx_file), False),
        (dynamic_model, True, str(onnx_file), False),
    ]

    for model_name, toggle_value, expected_path, expected_sharing in cases:
        captured: list[tuple[str, list]] = []

        def fake_inference_session(path, sess_options=None, providers=None):
            captured.append((path, providers))
            return object()

        mp = _make_processor(
            provider_name="TensorRT-Engine",
            control={"TrtContextMemorySharingToggle": toggle_value},
            cache_dir=tmp_path / "tensorrt-engines",
        )
        mp.models[model_name] = None
        mp.models_path[model_name] = str(onnx_file)
        mp.main_window.model_loading_signal = MagicMock()
        mp.main_window.model_loaded_signal = MagicMock()
        mp._ensure_trt_ready_onnx = lambda _name, p: p
        mp._resolve_valid_tensorrt_cache = lambda _name, _p: (
            "EXPLICIT",
            str(ctx_file),
            str(tmp_path),
        )
        mp._is_ep_context_safe_for_direct_load = lambda *_a: True

        with (
            patch(
                "app.processors.models_processor.onnxruntime.InferenceSession",
                side_effect=fake_inference_session,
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
            session = mp.load_model(model_name)

        assert session is not None
        assert len(captured) == 1
        loaded_path, providers = captured[0]
        assert loaded_path == expected_path
        trt_opts = dict(providers[0][1])
        assert trt_opts["trt_context_memory_sharing_enable"] is expected_sharing


def test_rtx_load_keeps_its_precision_when_the_provider_changes_meanwhile(tmp_path):
    """Inswapper128 runs in FP16 on RTX, and never on TensorRT."""
    from app.processors.utils import trt_rtx

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"onnx")
    mp = _make_processor(provider_name="TensorRT-RTX", cache_dir=tmp_path / "engines")
    mp.models["Inswapper128"] = None
    mp.models_path["Inswapper128"] = str(onnx_file)
    mp.main_window.model_loading_signal = MagicMock()
    mp.main_window.model_loaded_signal = MagicMock()
    mp.models_data = {}
    mp.cuda_ep_options = {}
    mp._batch_build_callbacks = {}  # no build window

    def _switch_provider(_model_name):
        mp.provider_name = "TensorRT"
        return 3

    mp.get_model_opt_level = _switch_provider
    with (
        patch.object(trt_rtx, "create_session") as create,
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            return_value=SimpleNamespace(log_severity_level=3),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        mp.load_model("Inswapper128")
    assert mp.get_model_precision("Inswapper128") != "fp16"
    assert create.call_args.kwargs["precision"] == "fp16"


def test_control_action_commits_value_and_reloads_only_when_needed():
    from app.ui.widgets.actions import control_actions

    heavy_model = trt_context_memory_sharing_models[0]
    heavy_session = object()

    mp = _make_processor(
        provider_name="TensorRT",
        control={"TrtContextMemorySharingToggle": True},
    )
    mp.models[heavy_model] = heavy_session
    mp.trt_shared_context_sessions.add(id(heavy_session))

    stop_processing = MagicMock()
    main_window = SimpleNamespace(
        control={"TrtContextMemorySharingToggle": True},
        models_processor=mp,
        video_processor=SimpleNamespace(stop_processing=stop_processing),
    )

    with patch(
        "app.ui.widgets.actions.control_actions.common_widget_actions.update_gpu_memory_progressbar"
    ) as mock_vram:
        control_actions.handle_trt_context_memory_sharing_toggle(main_window, False)

    assert main_window.control["TrtContextMemorySharingToggle"] is False
    stop_processing.assert_called_once()
    assert mp.models[heavy_model] is None
    mock_vram.assert_called_once_with(main_window)

    # Calling again with no mismatched models should not stop processing.
    stop_processing.reset_mock()
    with patch(
        "app.ui.widgets.actions.control_actions.common_widget_actions.update_gpu_memory_progressbar"
    ) as mock_vram:
        control_actions.handle_trt_context_memory_sharing_toggle(main_window, False)

    stop_processing.assert_not_called()
    mock_vram.assert_not_called()


# ---------------------------------------------------------------------------
# TensorRT engine cache discovery, precision validation, and build lifecycle
# ---------------------------------------------------------------------------


def _bare_trt_mp(**attrs: Any) -> ModelsProcessor:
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
        "trt_engine_cache_path": _ISOLATED_DEFAULT_TRT_CACHE,
    }
    mp.model_lock = threading.RLock()
    mp.dfm_inference_lock = threading.Lock()
    mp.models = {}
    mp.models_path = {}
    mp.dfm_models = {}
    mp.clip_session = []
    mp.models_pending_build = set()
    mp.trt_shared_context_sessions = set()
    mp.force_unload_in_progress = False
    mp.deferred_unloads = {}
    mp._models_loading = set()
    mp._build_cancel_event = threading.Event()
    mp._trt_build_session_count = 0
    mp.face_denoiser = None
    mp.main_window = cast(
        Any,
        SimpleNamespace(
            control={},
            parameters={},
            default_parameters={},
            current_widget_parameters={},
            markers={},
            video_processor=SimpleNamespace(processing=False, current_frame_number=0),
            model_loading_signal=MagicMock(),
            model_loaded_signal=MagicMock(),
        ),
    )
    for k, v in attrs.items():
        setattr(mp, k, v)
    return mp


def test_trt_cache_spaces_sibling_isolation_and_multi_engine(tmp_path):
    cache_dir = tmp_path / "tensorrt-engines"
    nested_dir = cache_dir / "tensorrt-engines"
    nested_dir.mkdir(parents=True)

    mp = _bare_trt_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(cache_dir)},
        models_path={
            "InStyleSwapper256 Version A": "model_assets/InStyleSwapper256_A.onnx",
            "LivePortraitWarping": "model_assets/warping_module.onnx",
            "PerformRecastWarping": "model_assets/performrecast_onnx/warping_module.onnx",
        },
    )

    eng1 = f"{mp.get_trt_engine_cache_prefix('InStyleSwapper256 Version A')}_0.engine"
    eng2 = f"{mp.get_trt_engine_cache_prefix('InStyleSwapper256 Version A')}_1.engine"
    (cache_dir / "InStyleSwapper256 Version A_ctx.onnx").write_bytes(
        b"\x00\x12"
        + eng1.encode("utf-8")
        + b"\x00\x12"
        + eng2.encode("utf-8")
        + b"\x00"
    )
    (nested_dir / eng1).write_bytes(b"e1")
    assert (
        mp._check_tensorrt_cache_state(
            "InStyleSwapper256 Version A", "model_assets/InStyleSwapper256_A.onnx"
        )
        is None
    )
    # Split across root + nested must NOT report valid cache
    (cache_dir / eng2).write_bytes(b"e2-root")
    assert (
        mp._check_tensorrt_cache_state(
            "InStyleSwapper256 Version A", "model_assets/InStyleSwapper256_A.onnx"
        )
        is None
    )
    (cache_dir / eng2).unlink()
    (nested_dir / eng2).write_bytes(b"e2")
    assert (
        mp._check_tensorrt_cache_state(
            "InStyleSwapper256 Version A", "model_assets/InStyleSwapper256_A.onnx"
        )
        == "EXPLICIT"
    )
    assert mp._resolve_valid_tensorrt_cache(
        "InStyleSwapper256 Version A", "model_assets/InStyleSwapper256_A.onnx"
    )[2] == str(nested_dir)

    # LivePortraitWarping ctx must not match or be deleted by PerformRecastWarping
    lp_eng = f"{mp.get_trt_engine_cache_prefix('LivePortraitWarping')}_0.engine"
    (cache_dir / "warping_module_ctx.onnx").write_bytes(lp_eng.encode("utf-8"))
    (cache_dir / lp_eng).write_bytes(b"lp")
    assert (
        mp._check_tensorrt_cache_state(
            "PerformRecastWarping",
            "model_assets/performrecast_onnx/warping_module.onnx",
        )
        is None
    )
    assert (
        mp._check_tensorrt_cache_state(
            "LivePortraitWarping", "model_assets/warping_module.onnx"
        )
        == "EXPLICIT"
    )

    (nested_dir / "PerformRecastWarping_0.profile").write_bytes(b"p")
    mp._clean_tensorrt_cache(
        "model_assets/performrecast_onnx/warping_module.onnx",
        {
            "trt_engine_cache_path": str(cache_dir),
            "trt_engine_cache_prefix": "PerformRecastWarping",
        },
    )
    assert (cache_dir / "warping_module_ctx.onnx").exists()
    assert (cache_dir / lp_eng).exists()
    assert not (nested_dir / "PerformRecastWarping_0.profile").exists()


def test_trt_cache_rejects_fp16_fp32_precision_mismatch_and_preserves_ctx_path(
    tmp_path,
):
    cache_dir = tmp_path / "tensorrt-engines"
    nested_dir = cache_dir / "tensorrt-engines"
    nested_dir.mkdir(parents=True)

    mp = _bare_trt_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(cache_dir)},
        models_path={
            "FaceLandmark203": "model_assets/landmark.onnx",
            "FaceParser": "model_assets/faceparser_resnet34.onnx",
        },
    )

    from app.helpers.trt_engine_versioning import TrtRuntimeEnv

    mp.get_trt_runtime_env = lambda: TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm89")  # type: ignore[method-assign]
    lm_prefix = mp.get_trt_engine_cache_prefix("FaceLandmark203")
    fp_prefix = mp.get_trt_engine_cache_prefix("FaceParser")

    stale_fp16 = f"{lm_prefix}_4493959673861177345_0_fp16_sm89.engine"
    ctx_landmark = cache_dir / "landmark_ctx.onnx"
    ctx_landmark.write_bytes(stale_fp16.encode("utf-8"))
    (nested_dir / stale_fp16).write_bytes(b"fp16")
    assert (
        mp._check_tensorrt_cache_state("FaceLandmark203", "model_assets/landmark.onnx")
        is None
    )

    valid_fp32 = f"{lm_prefix}_4493959673861177345_0_sm89.engine"
    ctx_landmark.write_bytes(valid_fp32.encode("utf-8"))
    (nested_dir / valid_fp32).write_bytes(b"fp32")
    state, matched_ctx = mp._find_valid_tensorrt_cache(
        "FaceLandmark203", "model_assets/landmark.onnx"
    )
    assert state == "EXPLICIT"
    assert matched_ctx == str(ctx_landmark)

    stale_fp32 = f"{fp_prefix}_999_0_sm89.engine"
    ctx_parser = cache_dir / "faceparser_resnet34_ctx.onnx"
    ctx_parser.write_bytes(stale_fp32.encode("utf-8"))
    (cache_dir / stale_fp32).write_bytes(b"fp32")
    assert (
        mp._check_tensorrt_cache_state(
            "FaceParser", "model_assets/faceparser_resnet34.onnx"
        )
        is None
    )


def test_trt_load_model_uses_nested_engine_dir_for_cached_and_new_builds(tmp_path):
    import os

    cache_dir = tmp_path / "tensorrt-engines"
    nested_dir = cache_dir / "tensorrt-engines"
    nested_dir.mkdir(parents=True)

    def _make_mp(model_name: str, onnx_rel: str) -> ModelsProcessor:
        mp = _bare_trt_mp(
            trt_ep_options={
                "device_id": 0,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(cache_dir),
                "trt_dump_ep_context_model": True,
                "trt_ep_context_file_path": str(cache_dir),
            },
            models={model_name: None},
            models_path={model_name: onnx_rel},
        )
        mp_any: Any = mp
        mp_any._build_time_store = SimpleNamespace(
            expected_seconds=lambda _n: -1.0, record=lambda *_a: None
        )
        mp_any._ensure_trt_ready_onnx = lambda _n, p: p
        mp_any.build_dialog_show = SimpleNamespace(emit=lambda *_a: None)
        mp_any.build_dialog_hide = SimpleNamespace(emit=lambda: None)
        mp_any.build_dialog_stage = SimpleNamespace(emit=lambda _s: None)
        return mp

    captured: list[dict[str, Any]] = []

    def _fake_session(_path, sess_options=None, providers=None):
        captured.append(dict(providers[0][1]))
        return object()

    def _run_load(mp_inst: ModelsProcessor, model_name: str):
        with (
            patch(
                "app.processors.models_processor.onnxruntime.InferenceSession",
                side_effect=_fake_session,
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
            return mp_inst.load_model(model_name)

    from app.helpers.trt_engine_versioning import TrtRuntimeEnv

    # 1. EXPLICIT cached in nested_dir (version-matched)
    mp1 = _make_mp("FaceLandmark203", "model_assets/landmark.onnx")
    mp1.get_trt_runtime_env = lambda: TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")  # type: ignore[method-assign]
    lm_ver_prefix = mp1.get_trt_engine_cache_prefix("FaceLandmark203")
    eng_explicit = f"{lm_ver_prefix}_4424938932807390152_0_sm120.engine"
    (cache_dir / "landmark_ctx.onnx").write_bytes(eng_explicit.encode("utf-8"))
    (nested_dir / eng_explicit).write_bytes(b"nested-engine")
    (cache_dir / eng_explicit).write_bytes(b"stray-root-engine")
    mp1._run_build_probe = MagicMock(return_value=0)
    assert _run_load(mp1, "FaceLandmark203") is not None
    mp1._run_build_probe.assert_not_called()
    assert captured[-1]["trt_dump_ep_context_model"] is False
    assert "trt_ep_context_file_path" not in captured[-1]
    assert captured[-1]["trt_engine_cache_path"] == str(nested_dir)
    assert captured[-1]["trt_engine_cache_prefix"] == lm_ver_prefix

    # 2. LEGACY cached in nested_dir when runtime env has no version constraints
    eng_legacy = "TensorrtExecutionProvider_TRTKernel_graph_123_0_fp16_sm120.engine"
    (cache_dir / "det_10g_ctx.onnx").write_bytes(eng_legacy.encode("utf-8"))
    (nested_dir / eng_legacy).write_bytes(b"legacy-engine")
    mp2 = _make_mp("RetinaFace", "model_assets/det_10g.onnx")
    mp2.get_trt_runtime_env = lambda: TrtRuntimeEnv(None, None, None)  # type: ignore[method-assign]
    mp2._run_build_probe = MagicMock(return_value=0)
    assert _run_load(mp2, "RetinaFace") is not None
    mp2._run_build_probe.assert_not_called()
    assert captured[-1]["trt_dump_ep_context_model"] is False
    assert "trt_engine_cache_prefix" not in captured[-1]
    assert captured[-1]["trt_engine_cache_path"] == str(nested_dir)

    # 3. Brand-new probe build -> ctx & versioned engine inside precision folder (engine-fp16),
    #    followed by post-probe non-dumping load
    probe_opts_seen: list[dict[str, Any]] = []
    fp16_dir = cache_dir / "engine-fp16"

    mp3 = _make_mp("FaceParser", "model_assets/faceparser_resnet34.onnx")
    mp3.get_trt_runtime_env = lambda: TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")  # type: ignore[method-assign]
    eng_new = f"{mp3.get_trt_engine_cache_prefix('FaceParser')}_999_0_fp16_sm120.engine"

    def _fake_probe_builds(_onnx, _providers, trt_opts, *_rest, **_kw):
        probe_opts_seen.append(dict(trt_opts))
        fp16_dir.mkdir(parents=True, exist_ok=True)
        (fp16_dir / "FaceParser_ctx.onnx").write_bytes(eng_new.encode("utf-8"))
        (fp16_dir / eng_new).write_bytes(b"new-engine")
        return 0

    mp3._run_build_probe = MagicMock(side_effect=_fake_probe_builds)
    assert _run_load(mp3, "FaceParser") is not None
    assert len(probe_opts_seen) == 1
    assert probe_opts_seen[0]["trt_dump_ep_context_model"] is True
    assert probe_opts_seen[0]["trt_ep_context_file_path"] == os.path.join(
        str(fp16_dir), "FaceParser_ctx.onnx"
    )
    assert (
        probe_opts_seen[0]["trt_engine_cache_path"]
        == ModelsProcessor.PRECISION_ENGINE_SUBDIR
    )
    assert captured[-1]["trt_dump_ep_context_model"] is False
    assert captured[-1]["trt_engine_cache_path"] == str(fp16_dir)

    # 4. Lazy-build (probe exits 0 without writing .engine) -> marks model pending lazy build
    mp4 = _make_mp("Occluder", "model_assets/occluder.onnx")
    mp4._run_build_probe = MagicMock(return_value=0)
    assert _run_load(mp4, "Occluder") is not None
    assert captured[-1]["trt_dump_ep_context_model"] is True
    assert (
        captured[-1]["trt_engine_cache_path"] == ModelsProcessor.PRECISION_ENGINE_SUBDIR
    )
    assert "Occluder" in mp4.models_pending_build


def test_clean_tensorrt_cache_is_delimiter_bounded(tmp_path):
    cache_dir = tmp_path / "trt"
    cache_dir.mkdir()
    target_ctx = cache_dir / "GFPGAN_v1.4_fp16_ctx.onnx"
    target_eng = cache_dir / "GFPGAN_v1.4_fp16.engine"
    similar_prefix = cache_dir / "GFPGAN_v1.40_fp16_ctx.onnx"
    for p in (target_ctx, target_eng, similar_prefix):
        p.write_bytes(b"dummy")

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp._clean_tensorrt_cache(
        onnx_path=str(tmp_path / "GFPGAN_v1.4.onnx"),
        trt_options={
            "trt_engine_cache_path": str(cache_dir),
            "trt_engine_cache_prefix": "GFPGAN_v1.4_fp16",
        },
    )
    assert not target_ctx.exists()
    assert not target_eng.exists()
    assert similar_prefix.exists()


def test_load_model_clears_cancel_event_synchronously_before_emit(tmp_path):
    cache_dir = tmp_path / "tensorrt-engines"
    cache_dir.mkdir()
    mp = _bare_trt_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(cache_dir)},
        models={"RetinaFace": None},
        models_path={"RetinaFace": "dummy_retina.onnx"},
    )
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: -1.0, record=lambda *_a: None
    )
    mp._check_tensorrt_cache_state = MagicMock(return_value=None)
    mp._resolve_valid_tensorrt_cache = MagicMock(return_value=(None, None, None))
    mp._ensure_trt_ready_onnx = lambda _n, p: p

    cancel_was_cleared_before_emit: list[bool] = []
    mp.build_dialog_show = SimpleNamespace(
        emit=lambda *_a: cancel_was_cleared_before_emit.append(
            not mp._build_cancel_event.is_set()
        )
    )
    mp.build_dialog_hide = SimpleNamespace(emit=lambda: None)
    mp.build_dialog_stage = SimpleNamespace(emit=lambda _s: None)
    mp._run_build_probe = MagicMock(return_value=0)

    mp._build_cancel_event.set()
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
        session = mp.load_model("RetinaFace")

    assert session is not None
    assert cancel_was_cleared_before_emit == [True]


def test_load_model_gates_ensure_trt_ready_on_tensorrt_only():
    mp = _bare_trt_mp(
        provider_name="CUDA",
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        models={"PerformRecastWarping": None},
        models_path={
            "PerformRecastWarping": "model_assets/performrecast_onnx/warping_module.onnx"
        },
    )
    mp._ensure_trt_ready_onnx = MagicMock(side_effect=lambda _n, p: p)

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
        session = mp.load_model("PerformRecastWarping")

    assert session is not None
    mp._ensure_trt_ready_onnx.assert_not_called()


def test_load_model_releases_model_lock_during_probe_and_coordinates_waiters(tmp_path):
    import time

    cache_dir = tmp_path / "tensorrt-engines"
    cache_dir.mkdir()
    mp = _bare_trt_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(cache_dir)},
        models={"RetinaFace": None},
        models_path={"RetinaFace": "model_assets/det_10g.onnx"},
    )
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: -1.0, record=lambda *_a: None
    )
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._check_tensorrt_cache_state = MagicMock(return_value=None)
    mp._resolve_valid_tensorrt_cache = MagicMock(return_value=(None, None, None))
    mp.build_dialog_show = SimpleNamespace(emit=lambda *_a: None)
    mp.build_dialog_hide = SimpleNamespace(emit=lambda: None)
    mp.build_dialog_stage = SimpleNamespace(emit=lambda _s: None)

    probe_entered = threading.Event()
    allow_probe_finish = threading.Event()
    lock_acquired_by_other_thread: list[bool] = []
    fake_session = object()

    def _blocking_probe(*_args, **_kwargs):
        probe_entered.set()
        allow_probe_finish.wait(timeout=3.0)
        return 0

    mp._run_build_probe = MagicMock(side_effect=_blocking_probe)
    results: dict[str, Any] = {}

    def _loader(tag: str):
        results[tag] = mp.load_model("RetinaFace")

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
        t1 = threading.Thread(target=_loader, args=("t1",))
        t1.start()
        assert probe_entered.wait(timeout=3.0)

        acquired = mp.model_lock.acquire(blocking=False)
        lock_acquired_by_other_thread.append(acquired)
        if acquired:
            mp.model_lock.release()

        t2 = threading.Thread(target=_loader, args=("t2",))
        t2.start()
        time.sleep(0.05)

        allow_probe_finish.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)

    assert lock_acquired_by_other_thread == [True]
    assert results["t1"] is fake_session
    assert results["t2"] is fake_session
    assert mp._run_build_probe.call_count == 1


def test_load_model_discards_session_if_provider_changes_mid_load():
    mp = _bare_trt_mp(
        provider_name="CUDA",
        device_type="cuda",
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        models={"RetinaFace": None},
        models_path={"RetinaFace": "model_assets/det_10g.onnx"},
    )

    def _switch_during_session(*_args, **_kwargs):
        with mp.model_lock:
            mp.provider_name = "CPU"
            mp.device_type = "cpu"
        return object()

    with (
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            side_effect=_switch_during_session,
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
        res = mp.load_model("RetinaFace")

    assert res is None
    assert mp.models["RetinaFace"] is None


def test_load_model_phase_c_invalidates_on_clear_epoch():
    mp = _bare_trt_mp(
        provider_name="CPU",
        device_type="cpu",
        providers=["CPUExecutionProvider"],
        models={},
        models_path={"DummyModel": "dummy.onnx"},
    )
    mp._model_clear_epoch = 0
    mp._model_unload_epochs = {}
    mp._model_load_events = {}
    mp._gui_loading_models = set()
    mp._gui_trt_build_active = False
    mp._trt_build_gate = threading.Lock()
    mp.build_dialog_hide = SimpleNamespace(emit=lambda *_a: None)
    mp.show_build_dialog = SimpleNamespace(emit=lambda *_a: None)
    mp.hide_build_dialog = SimpleNamespace(emit=lambda *_a: None)
    mp.trt_sharing_enabled = False

    def _fake_create(*_args, **_kwargs):
        mp._model_clear_epoch += 1
        return SimpleNamespace(closed=False)

    with (
        patch("app.processors.models_processor.os.path.isfile", return_value=True),
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            side_effect=_fake_create,
        ),
    ):
        result = mp.load_model("DummyModel")

    assert result is None
    assert mp.models.get("DummyModel") is None


def test_subprocessors_never_hold_model_lock_across_load_model():
    import pytest
    import torch

    from app.processors.face_denoiser import FaceDenoiser
    from app.processors.frame_enhancers import FrameEnhancers
    from app.processors.perform_recast import PerformRecast

    class _TrackingLock:
        def __init__(self):
            self.depth = 0

        def __enter__(self):
            self.depth += 1
            return self

        def __exit__(self, *_args):
            self.depth -= 1

    lock = _TrackingLock()
    observed_depths: list[int] = []

    def fake_load(_name):
        observed_depths.append(lock.depth)
        return None

    mp = SimpleNamespace(
        model_lock=lock,
        models={},
        load_model=fake_load,
        main_window=SimpleNamespace(fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV"),
        device=torch.device("cpu"),
        device_type="cpu",
        binding_device_id=0,
    )
    fw = SimpleNamespace()

    FaceDenoiser(cast(Any, mp), cast(Any, fw)).ensure_denoiser_models_loaded()
    FrameEnhancers(cast(Any, mp), cast(Any, fw))._run_enhancer_model(
        "RealEsrganx2Plus",
        torch.zeros((1, 3, 4, 4)),
        torch.zeros((1, 3, 8, 8)),
    )
    with pytest.raises(RuntimeError):
        PerformRecast(cast(Any, mp), cast(Any, fw))._session(
            "PerformRecastMotionExtractor"
        )

    assert len(observed_depths) >= 4
    assert all(d == 0 for d in observed_depths)


def test_shared_trt_session_attribute_serializes_concurrent_runs():
    """Distinct TRT sessions with intra-session context sharing run concurrently,
    while concurrent calls on the SAME session still serialize via session_lock."""
    import time

    from app.processors.workers.function_worker import FunctionWorker

    active = 0
    max_active = 0
    guard = threading.Lock()
    entered_first = threading.Event()
    release_first = threading.Event()

    class _DummySession:
        def __init__(self, block_first: bool = False):
            self._vm_trt_shared_context = True
            self._block_first = block_first
            self.calls = 0

        def run(self, _outputs, _feeds):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
                self.calls += 1
                should_block = self._block_first and self.calls == 1
            try:
                if should_block:
                    entered_first.set()
                    release_first.wait(timeout=3.0)
                return ["ok"]
            finally:
                with guard:
                    active -= 1

    s1 = _DummySession(block_first=True)
    s2 = _DummySession(block_first=False)

    mp = _bare_trt_mp()
    fw = FunctionWorker.__new__(FunctionWorker)
    fw.mp = mp
    fw._session_locks = {}
    fw._session_locks_mutex = threading.Lock()
    fw._trt_shared_context_lock = threading.Lock()
    fw._ort_gate_condition = threading.Condition()
    fw._ort_gate_readers = 0
    fw._ort_gate_writer_active = False
    fw._ort_gate_writers_waiting = 0
    fw._ort_shrink_generation = 0
    fw._ort_shrunk_generation = {}

    # 1. Distinct sessions with _vm_trt_shared_context=True MUST NOT block each other
    t1 = threading.Thread(target=lambda: fw.run_ort_session(s1, None, {}))
    t1.start()
    assert entered_first.wait(timeout=3.0)

    s2_done = threading.Event()

    def _run_s2():
        assert fw.run_ort_session(s2, None, {}) == ["ok"]
        s2_done.set()

    t2 = threading.Thread(target=_run_s2)
    t2.start()
    assert s2_done.wait(timeout=2.0)
    assert max_active == 2

    # 2. A second concurrent call on the SAME session s1 must still wait for s1's session_lock
    s1_second_done = threading.Event()

    def _run_s1_again():
        assert fw.run_ort_session(s1, None, {}) == ["ok"]
        s1_second_done.set()

    t3 = threading.Thread(target=_run_s1_again)
    t3.start()
    time.sleep(0.05)
    assert not s1_second_done.is_set()

    release_first.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    t3.join(timeout=3.0)
    assert s1_second_done.is_set()
    assert s1.calls == 2 and s2.calls == 1


def test_load_model_sets_cuda_initializer_allocator_and_rejects_cpu_fallback():
    config_entries: list[tuple[str, str]] = []

    class _FakeSessionOptions:
        def __init__(self):
            self.log_severity_level = 3

        def add_session_config_entry(self, key: str, value: str):
            config_entries.append((key, value))

    class _CpuFallbackSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    msg_emitted: list[tuple] = []
    mp = _bare_trt_mp(
        provider_name="CUDA",
        device_type="cuda",
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        models={"RetinaFace": None},
        models_path={"RetinaFace": "model_assets/det_10g.onnx"},
    )
    mp.main_window.display_messagebox_signal = SimpleNamespace(
        emit=lambda *args: msg_emitted.append(args)
    )

    with (
        patch(
            "app.processors.models_processor.onnxruntime.SessionOptions",
            side_effect=_FakeSessionOptions,
        ),
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            return_value=_CpuFallbackSession(),
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        session = mp.load_model("RetinaFace")

    assert ("session.use_device_allocator_for_initializers", "1") in config_entries
    assert session is None
    assert mp.models["RetinaFace"] is None
    assert len(msg_emitted) == 1
    assert "fell back to CPUExecutionProvider" in msg_emitted[0][1]


def test_onnx_probe_runner_fails_when_trt_provider_missing(tmp_path, monkeypatch):
    import json
    import sys

    from app.processors import onnx_probe_runner

    cfg = tmp_path / "probe.json"
    cfg.write_text(
        json.dumps(
            {
                "model_path": "m.onnx",
                "providers": [["TensorrtExecutionProvider", {"device_id": 0}]],
                "trt_options": {"device_id": 0},
                "session_options": {},
            }
        ),
        encoding="utf-8",
    )

    class _FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(log_severity_level=1),
        InferenceSession=lambda *_a, **_kw: _FakeSession(),
    )
    monkeypatch.setattr(sys, "argv", ["onnx_probe_runner.py", str(cfg)])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    assert onnx_probe_runner.main() == 1


def test_models_data_fp16_safe_and_dead_model_removed():
    from app.processors.models_data import (
        bf16_safe_models_list,
        fp16_safe_models_list,
        models_list,
    )

    model_names = {entry["model_name"] for entry in models_list}
    assert "PerformRecastMotionExtractor" not in fp16_safe_models_list
    assert "PerformRecastMotionExtractor" not in bf16_safe_models_list
    assert "LivePortraitWarpingSpadeFix" not in model_names
    assert "LivePortraitWarpingSpadeFix" not in fp16_safe_models_list
    assert "LivePortraitWarpingSpadeFix" not in bf16_safe_models_list


# ---------------------------------------------------------------------------
# P0 Coverage: models_data schema consistency & ModelsProcessor helpers
# ---------------------------------------------------------------------------


def test_models_data_schema_and_cross_reference_consistency():
    from app.processors import models_data as md

    names_list = [entry["model_name"] for entry in md.models_list]
    assert len(names_list) == len(set(names_list)), (
        "Duplicate model_name in models_list"
    )

    for entry in md.models_list:
        assert isinstance(entry["model_name"], str) and entry["model_name"].strip()
        assert isinstance(entry["local_path"], str) and entry["local_path"].strip()

    model_names = set(names_list)
    known_onnx_models = model_names | {"MouthActionDetector"}
    assert set(md.fp16_safe_models_list) <= known_onnx_models
    assert set(md.bf16_safe_models_list) <= known_onnx_models
    assert set(md.fp16_mild_drift_models) <= set(md.fp16_safe_models_list)
    assert set(md.bf16_mild_drift_models) <= set(md.bf16_safe_models_list)
    assert set(md.trt_context_memory_sharing_models) <= model_names
    assert set(md.landmark_model_mapping.values()) <= model_names
    assert set(md.detection_model_mapping.values()) <= model_names
    for sub_models in md.compound_models_mapping.values():
        assert set(sub_models) <= model_names
    assert set(md.restorer_model_mapping.values()) <= (
        model_names | set(md.compound_models_mapping)
    )


def test_models_processor_engine_precision_matrix_force_unload_scope_and_unload_dfm(
    monkeypatch,
):
    import threading
    import pytest
    from app.processors.models_processor import ModelsProcessor

    # 1. _engine_matches_precision matrix
    assert (
        ModelsProcessor._engine_matches_precision("model_fp16_sm89.engine", True)
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("model_fp16_sm89.engine", False)
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision("codeformer_fp16_sm89.engine", True)
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("codeformer_fp16_sm89.engine", False)
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision("model_sm89_abc.engine", True)
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision("model_sm89_abc.engine", False)
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("legacy_fp16_cached.engine", True)
        is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("legacy_fp16_cached.engine", False)
        is False
    )
    assert (
        ModelsProcessor._engine_matches_precision("legacy_plain.engine", True) is True
    )
    assert (
        ModelsProcessor._engine_matches_precision("legacy_plain.engine", False) is True
    )

    # 2. _force_unload_scope nesting & exception safety
    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.model_lock = threading.RLock()
    mp.dfm_inference_lock = threading.RLock()
    mp.force_unload_in_progress = False
    mp._force_unload_depth = 0

    with pytest.raises(RuntimeError, match="boom"):
        with mp._force_unload_scope():
            assert mp.force_unload_in_progress is True
            with mp._force_unload_scope():
                assert mp._force_unload_depth == 2
                raise RuntimeError("boom")
    assert mp.force_unload_in_progress is False
    assert mp._force_unload_depth == 0

    # Preserves pre-existing manual force_unload_in_progress=True
    mp.force_unload_in_progress = True
    with mp._force_unload_scope():
        assert mp.force_unload_in_progress is True
    assert mp.force_unload_in_progress is True
    mp.force_unload_in_progress = False

    # 3. unload_dfm_model: keep-alive skip, playback deferral, and immediate release
    released_sessions: list[int] = []
    sess_obj = object()
    dfm_inst = SimpleNamespace(_sess=sess_obj)
    mp.dfm_models = {"model_a.dfm": dfm_inst}
    mp.deferred_unloads = {}
    mp.gpu_id = 0
    mp.main_window = SimpleNamespace(
        control={"KeepModelsAliveToggle": True},
        video_processor=SimpleNamespace(processing=False, current_frame_number=10),
        function_worker=SimpleNamespace(
            synchronize_and_release_session=lambda sid: released_sessions.append(sid)
        ),
    )

    # KeepModelsAliveToggle skips unload when not force-unloading
    mp.unload_dfm_model("model_a.dfm")
    assert "model_a.dfm" in mp.dfm_models

    # Playback active defers unload into deferred_unloads
    mp.main_window.control["KeepModelsAliveToggle"] = False
    mp.main_window.video_processor.processing = True
    mp.unload_dfm_model("model_a.dfm", force_immediate=False)
    assert "model_a.dfm" in mp.dfm_models
    assert mp.deferred_unloads["model_a.dfm"] == {"type": "dfm", "target_frame": 11}

    # force_immediate unloads and synchronizes/releases session
    mp.unload_dfm_model("model_a.dfm", force_immediate=True)
    assert "model_a.dfm" not in mp.dfm_models
    assert released_sessions == [id(sess_obj)]


def test_live_workspace_models_and_engines_guard_blocks_mutations(tmp_path):
    project_root = Path(__file__).resolve().parents[3]
    protected_targets = (
        project_root / "tensorrt-engines" / "__guard_probe_nonexistent__.engine",
        project_root / "model_assets" / "__guard_probe_nonexistent__.onnx",
    )

    for target in protected_targets:
        with pytest.raises(AssertionError, match="live workspace path"):
            os.remove(target)
        with pytest.raises(AssertionError, match="live workspace path"):
            os.unlink(target)
        with pytest.raises(AssertionError, match="live workspace path"):
            os.replace(tmp_path / "src.tmp", target)
        with pytest.raises(AssertionError, match="live workspace path"):
            shutil.rmtree(target)
        with pytest.raises(AssertionError, match="live workspace path"):
            target.unlink()
        with pytest.raises(AssertionError, match="live workspace path"):
            (tmp_path / "src.tmp").replace(target)

    # Normal deletions and replacements inside tmp_path remain allowed.
    temp_a = tmp_path / "a.tmp"
    temp_b = tmp_path / "b.tmp"
    temp_a.write_bytes(b"ok")
    temp_a.replace(temp_b)
    assert temp_b.exists()
    os.remove(temp_b)
    assert not temp_b.exists()
