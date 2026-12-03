"""Regression tests for Subsystem 3 audit fixes (Models, TensorRT, Downloads, Helpers & Launcher)."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.helpers import (
    app_metadata,
    downloader,
    miscellaneous,
    multipart_zip_downloader,
)
from app.processors import onnx_probe_runner
from app.processors.models_processor import ModelsProcessor
from app.processors.workers.function_worker import FunctionWorker


def _bare_mp(**attrs: Any) -> ModelsProcessor:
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
    mp.trt_ep_options = {"device_id": 0, "trt_engine_cache_path": "tensorrt-engines"}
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


# --- C-09 ---


def test_c09_deferred_kv_unload_resolves_face_denoiser_and_handles_none():
    denoiser = MagicMock()
    mp = _bare_mp()
    mp.main_window.function_worker = SimpleNamespace(face_denoiser=denoiser)
    mp.is_model_active_in_ui = MagicMock(return_value=False)

    mp.deferred_unloads["kv_extractor"] = {"type": "kv", "target_frame": 1}
    mp.check_deferred_unloads(1)
    denoiser.unload_kv_extractor.assert_called_once_with(force_immediate=True)

    denoiser.reset_mock()
    mp.deferred_unloads["kv_extractor"] = {"type": "kv", "target_frame": 1}
    mp.execute_all_deferred_unloads()
    denoiser.unload_kv_extractor.assert_called_once_with(force_immediate=True)

    # None guard: must not crash when neither mp.face_denoiser nor function_worker.face_denoiser exists
    mp.face_denoiser = None
    mp.main_window.function_worker = None
    mp.deferred_unloads["kv_extractor"] = {"type": "kv", "target_frame": 1}
    mp.execute_all_deferred_unloads()


# --- H-08 ---


def test_h08_switch_providers_priority_force_unloads_all_subprocessors():
    mp = _bare_mp()
    mp.clip_session = ["clip"]
    mp.delete_models = MagicMock()
    mp.delete_models_dfm = MagicMock()
    mp.update_provider_configuration = MagicMock(return_value="CUDA")

    fw = FunctionWorker.__new__(FunctionWorker)
    fw.mp = mp
    for name in (
        "face_detectors",
        "face_landmark_detectors",
        "face_masks",
        "face_restorers",
        "face_swappers",
        "frame_enhancers",
        "face_editors",
        "perform_recast",
        "face_mattings",
        "face_reaging",
        "face_detailer",
    ):
        setattr(fw, name, MagicMock())
    fw.face_denoiser = MagicMock()

    force_states: list[bool] = []
    fw.frame_enhancers.unload_models.side_effect = lambda: force_states.append(
        mp.force_unload_in_progress
    )

    result = fw.switch_providers_priority("CUDA")

    assert result == "CUDA"
    assert force_states == [True]
    assert mp.force_unload_in_progress is False
    fw.frame_enhancers.unload_models.assert_called_once()
    fw.face_editors.unload_models.assert_called_once()
    fw.perform_recast.unload_models.assert_called_once()
    fw.face_mattings.unload_models.assert_called_once()
    fw.face_denoiser.unload_kv_extractor.assert_called_once()
    mp.delete_models.assert_called_once()
    mp.delete_models_dfm.assert_called_once()
    assert mp.clip_session == []


# --- H-17, H-18, H-21 ---


def test_h17_h18_h21_trt_cache_spaces_sibling_isolation_and_multi_engine(
    tmp_path: Path,
):
    cache_dir = tmp_path / "tensorrt-engines"
    nested_dir = cache_dir / "tensorrt-engines"
    nested_dir.mkdir(parents=True)

    mp = _bare_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(cache_dir)},
        models_path={
            "InStyleSwapper256 Version A": "model_assets/InStyleSwapper256_A.onnx",
            "LivePortraitWarping": "model_assets/warping_module.onnx",
            "PerformRecastWarping": "model_assets/performrecast_onnx/warping_module.onnx",
        },
    )

    # H-17 + H-21: spaces in engine name AND require ALL engines referenced in ctx
    eng1 = "InStyleSwapper256 Version A_0.engine"
    eng2 = "InStyleSwapper256 Version A_1.engine"
    (cache_dir / "InStyleSwapper256 Version A_ctx.onnx").write_bytes(
        b"\x00\x12"
        + eng1.encode("utf-8")
        + b"\x00\x12"
        + eng2.encode("utf-8")
        + b"\x00"
    )
    (nested_dir / eng1).write_bytes(b"e1")
    # Missing eng2 -> must NOT report valid cache
    assert (
        mp._check_tensorrt_cache_state(
            "InStyleSwapper256 Version A", "model_assets/InStyleSwapper256_A.onnx"
        )
        is None
    )
    # Split across root + nested must NOT report valid cache (ORT reads one dir per session)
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

    # H-18: LivePortraitWarping ctx must not match or be deleted by PerformRecastWarping
    lp_eng = "LivePortraitWarping_0.engine"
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

    # Cleaning PerformRecastWarping must NOT delete LivePortraitWarping's ctx or engine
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
    tmp_path: Path,
):
    """Stale _fp16_ engine for an FP32 model (or FP32 engine for an FP16 model) must invalidate cache."""
    cache_dir = tmp_path / "tensorrt-engines"
    nested_dir = cache_dir / "tensorrt-engines"
    nested_dir.mkdir(parents=True)

    mp = _bare_mp(
        trt_ep_options={"device_id": 0, "trt_engine_cache_path": str(cache_dir)},
        models_path={
            "FaceLandmark203": "model_assets/landmark.onnx",
            "FaceParser": "model_assets/faceparser_resnet34.onnx",
        },
    )

    # FaceLandmark203 is FP32 (not in fp16_safe_models_list): stale _fp16_sm89.engine must return None
    stale_fp16 = "FaceLandmark203_4493959673861177345_0_fp16_sm89.engine"
    ctx_landmark = cache_dir / "landmark_ctx.onnx"
    ctx_landmark.write_bytes(stale_fp16.encode("utf-8"))
    (nested_dir / stale_fp16).write_bytes(b"fp16")

    assert (
        mp._check_tensorrt_cache_state("FaceLandmark203", "model_assets/landmark.onnx")
        is None
    )

    # Matching FP32 engine must be accepted and return the actual matched ctx path
    valid_fp32 = "FaceLandmark203_4493959673861177345_0_sm89.engine"
    ctx_landmark.write_bytes(valid_fp32.encode("utf-8"))
    (nested_dir / valid_fp32).write_bytes(b"fp32")
    state, matched_ctx = mp._find_valid_tensorrt_cache(
        "FaceLandmark203", "model_assets/landmark.onnx"
    )
    assert state == "EXPLICIT"
    assert matched_ctx == str(ctx_landmark)

    # FaceParser is FP16 (in fp16_safe_models_list): stale FP32 _sm89.engine must return None
    stale_fp32 = "FaceParser_999_0_sm89.engine"
    ctx_parser = cache_dir / "faceparser_resnet34_ctx.onnx"
    ctx_parser.write_bytes(stale_fp32.encode("utf-8"))
    (cache_dir / stale_fp32).write_bytes(b"fp32")
    assert (
        mp._check_tensorrt_cache_state(
            "FaceParser", "model_assets/faceparser_resnet34.onnx"
        )
        is None
    )


def test_trt_load_model_uses_nested_engine_dir_for_cached_and_new_builds(
    tmp_path: Path,
):
    """Cached TRT loads must read from nested tensorrt-engines/tensorrt-engines and
    new builds must write ctx in root + engines in the nested subfolder."""
    cache_dir = tmp_path / "tensorrt-engines"
    nested_dir = cache_dir / "tensorrt-engines"
    nested_dir.mkdir(parents=True)

    def _make_mp(model_name: str, onnx_rel: str) -> ModelsProcessor:
        mp = _bare_mp(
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
        mp._build_time_store = SimpleNamespace(
            expected_seconds=lambda _n: -1.0, record=lambda *_a: None
        )
        mp._ensure_trt_ready_onnx = lambda _n, p: p
        mp.build_dialog_show = SimpleNamespace(emit=lambda *_a: None)
        mp.build_dialog_hide = SimpleNamespace(emit=lambda: None)
        mp.build_dialog_stage = SimpleNamespace(emit=lambda _s: None)
        return mp

    # Case 1: EXPLICIT cached in nested_dir (even with a stray duplicate in root)
    eng_explicit = "FaceLandmark203_4424938932807390152_0_sm120.engine"
    (cache_dir / "landmark_ctx.onnx").write_bytes(eng_explicit.encode("utf-8"))
    (nested_dir / eng_explicit).write_bytes(b"nested-engine")
    (cache_dir / eng_explicit).write_bytes(b"stray-root-engine")

    mp1 = _make_mp("FaceLandmark203", "model_assets/landmark.onnx")
    mp1._run_build_probe = MagicMock(return_value=0)
    captured: list[dict[str, Any]] = []

    def _fake_session(_path, sess_options=None, providers=None):
        captured.append(dict(providers[0][1]))
        return object()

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
        assert mp1.load_model("FaceLandmark203") is not None

    mp1._run_build_probe.assert_not_called()
    opts1 = captured[-1]
    assert opts1["trt_dump_ep_context_model"] is False
    assert "trt_ep_context_file_path" not in opts1
    assert opts1["trt_engine_cache_path"] == str(nested_dir)
    assert opts1["trt_timing_cache_path"] == str(cache_dir)
    assert opts1["trt_engine_cache_prefix"] == "FaceLandmark203"

    # Case 2: LEGACY cached in nested_dir
    eng_legacy = "TensorrtExecutionProvider_TRTKernel_graph_123_0_sm120.engine"
    (cache_dir / "det_10g_ctx.onnx").write_bytes(eng_legacy.encode("utf-8"))
    (nested_dir / eng_legacy).write_bytes(b"legacy-engine")

    mp2 = _make_mp("RetinaFace", "model_assets/det_10g.onnx")
    mp2._run_build_probe = MagicMock(return_value=0)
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
        assert mp2.load_model("RetinaFace") is not None

    mp2._run_build_probe.assert_not_called()
    opts2 = captured[-1]
    assert opts2["trt_dump_ep_context_model"] is False
    assert "trt_engine_cache_prefix" not in opts2
    assert "trt_ep_context_file_path" not in opts2
    assert opts2["trt_engine_cache_path"] == str(nested_dir)
    assert opts2["trt_timing_cache_path"] == str(cache_dir)

    # Case 3: Brand-new build -> probe dumps ctx in root + engines in nested subfolder;
    # post-probe InferenceSession switches to non-dumping load from nested_dir.
    probe_opts_seen: list[dict[str, Any]] = []
    eng_new = "FaceParser_999_0_fp16_sm120.engine"

    def _fake_probe_builds(_onnx, _providers, trt_opts, *_rest, **_kw):
        probe_opts_seen.append(dict(trt_opts))
        (cache_dir / "FaceParser_ctx.onnx").write_bytes(eng_new.encode("utf-8"))
        (nested_dir / eng_new).write_bytes(b"new-engine")
        return 0

    mp3 = _make_mp("FaceParser", "model_assets/faceparser_resnet34.onnx")
    mp3._run_build_probe = MagicMock(side_effect=_fake_probe_builds)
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
        assert mp3.load_model("FaceParser") is not None

    assert len(probe_opts_seen) == 1
    assert probe_opts_seen[0]["trt_dump_ep_context_model"] is True
    assert probe_opts_seen[0]["trt_ep_context_file_path"] == os.path.join(
        str(cache_dir), "FaceParser_ctx.onnx"
    )
    assert probe_opts_seen[0]["trt_engine_cache_path"] == "tensorrt-engines"
    assert probe_opts_seen[0]["trt_timing_cache_path"] == str(cache_dir)

    opts3_main = captured[-1]
    assert opts3_main["trt_dump_ep_context_model"] is False
    assert "trt_ep_context_file_path" not in opts3_main
    assert opts3_main["trt_engine_cache_path"] == str(nested_dir)

    # Case 4: Lazy-build (probe exits 0 without writing .engine) -> main InferenceSession
    # keeps trt_dump_ep_context_model=True and marks model pending lazy build.
    mp4 = _make_mp("Occluder", "model_assets/occluder.onnx")
    mp4._run_build_probe = MagicMock(return_value=0)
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
        assert mp4.load_model("Occluder") is not None

    opts4_main = captured[-1]
    assert opts4_main["trt_dump_ep_context_model"] is True
    assert opts4_main["trt_ep_context_file_path"] == os.path.join(
        str(cache_dir), "Occluder_ctx.onnx"
    )
    assert opts4_main["trt_engine_cache_path"] == "tensorrt-engines"
    assert "Occluder" in mp4.models_pending_build


def test_h21_shared_trt_session_attribute_stamp():
    class DummySession:
        def __init__(self):
            self.calls = 0

        def run(self, outputs, feeds):
            self.calls += 1
            return ["ok"]

    session = DummySession()
    session._vm_trt_shared_context = True

    mp = _bare_mp()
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

    assert fw.run_ort_session(session, None, {}) == ["ok"]
    assert session.calls == 1


# --- H-19 ---


def test_h19_load_model_clears_cancel_event_synchronously_before_emit():
    mp = _bare_mp(
        models={"RetinaFace": None},
        models_path={"RetinaFace": "dummy_retina.onnx"},
    )
    mp._build_time_store = SimpleNamespace(
        expected_seconds=lambda _n: -1.0, record=lambda *_a: None
    )
    mp._check_tensorrt_cache_state = MagicMock(return_value=None)
    mp._ensure_trt_ready_onnx = lambda _n, p: p

    cancel_was_cleared_before_emit = []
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


# --- H-20 ---


def test_h20_purge_unused_restorers_exclude_and_is_model_active_in_ui():
    mp = _bare_mp()
    mp.models["GFPGANv1.4"] = object()
    mp.models["GPENBFR512"] = object()
    mp.unload_model = MagicMock()

    # GFPGANv1.4 excluded from purge even when inactive; GPENBFR512 is purged
    mp.purge_unused_restorers(exclude={"GFPGANv1.4"})
    unloaded_names = [call.args[0] for call in mp.unload_model.call_args_list]
    assert "GFPGANv1.4" not in unloaded_names
    assert "GPENBFR512" in unloaded_names

    # is_model_active_in_ui inspects ParametersDict defaults, current_widget_parameters, and markers
    defaults = {
        "FaceRestorerEnableToggle": True,
        "FaceRestorerTypeSelection": "GFPGAN-v1.4",
    }
    face_p = miscellaneous.ParametersDict({}, defaults)
    mp.main_window.parameters = {"face_1": face_p}
    assert mp.is_model_active_in_ui("GFPGANv1.4") is True

    mp.main_window.parameters = {}
    mp.main_window.current_widget_parameters = {
        "FaceRestorerEnableToggle": True,
        "FaceRestorerTypeSelection": "GPEN-512",
    }
    assert mp.is_model_active_in_ui("GPENBFR512") is True

    mp.main_window.current_widget_parameters = {}
    mp.main_window.markers = {
        10: {
            "parameters": {
                "face_1": {
                    "FaceRestorerEnable2Toggle": True,
                    "FaceRestorerType2Selection": "CodeFormer",
                }
            }
        }
    }
    assert mp.is_model_active_in_ui("CodeFormer") is True


# --- H-22 ---


def test_h22_downloader_atomic_part_and_empty_hash_and_multipart_flag(
    tmp_path: Path, monkeypatch
):
    target = tmp_path / "model.onnx"
    payload = b"hello model bytes"
    good_hash = hashlib.sha256(payload).hexdigest()

    class FakeResp:
        headers = {"content-length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield payload

    monkeypatch.setattr(downloader.requests, "get", lambda *a, **kw: FakeResp())

    # Empty hash skips verification and atomically moves .part -> target
    assert downloader.download_file("M", str(target), "", "http://example/m") is True
    assert target.read_bytes() == payload
    assert not Path(f"{target}.part").exists()

    # Bad hash cleans up .part and leaves existing/non-existing target untouched
    target2 = tmp_path / "bad.onnx"
    assert (
        downloader.download_file("M", str(target2), "0" * 64, "http://example/m")
        is False
    )
    assert not target2.exists()
    assert not Path(f"{target2}.part").exists()

    # Valid hash succeeds
    assert (
        downloader.download_file("M", str(target2), good_hash, "http://example/m")
        is True
    )
    assert target2.read_bytes() == payload

    # Multipart zip always passes skip_hash_check=False for parts
    seen_flags: list[bool] = []

    def fake_dl(_name, _path, _h, _url, skip_hash_check=False):
        seen_flags.append(skip_hash_check)
        return False

    monkeypatch.setattr(multipart_zip_downloader, "download_file", fake_dl)
    multipart_zip_downloader.download_multipart_zip_model(
        {
            "model_name": "BigModel",
            "local_path": str(tmp_path / "big.onnx"),
            "hash": good_hash,
            "multipart_zip": {
                "parts": [
                    {
                        "model_name": "p1",
                        "local_path": str(tmp_path / "p1.zip"),
                        "hash": "abc",
                        "url": "http://example/p1",
                    }
                ]
            },
        },
        skip_hash_check=True,
    )
    assert seen_flags == [False]


# --- H-23a & H-23b ---


def test_h23a_parameters_dict_non_mutating_read_and_copy():
    defaults = {"a": 1, "items": [1, 2]}
    pd = miscellaneous.ParametersDict({"x": 10}, defaults)

    # Reading default does not mutate self.data and deep-copies mutable defaults
    got = pd["items"]
    got.append(3)
    assert "items" not in pd.data
    assert defaults["items"] == [1, 2]
    assert pd["items"] == [1, 2]

    # copy() returns a ParametersDict without mutating self.data
    cp = pd.copy()
    assert isinstance(cp, miscellaneous.ParametersDict)
    assert cp.data == {"x": 10}
    cp["x"] = 99
    assert pd["x"] == 10


def test_h23b_get_scaling_transforms_fallback_and_thread_safety():
    miscellaneous._transform_cache.clear()
    res = miscellaneous.get_scaling_transforms(
        {
            "get_cropped_face_kpsTypeSelection": "UNKNOWN_MODE",
            "block_shiftTypeSelection": "UNKNOWN_MODE",
        }
    )
    assert res[4] is not None
    assert res[11] == "nearest"


# --- H-23c, M-18, M-19 ---


def test_h23c_m18_m19_launcher_helpers(tmp_path: Path, monkeypatch):
    from app.ui.launcher import cfgtools, core, gittools, launcher_window

    # M-18: run_python returns CompletedProcess
    monkeypatch.setattr(
        core,
        "PATHS",
        {"PYTHON_EXE": Path("python.exe"), "APP_DIR": tmp_path},
    )
    monkeypatch.setattr(
        core.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0),
    )
    res = core.run_python(tmp_path / "script.py")
    assert res.returncode == 0

    # M-19: git_changed_files parses --porcelain -z with spaces and renames
    monkeypatch.setattr(
        gittools,
        "run_git",
        lambda args, capture=False: subprocess.CompletedProcess(
            args,
            0,
            stdout=" M file with spaces.py\0R  new name.py\0old name.py\0",
            stderr="",
        ),
    )
    assert gittools.git_changed_files(True) == [
        "file with spaces.py",
        "new name.py",
    ]

    # H-23c: _get_release_bat uses urlopen with timeout
    seen_timeout = []

    class FakeUrlResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"@echo off\n"

    def fake_urlopen(url, timeout=None, context=None):
        seen_timeout.append(timeout)
        return FakeUrlResp()

    monkeypatch.setattr(gittools, "PATHS", {"PORTABLE_DIR": tmp_path})
    monkeypatch.setattr(gittools, "_remote_bat_cache", None)
    monkeypatch.setattr(gittools.urllib.request, "urlopen", fake_urlopen)
    bat = gittools._get_release_bat(force=True)
    assert bat is not None and bat.exists()
    assert seen_timeout == [10]

    # M-19: compute_models_sha256 normalizes absolute vs relative paths
    monkeypatch.setattr(cfgtools, "PATHS", {"APP_DIR": tmp_path})
    sha_abs = cfgtools.compute_models_sha256(
        [{"model_name": "A", "local_path": str(tmp_path / "model_assets" / "a.onnx")}]
    )
    sha_rel = cfgtools.compute_models_sha256(
        [{"model_name": "A", "local_path": "model_assets/a.onnx"}]
    )
    assert sha_abs == sha_rel

    # M-18: optimize_models has faceparser_resnet34.onnx
    from app.tools import optimize_models

    assert "faceparser_resnet34.onnx" in optimize_models.MODEL_EXCEPTIONS
    assert "faceparser_fp16.onnx" not in optimize_models.MODEL_EXCEPTIONS

    # M-18: on_optimize_models does not set USE_OPTIMIZED_MODELS=true on failure
    cfg_writes = []
    monkeypatch.setattr(
        launcher_window,
        "with_busy_state",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        launcher_window.QtWidgets.QMessageBox,
        "question",
        lambda *_a, **_kw: launcher_window.QtWidgets.QMessageBox.Yes,
    )
    monkeypatch.setattr(
        launcher_window.QtWidgets.QMessageBox, "critical", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        launcher_window,
        "run_python",
        lambda _p: subprocess.CompletedProcess(["py"], 1),
    )
    monkeypatch.setattr(
        launcher_window,
        "write_portable_cfg",
        lambda d: cfg_writes.append(d),
    )
    launcher_window.LauncherWindow.on_optimize_models(object())
    assert cfg_writes == []


# --- M-14 ---


def test_m14_onnx_probe_runner_fails_when_trt_provider_missing(
    tmp_path: Path, monkeypatch
):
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

    class FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(log_severity_level=1),
        InferenceSession=lambda *a, **kw: FakeSession(),
    )
    monkeypatch.setattr(sys, "argv", ["onnx_probe_runner.py", str(cfg)])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    assert onnx_probe_runner.main() == 1


# --- M-15 ---


def test_m15_load_model_gates_ensure_trt_ready_on_tensorrt_only():
    mp = _bare_mp(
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


# --- M-16 & M-17 ---


def test_m16_m17_dfm_failure_pops_key_and_compound_failure_unloads_partial():
    mp = _bare_mp()
    mp.main_window.control = {"MaxDFMModelsSlider": 2, "KeepModelsAliveToggle": True}
    mp.main_window.dfm_model_manager = SimpleNamespace(
        get_models_data=lambda: {"bad.dfm": "bad.dfm"}
    )
    with patch(
        "app.processors.models_processor.DFMModel",
        side_effect=RuntimeError("boom"),
    ):
        assert mp.load_dfm_model("bad.dfm") is None
    assert "bad.dfm" not in mp.dfm_models

    # M-17: delete_models respects KeepModelsAliveToggle for clip_session
    mp.clip_session = ["clip_obj"]
    mp.delete_models()
    assert mp.clip_session == ["clip_obj"]
    mp.force_unload_in_progress = True
    mp.delete_models()
    assert mp.clip_session == []


# --- M-20 ---


def test_m20_main_defers_torch_import_and_unicode_thumbnail(tmp_path: Path):
    source = Path("main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_level_imports = [
        alias.name
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert "torch" not in top_level_imports

    # Unicode thumbnail directory works via cv2.imencode + open(..., "wb")
    uni_dir = tmp_path / "thumbs_日本語_é"
    tm = miscellaneous.ThumbnailManager(thumbnail_dir=uni_dir)
    img_path = tmp_path / "img_日本語.png"
    img_path.write_bytes(b"fake-image-bytes")
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    out = tm.create_thumbnail(frame, str(img_path))
    assert os.path.isfile(out)


# --- L-03 ---


@pytest.mark.parametrize("raw", ["[1, 2, 3]", '{"version": 123}', '{"version": "  "}'])
def test_l03_read_version_from_file_validates_types(tmp_path: Path, raw: str):
    (tmp_path / "version.json").write_text(raw, encoding="utf-8")
    assert app_metadata._read_version_from_file(tmp_path) is None
