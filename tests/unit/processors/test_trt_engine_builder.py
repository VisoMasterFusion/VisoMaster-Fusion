"""Unit tests for the headless simulated-swap TensorRT engine builder."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import torch

from app.helpers.trt_precision_preferences import (
    PRECISION_BF16,
    PRECISION_FP16,
    PRECISION_FP32,
)
from app.processors.trt_engine_builder import (
    DEFAULT_SOURCE_FACE_IMAGE_PATH,
    DEFAULT_TARGET_FACE_IMAGE_PATH,
    TrtEngineBuilder,
)


def _make_mock_mp_and_fw(tmp_path):
    cache_state_map: dict[tuple[str, bool], str | None] = {}
    precision_map: dict[str, str] = {
        "RetinaFace": PRECISION_FP32,
        "Inswapper128ArcFace": PRECISION_FP16,
        "Inswapper128": PRECISION_FP32,
        "FaceParser": PRECISION_FP16,
    }
    unloaded_models: list[str] = []
    deleted_caches: list[tuple[str, str | None]] = []

    mp = SimpleNamespace()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.gpu_id = 0
    mp.models = {}
    mp.models_path = {
        "RetinaFace": str(tmp_path / "det_10g.onnx"),
        "Inswapper128ArcFace": str(tmp_path / "w600k_r50.onnx"),
        "Inswapper128": str(tmp_path / "inswapper_128.fp16.onnx"),
        "FaceParser": str(tmp_path / "faceparser_resnet34.onnx"),
    }
    mp.models_pending_build = set()

    mp.get_model_precision = lambda name: precision_map.get(name, PRECISION_FP32)

    @contextmanager
    def _force_scope():
        yield

    @contextmanager
    def _batch_scope(**_kwargs):
        yield

    mp._force_unload_scope = _force_scope
    mp.batch_build_session = _batch_scope
    mp.delete_models = MagicMock()

    def _unload(name: str, force_immediate: bool = False):
        unloaded_models.append(name)
        mp.models[name] = None

    mp.unload_model = _unload

    def _delete_cache(name: str, precision: str | None = None):
        deleted_caches.append((name, precision))
        if precision is None:
            cache_state_map.pop((name, True), None)
            cache_state_map.pop((name, False), None)
        else:
            cache_state_map.pop((name, precision == PRECISION_FP16), None)
        return True

    mp.delete_model_engine_cache = _delete_cache

    def _resolve_cache(name: str, _path: str, expected_fp16: bool | None = None):
        use_fp16 = (
            precision_map.get(name) == PRECISION_FP16
            if expected_fp16 is None
            else bool(expected_fp16)
        )
        state = cache_state_map.get((name, use_fp16))
        return (
            state,
            f"/fake/{name}_ctx.onnx" if state else None,
            "/fake" if state else None,
        )

    mp._resolve_valid_tensorrt_cache = _resolve_cache

    def _load_model(name: str):
        sess = MagicMock(name=f"session-{name}")
        mp.models[name] = sess
        use_fp16 = precision_map.get(name) == PRECISION_FP16
        # Simulate RetinaFace as a lazy-build dynamic model (cache only created after inference),
        # while static models create cache immediately on load_model().
        if name == "RetinaFace":
            mp.models_pending_build.add(name)
        else:
            cache_state_map[(name, use_fp16)] = "EXPLICIT"
        return sess

    mp.load_model = MagicMock(side_effect=_load_model)

    def _fake_run_detect(img, detect_mode="RetinaFace", **_kw):
        # Running inference finalizes the lazy-build cache for RetinaFace.
        mp.models_pending_build.discard("RetinaFace")
        cache_state_map[("RetinaFace", False)] = "EXPLICIT"
        bbox = np.array([[200.0, 150.0, 800.0, 820.0, 0.99]], dtype=np.float32)
        kps = np.array(
            [[[390, 410], [610, 410], [500, 540], [410, 660], [590, 660]]],
            dtype=np.float32,
        )
        return bbox, kps, np.empty((0,))

    def _fake_recognize(*_a, **_kw):
        return np.ones((512,), dtype=np.float32) / np.sqrt(512.0), None

    def _fake_run_inswapper(_inp, _lat, out):
        out.fill_(0.5)

    fw = SimpleNamespace(
        face_detectors=SimpleNamespace(
            run_detect=MagicMock(side_effect=_fake_run_detect)
        ),
        face_swappers=SimpleNamespace(
            run_recognize_direct=MagicMock(side_effect=_fake_recognize),
            calc_inswapper_latent=MagicMock(
                return_value=np.ones((1, 512), dtype=np.float32)
            ),
            run_inswapper=MagicMock(side_effect=_fake_run_inswapper),
        ),
        face_masks=SimpleNamespace(_faceparser_labels=MagicMock()),
        face_landmark_detectors=SimpleNamespace(),
        face_restorers=SimpleNamespace(),
        face_mattings=SimpleNamespace(),
        face_editors=SimpleNamespace(),
        perform_recast=SimpleNamespace(),
        frame_enhancers=SimpleNamespace(),
        face_reaging=SimpleNamespace(),
    )

    return mp, fw, cache_state_map, unloaded_models, deleted_caches


def test_bundled_portrait_pngs_exist_and_load_as_1024_rgb():
    assert os.path.isfile(DEFAULT_SOURCE_FACE_IMAGE_PATH)
    assert os.path.isfile(DEFAULT_TARGET_FACE_IMAGE_PATH)

    mp = SimpleNamespace(device="cpu")
    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, SimpleNamespace()))
    ctx = builder.create_simulated_swap_context()

    assert ctx.source_img_rgb.shape == (3, 1024, 1024)
    assert ctx.target_img_rgb.shape == (3, 1024, 1024)
    assert ctx.source_img_rgb.dtype == torch.uint8
    assert ctx.target_img_rgb.dtype == torch.uint8
    assert ctx.source_face_512.shape == (3, 512, 512)
    assert ctx.target_face_512.shape == (3, 512, 512)


def test_builder_handles_lazy_warmup_skip_rebuild_and_unload(tmp_path, monkeypatch):
    mp, fw, cache_state_map, unloaded_models, deleted_caches = _make_mock_mp_and_fw(
        tmp_path
    )
    monkeypatch.setattr(
        "app.processors.trt_engine_builder.is_model_asset_present",
        lambda name: name != "FaceParser",  # simulate FaceParser missing ONNX
    )

    # Pre-mark Inswapper128ArcFace as already cached in FP16
    cache_state_map[("Inswapper128ArcFace", True)] = "EXPLICIT"

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    results = builder.build_models(
        ["Inswapper128", "RetinaFace", "Inswapper128ArcFace", "FaceParser"],
        rebuild_existing=False,
    )

    by_name = {r.model_name: r for r in results}
    # Build plan must execute RetinaFace before Inswapper128
    assert [r.model_name for r in results] == [
        "RetinaFace",
        "Inswapper128ArcFace",
        "Inswapper128",
        "FaceParser",
    ]
    assert by_name["RetinaFace"].status == "built"
    assert by_name["RetinaFace"].used_lazy_warmup is True
    assert by_name["Inswapper128ArcFace"].status == "skipped"
    assert by_name["Inswapper128"].status == "built"
    assert by_name["FaceParser"].status == "missing_onnx"

    # Both built models must be unloaded immediately after building
    assert "RetinaFace" in unloaded_models
    assert "Inswapper128" in unloaded_models

    # Now test force-rebuild on Inswapper128ArcFace (FP16)
    results_rebuild = builder.build_models(
        ["Inswapper128ArcFace"], rebuild_existing=True
    )
    assert results_rebuild[0].status == "built"
    assert ("Inswapper128ArcFace", PRECISION_FP16) in deleted_caches


def test_builder_respects_cancel_event(tmp_path, monkeypatch):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    monkeypatch.setattr(
        "app.processors.trt_engine_builder.is_model_asset_present", lambda _n: True
    )

    cancel = threading.Event()
    cancel.set()

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    results = builder.build_models(["RetinaFace", "Inswapper128"], cancel_event=cancel)

    assert all(r.status == "cancelled" for r in results)
    mp.load_model.assert_not_called()


def test_ghostface_warmup_passes_hyphenated_ui_name(tmp_path):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    fw.face_swappers.calc_swapper_latent_ghost = MagicMock(
        return_value=np.ones((1, 512), dtype=np.float32)
    )
    fw.face_swappers.run_swapper_ghostface = MagicMock()

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    ctx = builder.create_simulated_swap_context()
    builder._warmup_swapper("GhostFacev1", ctx)

    _, kwargs = fw.face_swappers.run_swapper_ghostface.call_args
    assert kwargs["swapper_model"] == "GhostFace-v1"


def test_gfpgan1024_warmup_uses_512_input_and_1024_output(tmp_path):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    fw.face_restorers.run_GFPGAN1024 = MagicMock()

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    ctx = builder.create_simulated_swap_context()
    builder._warmup_standard_restorer("GFPGAN1024", ctx)

    args, _ = fw.face_restorers.run_GFPGAN1024.call_args
    inp_tensor, out_tensor = args
    assert tuple(inp_tensor.shape) == (1, 3, 512, 512)
    assert tuple(out_tensor.shape) == (1, 3, 1024, 1024)


def test_performrecast_warping_fallback_uses_49_keypoints(tmp_path):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    fw.perform_recast._infer = MagicMock()

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    ctx = builder.create_simulated_swap_context()
    assert ctx.recast_kp_source is None
    builder._warmup_performrecast("PerformRecastWarpingModule", ctx)

    args, _ = fw.perform_recast._infer.call_args
    model_name, inputs, output_specs = args
    assert model_name == "PerformRecastWarpingModule"
    assert tuple(inputs["feature_3d"].shape) == (1, 32, 16, 64, 64)
    assert tuple(inputs["kp_source"].shape) == (1, 49, 3)
    assert tuple(inputs["kp_driving"].shape) == (1, 49, 3)
    assert output_specs == {"out": (1, 256, 64, 64)}


def test_refldm_unet_fallback_warmup_passes_realistic_kv_map_and_uncond(tmp_path):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    fw.face_restorers.run_ref_ldm_unet = MagicMock()

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    ctx = builder.create_simulated_swap_context()
    builder._warmup_refldm("RefLDM_UNET_EXTERNAL_KV", ctx)

    assert fw.face_restorers.run_ref_ldm_unet.call_count == 2
    first_kwargs = fw.face_restorers.run_ref_ldm_unet.call_args_list[0].kwargs
    second_kwargs = fw.face_restorers.run_ref_ldm_unet.call_args_list[1].kwargs

    kv_map = first_kwargs["kv_tensor_map"]
    assert isinstance(kv_map, dict)
    assert len(kv_map) == 16
    assert tuple(kv_map["input_blocks.4.1.attention"]["k"].shape) == (10, 32, 1024)
    assert tuple(kv_map["input_blocks.7.1.attention"]["v"].shape) == (10, 32, 256)
    assert tuple(kv_map["input_blocks.10.1.attention"]["k"].shape) == (20, 32, 64)
    assert bool(first_kwargs["is_ref_flag_tensor"].item()) is True

    assert second_kwargs["kv_tensor_map"] is None
    assert bool(second_kwargs["is_ref_flag_tensor"].item()) is False


def test_builder_records_opt_level_and_propagates_failure_diagnosis(
    tmp_path, monkeypatch
):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    monkeypatch.setattr(
        "app.processors.trt_engine_builder.is_model_asset_present", lambda _n: True
    )
    mp.get_model_opt_level = lambda name: 1 if name == "Inswapper128" else 5
    mp.get_last_probe_failure_diagnosis = lambda name: (
        "GFPGAN/Inswapper crashed with 0xC0000005 (opt_level=1)"
        if name == "Inswapper128"
        else ""
    )
    mp.load_model = MagicMock(return_value=None)

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    results = builder.build_models(["Inswapper128"], rebuild_existing=False)

    assert len(results) == 1
    res = results[0]
    assert res.status == "failed"
    assert res.opt_level == 1
    assert "0xC0000005" in res.failure_diagnosis
    assert res.message == res.failure_diagnosis


def test_builder_checks_bf16_cache_with_expected_precision(tmp_path, monkeypatch):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    monkeypatch.setattr(
        "app.processors.trt_engine_builder.is_model_asset_present", lambda _n: True
    )
    mp.get_model_precision = lambda _name: PRECISION_BF16
    mp.get_model_opt_level = lambda _name: 2
    seen_precisions: list[str] = []

    def _resolve_with_precision(
        name: str, _path: str, expected_precision: str | None = None
    ):
        seen_precisions.append(str(expected_precision))
        return ("EXPLICIT", f"/fake/engine-bf16/{name}_ctx.onnx", "/fake/engine-bf16")

    mp._resolve_valid_tensorrt_cache = _resolve_with_precision

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    results = builder.build_models(["Inswapper128"], rebuild_existing=False)

    assert len(results) == 1
    assert results[0].status == "skipped"
    assert results[0].precision == PRECISION_BF16
    assert results[0].opt_level == 2
    assert seen_precisions == [PRECISION_BF16]


def test_warmup_detector_respects_configured_detector_input_size(tmp_path):
    mp, fw, _, _, _ = _make_mock_mp_and_fw(tmp_path)
    mp.main_window = SimpleNamespace(control={"DetectorInputSizeSelection": "640"})

    builder = TrtEngineBuilder(cast(Any, mp), cast(Any, fw))
    ctx = builder.create_simulated_swap_context()
    builder._warmup_detector("RetinaFace", ctx)

    assert fw.face_detectors.run_detect.call_count == 2
    for call in fw.face_detectors.run_detect.call_args_list:
        assert call.kwargs["input_size"] == (640, 640)
