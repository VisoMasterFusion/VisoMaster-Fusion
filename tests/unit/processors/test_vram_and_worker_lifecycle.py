"""Unit tests for VRAM lifecycle, ORT arena-shrink isolation, and worker cleanup fixes."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import os
import queue
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.processors.face_reaging import FaceReaging
from app.processors.models_processor import ModelsProcessor
from app.processors.video_processor import VideoProcessor
from app.processors.video_utils.media_pipeline import MediaPipeline
from app.processors.workers.frame_worker import FrameWorker
from app.processors.workers.function_worker import FunctionWorker


def _make_function_worker(provider_name: str = "TensorRT") -> FunctionWorker:
    fw = FunctionWorker.__new__(FunctionWorker)
    fw.mp = cast(
        ModelsProcessor,
        SimpleNamespace(
            provider_name=provider_name,
            device_type="cuda",
            gpu_id=0,
            models={},
            trt_shared_context_sessions=set(),
            syncvec=SimpleNamespace(cpu=lambda: None),
        ),
    )
    fw._session_locks = {}
    fw._session_locks_mutex = threading.Lock()
    fw._trt_shared_context_lock = threading.Lock()
    fw._ort_gate_condition = threading.Condition()
    fw._ort_gate_readers = 0
    fw._ort_gate_writer_active = False
    fw._ort_gate_writers_waiting = 0
    fw._ort_shrink_generation = 0
    fw._ort_shrunk_generation = {}
    return fw


def test_request_ort_arena_shrink_handles_cuda_and_trt_cuda_fallback():
    trt_session = SimpleNamespace(
        get_providers=lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
    )
    cuda_fallback_session = SimpleNamespace(
        get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    for trt_provider in ("TensorRT", "TensorRT-Engine"):
        fw = _make_function_worker(provider_name=trt_provider)
        fw.request_ort_arena_shrink()
        assert fw._ort_shrink_generation == 1
        # TRT-backed sessions and sessions without get_providers must be skipped.
        assert fw._ort_run_options(trt_session) is None
        assert fw._ort_run_options(object()) is None
        # CUDA-only fallback sessions under TRT/TRT-Engine shrink once per generation.
        ro_fb = fw._ort_run_options(cuda_fallback_session)
        assert ro_fb is not None
        assert fw._ort_run_options(cuda_fallback_session) is None

    fw_cpu = _make_function_worker(provider_name="CPU")
    fw_cpu.request_ort_arena_shrink()
    assert fw_cpu._ort_shrink_generation == 0
    assert fw_cpu._ort_run_options(cuda_fallback_session) is None

    fw_cuda = _make_function_worker(provider_name="CUDA")
    fw_cuda.request_ort_arena_shrink()
    assert fw_cuda._ort_shrink_generation == 1

    s1, s2 = object(), object()
    ro1 = fw_cuda._ort_run_options(s1)
    ro2 = fw_cuda._ort_run_options(s2)
    assert ro1 is not None
    assert ro2 is not None
    # Each session gets its own RunOptions instance rather than sharing one mutable object.
    assert ro1 is not ro2
    # Subsequent calls in the same generation return None.
    assert fw_cuda._ort_run_options(s1) is None


def test_cuda_arena_shrink_runs_under_exclusive_ort_gate():
    fw = _make_function_worker(provider_name="CUDA")
    fw.request_ort_arena_shrink()

    gate_modes: list[bool] = []
    orig_gate = fw._ort_inference_gate

    def spy_gate(exclusive: bool):
        gate_modes.append(exclusive)
        return orig_gate(exclusive)

    fw._ort_inference_gate = spy_gate  # type: ignore[method-assign]

    session = MagicMock()
    io_binding = MagicMock()

    with patch(
        "app.processors.workers.function_worker.platform_support.blocking_stream_sync"
    ):
        # First run triggers shrink -> must be exclusive
        fw.run_ort_with_iobinding(session, io_binding)
        # Second run has no shrink -> shared reader gate
        fw.run_ort_with_iobinding(session, io_binding)

    assert gate_modes == [True, False]


def test_unload_model_releases_function_worker_session_tracking():
    fw = _make_function_worker(provider_name="TensorRT")
    session = object()
    sid = id(session)
    fw._get_session_lock(session)
    fw._ort_shrunk_generation[sid] = 1
    assert sid in fw._session_locks
    assert sid in fw._ort_shrunk_generation

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.model_lock = threading.RLock()
    mp.models = {"FaceParser": session}
    mp.trt_shared_context_sessions = {sid}
    mp.force_unload_in_progress = True
    mp.deferred_unloads = {}
    mp.main_window = SimpleNamespace(
        control={"KeepModelsAliveToggle": False},
        video_processor=SimpleNamespace(processing=False),
        function_worker=fw,
    )

    with (
        patch(
            "app.processors.models_processor.torch.cuda.is_available",
            return_value=False,
        ),
    ):
        mp.unload_model("FaceParser", force_immediate=True)

    assert mp.models["FaceParser"] is None
    assert sid not in mp.trt_shared_context_sessions
    assert sid not in fw._session_locks
    assert sid not in fw._ort_shrunk_generation


def test_face_reaging_routes_through_function_worker_run_ort_session():
    fw = _make_function_worker(provider_name="TensorRT")
    session = MagicMock()
    inp_meta = MagicMock()
    inp_meta.name = "input"
    out_meta = MagicMock()
    out_meta.name = "output"
    session.get_inputs.return_value = [inp_meta]
    session.get_outputs.return_value = [out_meta]
    session.run.side_effect = lambda _out, feeds: [
        np.zeros((1, 3, 64, 64), dtype=np.float32)
    ]

    fw.mp.trt_shared_context_sessions.add(id(session))
    fw.run_ort_session = MagicMock(wraps=fw.run_ort_session)  # type: ignore[method-assign]

    mp = SimpleNamespace(device=torch.device("cpu"), load_model=lambda _name: session)
    reaging = FaceReaging(mp, fw)  # type: ignore[arg-type]

    face = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    out = reaging.apply_reaging(face, source_age=30, target_age=50)

    assert out.shape == (3, 64, 64)
    fw.run_ort_session.assert_called_once()


def test_worker_pool_manager_reuses_persistent_cuda_streams():
    from app.processors.video_utils.worker_pool_manager import WorkerPoolManager

    mgr = WorkerPoolManager.__new__(WorkerPoolManager)
    mgr.worker_threads = []
    mgr.worker_streams = []
    mgr.frame_queue = SimpleNamespace(
        mutex=threading.Lock(),
        queue=[],
        put=lambda *a, **kw: None,
    )
    mgr.main_window = SimpleNamespace(
        control={"nStreamSlider": 3},
        function_worker=SimpleNamespace(request_ort_arena_shrink=MagicMock()),
        models_processor=SimpleNamespace(device_type="cuda"),
    )

    created_streams: list[MagicMock] = []

    def make_stream(device=None):
        s = MagicMock(name=f"stream-{len(created_streams)}")
        s._device = device
        created_streams.append(s)
        return s

    fake_workers: list[MagicMock] = []

    def make_worker(**kwargs):
        w = MagicMock()
        w.is_alive.return_value = False
        w.stop_event = threading.Event()
        w.worker_stream = kwargs.get("worker_stream")
        fake_workers.append(w)
        return w

    with (
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.is_initialized",
            return_value=True,
        ),
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.Stream",
            side_effect=make_stream,
        ),
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.synchronize"
        ) as mock_sync,
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.empty_cache"
        ) as mock_empty,
        patch(
            "app.processors.video_utils.worker_pool_manager.FrameWorker",
            side_effect=make_worker,
        ),
    ):
        mgr.start_persistent_pool(num_threads=3)
        first_streams = list(mgr.worker_streams)
        assert len(first_streams) == 3
        assert len(created_streams) == 3

        mgr.join_and_clear_threads(clear_module_caches=False)
        # Streams remain allocated & reused across playbacks; synced before empty_cache.
        assert mgr.worker_streams == first_streams
        mock_sync.assert_called_once()
        mock_empty.assert_called_once()

        # Starting playback again with same settings allocates 0 new streams.
        mgr.start_persistent_pool(num_threads=3)
        assert mgr.worker_streams == first_streams
        assert len(created_streams) == 3


def test_media_pipeline_release_pinned_ring_buffers_clears_buffers():
    from app.processors.video_utils.media_pipeline import MediaPipeline

    mp_pipe = MediaPipeline.__new__(MediaPipeline)
    mp_pipe._video_pinned_ring_buffer = [np.zeros((4, 4, 3), dtype=np.uint8)]
    mp_pipe._video_pinned_ring_shape = (4, 4, 3)
    mp_pipe._video_pinned_ring_idx = 1
    mp_pipe._webcam_pinned_ring_buffer = [np.zeros((4, 4, 3), dtype=np.uint8)]
    mp_pipe._webcam_pinned_ring_shape = (4, 4, 3)
    mp_pipe._webcam_pinned_ring_idx = 1

    mp_pipe.release_pinned_ring_buffers()

    assert mp_pipe._video_pinned_ring_buffer == []
    assert mp_pipe._video_pinned_ring_shape is None
    assert mp_pipe._video_pinned_ring_idx == 0
    assert mp_pipe._webcam_pinned_ring_buffer == []
    assert mp_pipe._webcam_pinned_ring_shape is None
    assert mp_pipe._webcam_pinned_ring_idx == 0


# ---------------------------------------------------------------------------
# Deferred unloads, active-in-UI tracking, DFM/CLIP/pending-build cleanup
# ---------------------------------------------------------------------------


def _bare_mp(**attrs):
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
        "trt_engine_cache_path": os.path.join(
            tempfile.gettempdir(), "vmf_test_isolated_trt_cache"
        ),
    }
    mp.cpu_ep_options = {}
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
        ModelsProcessor,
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


def test_deferred_kv_unload_resolves_face_denoiser_handles_none_and_denoiser_enabled():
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

    # None guard when neither mp.face_denoiser nor function_worker.face_denoiser exists
    mp.face_denoiser = None
    mp.main_window.function_worker = None
    mp.deferred_unloads["kv_extractor"] = {"type": "kv", "target_frame": 1}
    mp.execute_all_deferred_unloads()

    # Even with all denoiser toggles ON, KVExtractor is JIT-only and still unloads
    mp2 = _bare_mp(face_denoiser=denoiser)
    mp2.main_window.control = {
        "DenoiserUNetEnableBeforeRestorersToggle": True,
        "DenoiserAfterFirstRestorerToggle": True,
        "DenoiserAfterRestorersToggle": True,
    }
    assert mp2.is_model_active_in_ui("KVExtractor") is False
    denoiser.reset_mock()
    mp2.deferred_unloads["KVExtractor"] = {"type": "kv", "target_frame": 5}
    mp2.check_deferred_unloads(5)
    denoiser.unload_kv_extractor.assert_called_once_with(force_immediate=True)


def test_purge_unused_restorers_and_is_model_active_in_ui_families():
    from app.helpers import miscellaneous

    mp = _bare_mp()
    mp.models["GFPGANv1.4"] = object()
    mp.models["GPENBFR512"] = object()
    mp.unload_model = MagicMock()

    mp.purge_unused_restorers(exclude={"GFPGANv1.4"})
    unloaded_names = [call.args[0] for call in mp.unload_model.call_args_list]
    assert "GFPGANv1.4" not in unloaded_names
    assert "GPENBFR512" in unloaded_names

    # Inspects ParametersDict defaults, current_widget_parameters, and markers
    defaults = {
        "FaceRestorerEnableToggle": True,
        "FaceRestorerTypeSelection": "GFPGAN-v1.4",
    }
    mp.main_window.parameters = {"face_1": miscellaneous.ParametersDict({}, defaults)}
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

    # Selection-switched model families
    mp2 = _bare_mp()
    mp2.main_window.control = {
        "DetectorModelSelection": "SCRFD",
        "RecognitionModelSelection": "SimSwapArcFace",
        "LandmarkDetectToggle": True,
        "LandmarkDetectModelSelection": "tufa98",
        "FrameEnhancerEnableToggle": True,
        "FrameEnhancerTypeSelection": "RealEsrgan-x4-Plus",
    }
    mp2.main_window.current_widget_parameters = {
        "SwapModelSelection": "AlphaFace",
        "SecondarySwapperEnableToggle": False,
        "FaceExpressionEnableBothToggle": True,
        "FaceExpressionModeSelection": "Recast",
    }
    mp2.dfm_models = {"old.dfm": object()}

    assert mp2.is_model_active_in_ui("AlphaFace") is True
    assert mp2.is_model_active_in_ui("Inswapper128") is False
    assert mp2.is_model_active_in_ui("Inswapper128ArcFace") is True
    assert mp2.is_model_active_in_ui("SimSwapArcFace") is True
    assert mp2.is_model_active_in_ui("GhostArcFace") is False
    assert mp2.is_model_active_in_ui("SCRFD2.5g") is True
    assert mp2.is_model_active_in_ui("RetinaFace") is False
    assert mp2.is_model_active_in_ui("FaceLandmarkTUFA98") is True
    assert mp2.is_model_active_in_ui("FaceLandmark68") is False
    assert mp2.is_model_active_in_ui("RealEsrganx4Plus") is True
    assert mp2.is_model_active_in_ui("RealEsrganx2Plus") is False
    assert mp2.is_model_active_in_ui("PerformRecastSpadeGenerator") is True
    assert mp2.is_model_active_in_ui("LivePortraitWarpingSpade") is False
    assert mp2.is_model_active_in_ui("old.dfm") is False

    # default_parameters alone must not pin Inswapper128, and CSCSIDArcFace is tracked
    mp3 = _bare_mp()
    mp3.main_window.default_parameters = {"SwapModelSelection": "Inswapper128"}
    mp3.main_window.parameters = {"face1": {"SwapModelSelection": "SimSwap512"}}
    mp3.main_window.control = {"RecognitionModelSelection": "CSCSArcFace"}
    mp3.main_window.target_faces = {}
    assert mp3.is_model_active_in_ui("Inswapper128") is False
    assert mp3.is_model_active_in_ui("CSCSIDArcFace") is True

    mp3.main_window.control = {"RecognitionModelSelection": "Inswapper128ArcFace"}
    mp3.main_window.parameters = {
        "face1": {
            "SwapModelSelection": "SimSwap512",
            "SecondarySwapperEnableToggle": True,
            "SecondarySwapModelSelection": "CSCS",
        }
    }
    assert mp3.is_model_active_in_ui("CSCSIDArcFace") is True
    assert mp3.is_model_active_in_ui("Inswapper128") is False


def test_dfm_failure_pops_key_and_clip_session_and_pending_build_cleanup():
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

    # delete_models respects KeepModelsAliveToggle for clip_session unless force_unload_in_progress
    mp.clip_session = ["clip_obj"]
    mp.delete_models()
    assert mp.clip_session == ["clip_obj"]
    mp.force_unload_in_progress = True
    mp.delete_models()
    assert mp.clip_session == []

    # unload_clip_session immediate & deferred
    mp2 = _bare_mp()
    mp2.clip_session = ["fake_pytorch_clip"]
    mp2.unload_clip_session(force_immediate=True)
    assert mp2.clip_session == []

    mp2.clip_session = ["fake_pytorch_clip"]
    mp2.main_window.video_processor = SimpleNamespace(
        processing=True, current_frame_number=10
    )
    mp2.unload_clip_session(force_immediate=False)
    assert mp2.clip_session == ["fake_pytorch_clip"]
    assert mp2.deferred_unloads["RD64ClipText"]["type"] == "clip"
    mp2.check_deferred_unloads(11)
    assert mp2.clip_session == []

    # models_pending_build cleared by unload_model, delete_models, and update_provider_configuration
    mp3 = _bare_mp(
        models={"ModelA": None, "ModelB": None},
        models_pending_build={"ModelA", "ModelB"},
        force_unload_in_progress=True,
    )
    mp3.main_window.function_worker = None
    mp3.unload_model("ModelA", force_immediate=True)
    assert mp3.models_pending_build == {"ModelB"}
    mp3.models_pending_build.add("ModelC")
    mp3.delete_models()
    assert mp3.models_pending_build == set()
    mp3.models_pending_build.add("ModelD")
    mp3.update_provider_configuration("CPU")
    assert mp3.models_pending_build == set()


# ---------------------------------------------------------------------------
# FunctionWorker provider switch, clear_gpu_memory, lock order & cosine distance
# ---------------------------------------------------------------------------


def test_function_worker_switch_providers_priority_force_unloads_all_subprocessors():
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


def test_clear_gpu_memory_offloads_source_kv_maps_to_cpu_and_clears_caches():
    offloaded: list[str] = []

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, tag: str):
            t = torch.Tensor._make_subclass(cls, data, require_grad=False)
            t._tag = tag
            return t

        @property
        def is_cuda(self):  # type: ignore[override]
            return True

        def detach(self):
            return self

        def cpu(self):
            offloaded.append(self._tag)
            return torch.ones_like(torch.Tensor._make_subclass(torch.Tensor, self))

    fw = FunctionWorker.__new__(FunctionWorker)
    src_card = SimpleNamespace(
        kv_map={
            "l0": {
                "k": _FakeCudaTensor(torch.ones(2), "src_k"),
                "v": _FakeCudaTensor(torch.zeros(2), "src_v"),
            }
        }
    )
    emb_card = SimpleNamespace(
        _kv_map={"l0": {"k": _FakeCudaTensor(torch.ones(2), "emb_k")}},
        _kv_map_list=[{"l0": {"k": _FakeCudaTensor(torch.ones(2), "emb_list_k")}}],
    )
    tab_emb_card = SimpleNamespace(
        _kv_map={"l0": {"k": _FakeCudaTensor(torch.ones(2), "tab_k")}},
        _kv_map_list=[{"l0": {"k": _FakeCudaTensor(torch.ones(2), "tab_list_k")}}],
    )
    mw = SimpleNamespace(
        current_kv_tensors_map={"l0": {"k": torch.ones(2)}},
        input_faces={"i1": src_card},
        merged_embeddings={"e1": emb_card},
        embedding_tab_states=[{"name": "Tab 1", "embeddings": {"e2": tab_emb_card}}],
        target_faces={
            "t1": SimpleNamespace(
                assigned_kv_map={"l0": {"k": torch.ones(2)}},
                _assigned_kv_average_mode=False,
                _kv_state=({"l0": {"k": torch.ones(2)}}, False),
                _kv_absent_sig=(("i1",), ()),
                aged_kv_map={"l0": {"k": torch.ones(2)}},
            )
        },
        video_processor=SimpleNamespace(stop_processing=MagicMock()),
    )
    fw.mp = cast(
        ModelsProcessor,
        SimpleNamespace(
            main_window=mw,
            device_type="cpu",
            model_lock=threading.RLock(),
            delete_models=MagicMock(),
            delete_models_dfm=MagicMock(),
            unload_clip_session=MagicMock(),
        ),
    )
    fw.face_denoiser = cast(object, SimpleNamespace(unload_kv_extractor=MagicMock()))  # type: ignore[assignment]
    for name in (
        "face_restorers",
        "face_masks",
        "face_detectors",
        "face_landmark_detectors",
        "face_swappers",
        "frame_enhancers",
        "frame_edits",
        "face_editors",
        "perform_recast",
        "face_mattings",
        "face_reaging",
        "face_detailer",
    ):
        setattr(fw, name, SimpleNamespace(unload_models=MagicMock()))

    with patch(
        "app.processors.utils.platform_support.clear_all_vram_caches"
    ) as mock_clear_vram:
        fw.clear_gpu_memory()

    assert mw.current_kv_tensors_map is None
    assert mw.target_faces["t1"].assigned_kv_map is None
    assert mw.target_faces["t1"]._assigned_kv_average_mode is None
    assert mw.target_faces["t1"]._kv_state is None
    assert mw.target_faces["t1"]._kv_absent_sig is None
    assert mw.target_faces["t1"].aged_kv_map is None
    assert src_card.kv_map["l0"]["k"].device.type == "cpu"
    assert not src_card.kv_map["l0"]["k"].is_cuda
    assert emb_card._kv_map["l0"]["k"].device.type == "cpu"
    assert tab_emb_card._kv_map["l0"]["k"].device.type == "cpu"
    assert set(offloaded) == {
        "src_k",
        "src_v",
        "emb_k",
        "emb_list_k",
        "tab_k",
        "tab_list_k",
    }
    fw.face_reaging.unload_models.assert_called_once()  # type: ignore[attr-defined]
    fw.face_detailer.unload_models.assert_called_once()  # type: ignore[attr-defined]
    fw.mp.unload_clip_session.assert_called_once_with(force_immediate=True)
    mock_clear_vram.assert_called()


def test_unload_denoiser_kv_extractor_does_not_acquire_model_lock_first():
    class _ForbiddenLock:
        def __enter__(self):
            raise AssertionError(
                "unload_denoiser_kv_extractor must not acquire model_lock first"
            )

        def __exit__(self, *_args):
            return False

    fw = FunctionWorker.__new__(FunctionWorker)
    fw.mp = cast(ModelsProcessor, SimpleNamespace(model_lock=_ForbiddenLock()))
    fw.face_denoiser = SimpleNamespace(unload_kv_extractor=MagicMock())  # type: ignore[assignment]

    fw.unload_denoiser_kv_extractor(force_immediate=True)
    fw.face_denoiser.unload_kv_extractor.assert_called_once_with(force_immediate=True)  # type: ignore[attr-defined]


def test_find_cosine_distance_zero_norm_and_shape_guard():
    import pytest

    fw = FunctionWorker.__new__(FunctionWorker)
    zero = np.zeros(512, dtype=np.float32)
    unit = np.ones(512, dtype=np.float32)
    other_shape = np.ones(128, dtype=np.float32)

    assert fw.findCosineDistance(zero, unit) == 0.0
    assert fw.findCosineDistance(unit, zero) == 0.0
    assert fw.findCosineDistance(unit, other_shape) == 0.0
    assert fw.findCosineDistance(unit, unit) == pytest.approx(100.0, abs=1e-4)


def test_face_reaging_missing_model_returns_cpu_tensor_safely():
    mp = MagicMock()
    mp.device = "cpu"
    mp.load_model.return_value = None
    reager = FaceReaging(mp, MagicMock())
    inp = torch.zeros((3, 32, 32), dtype=torch.uint8)
    out = reager.apply_reaging(inp, 30.0, 60.0)
    assert out.device.type == "cpu"


# ---------------------------------------------------------------------------
# ensure_target_face_kv_map promotion, mode mismatch & no-KV skip
# ---------------------------------------------------------------------------


def test_ensure_target_face_kv_map_promotes_rebuilds_and_skips_no_kv():
    from app.processors.workers.frame_worker_pipeline import ensure_target_face_kv_map

    lock_events: list[str] = []

    class _SpyLock:
        def __init__(self, name: str):
            self.name = name

        def __enter__(self):
            lock_events.append(f"enter:{self.name}")
            return self

        def __exit__(self, *_args):
            lock_events.append(f"exit:{self.name}")
            return False

    received_overrides: list = []
    tf = SimpleNamespace(
        assigned_kv_map=None,
        _assigned_kv_average_mode=None,
        assigned_input_faces={},
        assigned_merged_embeddings={"e1": {"arc": np.ones(4, dtype=np.float32)}},
        main_window=None,
    )

    def _calc(control_override=None):
        received_overrides.append(control_override)
        new_kv = {"l0": {"k": torch.ones(2), "v": torch.ones(2)}}
        new_avg = bool((control_override or {}).get("AverageKVToggle", True))
        tf.assigned_kv_map = new_kv
        tf._assigned_kv_average_mode = new_avg
        tf._kv_state = (new_kv, new_avg)

    tf.calculate_assigned_input_embedding = _calc
    worker = SimpleNamespace(
        main_window=None,
        function_worker=SimpleNamespace(
            denoiser_kv_extraction_lock=_SpyLock("kv_lock")
        ),
        models_processor=SimpleNamespace(model_lock=_SpyLock("model_lock")),
    )
    control = {"DenoiserAfterFirstRestorerToggle": True, "AverageKVToggle": False}

    # 1. Promotes merged embedding KV under denoiser_kv_extraction_lock
    ensure_target_face_kv_map(worker, tf, control)
    assert tf.assigned_kv_map is not None
    assert tf._assigned_kv_average_mode is False
    assert received_overrides == [control]
    assert lock_events == ["enter:kv_lock", "exit:kv_lock"]

    # 2. Matching mode is a no-op; mismatched mode rebuilds
    ensure_target_face_kv_map(worker, tf, control)
    assert len(received_overrides) == 1
    control_avg = {"DenoiserAfterFirstRestorerToggle": True, "AverageKVToggle": True}
    ensure_target_face_kv_map(worker, tf, control_avg)
    assert len(received_overrides) == 2
    assert tf._assigned_kv_average_mode is True

    # 2b. Rebuilds after clear_gpu_memory resets assigned_kv_map and _kv_state,
    # and even defensively if assigned_kv_map is None while _kv_state is stale.
    stale_kv = tf.assigned_kv_map
    tf.assigned_kv_map = None
    tf._kv_state = (stale_kv, True)
    ensure_target_face_kv_map(worker, tf, control_avg)
    assert len(received_overrides) == 3
    assert tf.assigned_kv_map is not None
    assert tf._kv_state == (tf.assigned_kv_map, True)

    # 3. Skips retry when merged embeddings contain no KV data
    mw = SimpleNamespace(
        merged_embeddings={"e1": SimpleNamespace(kv_map=None, kv_map_list=None)},
        embedding_tab_states=[],
        input_faces={},
    )
    calc_mock = MagicMock()
    tf_empty = SimpleNamespace(
        assigned_kv_map=None,
        _assigned_kv_average_mode=None,
        assigned_input_faces={},
        assigned_merged_embeddings={"e1": {"arc": np.ones(4, dtype=np.float32)}},
        main_window=mw,
        calculate_assigned_input_embedding=calc_mock,
    )
    worker_empty = SimpleNamespace(
        main_window=mw,
        function_worker=SimpleNamespace(denoiser_kv_extraction_lock=threading.RLock()),
        models_processor=SimpleNamespace(model_lock=threading.RLock()),
    )
    ensure_target_face_kv_map(worker_empty, tf_empty, control)
    calc_mock.assert_not_called()


# ---------------------------------------------------------------------------
# WorkerPoolManager, MediaPipeline ring buffer fallback & platform_support
# ---------------------------------------------------------------------------


def test_worker_pool_cancel_keeps_live_worker_and_tracks_retiring_threads():
    from app.processors.video_utils.worker_pool_manager import WorkerPoolManager

    wpm = WorkerPoolManager.__new__(WorkerPoolManager)
    wpm.single_frame_request_generation = 0
    wpm.active_single_frame_request_generation = 0
    wpm.pending_single_frame_request = None
    wpm.single_frame_handoff_timer = MagicMock()
    wpm.fit_on_single_frame_request_generation = None
    wpm._trigger_smart_single_frame_gc = MagicMock()

    stuck_worker = MagicMock()
    stuck_worker.is_alive.return_value = True
    stuck_worker.stop_event = threading.Event()
    wpm.current_single_frame_worker = stuck_worker

    wpm.cancel_single_frame_preview_state(wait=True)
    assert stuck_worker.stop_event.is_set()
    stuck_worker.join.assert_called_once_with(timeout=2.0)
    assert wpm.current_single_frame_worker is stuck_worker

    wpm.worker_threads = []
    wpm._retiring_worker_threads = [SimpleNamespace(is_alive=lambda: True)]
    assert wpm.has_live_workers() is True
    wpm._retiring_worker_threads = [SimpleNamespace(is_alive=lambda: False)]
    assert wpm.has_live_workers() is False


def test_worker_pool_recreates_streams_on_gpu_change_and_skips_on_cpu():
    import queue

    from app.processors.video_utils.worker_pool_manager import WorkerPoolManager

    mgr = WorkerPoolManager.__new__(WorkerPoolManager)
    mgr.worker_threads = []
    mgr.worker_streams = []
    mgr._worker_streams_gpu_id = None
    mgr.frame_queue = queue.Queue()  # type: ignore[assignment]
    mp_ns = SimpleNamespace(device_type="cuda", gpu_id=0)
    mgr.main_window = SimpleNamespace(  # type: ignore[assignment]
        control={"nStreamSlider": 2},
        models_processor=mp_ns,
    )

    devices_seen: list = []

    def fake_stream(device=None):
        devices_seen.append(device)
        return MagicMock(name=f"stream-gpu{device}")

    fake_worker = MagicMock()
    with (
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "app.processors.video_utils.worker_pool_manager.torch.cuda.Stream",
            side_effect=fake_stream,
        ),
        patch(
            "app.processors.video_utils.worker_pool_manager.FrameWorker",
            return_value=fake_worker,
        ),
    ):
        mgr.start_persistent_pool(2)
        assert devices_seen == [0, 0]

        mp_ns.gpu_id = 1
        mgr.start_persistent_pool(2)
        assert devices_seen == [0, 0, 1, 1]

        mp_ns.device_type = "cpu"
        mgr.start_persistent_pool(2)
        assert mgr.worker_streams == []
        assert devices_seen == [0, 0, 1, 1]


def test_media_pipeline_ring_buffer_falls_back_to_pageable_ram_on_pin_memory_error():
    from app.processors.video_utils.media_pipeline import MediaPipeline

    mp_pipe = MediaPipeline.__new__(MediaPipeline)
    mp_pipe.main_window = SimpleNamespace(  # type: ignore[assignment]
        models_processor=SimpleNamespace(device_type="cuda")
    )

    with (
        patch(
            "app.processors.video_utils.media_pipeline.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "app.processors.video_utils.media_pipeline.torch.cuda.is_initialized",
            return_value=True,
        ),
        patch(
            "app.processors.video_utils.media_pipeline.torch.empty",
            side_effect=RuntimeError("CUDA pinned OOM"),
        ) as reserve,
    ):
        bufs = mp_pipe._allocate_ring_buffer((16, 16, 3), 4)

    # Reserved directly as pinned memory: a copy would leave idle threads behind.
    reserve.assert_called_once_with((16, 16, 3), dtype=torch.uint8, pin_memory=True)

    assert len(bufs) == 4
    assert all(isinstance(b, np.ndarray) and b.shape == (16, 16, 3) for b in bufs)


def test_platform_support_clear_all_vram_caches_and_empty_cache_init_guard():
    from app.processors.external import Perspec2Equirec_vr
    from app.processors.perform_recast import PerformRecast
    from app.processors.utils import faceutil, platform_support

    faceutil.get_gaussian_kernel(1.5, 5)
    assert len(faceutil._gaussian_kernel_cache) > 0
    faceutil.get_face_orientation_t(112.0, torch.zeros((5, 2), dtype=torch.float32))
    assert len(faceutil._arcface_src_cache) > 0
    PerformRecast._headpose_to_degree(torch.zeros((1, 66), dtype=torch.float32))
    assert len(PerformRecast._headpose_idx_cache) > 0
    Perspec2Equirec_vr._get_rotation_matrices_cached(0.0, 0.0, "cpu")
    assert Perspec2Equirec_vr._get_rotation_matrices_cached.cache_info().currsize > 0

    platform_support.clear_all_vram_caches("cpu")

    assert len(faceutil._gaussian_kernel_cache) == 0
    assert len(faceutil._arcface_src_cache) == 0
    assert len(PerformRecast._headpose_idx_cache) == 0
    assert Perspec2Equirec_vr._get_rotation_matrices_cached.cache_info().currsize == 0

    with (
        patch(
            "app.processors.utils.platform_support.torch.cuda.is_available",
            return_value=True,
        ),
        patch(
            "app.processors.utils.platform_support.torch.cuda.is_initialized",
            return_value=False,
        ),
        patch(
            "app.processors.utils.platform_support.torch.cuda.empty_cache"
        ) as mock_empty,
    ):
        platform_support.empty_cache("cuda")
        mock_empty.assert_not_called()


# ---------------------------------------------------------------------------
# gpu_memory.py & ModelsProcessor.get_gpu_memory fallback hierarchy
# ---------------------------------------------------------------------------


def test_get_gpu_memory_prefers_nvml_then_nvidia_smi_then_cuda_mem_get_info(
    monkeypatch,
):
    from app.processors.utils import gpu_memory

    monkeypatch.setattr("app.processors.utils.platform_support.IS_MACOS", False)
    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.gpu_id = 0
    mp._nvidia_smi_missing = False

    # 1. Primary path: in-process NVML
    with (
        patch.object(gpu_memory, "get_cuda_pci_bus_id", return_value="0000:01:00.0"),
        patch.object(gpu_memory, "query_nvml_gpu_memory", return_value=(8123, 16303)),
        patch(
            "torch.cuda.mem_get_info",
            side_effect=AssertionError("should prefer NVML over mem_get_info"),
        ),
        patch(
            "subprocess.check_output",
            side_effect=AssertionError("should not spawn nvidia-smi when NVML works"),
        ),
    ):
        assert mp.get_gpu_memory() == (8123, 16303)

    # 2. Secondary fallback: bounded nvidia-smi
    captured_cmd: dict = {}

    def _fake_smi(cmd, **kwargs):
        captured_cmd["cmd"] = cmd
        captured_cmd["kwargs"] = kwargs
        return b"16303, 8121\n"

    with (
        patch.object(gpu_memory, "get_cuda_pci_bus_id", return_value="0000:01:00.0"),
        patch.object(gpu_memory, "query_nvml_gpu_memory", return_value=None),
        patch("subprocess.check_output", side_effect=_fake_smi),
    ):
        assert mp.get_gpu_memory() == (8121, 16303)
    assert "--query-gpu=memory.total,memory.used" in captured_cmd["cmd"]
    assert "--id=0000:01:00.0" in captured_cmd["cmd"]
    assert captured_cmd["kwargs"]["timeout"] == 2

    # 3. Tertiary fallback: torch.cuda.mem_get_info when CUDA is already initialized
    free_b = 4 * 1024 * 1024 * 1024
    total_b = 12 * 1024 * 1024 * 1024
    with (
        patch.object(gpu_memory, "get_cuda_pci_bus_id", return_value=None),
        patch.object(gpu_memory, "query_nvml_gpu_memory", return_value=None),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_initialized", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_b, total_b)),
        patch(
            "subprocess.check_output", side_effect=FileNotFoundError("no nvidia-smi")
        ),
    ):
        assert mp.get_gpu_memory() == (8192, 12288)

    # 4. Never initializes CUDA context via mem_get_info before CUDA init
    mp2 = ModelsProcessor.__new__(ModelsProcessor)
    mp2.gpu_id = 0
    mp2._nvidia_smi_missing = False
    with (
        patch.object(gpu_memory, "query_nvml_gpu_memory", return_value=None),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_initialized", return_value=False),
        patch(
            "torch.cuda.mem_get_info",
            side_effect=AssertionError("should not call mem_get_info before CUDA init"),
        ),
        patch(
            "subprocess.check_output", side_effect=FileNotFoundError("no nvidia-smi")
        ),
    ):
        assert mp2.get_gpu_memory() == (0, 0)


def test_nvml_memory_reader_v2_v1_and_device_resolution(monkeypatch):
    from app.processors.utils import gpu_memory

    mib = 1024 * 1024
    calls: list[tuple] = []

    class _FakeNvmlLib:
        def __init__(self, *, v2_rc=0, include_v2=True):
            self._v2_rc = v2_rc
            self.nvmlInit_v2 = self._make_fn(self._init)
            self.nvmlShutdown = self._make_fn(lambda: 0)
            self.nvmlDeviceGetHandleByIndex_v2 = self._make_fn(self._by_index)
            self.nvmlDeviceGetHandleByPciBusId_v2 = self._make_fn(self._by_pci)
            self.nvmlDeviceGetHandleByUUID = self._make_fn(self._by_uuid)
            self.nvmlDeviceGetMemoryInfo = self._make_fn(self._mem_v1)
            if include_v2:
                self.nvmlDeviceGetMemoryInfo_v2 = self._make_fn(self._mem_v2)

        @staticmethod
        def _make_fn(fn):
            class _Callable:
                def __call__(self, *args):
                    return fn(*args)

            return _Callable()

        def _init(self):
            calls.append(("init",))
            return 0

        def _by_index(self, idx, out_ptr):
            calls.append(("index", idx))
            out_ptr._obj.value = 100 + idx
            return 0

        def _by_pci(self, pci_bytes, out_ptr):
            calls.append(("pci", pci_bytes.decode("ascii")))
            out_ptr._obj.value = 200
            return 0

        def _by_uuid(self, uuid_bytes, out_ptr):
            calls.append(("uuid", uuid_bytes.decode("ascii")))
            out_ptr._obj.value = 300
            return 0

        def _mem_v2(self, _handle, out_ptr):
            if self._v2_rc != 0:
                return self._v2_rc
            mem = out_ptr._obj
            assert mem.version == gpu_memory._NVML_MEMORY_V2_VERSION
            mem.total = 16303 * mib
            mem.reserved = 308 * mib
            mem.free = 7872 * mib
            mem.used = 8123 * mib
            return 0

        def _mem_v1(self, _handle, out_ptr):
            mem = out_ptr._obj
            mem.total = 16303 * mib
            mem.free = 7872 * mib
            mem.used = 8431 * mib
            return 0

    reader_v2 = gpu_memory._NvmlMemoryReader(loader=lambda: _FakeNvmlLib(v2_rc=0))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert reader_v2.query(0, pci_bus_id="0000:01:00.0") == (8123, 16303)
    assert ("pci", "0000:01:00.0") in calls

    calls.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc-123,GPU-def-456")
    assert reader_v2.query(1, pci_bus_id=None) == (8123, 16303)
    assert ("uuid", "GPU-def-456") in calls

    calls.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert reader_v2.query(0, pci_bus_id=None) == (8123, 16303)
    assert ("index", 2) in calls

    calls.clear()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert reader_v2.query(1, pci_bus_id=None) == (8123, 16303)
    assert ("index", 1) in calls
    reader_v2.shutdown()

    reader_v1_err = gpu_memory._NvmlMemoryReader(loader=lambda: _FakeNvmlLib(v2_rc=3))
    assert reader_v1_err.query(0) == (8431, 16303)
    reader_v1_err.shutdown()

    reader_v1_absent = gpu_memory._NvmlMemoryReader(
        loader=lambda: _FakeNvmlLib(include_v2=False)
    )
    assert reader_v1_absent.query(0) == (8431, 16303)
    reader_v1_absent.shutdown()


@pytest.mark.gpu
def test_nvml_live_query_sanity():
    from app.processors.utils import gpu_memory

    res = gpu_memory.query_nvml_gpu_memory(0)
    if res is None:
        pytest.skip("NVML not available on this host")
    used_mb, total_mb = res
    assert total_mb > 0
    assert 0 <= used_mb <= total_mb


# ---------------------------------------------------------------------------
# P0 Coverage: platform_support providers/sync & WorkerPoolManager lifecycle
# ---------------------------------------------------------------------------


def test_platform_support_providers_and_torch_device_mapping(monkeypatch):
    from app.processors.utils import platform_support

    # 1. CUDA + TensorRT
    monkeypatch.setattr(platform_support, "has_tensorrt_rtx", lambda gpu_id=0: False)
    monkeypatch.setattr(platform_support, "has_cuda", lambda: True)
    monkeypatch.setattr(platform_support, "has_tensorrt", lambda: True)
    monkeypatch.setattr(platform_support, "has_coreml", lambda: False)
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: False)
    assert platform_support.available_execution_providers() == [
        "TensorRT",
        "TensorRT-Engine",
        "CUDA",
        "CPU",
    ]
    assert platform_support.default_execution_provider() == "TensorRT"
    assert platform_support.default_torch_device() == "cuda:0"

    # 2. CUDA without TensorRT
    monkeypatch.setattr(platform_support, "has_tensorrt", lambda: False)
    assert platform_support.available_execution_providers() == ["CUDA", "CPU"]
    assert platform_support.default_execution_provider() == "CUDA"

    # 3. Apple Silicon CoreML leads CPU
    monkeypatch.setattr(platform_support, "has_cuda", lambda: False)
    monkeypatch.setattr(platform_support, "has_coreml", lambda: True)
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: True)
    assert platform_support.available_execution_providers() == ["CoreML", "CPU"]
    assert platform_support.default_execution_provider() == "CoreML"
    assert platform_support.default_torch_device() == "cpu"

    # 4. Intel Mac CoreML ranks below CPU
    monkeypatch.setattr(platform_support, "has_neural_engine", lambda: False)
    assert platform_support.available_execution_providers() == ["CPU", "CoreML"]
    assert platform_support.default_execution_provider() == "CPU"

    # 5. Direct provider -> torch device mapping
    assert platform_support.torch_device_for_provider("TensorRT", gpu_id=1) == (
        "cuda:1",
        "cuda",
    )
    assert platform_support.torch_device_for_provider("TensorRT-Engine", gpu_id=2) == (
        "cuda:2",
        "cuda",
    )
    assert platform_support.torch_device_for_provider("CUDA", gpu_id=0) == (
        "cuda:0",
        "cuda",
    )
    assert platform_support.torch_device_for_provider("CoreML", gpu_id=0) == (
        "cpu",
        "cpu",
    )
    assert platform_support.torch_device_for_provider("CPU", gpu_id=0) == ("cpu", "cpu")


def test_platform_support_blocking_stream_sync_branches(monkeypatch):
    from app.processors.utils import platform_support

    # 1. No-op when CUDA is unavailable or uninitialized
    monkeypatch.setattr(platform_support, "_cuda_ok", lambda: False)
    platform_support.blocking_stream_sync()

    monkeypatch.setattr(platform_support, "_cuda_ok", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    platform_support.blocking_stream_sync()

    # 2. Spin-sync path delegates to stream.synchronize()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(platform_support, "_SPIN_SYNC", True)
    spin_stream = MagicMock()
    platform_support.blocking_stream_sync(stream=spin_stream)
    spin_stream.synchronize.assert_called_once()

    # 3. Blocking-event path caches one blocking Event per device in TLS
    monkeypatch.setattr(platform_support, "_SPIN_SYNC", False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    if hasattr(platform_support._TLS, "sync_events"):
        platform_support._TLS.sync_events.clear()

    created_events: list[MagicMock] = []

    def _fake_event(blocking=False):
        assert blocking is True
        ev = MagicMock()
        created_events.append(ev)
        return ev

    monkeypatch.setattr(torch.cuda, "Event", _fake_event)
    fake_stream = SimpleNamespace(device=SimpleNamespace(index=0))
    platform_support.blocking_stream_sync(stream=fake_stream)
    platform_support.blocking_stream_sync(stream=fake_stream)

    assert len(created_events) == 1
    assert created_events[0].record.call_count == 2
    assert created_events[0].synchronize.call_count == 2
    platform_support._TLS.sync_events.clear()


def test_worker_pool_single_frame_handoff_retiring_join_and_debounced_cleanup(
    qapp, monkeypatch
):
    from app.processors.video_utils import worker_pool_manager as wpm_mod

    mw = SimpleNamespace(control={"FrameWorkerDelayDecimalSlider": 0.05})
    pool = wpm_mod.WorkerPoolManager(mw)

    # 1. Pending single-frame handoff while previous worker is alive
    prev_stop = threading.Event()
    prev_alive = {"flag": True}
    prev_worker = SimpleNamespace(
        is_alive=lambda: prev_alive["flag"],
        stop_event=prev_stop,
        frame="old_frame",
        parameters={"k": "v"},
    )
    pool.current_single_frame_worker = prev_worker

    launched: list[tuple[int, object, int]] = []
    monkeypatch.setattr(
        pool,
        "_launch_async_single_frame_worker",
        lambda fn, fr, gen: launched.append((fn, fr, gen)),
    )

    frame_arr = np.zeros((4, 4, 3), dtype=np.uint8)
    returned = pool.start_single_frame_worker(
        frame_number=12, frame=frame_arr, synchronous=False, fit_on_complete=True
    )
    assert returned is prev_worker
    assert prev_stop.is_set()
    assert pool.pending_single_frame_request is not None
    assert pool.pending_single_frame_request["frame_number"] == 12
    assert pool.single_frame_handoff_timer.isActive()

    # While prev is still alive, timer callback defers launch
    pool._try_start_pending_single_frame_worker()
    assert launched == []

    # Once prev exits, callback releases refs, triggers smart GC, and launches pending frame
    prev_alive["flag"] = False
    pool._try_start_pending_single_frame_worker()
    assert prev_worker.frame is None
    assert prev_worker.parameters == {}
    assert pool.pending_single_frame_request is None
    assert not pool.single_frame_handoff_timer.isActive()
    assert len(launched) == 1
    assert launched[0][0] == 12
    assert launched[0][2] == pool.single_frame_request_generation

    pool.start_single_frame_worker(frame_number=13, frame=frame_arr, debounce=False)
    assert launched[-1][0] == 13
    assert pool.pending_single_frame_request is None
    assert not pool.single_frame_handoff_timer.isActive()

    # 2. _join_retiring_workers prunes exited threads and keeps stuck threads
    joined_flags: list[str] = []

    class _RetiringThread:
        def __init__(self, name: str, exits_on_join: bool):
            self.name = name
            self._alive = True
            self._exits = exits_on_join

        def is_alive(self) -> bool:
            return self._alive

        def join(self, timeout=None) -> None:
            joined_flags.append(self.name)
            if self._exits:
                self._alive = False

    t_done = _RetiringThread("done", exits_on_join=True)
    t_stuck = _RetiringThread("stuck", exits_on_join=False)
    pool._retiring_worker_threads = [t_done, t_stuck]
    pool._join_retiring_workers(timeout_each=0.01)
    assert joined_flags == ["done", "stuck"]
    assert pool._retiring_worker_threads == [t_stuck]

    # 3. _perform_debounced_vram_cleanup stops timer, resets scrub count, and empties CUDA cache
    pool._single_frame_scrub_count = 17
    pool._vram_idle_cleanup_timer.start(300)
    empty_cache_calls: list[bool] = []
    monkeypatch.setattr(wpm_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(wpm_mod.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        wpm_mod.torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True)
    )
    pool._perform_debounced_vram_cleanup()
    assert not pool._vram_idle_cleanup_timer.isActive()
    assert pool._single_frame_scrub_count == 0
    assert empty_cache_calls == [True]


# --- Stability, deadlock, ORT/TRT lifecycle, and async stream regression tests ---


def _make_lifecycle_function_worker():
    from app.processors.workers.function_worker import FunctionWorker

    fw = FunctionWorker.__new__(FunctionWorker)
    fw.mp = SimpleNamespace(
        models={},
        trt_shared_context_sessions=set(),
        device_type="cuda",
        gpu_id=0,
        provider_name="TensorRT-Engine",
        syncvec=torch.empty((1, 1)),
    )
    fw._session_locks = {}
    fw._session_locks_mutex = threading.Lock()
    fw._trt_shared_context_lock = threading.Lock()
    fw._ort_gate_condition = threading.Condition()
    fw._ort_gate_readers = 0
    fw._ort_gate_writers_waiting = 0
    fw._ort_gate_writer_active = False
    fw._ort_shrink_generation = 0
    fw._ort_shrunk_generation = {}
    fw._low_vram_purge_lock = threading.Lock()
    fw._last_low_vram_purge_ts = 0.0
    fw._low_vram_purge_cooldown_sec = 5.0
    return fw


def test_safe_empty_cuda_cache_uses_exclusive_ort_gate(monkeypatch):
    fw = _make_lifecycle_function_worker()
    events: list[str] = []

    @contextmanager
    def fake_gate(exclusive: bool):
        events.append(f"gate_enter:{exclusive}")
        try:
            yield
        finally:
            events.append(f"gate_exit:{exclusive}")

    fw._ort_inference_gate = fake_gate
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda *_a, **_kw: events.append("cuda_sync")
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    fw.safe_empty_cuda_cache(run_gc=False, synchronize=True)

    assert events == [
        "gate_enter:True",
        "cuda_sync",
        "empty_cache",
        "gate_exit:True",
    ]


def test_request_low_vram_purge_cooldown_backoff_and_reset(monkeypatch):
    fw = _make_lifecycle_function_worker()
    fake_clock = [100.0]
    free_bytes = [100 * 1024 * 1024]  # 100 MiB (below 512 MiB threshold)
    purge_calls: list[float] = []
    shrink_calls: list[float] = []

    monkeypatch.setattr(
        "app.processors.workers.function_worker.time.monotonic",
        lambda: fake_clock[0],
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _gpu_id=0: (free_bytes[0], 16 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _gpu_id=0: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _gpu_id=0: 0)
    fw.safe_empty_cuda_cache = lambda **_kw: purge_calls.append(fake_clock[0])
    fw.request_ort_arena_shrink = lambda: shrink_calls.append(fake_clock[0])

    threshold = 512 * 1024 * 1024

    # 1st call: triggers purge, reclaims 0 -> backs off cooldown 5s -> 10s
    did_purge, _ = fw.request_low_vram_purge(0, threshold)
    assert did_purge is True
    assert len(purge_calls) == 1
    assert len(shrink_calls) == 1
    assert fw._low_vram_purge_cooldown_sec == 10.0

    # Within 10s cooldown -> skipped
    fake_clock[0] = 109.0
    did_purge, _ = fw.request_low_vram_purge(0, threshold)
    assert did_purge is False
    assert len(purge_calls) == 1

    # Past 10s cooldown -> purges again, backs off 10s -> 15s (capped)
    fake_clock[0] = 110.5
    did_purge, _ = fw.request_low_vram_purge(0, threshold)
    assert did_purge is True
    assert len(purge_calls) == 2
    assert fw._low_vram_purge_cooldown_sec == 15.0

    # Within 15s -> skipped
    fake_clock[0] = 124.0
    did_purge, _ = fw.request_low_vram_purge(0, threshold)
    assert did_purge is False

    # Free VRAM rises above threshold -> resets cooldown back to 5s
    free_bytes[0] = 1024 * 1024 * 1024
    fake_clock[0] = 125.0
    did_purge, actual_free = fw.request_low_vram_purge(0, threshold)
    assert did_purge is False
    assert actual_free == 1024 * 1024 * 1024
    assert fw._low_vram_purge_cooldown_sec == 5.0


def test_unload_model_releases_model_lock_before_cuda_sync_and_detaches_mouth(
    monkeypatch,
):
    from app.processors.models_processor import ModelsProcessor
    from app.processors.mouth_action_detector import MouthActionDetector

    fw = _make_lifecycle_function_worker()
    gate_events: list[bool] = []
    lock_free_during_sync: list[bool] = []

    @contextmanager
    def spy_gate(exclusive: bool):
        gate_events.append(exclusive)
        yield

    fw._ort_inference_gate = spy_gate

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.model_lock = threading.Lock()
    mp.force_unload_in_progress = False
    mp.gpu_id = 0
    mp.deferred_unloads = {}
    mp.trt_shared_context_sessions = set()
    mp.models_pending_build = set()
    mp.main_window = SimpleNamespace(
        control={"KeepModelsAliveToggle": False},
        video_processor=SimpleNamespace(processing=False),
        function_worker=fw,
    )

    fake_session = object()
    mp.models = {"MouthActionDetector": fake_session}

    # Attach singleton MouthActionDetector to fake_session
    det = MouthActionDetector.__new__(MouthActionDetector)
    det._infer_lock = threading.Lock()
    det._session = fake_session
    MouthActionDetector._instance = det

    def fake_cuda_sync(_gpu_id=0):
        # Verify model_lock is NOT held during GPU synchronization
        acquired = mp.model_lock.acquire(blocking=False)
        lock_free_during_sync.append(acquired)
        if acquired:
            mp.model_lock.release()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", fake_cuda_sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    try:
        mp.unload_model("MouthActionDetector", force_immediate=True)

        assert mp.models["MouthActionDetector"] is None
        assert gate_events == [True]
        assert lock_free_during_sync == [True]
        assert det._session is None
        assert MouthActionDetector._instance is None
    finally:
        MouthActionDetector._instance = None


def test_unload_dfm_model_releases_model_lock_before_cuda_sync(monkeypatch):
    from app.processors.models_processor import ModelsProcessor

    fw = _make_lifecycle_function_worker()
    gate_events: list[bool] = []
    lock_free_during_sync: list[bool] = []

    @contextmanager
    def spy_gate(exclusive: bool):
        gate_events.append(exclusive)
        yield

    fw._ort_inference_gate = spy_gate

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.model_lock = threading.Lock()
    mp.dfm_inference_lock = threading.Lock()
    mp.force_unload_in_progress = False
    mp.gpu_id = 0
    mp.deferred_unloads = {}
    mp.main_window = SimpleNamespace(
        control={"KeepModelsAliveToggle": False},
        video_processor=SimpleNamespace(processing=False),
        function_worker=fw,
    )
    mp.dfm_models = {"model_a.dfm": SimpleNamespace(_sess=object())}

    def fake_cuda_sync(_gpu_id=0):
        acquired = mp.model_lock.acquire(blocking=False)
        lock_free_during_sync.append(acquired)
        if acquired:
            mp.model_lock.release()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", fake_cuda_sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    mp.unload_dfm_model("model_a.dfm", force_immediate=True)

    assert "model_a.dfm" not in mp.dfm_models
    assert gate_events == [True]
    assert lock_free_during_sync == [True]


def _make_minimal_video_processor_for_stop():
    from app.processors.video_processor import VideoProcessor

    vp = VideoProcessor.__new__(VideoProcessor)
    vp.processing = True
    vp.is_processing_segments = False
    vp.recording = False
    vp.file_type = "image"  # avoid reopen branch
    vp.media_path = ""
    vp.media_capture = object()
    vp._fatal_processing_error_latched = False
    vp.tail_pending_stall_start_sec = 0.0
    vp.tail_force_finalize_due_to_stall = False
    vp.triggered_by_job_manager = False
    vp.active_output_folder = ""
    vp.media_pipeline = SimpleNamespace(
        raw_frame_queue=queue.Queue(),
        frames_to_display={},
        webcam_frames_to_display=queue.Queue(),
        feeder_thread=None,
        detector_thread=None,
        preroll_timer=MagicMock(),
        playback_display_start_time=0.0,
        total_skipped_frames=0,
        reset_playback_buffers_state=MagicMock(),
        release_pinned_ring_buffers=MagicMock(),
    )
    vp.feeder_thread = None
    vp.detector_thread = None
    vp.temp_file = ""
    vp.segments_to_process = []
    vp.current_segment_index = -1
    vp.temp_segment_files = []
    vp.current_segment_end_frame = None
    vp.playback_display_start_time = 0.0
    vp._used_ffmpeg_cap = False
    vp.fps = 30.0
    vp.recording_source_fps = 30.0
    vp.next_frame_to_display = 0
    vp.max_frame_number = 10
    vp.current_frame_number = 0
    vp.start_time = time.perf_counter()
    vp.play_start_time = 0.0
    vp._compute_play_end = lambda: (0.0, 0, 0, None)
    vp._log_processing_summary = MagicMock()
    vp.gpu_memory_update_timer = MagicMock()
    vp.sequential_detector = MagicMock()
    vp.worker_pool_manager = SimpleNamespace(
        frame_queue=queue.Queue(),
        worker_threads=[],
        has_live_workers=lambda: False,
    )
    vp.encoder = SimpleNamespace(is_running=lambda: False, close_process=MagicMock())
    vp.main_window = SimpleNamespace(
        models_processor=SimpleNamespace(execute_all_deferred_unloads=MagicMock()),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        control={},
    )
    vp._cancel_single_frame_preview_state = MagicMock()
    vp.stop_live_sound = MagicMock()
    vp._stop_recording_ffmpeg_input_stream = MagicMock()
    vp._clear_single_frame_preview_caches = MagicMock()
    vp.join_and_clear_threads = MagicMock()
    vp.disable_virtualcam = MagicMock()
    vp.processing_stopped_signal = MagicMock()
    return vp


def test_stop_processing_joins_feeder_before_releasing_capture_and_resetting_detector(
    monkeypatch,
):
    from app.processors import video_processor as vp_mod

    vp = _make_minimal_video_processor_for_stop()
    events: list[str] = []

    class FakeFeeder:
        def __init__(self):
            self._alive = True

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            events.append("feeder_join")
            self._alive = False

    vp.feeder_thread = FakeFeeder()
    vp.sequential_detector.reset_state.side_effect = lambda: events.append("seq_reset")
    vp.join_and_clear_threads.side_effect = lambda: events.append("workers_join")
    monkeypatch.setattr(
        vp_mod.misc_helpers,
        "release_capture",
        lambda _cap: events.append("release_capture"),
    )
    monkeypatch.setattr(
        vp_mod.video_control_actions, "reset_media_buttons", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        vp_mod.layout_actions,
        "enable_all_parameters_and_control_widget",
        lambda *_a, **_kw: None,
    )

    vp.stop_processing(refresh_current_frame=False)

    assert events.index("feeder_join") < events.index("release_capture")
    assert events.index("feeder_join") < events.index("seq_reset")
    assert events.index("workers_join") < events.index("seq_reset")
    assert events.count("seq_reset") == 1


def test_release_media_capture_safely_uses_async_daemon_when_feeder_wedged(
    monkeypatch,
):
    from app.processors import video_processor as vp_mod

    vp = _make_minimal_video_processor_for_stop()
    released_on_thread = threading.Event()
    caller_tid = threading.get_ident()
    release_tid: list[int] = []

    def slow_release(_cap):
        release_tid.append(threading.get_ident())
        released_on_thread.set()

    monkeypatch.setattr(vp_mod.misc_helpers, "release_capture", slow_release)

    vp._release_media_capture_safely(feeder_still_alive=True)
    assert vp.media_capture is None
    assert released_on_thread.wait(timeout=2.0)
    assert release_tid and release_tid[0] != caller_tid


def test_finalize_segment_concatenation_stops_threads_before_closing_encoder(
    monkeypatch,
):
    from app.processors import video_processor as vp_mod
    from app.processors.video_processor import VideoProcessor

    events: list[str] = []

    class FakeThread:
        def __init__(self, label):
            self._alive = True
            self._label = label

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            events.append(f"join:{self._label}")
            self._alive = False

    dummy = SimpleNamespace(
        stopped_by_error_limit=False,
        consecutive_read_errors=0,
        total_skipped_frames=0,
        triggered_by_job_manager=False,
        processing=True,
        is_processing_segments=True,
        recording=True,
        current_segment_index=0,
        temp_segment_files=[],
        file_type="image",
        media_path="",
        gpu_memory_update_timer=SimpleNamespace(
            stop=lambda: events.append("stop_gpu_timer")
        ),
        preroll_timer=SimpleNamespace(stop=lambda: events.append("stop_preroll_timer")),
        media_pipeline=SimpleNamespace(
            precise_metronome=SimpleNamespace(
                stop=lambda: events.append("stop_metronome")
            ),
            reset_playback_buffers_state=lambda: events.append("reset_bufs"),
        ),
        feeder_thread=FakeThread("feeder"),
        detector_thread=FakeThread("detector"),
        join_and_clear_threads=lambda: events.append("join_workers"),
        sequential_detector=SimpleNamespace(
            reset_state=lambda: events.append("reset_seq")
        ),
        encoder=SimpleNamespace(
            is_running=lambda: True,
            close_process=lambda: events.append("close_encoder"),
        ),
        _cleanup_temp_dir=lambda: None,
        processing_stopped_signal=MagicMock(),
        main_window=SimpleNamespace(control={}),
    )

    monkeypatch.setattr(
        vp_mod.common_widget_actions,
        "create_and_show_toast_message",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        vp_mod.layout_actions,
        "enable_all_parameters_and_control_widget",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        vp_mod.video_control_actions,
        "reset_media_buttons",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        VideoProcessor,
        "_release_pipeline_resources_if_workers_idle",
        staticmethod(lambda *_a, **_kw: None),
    )

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert "close_encoder" in events
    assert events.index("stop_metronome") < events.index("close_encoder")
    assert events.index("join:feeder") < events.index("close_encoder")
    assert events.index("join:detector") < events.index("close_encoder")
    assert events.index("join_workers") < events.index("close_encoder")


def test_single_frame_handoff_discards_pending_request_when_video_processing():
    from app.processors.video_utils.worker_pool_manager import WorkerPoolManager

    wpm = WorkerPoolManager.__new__(WorkerPoolManager)
    wpm.main_window = SimpleNamespace(
        video_processor=SimpleNamespace(processing=True, is_processing_segments=False)
    )
    wpm.pending_single_frame_request = {
        "frame_number": 5,
        "frame": None,
        "generation": 1,
    }
    wpm.current_single_frame_worker = None
    wpm.single_frame_handoff_timer = MagicMock()
    wpm._launch_async_single_frame_worker = MagicMock()

    wpm._try_start_pending_single_frame_worker()

    assert wpm.pending_single_frame_request is None
    wpm.single_frame_handoff_timer.stop.assert_called_once()
    wpm._launch_async_single_frame_worker.assert_not_called()


def test_process_video_cancels_single_frame_preview_state_on_entry(monkeypatch):
    from app.processors import video_processor as vp_mod
    from app.processors.video_processor import VideoProcessor

    vp = VideoProcessor.__new__(VideoProcessor)
    vp.processing = False
    vp.is_processing_segments = False
    vp.recording = False
    vp.file_type = "video"
    vp.media_capture = None
    vp.media_path = ""
    vp._cancel_single_frame_preview_state = MagicMock()
    vp.main_window = SimpleNamespace()
    monkeypatch.setattr(
        vp_mod.video_control_actions,
        "reset_media_buttons",
        lambda *_a, **_kw: None,
    )

    vp.process_video()
    vp._cancel_single_frame_preview_state.assert_called_once()


def test_media_pipeline_playback_stall_recovery():
    from app.processors.video_utils.media_pipeline import MediaPipeline

    mp = MediaPipeline.__new__(MediaPipeline)
    mp.state_lock = threading.Lock()
    mp._pending_display_signals = 0
    mp.feeder_thread = None
    mp.detector_thread = None
    mp.frames_to_display = {12: "frame12", 15: "frame15"}
    mp.vp = SimpleNamespace(
        recording=False,
        is_processing_segments=False,
        frame_queue=queue.Queue(),
        worker_pool_manager=SimpleNamespace(worker_threads=[]),
        next_frame_to_display=10,
        stop_processing=MagicMock(),
        _safe_unfinished_tasks=lambda: 0,
    )

    # Pending Qt display signals -> must NOT abort or jump yet
    mp._pending_display_signals = 1
    assert mp._abort_if_pipeline_cannot_produce_frame(10) is False
    assert mp.vp.next_frame_to_display == 10
    mp.vp.stop_processing.assert_not_called()

    # No pending signals, buffered future frames exist -> advance to min buffered
    mp._pending_display_signals = 0
    assert mp._abort_if_pipeline_cannot_produce_frame(10) is False
    assert mp.vp.next_frame_to_display == 12
    mp.vp.stop_processing.assert_not_called()

    # No buffered frames remain and pipeline is dead -> stop playback cleanly
    mp.frames_to_display.clear()
    assert mp._abort_if_pipeline_cannot_produce_frame(12) is True
    mp.vp.stop_processing.assert_called_once()


def test_calculate_assigned_input_embedding_publishes_atomically_and_guards_ui(
    monkeypatch,
):
    from app.ui.widgets import widget_components as wc

    btn = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    btn.face_id = "face-1"
    btn.assigned_input_faces = {
        "in-1": {"Inswapper128ArcFace": np.ones(4, dtype=np.float32)}
    }
    btn.assigned_merged_embeddings = {}
    old_emb = {"Inswapper128ArcFace": np.zeros(4, dtype=np.float32)}
    old_kv = {"layer0": {"k": torch.zeros(1, 2)}}
    btn.assigned_input_embedding = old_emb
    btn.assigned_kv_map = old_kv
    btn._assigned_kv_average_mode = True

    observed_during_merge: list[tuple[dict, object]] = []

    def spy_merge(embs, merge_type="Mean"):
        # While computing new embeddings, old attributes must still be intact
        observed_during_merge.append(
            (dict(btn.assigned_input_embedding), btn.assigned_kv_map)
        )
        return np.mean(embs, axis=0)

    monkeypatch.setattr(wc.misc_helpers, "merge_embeddings", spy_merge)

    input_btn = SimpleNamespace(kv_map={"layer0": {"k": torch.ones(1, 2)}})
    mw = SimpleNamespace(
        control={
            "EmbMergeMethodSelection": "Mean",
            "DenoiserUNetEnableBeforeRestorersToggle": True,
            "AverageKVToggle": False,
        },
        selected_target_face_id="face-1",
        current_kv_tensors_map="sentinel_ui_kv",
        input_faces={"in-1": input_btn},
        function_worker=SimpleNamespace(denoiser_kv_extraction_lock=threading.Lock()),
        models_processor=SimpleNamespace(device="cpu"),
        video_processor=SimpleNamespace(ui_state_is_dirty=False),
    )
    btn.main_window = mw

    # Worker lazy promotion publishes atomically and does not mark UI dirty
    btn.calculate_assigned_input_embedding(control_override=mw.control)

    assert observed_during_merge == [(old_emb, old_kv)]
    assert mw.current_kv_tensors_map is btn.assigned_kv_map
    assert mw.video_processor.ui_state_is_dirty is False
    assert btn._kv_state == (btn.assigned_kv_map, False)
    assert btn._assigned_kv_average_mode is False
    assert torch.equal(btn.assigned_kv_map["layer0"]["k"], torch.ones(1, 2))


def test_ensure_target_face_kv_map_caches_kv_absent_sig():
    from app.processors.workers.frame_worker_pipeline import (
        ensure_target_face_kv_map,
    )

    calc_mock = MagicMock()
    mw = SimpleNamespace(
        merged_embeddings={
            "emb-legacy": SimpleNamespace(kv_map=None, kv_map_list=None)
        },
        embedding_tab_states=[],
        input_faces={},
    )
    target_face = SimpleNamespace(
        assigned_kv_map=None,
        _assigned_kv_average_mode=None,
        assigned_input_faces={},
        assigned_merged_embeddings={"emb-legacy": {"ArcFace": np.ones(4)}},
        main_window=mw,
        calculate_assigned_input_embedding=calc_mock,
    )
    worker = SimpleNamespace(main_window=mw)
    control = {"DenoiserUNetEnableBeforeRestorersToggle": True}

    ensure_target_face_kv_map(worker, target_face, control)
    assert getattr(target_face, "_kv_absent_sig", None) == ((), ("emb-legacy",))
    calc_mock.assert_not_called()

    # Second call exits immediately via cached _kv_absent_sig without scanning mw
    mw.merged_embeddings = None
    ensure_target_face_kv_map(worker, target_face, control)
    calc_mock.assert_not_called()


def test_apply_likeness_antipodal_vectors_produce_finite_output():
    from app.processors.workers.frame_worker_pipeline import PipelineProcessor

    pp = PipelineProcessor.__new__(PipelineProcessor)
    s = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    t = torch.tensor([-1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    # factor=-0.5 blends 0.5*s + 0.5*t == [0, 0, 0, 0] -> zero norm before clamp_min
    out = pp._apply_likeness(
        s,
        t,
        params={
            "FaceLikenessEnableToggle": True,
            "FaceLikenessFactorDecimalSlider": -0.5,
            "FaceLikenessStrengthDecimalSlider": 1.0,
        },
    )
    assert torch.isfinite(out).all()


def test_gabor_cache_separates_theta_count_1_and_10():
    from app.processors.workers.frame_worker_pipeline import PipelineProcessor

    pp = PipelineProcessor.__new__(PipelineProcessor)
    pp._gabor_kernels_cache = OrderedDict()
    pp._gabor_kernels_expanded_cache = OrderedDict()

    # Asymmetric diagonal/vertical test pattern so theta=0 and theta=pi/4 differ
    img = torch.zeros((3, 16, 16), dtype=torch.float32)
    for i in range(16):
        img[:, i, i] = 1.0

    k_zero = pp.get_gabor_kernels(
        5, 1.5, 4.0, 0.5, 0.0, torch.tensor([0.0]), torch.device("cpu")
    )
    k_diag = pp.get_gabor_kernels(
        5, 1.5, 4.0, 0.5, 0.0, torch.tensor([np.pi / 4]), torch.device("cpu")
    )
    assert not torch.allclose(k_zero, k_diag)

    out_1 = pp.apply_gabor_filter_torch(
        img,
        5,
        1.5,
        4.0,
        0.5,
        0.0,
        torch.tensor([0.0]),
        theta_key=("linspace", 1),
    )
    out_10 = pp.apply_gabor_filter_torch(
        img,
        5,
        1.5,
        4.0,
        0.5,
        0.0,
        torch.tensor([np.pi / 4]),
        theta_key=("pi_over_4",),
    )
    assert not torch.allclose(out_1, out_10)


def test_configure_session_options_gpu_vs_cpu():
    import onnxruntime
    from app.processors.models_processor import ModelsProcessor

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.main_window = SimpleNamespace(control={"ThreadsSlider": 2})

    entries_gpu: list[tuple[str, str]] = []

    class _FakeOpts:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.execution_mode = None

        def add_session_config_entry(self, k, v):
            entries_gpu.append((k, v))

    gpu_opts = _FakeOpts()
    mp._configure_session_options(
        gpu_opts, [("TensorrtExecutionProvider", {}), "CPUExecutionProvider"]
    )
    assert gpu_opts.intra_op_num_threads == 1
    assert gpu_opts.inter_op_num_threads == 1
    assert gpu_opts.execution_mode == onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    assert ("session.intra_op.allow_spinning", "0") in entries_gpu
    assert ("session.inter_op.allow_spinning", "0") in entries_gpu

    cpu_opts = _FakeOpts()
    mp._configure_session_options(cpu_opts, ["CPUExecutionProvider"])
    assert cpu_opts.intra_op_num_threads >= 1
    assert cpu_opts.inter_op_num_threads == 1
    assert cpu_opts.execution_mode == onnxruntime.ExecutionMode.ORT_SEQUENTIAL


def test_check_and_clear_pending_build_and_load_model_lock_free_fast_paths():
    from app.processors.models_processor import ModelsProcessor

    class _FailIfAcquiredLock:
        def __enter__(self):
            raise AssertionError("model_lock should not be acquired on fast path")

        def __exit__(self, *args):
            return False

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.model_lock = _FailIfAcquiredLock()
    mp.models_pending_build = set()
    sentinel = object()
    mp.models = {"RetinaFace": sentinel}

    assert mp.check_and_clear_pending_build("RetinaFace") is False
    assert mp.load_model("RetinaFace") is sentinel


def test_ort_run_options_caches_skipped_trt_session_per_generation():
    fw = _make_lifecycle_function_worker()
    fw._ort_shrink_generation = 1

    class _FakeTrtSession:
        def __init__(self):
            self.provider_queries = 0

        def get_providers(self):
            self.provider_queries += 1
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

    sess = _FakeTrtSession()
    assert fw._ort_run_options(sess) is None
    assert fw._ort_run_options(sess) is None
    assert fw._ort_run_options(sess) is None
    assert sess.provider_queries == 1

    # Advancing shrink generation allows re-check once
    fw.request_ort_arena_shrink()
    assert fw._ort_run_options(sess) is None
    assert fw._ort_run_options(sess) is None
    assert sess.provider_queries == 2


def test_run_ort_with_iobinding_batch_single_sync_and_lock(monkeypatch):
    from app.processors.utils import platform_support

    fw = _make_lifecycle_function_worker()
    sync_calls = []
    monkeypatch.setattr(
        platform_support,
        "blocking_stream_sync",
        lambda **_kw: sync_calls.append("pre_sync"),
    )

    events: list[str] = []

    class _FakeBinding:
        def synchronize_outputs(self):
            events.append("sync_outputs")

    class _FakeSession:
        def run_with_iobinding(self, _binding, _opts=None):
            events.append("run")

    fw.run_ort_with_iobinding_batch(
        _FakeSession(),
        _FakeBinding(),
        lambda idx: events.append(f"bind:{idx}"),
        batch_size=4,
    )

    assert len(sync_calls) == 1
    assert events == [
        "bind:0",
        "run",
        "bind:1",
        "run",
        "bind:2",
        "run",
        "bind:3",
        "run",
        "sync_outputs",
    ]


def test_ref_ldm_unet_caches_kv_specs_and_zero_tensors():
    from app.processors.face_restorers import FaceRestorers

    class _FakeInput:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _FakeBinding:
        def __init__(self):
            self.inputs: dict[str, int] = {}

        def clear_binding_inputs(self):
            self.inputs.clear()

        def clear_binding_outputs(self):
            pass

        def bind_input(self, **kw):
            self.inputs[kw["name"]] = kw["buffer_ptr"]

        def bind_output(self, **kw):
            pass

    class _FakeSession:
        def __init__(self):
            self.get_inputs_calls = 0

        def get_inputs(self):
            self.get_inputs_calls += 1
            return [
                _FakeInput("x_noisy_plus_lq_latent", [1, 16, 4, 4]),
                _FakeInput("layer_0_k_ext", [1, 2, 4]),
                _FakeInput("layer_0_v_ext", [1, 2, 4]),
            ]

        def io_binding(self):
            return _FakeBinding()

    sess = _FakeSession()
    mp = SimpleNamespace(
        main_window=SimpleNamespace(fixed_unet_model_name="RefLDM"),
        models={"RefLDM": sess},
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        check_and_clear_pending_build=lambda _n: False,
    )
    fw = SimpleNamespace(run_ort_with_iobinding=lambda *_a, **_kw: None)
    fr = FaceRestorers(mp, fw)

    x = torch.zeros((1, 16, 4, 4))
    ts = torch.zeros((1,), dtype=torch.int64)
    flag = torch.zeros((1,), dtype=torch.bool)
    out = torch.empty((1, 8, 4, 4))

    b1 = sess.io_binding()
    fr.run_ref_ldm_unet(x, ts, flag, flag, None, out, io_binding=b1)
    k_ptr_1 = b1.inputs["layer_0_k_ext"]
    v_ptr_1 = b1.inputs["layer_0_v_ext"]

    b2 = sess.io_binding()
    fr.run_ref_ldm_unet(x, ts, flag, flag, None, out, io_binding=b2)
    assert sess.get_inputs_calls == 1
    assert b2.inputs["layer_0_k_ext"] == k_ptr_1
    assert b2.inputs["layer_0_v_ext"] == v_ptr_1


def test_face_denoiser_ddim_schedule_cache_hits_and_matches():
    from app.processors.face_denoiser import FaceDenoiser

    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        model_lock=threading.Lock(),
        models={
            "RefLDM": object(),
            "RefLDMVAEEncoder": object(),
            "RefLDMVAEDecoder": object(),
        },
        main_window=SimpleNamespace(fixed_unet_model_name="RefLDM"),
    )
    fw = SimpleNamespace(
        run_vae_encoder=lambda _inp, out: (out.zero_(), True)[1],
        run_ref_ldm_unet=lambda *_a, **kw: (kw["output_unet_tensor"].zero_(), True)[1],
        run_vae_decoder=lambda _inp, out: (out.zero_(), True)[1],
        face_restorers=None,
    )
    fd = FaceDenoiser(mp, fw)
    fd.ensure_denoiser_models_loaded = lambda: True

    make_ts_calls = [0]
    orig_make_ts = fd.make_ddim_timesteps

    def spy_make_ts(*a, **kw):
        make_ts_calls[0] += 1
        return orig_make_ts(*a, **kw)

    fd.make_ddim_timesteps = spy_make_ts

    img = torch.full((3, 512, 512), 120, dtype=torch.uint8)
    fd.apply_denoiser_unet(
        image_cxhxw_uint8=img,
        reference_kv_map=None,
        use_reference_exclusive_path=False,
        denoiser_mode="Full Restore (DDIM)",
        denoiser_ddim_steps=2,
        denoiser_cfg_scale=1.0,
        denoiser_ddim_eta=0.0,
        base_seed=42,
        enable_color_correction=False,
    )
    fd.apply_denoiser_unet(
        image_cxhxw_uint8=img,
        reference_kv_map=None,
        use_reference_exclusive_path=False,
        denoiser_mode="Full Restore (DDIM)",
        denoiser_ddim_steps=2,
        denoiser_cfg_scale=1.0,
        denoiser_ddim_eta=0.0,
        base_seed=42,
        enable_color_correction=False,
    )

    assert make_ts_calls[0] == 1
    assert len(fd._ddim_schedule_cache) == 1


def test_frame_edits_zero_head_sliders_bypass_rotation_matrix(monkeypatch):
    from app.processors.frame_edits import FrameEdits
    from app.processors.utils import faceutil

    rot_calls = [0]
    orig_get_rot = faceutil.get_rotation_matrix

    def spy_rot(*a, **kw):
        rot_calls[0] += 1
        return orig_get_rot(*a, **kw)

    monkeypatch.setattr(faceutil, "get_rotation_matrix", spy_rot)

    angles = np.linspace(0.0, 2.0 * np.pi, 203, endpoint=False, dtype=np.float32)
    lm203 = np.stack(
        [256.0 + 80.0 * np.cos(angles), 256.0 + 90.0 * np.sin(angles)], axis=-1
    ).astype(np.float32)

    mp = SimpleNamespace(device="cpu", device_type="cpu")
    fw = SimpleNamespace(
        lp_motion_extractor=lambda *_a, **_kw: {
            "pitch": torch.zeros((1, 1)),
            "yaw": torch.zeros((1, 1)),
            "roll": torch.zeros((1, 1)),
            "kp": torch.zeros((1, 21, 3)),
            "exp": torch.zeros((1, 21, 3)),
            "scale": torch.ones((1, 1)),
            "t": torch.zeros((1, 3)),
        },
        lp_appearance_feature_extractor=lambda *_a, **_kw: torch.zeros(
            (1, 32, 16, 16, 16)
        ),
        lp_stitching=lambda _src, dst, *_a, **_kw: dst,
        lp_warp_decode=lambda *_a, **_kw: torch.zeros((1, 3, 512, 512)),
        lp_warping_spade_fix=lambda *_a, **_kw: torch.zeros((3, 512, 512)),
        run_detect_landmark=lambda *_a, **_kw: (
            lm203[:5].copy(),
            lm203.copy(),
            np.ones((203,), dtype=np.float32),
        ),
    )
    fe = FrameEdits(mp, fw)

    params = {
        "FaceEditorEnableToggle": True,
        "FaceEditorTypeSelection": "Human-Face",
        "FaceEditorCropScaleDecimalSlider": 2.3,
        "FaceEditorVYRatioDecimalSlider": -0.125,
        "FaceEditorBlurAmountSlider": 0,
        "HeadPitchSlider": 0,
        "HeadYawSlider": 0,
        "HeadRollSlider": 0,
        "XAxisMovementDecimalSlider": 0.0,
        "YAxisMovementDecimalSlider": 0.0,
        "ZAxisMovementDecimalSlider": 1.0,
        "EyeGazeHorizontalDecimalSlider": 0.0,
        "EyeGazeVerticalDecimalSlider": 0.0,
        "EyeWinkDecimalSlider": 0.0,
        "EyeBrowsDirectionDecimalSlider": 0.0,
        "MouthSmileDecimalSlider": 0.0,
        "MouthPoutingDecimalSlider": 0.0,
        "MouthPursingDecimalSlider": 0.0,
        "MouthGrinDecimalSlider": 0.0,
        "LipsCloseOpenSlider": 0.0,
        "EyesOpenRatioDecimalSlider": 0.0,
        "LipsOpenRatioDecimalSlider": 0.0,
    }
    img = torch.zeros((3, 512, 512), dtype=torch.uint8)
    fe.swap_edit_face_core(img, img, params, {})
    zero_slider_rot_calls = rot_calls[0]

    rot_calls[0] = 0
    nonzero_params = dict(params, HeadPitchSlider=5)
    fe.swap_edit_face_core(img, img, nonzero_params, {})
    nonzero_slider_rot_calls = rot_calls[0]

    # Zero head sliders bypass the extra R_sliders get_rotation_matrix call
    assert nonzero_slider_rot_calls == zero_slider_rot_calls + 1


def test_function_worker_async_stream_handoff_and_sync_fallback():
    events_log: list[str] = []

    class FakeEvent:
        def __init__(self):
            self.tag = None

        def record(self, stream):
            self.tag = stream.name
            events_log.append(f"record:{stream.name}")

    class FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev):
            events_log.append(f"wait:{self.name}<-{ev.tag}")

    caller_stream = FakeStream("caller")
    ort_stream = FakeStream("ort")

    session = MagicMock()
    session.run_with_iobinding.side_effect = lambda *_a, **_kw: events_log.append("run")
    io_binding = MagicMock()

    mp = SimpleNamespace(
        device_type="cuda",
        gpu_id=0,
        provider_name="TensorRT-Engine",
        models={},
        syncvec=torch.zeros(1),
        get_session_cuda_stream=lambda s: ort_stream if s is session else None,
    )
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

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_stream", return_value=caller_stream),
        patch.object(torch.cuda, "Event", side_effect=FakeEvent),
        patch(
            "app.processors.workers.function_worker.platform_support.blocking_stream_sync"
        ) as mock_sync,
    ):
        fw.run_ort_with_iobinding(session, io_binding)

        assert mock_sync.call_count == 0
        assert io_binding.synchronize_outputs.call_count == 0
        assert events_log == [
            "record:caller",
            "wait:ort<-caller",
            "run",
            "record:ort",
            "wait:caller<-ort",
        ]

        # Batch async handoff: 2 steps -> 0 blocking syncs, 0 synchronize_outputs
        events_log.clear()
        bound_steps: list[int] = []
        fw.run_ort_with_iobinding_batch(
            session, io_binding, lambda idx: bound_steps.append(idx), batch_size=2
        )
        assert bound_steps == [0, 1]
        assert mock_sync.call_count == 0
        assert io_binding.synchronize_outputs.call_count == 0
        assert events_log == [
            "record:caller",
            "wait:ort<-caller",
            "run",
            "run",
            "record:ort",
            "wait:caller<-ort",
        ]

        # sync_outputs=True synchronizes out_event on CPU for host reads (copy_outputs_to_cpu)
        events_log.clear()
        synced: list[str] = []

        class SyncFakeEvent(FakeEvent):
            def synchronize(self):
                synced.append(f"sync:{self.tag}")

        with patch.object(torch.cuda, "Event", side_effect=SyncFakeEvent):
            fw.run_ort_with_iobinding(session, io_binding, sync_outputs=True)
        assert synced == ["sync:ort"]
        assert "wait:caller<-ort" not in events_log

        # Fallback to sync path when session has no dedicated stream
        session_no_stream = MagicMock()
        fw.run_ort_with_iobinding(session_no_stream, io_binding)
        assert mock_sync.call_count == 1
        assert io_binding.synchronize_outputs.call_count == 1


def test_models_processor_stream_attachment_ctx_fallback_and_unload_order(tmp_path):
    onnx_file = tmp_path / "dummy.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    ctx_file = tmp_path / "DummyModel_ctx.onnx"
    ctx_file.write_bytes(b"not-a-valid-ctx")
    eng_file = tmp_path / "DummyModel_engine.engine"
    eng_file.write_bytes(b"fake-engine")

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.main_window = SimpleNamespace(control={"KeepModelsAliveToggle": False})
    mp.gpu_id = 0
    mp.device = "cuda:0"
    mp.device_type = "cuda"
    mp.provider_name = "TensorRT-Engine"
    mp.providers = [
        (
            "TensorrtExecutionProvider",
            {"device_id": 0, "trt_engine_cache_path": str(tmp_path)},
        ),
        ("CUDAExecutionProvider", {"device_id": 0, "do_copy_in_default_stream": 0}),
    ]
    mp.trt_ep_options = {"device_id": 0, "trt_engine_cache_path": str(tmp_path)}
    mp.cuda_ep_options = {"device_id": 0, "do_copy_in_default_stream": 0}
    mp.models_path = {"DummyModel": str(onnx_file)}
    mp.models = {"DummyModel": None}
    mp.models_data = {}
    mp.models_pending_build = set()
    mp.trt_shared_context_sessions = set()
    mp._session_cuda_streams = {}
    mp.model_lock = threading.RLock()
    mp._models_loading = set()
    mp._model_load_events = {}
    mp._trt_build_gate = threading.Lock()
    mp._gui_loading_models = set()
    mp._gui_trt_build_active = False
    mp._model_clear_epoch = 0
    mp._model_unload_epochs = {}
    mp._force_unload_depth = 0
    mp.force_unload_in_progress = False
    mp._trt_build_session_count = 0
    mp._build_cancel_event = threading.Event()
    mp.deferred_unloads = {}
    mp.is_trt_context_memory_sharing_enabled = lambda: False
    mp._ensure_trt_ready_onnx = lambda _n, p: p
    mp._is_ep_context_safe_for_direct_load = lambda *_a: True
    mp._resolve_valid_tensorrt_cache = lambda _n, _p: (
        "EXPLICIT",
        str(ctx_file),
        str(tmp_path),
    )

    class FakeCudaStream:
        def __init__(self, device=0):
            self.device = device
            self.cuda_stream = 0xDEADBEEF

    calls: list[tuple[str, list]] = []
    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
    ]

    def fake_infer_session(path, sess_options=None, providers=None):
        calls.append((path, providers))
        if path == str(ctx_file):
            raise RuntimeError("corrupt ctx")
        return fake_sess

    with (
        patch(
            "app.processors.models_processor.torch.cuda.is_available", return_value=True
        ),
        patch("app.processors.models_processor.torch.cuda.Stream", FakeCudaStream),
        patch(
            "app.processors.models_processor.onnxruntime.InferenceSession",
            side_effect=fake_infer_session,
        ),
        patch(
            "app.processors.models_processor.QtCore.QCoreApplication.instance",
            return_value=None,
        ),
    ):
        loaded = mp.load_model("DummyModel")

    assert loaded is fake_sess
    # Tried direct _ctx.onnx first, then cleanly fell back to onnx_path
    assert calls[0][0] == str(ctx_file)
    assert calls[1][0] == str(onnx_file)
    # Dedicated user_compute_stream attached to both TRT and CUDA EPs
    trt_opts = calls[1][1][0][1]
    cuda_opts = calls[1][1][1][1]
    assert trt_opts["user_compute_stream"] == str(0xDEADBEEF)
    assert cuda_opts["user_compute_stream"] == str(0xDEADBEEF)
    assert cuda_opts["do_copy_in_default_stream"] == 0
    assert mp.get_session_cuda_stream(fake_sess) is not None

    # Verify unload_model synchronizes GPU BEFORE removing the stream reference
    order: list[str] = []

    def fake_sync(_gpu_id):
        assert mp.get_session_cuda_stream(fake_sess) is not None
        order.append("sync")

    with (
        patch(
            "app.processors.models_processor.torch.cuda.is_available", return_value=True
        ),
        patch(
            "app.processors.models_processor.torch.cuda.is_initialized",
            return_value=True,
        ),
        patch(
            "app.processors.models_processor.torch.cuda.synchronize",
            side_effect=fake_sync,
        ),
        patch("app.processors.models_processor.torch.cuda.empty_cache"),
    ):
        mp.unload_model("DummyModel", force_immediate=True)

    assert order == ["sync"]
    assert mp.get_session_cuda_stream(fake_sess) is None


def test_models_processor_nvidia_smi_backoff_and_deferred_unloads_jit(monkeypatch):
    monkeypatch.setattr("app.processors.utils.platform_support.IS_MACOS", False)
    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.gpu_id = 0
    mp._nvidia_smi_missing = False
    mp._nvidia_smi_backoff_until = 0.0
    mp.model_lock = threading.RLock()
    mp._deferred_unload_lock = threading.Lock()
    mp.deferred_unloads = {
        "KeepMe": {"type": "onnx", "target_frame": 10},
        "DropMe": {"type": "onnx", "target_frame": 10},
    }
    mp.main_window = SimpleNamespace(video_processor=SimpleNamespace(processing=False))
    mp.face_denoiser = None

    with (
        patch(
            "app.processors.models_processor.gpu_memory.get_cuda_pci_bus_id",
            return_value=None,
        ),
        patch(
            "app.processors.models_processor.gpu_memory.query_nvml_gpu_memory",
            return_value=None,
        ),
        patch(
            "app.processors.models_processor.gpu_memory.resolve_cuda_visible_device_token",
            return_value="0",
        ),
        patch(
            "app.processors.models_processor.sp.check_output",
            side_effect=subprocess.TimeoutExpired("nvidia-smi", 2),
        ) as mock_smi,
        patch(
            "app.processors.models_processor.torch.cuda.is_available",
            return_value=False,
        ),
    ):
        assert mp.get_gpu_memory() == (0, 0)
        assert mock_smi.call_count == 1
        # Second call within 30s backoff must skip spawning nvidia-smi
        assert mp.get_gpu_memory() == (0, 0)
        assert mock_smi.call_count == 1

    unloaded: list[str] = []
    mp.is_model_active_in_ui = lambda name: name == "KeepMe"
    mp.unload_model = lambda name, force_immediate=False: unloaded.append(name)

    with patch(
        "app.processors.models_processor.QtCore.QCoreApplication.instance",
        return_value=None,
    ):
        mp.check_deferred_unloads(current_displayed_frame=15)

    assert unloaded == ["DropMe"]
    assert mp.deferred_unloads == {}


def test_frame_worker_pinned_d2h_conversion_exact_and_non_aliasing():
    w = FrameWorker.__new__(FrameWorker)
    t1 = torch.zeros((3, 16, 20), dtype=torch.uint8)
    t1[0] = 240  # R
    t1[1] = 120  # G
    t1[2] = 10  # B

    t2 = torch.zeros((3, 16, 20), dtype=torch.uint8)
    t2[0] = 5
    t2[1] = 15
    t2[2] = 25

    bgr1 = w._gpu_rgb_chw_to_cpu_bgr_hwc(t1)
    bgr2 = w._gpu_rgb_chw_to_cpu_bgr_hwc(t2)

    assert bgr1.flags["C_CONTIGUOUS"]
    assert tuple(int(v) for v in bgr1[0, 0]) == (10, 120, 240)
    assert tuple(int(v) for v in bgr2[0, 0]) == (25, 15, 5)
    # Verify bgr1 was not overwritten by bgr2
    assert tuple(int(v) for v in bgr1[8, 8]) == (10, 120, 240)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_media_pipeline_recording_writer_thread_orders_frames_and_drains(checkpointed):
    written: list[tuple[int, str]] = []
    drain_events: list[bool] = []
    drain_done = threading.Event()
    preview_events: list[tuple[int, int, object]] = []

    class FakeEncoder:
        def is_running(self):
            return True

        def write_frame(self, frame):
            written.append((int(frame[0, 0, 0]), threading.current_thread().name))
            return True

    encoder = FakeEncoder()
    written_indexes = []

    def write_checkpointed(frame, frame_number):
        written_indexes.append(frame_number)
        encoder.write_frame(frame)

    vp = SimpleNamespace(
        processing=True,
        recording=True,
        is_processing_segments=False,
        file_type="video",
        fps=30.0,
        recording_source_fps=30.0,
        _used_ffmpeg_cap=False,
        next_frame_to_display=0,
        max_frame_number=2,
        current_segment_end_frame=None,
        current_segment_index=-1,
        frames_written=0,
        last_displayed_frame=None,
        tail_pending_stall_start_sec=0.0,
        tail_force_finalize_due_to_stall=False,
        encoder=encoder,
        rolling_recording=SimpleNamespace(write=write_checkpointed)
        if checkpointed
        else None,
        virtcam=None,
        gpu_memory_update_timer=MagicMock(),
        processing_started_signal=MagicMock(),
        processing_heartbeat_signal=MagicMock(),
        fatal_processing_error_signal=MagicMock(),
        frame_queue=MagicMock(qsize=lambda: 0),
        worker_pool_manager=SimpleNamespace(worker_threads=[]),
        _safe_unfinished_tasks=lambda: 0,
        num_threads=2,
        max_display_buffer_size=8,
    )
    mw = SimpleNamespace(
        videoSeekSlider=SimpleNamespace(maximum=lambda: 10),
        models_processor=SimpleNamespace(check_deferred_unloads=MagicMock()),
        control={},
    )

    pipe = MediaPipeline.__new__(MediaPipeline)
    pipe.vp = vp
    pipe.main_window = mw
    pipe.state_lock = threading.Lock()
    pipe._recording_cv = threading.Condition(pipe.state_lock)
    pipe._recording_writer_thread = None
    pipe._recording_writer_stop = threading.Event()
    pipe._recording_writer_active = False
    pipe._last_gpu_preview_update_sec = 0.0
    pipe._last_recording_ui_update_sec = 0.0
    pipe.frames_to_display = {}
    pipe.skipped_frames = set()
    pipe.recording_input_eof = True
    feeder_alive = True
    pipe.feeder_thread = SimpleNamespace(is_alive=lambda: feeder_alive)
    pipe.detector_thread = SimpleNamespace(is_alive=lambda: False)
    pipe._pending_display_signals = 0
    pipe._fps_window_start_sec = 0.0
    pipe._fps_window_frames = 0
    pipe._display_fps_ema = 0.0
    pipe.heartbeat_frame_counter = 0
    pipe._reset_playback_fps_display = lambda: None
    pipe._recording_session_id = 0
    pipe.recording_preview_signal = SimpleNamespace(
        emit=lambda sid, fn, sf, img: preview_events.append((sid, fn, sf, img))
    )

    def on_drain(sid, is_seg):
        drain_events.append((sid, is_seg))
        drain_done.set()

    pipe.recording_drain_complete_signal = SimpleNamespace(emit=on_drain)

    pipe.start_recording_writer(is_first_start=True)
    active_sid = pipe._recording_session_id
    assert pipe.is_recording_writer_active()

    # Enqueue out-of-order: 1, then 0, then 2
    f0 = np.full((64, 64, 3), 0, dtype=np.uint8)
    f1 = np.full((64, 64, 3), 1, dtype=np.uint8)
    f2 = np.full((64, 64, 3), 2, dtype=np.uint8)
    pipe.enqueue_recording_frame(1, f1)
    pipe.enqueue_recording_frame(0, f0)
    pipe.enqueue_recording_frame(2, f2)
    feeder_alive = False

    assert drain_done.wait(timeout=3.0), "Recording writer did not complete drain"
    pipe.stop_recording_writer()

    assert [val for val, _ in written] == [0, 1, 2]
    assert written_indexes == ([0, 1, 2] if checkpointed else [])
    assert all(tname == "RecordingWriterThread" for _, tname in written)
    assert vp.frames_written == 3
    assert drain_events == [(active_sid, False)]
    assert len(preview_events) >= 1

    # Stale session_id drain signal must be ignored (cannot truncate a newer recording)
    vp._finalize_default_style_recording = MagicMock()
    pipe._on_recording_drain_complete(active_sid, False)
    assert vp._finalize_default_style_recording.call_count == 0


def test_video_processor_run_blocking_off_gui_sync_without_gui():
    with patch(
        "app.processors.video_processor.QCoreApplication.instance", return_value=None
    ):
        assert VideoProcessor._run_blocking_off_gui(lambda: 42) == 42
        with pytest.raises(ValueError, match="boom"):
            VideoProcessor._run_blocking_off_gui(
                lambda: (_ for _ in ()).throw(ValueError("boom"))
            )


def test_ep_context_direct_load_safety_guard(tmp_path):
    """Verify partial-subgraph and output-reordered *_ctx.onnx models are rejected."""
    import onnx
    from onnx import TensorProto, helper

    def _write_model(path, inputs, outputs, ep_engine_name=None):
        in_vi = [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 3]) for n in inputs
        ]
        out_vi = [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 3]) for n in outputs
        ]
        if ep_engine_name is not None:
            node = helper.make_node(
                "EPContext",
                inputs=inputs,
                outputs=outputs,
                domain="com.microsoft",
                ep_cache_context=ep_engine_name,
            )
        else:
            node = helper.make_node(
                "Identity", inputs=[inputs[0]], outputs=[outputs[0]]
            )
        graph = helper.make_graph([node], "g", in_vi, out_vi)
        onnx.save(helper.make_model(graph), str(path))

    mp = ModelsProcessor.__new__(ModelsProcessor)
    eng_dir = tmp_path / "engines"
    eng_dir.mkdir()

    # 1. Exact single-subgraph match -> safe
    src_ok = tmp_path / "ok.onnx"
    ctx_ok = tmp_path / "ok_ctx.onnx"
    eng_ok = "OkModel_1111_0_sm120.engine"
    (eng_dir / eng_ok).write_bytes(b"e")
    _write_model(src_ok, ["target", "source"], ["output"])
    _write_model(ctx_ok, ["target", "source"], ["output"], ep_engine_name=eng_ok)
    assert mp._is_ep_context_safe_for_direct_load(
        str(ctx_ok), str(src_ok), str(eng_dir)
    )

    # 2. Multi-subgraph sibling (_1_ alongside _0_) -> unsafe even if I/O matched
    (eng_dir / "OkModel_1111_1_sm120.engine").write_bytes(b"e")
    assert not mp._is_ep_context_safe_for_direct_load(
        str(ctx_ok), str(src_ok), str(eng_dir)
    )

    # 3. Partial subgraph (like PerformRecastWarpingModule missing feature_3d) -> unsafe
    src_warp = tmp_path / "warp.onnx"
    ctx_warp = tmp_path / "warp_ctx.onnx"
    eng_warp = "Warp_2222_0_sm120.engine"
    (eng_dir / eng_warp).write_bytes(b"e")
    _write_model(
        src_warp, ["feature_3d", "kp_driving", "kp_source"], ["occlusion_map", "out"]
    )
    _write_model(
        ctx_warp,
        ["/model/GridSample_output_0", "occlusion_map"],
        ["out"],
        ep_engine_name=eng_warp,
    )
    assert not mp._is_ep_context_safe_for_direct_load(
        str(ctx_warp), str(src_warp), str(eng_dir)
    )

    # 4. Reordered multi-output (like RetinaFace / YawNet) -> unsafe
    src_yaw = tmp_path / "yaw.onnx"
    ctx_yaw = tmp_path / "yaw_ctx.onnx"
    eng_yaw = "Yaw_3333_0_sm120.engine"
    (eng_dir / eng_yaw).write_bytes(b"e")
    _write_model(src_yaw, ["images"], ["cos_sin", "kappa"])
    _write_model(ctx_yaw, ["images"], ["kappa", "cos_sin"], ep_engine_name=eng_yaw)
    assert not mp._is_ep_context_safe_for_direct_load(
        str(ctx_yaw), str(src_yaw), str(eng_dir)
    )


def test_dfm_unload_lock_order_prevents_abba_deadlock():
    """unload_dfm_model must acquire dfm_inference_lock BEFORE _ort_inference_gate(exclusive=True)."""
    from contextlib import contextmanager

    acq_order: list[str] = []

    class TrackingLock:
        def __init__(self, name: str):
            self.name = name

        def __enter__(self):
            acq_order.append(self.name)

        def __exit__(self, *args):
            pass

    @contextmanager
    def fake_gate(exclusive: bool = False):
        acq_order.append(f"gate:{exclusive}")
        yield

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.gpu_id = 0
    mp.force_unload_in_progress = True
    mp.model_lock = threading.RLock()
    mp.dfm_inference_lock = TrackingLock("dfm_lock")
    mp.dfm_models = {"test.dfm": SimpleNamespace(_sess=object())}
    mp._dfm_unload_epochs = {}
    mp.main_window = SimpleNamespace(
        control={"KeepModelsAliveToggle": False},
        function_worker=SimpleNamespace(
            _ort_inference_gate=fake_gate,
            synchronize_and_release_session=lambda _sid: None,
        ),
    )

    with (
        patch(
            "app.processors.models_processor.torch.cuda.is_available",
            return_value=False,
        ),
    ):
        mp.unload_dfm_model("test.dfm", force_immediate=True)

    assert acq_order == ["dfm_lock", "gate:True"]


def test_recording_writer_aborts_on_mid_video_producer_crash():
    """Producer crash mid-recording must emit fatal_processing_error_signal, not drain complete."""
    import queue

    fatal_events: list[str] = []
    drain_events: list[tuple[int, bool]] = []
    fatal_done = threading.Event()

    encoder = SimpleNamespace(is_running=lambda: True, write_frame=lambda _f: True)
    vp = SimpleNamespace(
        processing=True,
        recording=True,
        is_processing_segments=False,
        next_frame_to_display=0,
        max_frame_number=100,
        current_segment_end_frame=None,
        current_segment_index=0,
        frames_written=0,
        last_displayed_frame=-1,
        tail_pending_stall_start_sec=0.0,
        tail_force_finalize_due_to_stall=False,
        _used_ffmpeg_cap=False,
        fps=30.0,
        recording_source_fps=30.0,
        encoder=encoder,
        virtcam=None,
        frame_queue=queue.Queue(),
        _safe_unfinished_tasks=lambda: 0,
        worker_pool_manager=SimpleNamespace(worker_threads=[]),
        last_processing_error=None,
        fatal_processing_error_signal=SimpleNamespace(
            emit=lambda msg: (fatal_events.append(msg), fatal_done.set())
        ),
        gpu_memory_update_timer=SimpleNamespace(start=lambda _ms: None),
        processing_started_signal=SimpleNamespace(emit=lambda: None),
        processing_heartbeat_signal=SimpleNamespace(emit=lambda: None),
    )
    pipe = MediaPipeline.__new__(MediaPipeline)
    pipe.vp = vp
    pipe.main_window = SimpleNamespace(models_processor=None)
    pipe.state_lock = threading.Lock()
    pipe._recording_cv = threading.Condition(pipe.state_lock)
    pipe._recording_writer_thread = None
    pipe._recording_writer_stop = threading.Event()
    pipe._recording_writer_active = False
    pipe._recording_session_id = 0
    pipe._last_gpu_preview_update_sec = 0.0
    pipe._last_recording_ui_update_sec = 0.0
    pipe.frames_to_display = {}
    pipe.skipped_frames = set()
    pipe.feeder_thread = SimpleNamespace(is_alive=lambda: False)
    pipe.detector_thread = SimpleNamespace(is_alive=lambda: False)
    pipe._pending_display_signals = 0
    pipe._fps_window_start_sec = 0.0
    pipe._fps_window_frames = 0
    pipe._display_fps_ema = 0.0
    pipe.heartbeat_frame_counter = 0
    pipe._reset_playback_fps_display = lambda: None
    pipe.recording_preview_signal = SimpleNamespace(emit=lambda *a: None)
    pipe.recording_drain_complete_signal = SimpleNamespace(
        emit=lambda sid, seg: drain_events.append((sid, seg))
    )

    pipe.start_recording_writer(is_first_start=True)
    assert fatal_done.wait(timeout=3.0), (
        "Mid-video producer crash did not emit fatal error"
    )
    pipe.stop_recording_writer()
    assert len(fatal_events) == 1
    assert drain_events == []


def test_purge_unused_restorers_does_not_hold_the_model_lock_while_unloading():
    """An unload waits for the running inference; the interface must not wait too."""
    mp = _bare_mp()
    mp.models["GPENBFR512"] = object()
    lock_was_free = []

    def unload(_name, **_kwargs):
        def try_lock():
            acquired = mp.model_lock.acquire(timeout=1)
            lock_was_free.append(acquired)
            if acquired:
                mp.model_lock.release()

        other_thread = threading.Thread(target=try_lock)
        other_thread.start()
        other_thread.join()

    mp.unload_model = unload
    mp.purge_unused_restorers()
    assert lock_was_free == [True]


def test_purge_discards_the_load_of_a_restorer_no_longer_selected():
    mp = _bare_mp()
    mp.main_window.current_widget_parameters = {
        "FaceRestorerEnableToggle": True,
        "FaceRestorerTypeSelection": "GPEN-512",
    }
    mp._models_loading = {"CodeFormer", "GPENBFR512", "OSDFaceUNet", "XSeg"}
    mp._model_unload_epochs = {}
    mp.purge_unused_restorers()
    assert mp._model_unload_epochs == {"CodeFormer": 1, "OSDFaceUNet": 1}

    mp._batch_build_callbacks = {}  # The model manager builds unselected models
    mp.purge_unused_restorers()
    assert mp._model_unload_epochs == {"CodeFormer": 1, "OSDFaceUNet": 1}


def test_purge_spares_a_restorer_loaded_again_meanwhile():
    mp = _bare_mp()
    old, new = object(), object()
    mp.models["GPENBFR512"] = old
    unload_model = mp.unload_model

    def reload_then_unload(name, **kwargs):
        mp.models[name] = new
        unload_model(name, **kwargs)

    mp.unload_model = reload_then_unload
    mp.purge_unused_restorers()
    assert mp.models["GPENBFR512"] is new


def test_purge_defers_a_restorer_only_once_during_playback(capsys):
    mp = _bare_mp()
    mp.models["GPENBFR512"] = object()
    mp.main_window.video_processor = SimpleNamespace(
        processing=True, current_frame_number=4
    )
    for _ in range(3):
        mp.purge_unused_restorers()
    assert mp.models["GPENBFR512"] is not None
    assert capsys.readouterr().out.count("Deferring purge") == 1


def test_model_liveness_reads_a_copy_of_the_markers():
    """The interface can add a marker while another thread looks at them."""
    mp = _bare_mp()

    class Marker(dict):
        def get(self, key, default=None):
            mp.main_window.markers[len(mp.main_window.markers)] = {}
            return super().get(key, default)

    mp.main_window.markers = {0: Marker(control={}), 1: Marker(control={})}
    assert mp.is_model_active_in_ui("CodeFormer") is False
