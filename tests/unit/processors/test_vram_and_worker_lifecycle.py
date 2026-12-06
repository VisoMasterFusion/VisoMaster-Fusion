"""Unit tests for VRAM lifecycle, ORT arena-shrink isolation, and worker cleanup fixes."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.processors.face_reaging import FaceReaging
from app.processors.models_processor import ModelsProcessor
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
    mp.trt_ep_options = {"device_id": 0, "trt_engine_cache_path": "tensorrt-engines"}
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
        tf.assigned_kv_map = {"l0": {"k": torch.ones(2), "v": torch.ones(2)}}
        tf._assigned_kv_average_mode = bool(
            (control_override or {}).get("AverageKVToggle", True)
        )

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
        patch.object(
            torch.Tensor, "pin_memory", side_effect=RuntimeError("CUDA pinned OOM")
        ),
    ):
        bufs = mp_pipe._allocate_ring_buffer((16, 16, 3), 4)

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


def test_get_gpu_memory_prefers_nvml_then_nvidia_smi_then_cuda_mem_get_info():
    from app.processors.utils import gpu_memory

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
