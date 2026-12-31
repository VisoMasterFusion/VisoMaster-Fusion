from contextlib import contextmanager
from functools import partial
import gc
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple
import weakref

import numpy as np
import torch
import threading


# --- Internal Sub-Processor Imports ---
from app.processors.face_detectors import FaceDetectors
from app.processors.face_landmark_detectors import FaceLandmarkDetectors
from app.processors.face_masks import FaceMasks
from app.processors.face_restorers import FaceRestorers
from app.processors.face_swappers import FaceSwappers
from app.processors.frame_enhancers import FrameEnhancers
from app.processors.face_editors import FaceEditors
from app.processors.face_reaging import FaceReaging
from app.processors.perform_recast import PerformRecast
from app.processors.face_denoiser import FaceDenoiser
from app.processors.face_detailer import FaceDetailer
from app.processors.face_mattings import FaceMattings
from app.processors.frame_edits import FrameEdits
from app.processors.models_data import arcface_mapping_model_dict
from app.processors.step_times import (
    model_must_be_alone,
    model_run,
    model_starts,
    timed,
)
from app.processors.utils import grouped_launch
from app.processors.utils import platform_support
from app.processors.utils import trt_rtx

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor


def _detection_name(
    _worker: Any, _img: Any, detect_mode: str = "RetinaFace", *_: Any, **__: Any
) -> str:
    return f"Face Detection ({detect_mode})"


def _restorer_name(
    _worker: Any, _face: Any, _det_type: str, restorer_type: str, *_: Any, **__: Any
) -> str:
    return restorer_type


class FunctionWorker:
    """
    Centralized dispatcher for all AI model function calls.
    Acts as a Thread-Safe Facade pattern.

    By instantiating sub-processors here, we ensure that:
    1. Worker threads do not duplicate sub-processor caches (saving VRAM).
    2. ModelsProcessor is decoupled from inference routing.
    """

    def __init__(self, models_processor: "ModelsProcessor") -> None:
        """
        Initializes the FunctionWorker and all sub-processors.

        Args:
            models_processor: The central Model resource manager. Passed to sub-processors
                              so they can request model loading/unloading safely.
        """
        self.mp = models_processor

        # --- Granular Locking ---
        self._session_locks: dict[int, threading.RLock] = {}
        self._session_locks_mutex = threading.Lock()
        self._trt_shared_context_lock = threading.Lock()

        # Sessions may run at the same time; arena shrinking and recording run alone.
        self._ort_gate_condition = threading.Condition()
        self._ort_gate_readers = 0
        self._ort_gate_writer_active = False
        self._ort_gate_writers_waiting = 0

        # CUDA provider: ONNX Runtime keeps the GPU memory it frees in each session's
        # arena and does not give it back. Runs made from new threads (every recording
        # starts new workers) leave that memory unused, so VRAM grows on every
        # recording until the card is full. After request_ort_arena_shrink(), the next
        # run of each session releases the unused part of its arena.
        self._ort_shrink_generation = 0
        self._ort_shrunk_generation: dict[int, int] = {}

        # Low-VRAM purge cooldown shared across worker threads to prevent
        # per-frame gc.collect() + cudaFree storms when models occupy >97% VRAM.
        self._low_vram_purge_lock = threading.Lock()
        self._last_low_vram_purge_ts: float = 0.0
        self._low_vram_purge_cooldown_sec: float = 5.0

        # Initialize Sub-Processors centrally.
        # We pass `self.mp` for VRAM management, and `self` so they can route calls through this Facade.
        self.face_detectors = FaceDetectors(self.mp, self)
        self.face_landmark_detectors = FaceLandmarkDetectors(self.mp, self)
        self.face_masks = FaceMasks(self.mp, self)
        self.face_restorers = FaceRestorers(self.mp, self)
        self.face_swappers = FaceSwappers(self.mp, self)
        self.frame_enhancers = FrameEnhancers(self.mp, self)
        self.face_editors = FaceEditors(self.mp, self)
        self.face_reaging = FaceReaging(self.mp, self)
        self.perform_recast = PerformRecast(self.mp, self)
        self.face_denoiser = FaceDenoiser(self.mp, self)
        self.mp.face_denoiser = self.face_denoiser
        self.face_detailer = FaceDetailer(self.mp, self)
        self.face_mattings = FaceMattings(self.mp, self)
        self.frame_edits = FrameEdits(self.mp, self)

    def _get_session_lock(self, session: Any) -> threading.RLock:
        """Retrieves or creates a dedicated lock for a specific ORT Session."""
        session_id = id(session)
        with self._session_locks_mutex:
            if session_id not in self._session_locks:
                self._session_locks[session_id] = threading.RLock()
                try:
                    weakref.finalize(session, self.release_session_tracking, session_id)
                except TypeError:
                    pass
            return self._session_locks[session_id]

    def release_session_tracking(self, session_id: int) -> None:
        """Removes per-session lock and arena-shrink tracking when a session is unloaded."""
        with self._session_locks_mutex:
            self._session_locks.pop(session_id, None)
            self._ort_shrunk_generation.pop(session_id, None)

    def synchronize_and_release_session(
        self, session_id: int, uses_shared_trt_context: bool = False
    ) -> None:
        """Waits for any in-flight inference on ``session_id`` before releasing its tracking."""
        with self._session_locks_mutex:
            session_lock = self._session_locks.get(session_id)

        if uses_shared_trt_context:
            with self._trt_shared_context_lock:
                if session_lock is not None:
                    with session_lock:
                        pass
                self.release_session_tracking(session_id)
        else:
            if session_lock is not None:
                with session_lock:
                    pass
            self.release_session_tracking(session_id)

    def request_ort_arena_shrink(self) -> None:
        """Asks eligible CUDA ORT sessions to release unused GPU arena memory on next run.

        Under CUDA EP, all sessions shrink. Under TensorRT / TensorRT-Engine, only
        CUDA-only fallback sessions shrink (TRT-backed sessions are skipped in
        ``_ort_run_options`` to avoid TRT stream/BFCArena hangs).
        """
        if self.mp.provider_name not in {
            "CUDA",
            "TensorRT",
            "TensorRT-Engine",
            "TensorRT-RTX",
        }:
            return
        with self._session_locks_mutex:
            self._ort_shrink_generation += 1
            self._ort_shrunk_generation.clear()
        try:
            from app.processors.mouth_action_detector import MouthActionDetector

            MouthActionDetector.request_arena_shrink(getattr(self.mp, "gpu_id", 0))
        except Exception:
            pass

    def _ort_run_options(self, session: Any) -> Optional[Any]:
        """Fresh RunOptions that shrink the session's arena, once per shrink request."""
        provider_name = self.mp.provider_name
        generation = self._ort_shrink_generation
        if (
            provider_name not in {"CUDA", "TensorRT", "TensorRT-Engine", "TensorRT-RTX"}
            or generation == 0
        ):
            return None
        session_id = id(session)
        with self._session_locks_mutex:
            generation = self._ort_shrink_generation
            if (
                generation == 0
                or self._ort_shrunk_generation.get(session_id) == generation
            ):
                return None

        if provider_name in {"TensorRT", "TensorRT-Engine", "TensorRT-RTX"}:
            eligible_cuda_fallback = False
            get_providers = getattr(session, "get_providers", None)
            if callable(get_providers):
                try:
                    active_providers = set(get_providers() or ())
                    eligible_cuda_fallback = (
                        "CUDAExecutionProvider" in active_providers
                        and "TensorrtExecutionProvider" not in active_providers
                        and trt_rtx.EP_NAME not in active_providers
                    )
                except Exception:
                    eligible_cuda_fallback = False
            if not eligible_cuda_fallback:
                # Record skipped TRT session for this shrink generation so we don't
                # query session.get_providers() on 100% of subsequent TRT calls.
                with self._session_locks_mutex:
                    is_new = session_id not in self._ort_shrunk_generation
                    self._ort_shrunk_generation[session_id] = generation
                    if is_new and session_id not in self._session_locks:
                        try:
                            weakref.finalize(
                                session, self.release_session_tracking, session_id
                            )
                        except TypeError:
                            pass
                return None

        with self._session_locks_mutex:
            generation = self._ort_shrink_generation
            if self._ort_shrunk_generation.get(session_id) == generation:
                return None
            is_new = session_id not in self._ort_shrunk_generation
            self._ort_shrunk_generation[session_id] = generation
            if is_new and session_id not in self._session_locks:
                try:
                    weakref.finalize(session, self.release_session_tracking, session_id)
                except TypeError:
                    pass

        import onnxruntime

        run_options = onnxruntime.RunOptions()
        run_options.add_run_config_entry(
            "memory.enable_memory_arena_shrinkage", f"gpu:{self.mp.gpu_id}"
        )
        return run_options

    @contextmanager
    def _ort_inference_gate(self, exclusive: bool) -> Iterator[None]:
        grouped_launch.ignore_recordings()
        if exclusive:
            with self._ort_gate_condition:
                self._ort_gate_writers_waiting += 1
                try:
                    while self._ort_gate_writer_active or self._ort_gate_readers:
                        self._ort_gate_condition.wait()
                    self._ort_gate_writer_active = True
                finally:
                    self._ort_gate_writers_waiting -= 1
                    self._ort_gate_condition.notify_all()
        else:
            with self._ort_gate_condition:
                while (
                    self._ort_gate_writer_active or self._ort_gate_writers_waiting > 0
                ):
                    self._ort_gate_condition.wait()
                self._ort_gate_readers += 1

        try:
            yield
        finally:
            with self._ort_gate_condition:
                if exclusive:
                    self._ort_gate_writer_active = False
                else:
                    self._ort_gate_readers -= 1
                self._ort_gate_condition.notify_all()

    def safe_empty_cuda_cache(
        self, *, run_gc: bool = False, synchronize: bool = True
    ) -> None:
        """Runs optional GC, drains async CUDA streams, and calls ``torch.cuda.empty_cache()``
        under the exclusive ORT gate.

        ``cudaFree`` inside ``empty_cache()`` triggers an implicit device-wide CUDA
        synchronization; serializing it through ``_ort_inference_gate(exclusive=True)``
        and draining in-flight async ``user_compute_stream`` kernels first prevents
        racing concurrent TensorRT / ORT ``enqueueV3`` calls on sibling streams.
        """
        if run_gc:
            gc.collect()
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return
        gpu_id = getattr(self.mp, "gpu_id", 0)
        with self._ort_inference_gate(exclusive=True):
            if synchronize:
                try:
                    torch.cuda.synchronize(gpu_id)
                except Exception:
                    pass
            torch.cuda.empty_cache()

    def request_low_vram_purge(
        self, gpu_id: int, min_required_vram: int
    ) -> tuple[bool, int]:
        """Throttled, pool-wide low-VRAM reclamation under the exclusive ORT gate.

        Returns ``(did_purge, actual_free_vram_bytes)``. Enforces a shared monotonic
        cooldown (with exponential backoff up to 15s when reclamation recovers <64 MiB)
        so multi-model workloads legitimately using >97% VRAM do not enter a per-frame
        ``gc.collect()`` + ``cudaFree`` thrashing loop across all workers.
        """

        def _measure_actual_free() -> int:
            free_vram_os, _ = torch.cuda.mem_get_info(gpu_id)
            pytorch_cached_free = torch.cuda.memory_reserved(
                gpu_id
            ) - torch.cuda.memory_allocated(gpu_id)
            return int(free_vram_os + max(0, pytorch_cached_free))

        lock = getattr(self, "_low_vram_purge_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._low_vram_purge_lock = lock

        with lock:
            before_free = _measure_actual_free()
            if before_free >= min_required_vram:
                self._low_vram_purge_cooldown_sec = 5.0
                return False, before_free

            now = time.monotonic()
            last_ts = float(getattr(self, "_last_low_vram_purge_ts", 0.0) or 0.0)
            cooldown = float(getattr(self, "_low_vram_purge_cooldown_sec", 5.0) or 5.0)
            if last_ts > 0.0 and (now - last_ts) < cooldown:
                return False, before_free

            self._last_low_vram_purge_ts = now
            self.safe_empty_cuda_cache(run_gc=True)
            self.request_ort_arena_shrink()

            after_free = _measure_actual_free()
            reclaimed = after_free - before_free
            if after_free >= min_required_vram:
                self._low_vram_purge_cooldown_sec = 5.0
            elif reclaimed < 64 * 1024 * 1024:
                self._low_vram_purge_cooldown_sec = min(15.0, cooldown * 2.0)
            else:
                self._low_vram_purge_cooldown_sec = 5.0
            return True, after_free

    def _runs_alone(self, session: Any, run_options: Any, ort_stream: Any) -> bool:
        """Whether no other model may run at the same time.

        GFPGAN shares nothing with the others once it has a CUDA stream of its own.
        """
        return (
            run_options is not None
            or (ort_stream is None and self.mp.models.get("GFPGANv1.4") is session)
            or (model_must_be_alone() and self.mp.device_type == "cuda")
        )

    @model_run()
    def run_ort_with_iobinding(
        self, session: Any, io_binding: Any, *, sync_outputs: bool = False
    ) -> None:
        """Serialize each session and isolate arena-shrinkage runs.

        When the session owns a dedicated CUDA compute stream (Phase 4A) and no
        exclusive isolation (arena-shrinkage) is required, hands off
        execution via lightweight GPU-to-GPU ``torch.cuda.Event`` synchronization.
        Pass ``sync_outputs=True`` whenever the caller will immediately read outputs
        on the CPU (e.g. ``io_binding.copy_outputs_to_cpu()``) so ``ort_stream`` is
        guaranteed complete before host transfer.
        """
        session_lock = self._get_session_lock(session)
        run_options = self._ort_run_options(session)
        get_stream = getattr(self.mp, "get_session_cuda_stream", None)
        ort_stream = get_stream(session) if callable(get_stream) else None
        exclusive = self._runs_alone(session, run_options, ort_stream)
        use_async_stream = (
            self.mp.device_type == "cuda"
            and ort_stream is not None
            and not exclusive
            and torch.cuda.is_available()
        )

        if use_async_stream and ort_stream is not None:
            caller_stream = torch.cuda.current_stream(self.mp.gpu_id)
            in_event = torch.cuda.Event()
            in_event.record(caller_stream)
            out_event = None
            with self._ort_inference_gate(False):
                with session_lock:
                    ort_stream.wait_event(in_event)
                    try:
                        session.run_with_iobinding(io_binding)
                    finally:
                        out_event = torch.cuda.Event()
                        out_event.record(ort_stream)
            if out_event is not None:
                if sync_outputs:
                    out_event.synchronize()
                else:
                    caller_stream.wait_event(out_event)
            return

        # 1. PRE-INFERENCE SYNC (Outside the lock)
        # Ensure PyTorch has finished writing inputs to the GPU on the isolated worker_stream.
        if self.mp.device_type == "cuda":
            platform_support.blocking_stream_sync(device=self.mp.gpu_id)
        elif self.mp.device_type != "cpu":
            self.mp.syncvec.cpu()

        # 2. Keep arena-shrinking runs strictly isolated from all in-flight
        # GPU work on sibling async streams.
        with self._ort_inference_gate(exclusive):
            if (
                exclusive
                and self.mp.device_type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                torch.cuda.synchronize(self.mp.gpu_id)
            with session_lock:
                model_starts(exclusive)
                if run_options is not None:
                    session.run_with_iobinding(io_binding, run_options)
                else:
                    session.run_with_iobinding(io_binding)
                if ort_stream is not None and hasattr(ort_stream, "synchronize"):
                    ort_stream.synchronize()
                io_binding.synchronize_outputs()

    @model_run()
    def run_ort_with_iobinding_batch(
        self,
        session: Any,
        io_binding: Any,
        bind_step_fn: Any,
        batch_size: int,
    ) -> None:
        """Runs a multi-tile batch under one lock cycle using async CUDA events when available."""
        if batch_size <= 0:
            return
        session_lock = self._get_session_lock(session)
        run_options = self._ort_run_options(session)
        get_stream = getattr(self.mp, "get_session_cuda_stream", None)
        ort_stream = get_stream(session) if callable(get_stream) else None
        exclusive = self._runs_alone(session, run_options, ort_stream)
        use_async_stream = (
            self.mp.device_type == "cuda"
            and ort_stream is not None
            and not exclusive
            and torch.cuda.is_available()
        )

        if use_async_stream and ort_stream is not None:
            caller_stream = torch.cuda.current_stream(self.mp.gpu_id)
            in_event = torch.cuda.Event()
            in_event.record(caller_stream)
            out_event = None
            launched_any = False
            with self._ort_inference_gate(False):
                with session_lock:
                    ort_stream.wait_event(in_event)
                    try:
                        for idx in range(batch_size):
                            bind_step_fn(idx)
                            launched_any = True
                            session.run_with_iobinding(io_binding)
                    finally:
                        if launched_any:
                            out_event = torch.cuda.Event()
                            out_event.record(ort_stream)
            if out_event is not None:
                caller_stream.wait_event(out_event)
            return

        if self.mp.device_type == "cuda":
            platform_support.blocking_stream_sync(device=self.mp.gpu_id)
        elif self.mp.device_type != "cpu":
            self.mp.syncvec.cpu()

        with self._ort_inference_gate(exclusive):
            if (
                exclusive
                and self.mp.device_type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                torch.cuda.synchronize(self.mp.gpu_id)
            with session_lock:
                model_starts(exclusive)
                last_idx = batch_size - 1
                for idx in range(batch_size):
                    bind_step_fn(idx)
                    if run_options is not None and idx == last_idx:
                        session.run_with_iobinding(io_binding, run_options)
                    else:
                        session.run_with_iobinding(io_binding)
                if ort_stream is not None and hasattr(ort_stream, "synchronize"):
                    ort_stream.synchronize()
                io_binding.synchronize_outputs()

    @model_run()
    def run_ort_session(
        self, session: Any, output_names: Any, feeds: dict[str, Any]
    ) -> Any:
        """Thread-safe session.run() wrapper mirroring run_ort_with_iobinding locking."""
        session_lock = self._get_session_lock(session)
        run_options = self._ort_run_options(session)
        get_stream = getattr(self.mp, "get_session_cuda_stream", None)
        ort_stream = get_stream(session) if callable(get_stream) else None
        exclusive = self._runs_alone(session, run_options, ort_stream)

        with self._ort_inference_gate(exclusive):
            if (
                exclusive
                and self.mp.device_type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                torch.cuda.synchronize(self.mp.gpu_id)
            with session_lock:
                model_starts(exclusive)
                if run_options is not None:
                    result = session.run(output_names, feeds, run_options)
                else:
                    result = session.run(output_names, feeds)
                # Ensure host NumPy arrays returned by session.run() are fully materialized
                # when session.disable_synchronize_execution_providers="1" is active.
                if ort_stream is not None and hasattr(ort_stream, "synchronize"):
                    ort_stream.synchronize()
                return result

    # --- Models Unloaders ---

    def unload_face_detector_models(self) -> None:
        """Unloads the active face detector model under the model lock."""
        with self.mp.model_lock:
            self.face_detectors.unload_models()

    def unload_face_landmark_detector_models(self) -> None:
        """Unloads the active face landmark detector model under the model lock."""
        with self.mp.model_lock:
            self.face_landmark_detectors.unload_models()

    def unload_face_editor_models(self) -> None:
        """Unloads all loaded face editor models under the model lock."""
        with self.mp.model_lock:
            self.face_editors.unload_models()

    def unload_perform_recast_models(self) -> None:
        """Unloads all loaded PerformRecast (Recast mode) models under the lock."""
        with self.mp.model_lock:
            self.perform_recast.unload_models()

    def unload_face_mask_models(self) -> None:
        """Unloads all loaded face mask models under the model lock."""
        with self.mp.model_lock:
            self.face_masks.unload_models()

    def unload_frame_enhancer_models(self) -> None:
        """Unloads all loaded frame enhancer models under the model lock."""
        with self.mp.model_lock:
            self.frame_enhancers.unload_models()

    def unload_face_restorer_models(self) -> None:
        """Unloads all loaded face restorer models under the model lock."""
        with self.mp.model_lock:
            self.face_restorers.unload_models()

    def unload_face_swapper_models(self) -> None:
        """Unloads all loaded face swapper models under the model lock."""
        with self.mp.model_lock:
            self.face_swappers.unload_models()

    def unload_face_matting_models(self) -> None:
        """Unloads the MODNet matting model under the model lock."""
        with self.mp.model_lock:
            self.face_mattings.unload_models()

    # HARDWARE ORCHESTRATION

    def _clear_and_offload_kv_caches(self) -> None:
        """Clears active GPU KV maps and offloads source/embedding KV maps to CPU."""
        try:
            mw = self.mp.main_window
            for target_face in (getattr(mw, "target_faces", None) or {}).values():
                target_face.assigned_kv_map = None
                if hasattr(target_face, "_assigned_kv_average_mode"):
                    target_face._assigned_kv_average_mode = None
                if hasattr(target_face, "_kv_state"):
                    target_face._kv_state = None
                if hasattr(target_face, "_kv_absent_sig"):
                    target_face._kv_absent_sig = None
                if hasattr(target_face, "aged_kv_map"):
                    target_face.aged_kv_map = None
            if hasattr(mw, "current_kv_tensors_map"):
                mw.current_kv_tensors_map = None

            def _offload_kv_to_cpu(kv_obj: Any) -> None:
                if isinstance(kv_obj, dict):
                    for layer_dict in kv_obj.values():
                        if isinstance(layer_dict, dict):
                            for k, v in list(layer_dict.items()):
                                if isinstance(v, torch.Tensor) and v.is_cuda:
                                    layer_dict[k] = v.detach().cpu().contiguous()

            for input_face in (getattr(mw, "input_faces", None) or {}).values():
                _offload_kv_to_cpu(getattr(input_face, "kv_map", None))

            all_embeds: list[Any] = list(
                (getattr(mw, "merged_embeddings", None) or {}).values()
            )
            for tab_state in getattr(mw, "embedding_tab_states", None) or []:
                if isinstance(tab_state, dict):
                    all_embeds.extend((tab_state.get("embeddings") or {}).values())
            seen_ids: set[int] = set()
            for embed_btn in all_embeds:
                if id(embed_btn) in seen_ids:
                    continue
                seen_ids.add(id(embed_btn))
                _offload_kv_to_cpu(getattr(embed_btn, "_kv_map", None))
                for m in getattr(embed_btn, "_kv_map_list", None) or []:
                    _offload_kv_to_cpu(m)
        except Exception as e:
            print(f"[WARN] Could not clear target face KV caches: {e}")

    def _enter_force_unload_scope(self):
        """Uses ModelsProcessor._force_unload_scope() if available, with safe fallback."""
        scope_fn = getattr(self.mp, "_force_unload_scope", None)
        if callable(scope_fn):
            return scope_fn()

        import contextlib

        @contextlib.contextmanager
        def _fallback_scope():
            prev = getattr(self.mp, "force_unload_in_progress", False)
            self.mp.force_unload_in_progress = True
            try:
                yield
            finally:
                self.mp.force_unload_in_progress = prev

        return _fallback_scope()

    def clear_gpu_memory(self) -> None:
        """
        Force-unloads every loaded model (ONNX, DFM, KV Extractor, CLIP) and
        releases all GPU memory safely across all sub-processors.
        """
        print("[INFO] Clearing GPU Memory: Unloading all models...")
        # 1. Stop processing to ensure no workers try to access models during unload
        self.mp.main_window.video_processor.stop_processing(refresh_current_frame=False)

        # --- Clear Global Target Face KV Caches & Offload Source KV Maps ---
        self._clear_and_offload_kv_caches()

        # 2. Bypass KeepModelsAliveToggle via ref-counted scope
        with self._enter_force_unload_scope():
            self.unload_face_detector_models()
            self.unload_face_landmark_detector_models()
            self.unload_face_mask_models()
            self.unload_face_restorer_models()
            self.unload_face_swapper_models()
            self.unload_frame_enhancer_models()
            self.unload_face_editor_models()
            self.unload_perform_recast_models()
            self.unload_face_matting_models()
            frame_edits = getattr(self, "frame_edits", None)
            if frame_edits is not None and hasattr(frame_edits, "unload_models"):
                frame_edits.unload_models()
            face_reaging = getattr(self, "face_reaging", None)
            if face_reaging is not None and hasattr(face_reaging, "unload_models"):
                face_reaging.unload_models()
            face_detailer = getattr(self, "face_detailer", None)
            if face_detailer is not None and hasattr(face_detailer, "unload_models"):
                face_detailer.unload_models()
            try:
                from app.processors.mouth_action_detector import MouthActionDetector

                MouthActionDetector.unload()
            except Exception:
                pass

            self.mp.delete_models()
            self.mp.delete_models_dfm()

            self.face_denoiser.unload_kv_extractor()
            if hasattr(self.mp, "unload_clip_session"):
                self.mp.unload_clip_session(force_immediate=True)
            elif self.mp.clip_session:
                del self.mp.clip_session
                self.mp.clip_session = []

        # 3. Clean up module-level GPU caches & VRAM
        import gc

        gc.collect()
        platform_support.clear_all_vram_caches(getattr(self.mp, "device_type", ""))

        print("[INFO] GPU Memory Cleared.")

    def switch_providers_priority(self, provider_name: str) -> str:
        """
        Reconfigures the ONNX Runtime provider list and the active device.
        Safely unloads existing sessions and migrates persistent tensors to the new device.
        """
        old_device_type = getattr(self.mp, "device_type", "")
        vp = getattr(getattr(self.mp, "main_window", None), "video_processor", None)
        if vp is not None and hasattr(vp, "stop_processing"):
            vp.stop_processing(refresh_current_frame=False)

        self._clear_and_offload_kv_caches()

        # 1. Release all existing ORT/DFM/PyTorch sessions from the old provider to free VRAM
        with self._enter_force_unload_scope():
            self.unload_face_detector_models()
            self.unload_face_landmark_detector_models()
            self.unload_face_mask_models()
            self.unload_face_restorer_models()
            self.unload_face_swapper_models()
            self.unload_frame_enhancer_models()
            self.unload_face_editor_models()
            self.unload_perform_recast_models()
            self.unload_face_matting_models()
            frame_edits = getattr(self, "frame_edits", None)
            if frame_edits is not None and hasattr(frame_edits, "unload_models"):
                frame_edits.unload_models()

            face_reaging = getattr(self, "face_reaging", None)
            if face_reaging is not None and hasattr(face_reaging, "unload_models"):
                face_reaging.unload_models()
            face_detailer = getattr(self, "face_detailer", None)
            if face_detailer is not None and hasattr(face_detailer, "unload_models"):
                face_detailer.unload_models()
            try:
                from app.processors.mouth_action_detector import MouthActionDetector

                MouthActionDetector.unload()
            except Exception:
                pass

            self.mp.delete_models()
            self.mp.delete_models_dfm()
            self.face_denoiser.unload_kv_extractor()
            if hasattr(self.mp, "unload_clip_session"):
                self.mp.unload_clip_session(force_immediate=True)
            else:
                with self.mp.model_lock:
                    if getattr(self.mp, "clip_session", None):
                        del self.mp.clip_session
                        self.mp.clip_session = []

        # Clear cached CUDA detector & worker pool streams on provider/device switch (H-08)
        media_pipe = getattr(vp, "media_pipeline", None) if vp is not None else None
        if media_pipe is not None and hasattr(media_pipe, "_detector_stream"):
            media_pipe._detector_stream = None
            if hasattr(media_pipe, "_detector_stream_gpu_id"):
                media_pipe._detector_stream_gpu_id = None
        wpm = getattr(vp, "worker_pool_manager", None) if vp is not None else None
        if wpm is not None:
            if hasattr(wpm, "worker_streams") and isinstance(wpm.worker_streams, list):
                wpm.worker_streams.clear()
            if hasattr(wpm, "_worker_streams_gpu_id"):
                wpm._worker_streams_gpu_id = None

        import gc

        gc.collect()
        platform_support.clear_all_vram_caches(old_device_type)

        # 2. Delegate the raw hardware string/dict configuration to the Resource Manager
        new_provider = self.mp.update_provider_configuration(provider_name)

        # 3. Migrate persistent tensors to the new device to prevent device-mismatch crashes
        if hasattr(self.mp, "syncvec") and isinstance(self.mp.syncvec, torch.Tensor):
            self.mp.syncvec = self.mp.syncvec.to(self.mp.device)

        if hasattr(self.mp, "lp_mask_crop_latent"):
            self.mp.lp_mask_crop_latent = self.mp.lp_mask_crop_latent.to(self.mp.device)

        if hasattr(self.face_editors, "lp_mask_crop"):
            self.face_editors.lp_mask_crop = self.face_editors.lp_mask_crop.to(
                self.mp.device
            )

        if hasattr(self.face_denoiser, "alphas_cumprod_torch"):
            self.face_denoiser.alphas_cumprod_torch = (
                self.face_denoiser.alphas_cumprod_torch.to(self.mp.device)
            )

        return new_provider

    # --- Face Detector & Landmark Detector Wrappers ---

    @timed(_detection_name, detection=True)
    def run_detect(
        self,
        img: np.ndarray,
        detect_mode: str = "RetinaFace",
        max_num: int = 1,
        score: float = 0.5,
        input_size: Tuple[int, int] = (512, 512),
        use_landmark_detection: bool = False,
        landmark_detect_mode: str = "203",
        landmark_score: float = 0.5,
        from_points: bool = False,
        rotation_angles: Optional[List[int]] = None,
        tracking: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """``tracking``: use another tracker, that starts from this state."""
        rotation_angles = rotation_angles or [0]
        run_detect: Callable[..., Any] = self.face_detectors.run_detect
        if tracking is not None:
            run_detect = partial(self.face_detectors.run_detect_from, tracking)
        return run_detect(
            img,
            detect_mode,
            max_num,
            score,
            input_size,
            use_landmark_detection,
            landmark_detect_mode,
            landmark_score,
            from_points,
            rotation_angles,
            **kwargs,
        )

    @timed("Landmarks", detection=True)
    def run_detect_landmark(
        self,
        img: np.ndarray,
        bbox: np.ndarray,
        det_kpss: np.ndarray,
        detect_mode: str = "203",
        score: float = 0.5,
        from_points: bool = False,
        **kwargs: Any,
    ) -> Any:
        return self.face_landmark_detectors.run_detect_landmark(
            img, bbox, det_kpss, detect_mode, score, from_points, **kwargs
        )

    @timed("Landmarks", detection=True)
    def run_detect_head_bboxes(
        self,
        img: torch.Tensor,
        score_threshold: float | None = None,
    ) -> np.ndarray:
        """
        Whole-head boxes for a full frame (DEIMv2-Wholebody49), for the 'hrffa'
        landmark mode. Callers with a per-face loop run this once per frame and hand
        the result to run_detect_landmark as head_bboxes=, so the head detector fires
        once instead of once per face.
        """
        return self.face_landmark_detectors.detect_head_bboxes_wholebody49(
            img, score_threshold
        )

    @timed("Landmarks", detection=True)
    def estimate_head_yaw(
        self,
        img: torch.Tensor,
        bbox: np.ndarray,
        head_bboxes: np.ndarray | list | None = None,
        min_kappa: float | None = None,
    ) -> tuple[float, float] | None:
        """
        Full-circle head yaw for one face (YawNet). Returns (orientation_deg, kappa) in
        the ring convention -- 0 = facing camera, 90 = right, 180 = away, 270 = left --
        or None when unavailable or too uncertain to act on.

        Pass head_bboxes when the caller already ran the head detector for this frame
        ('hrffa' landmark mode) so it fires once per frame instead of once per face.
        """
        return self.face_landmark_detectors.estimate_head_yaw_yawnet(
            img, bbox, head_bboxes, min_kappa=min_kappa
        )

    @staticmethod
    def yaw_from_frontal(orientation_deg: float) -> float:
        """Fold a ring angle onto 0..180 degrees away from facing the camera."""
        return FaceLandmarkDetectors.yaw_from_frontal(orientation_deg)

    def get_arcface_model(self, face_swapper_model: str) -> str:
        if face_swapper_model in arcface_mapping_model_dict:
            return arcface_mapping_model_dict[face_swapper_model]
        else:
            raise ValueError(f"Face swapper model {face_swapper_model} not found.")

    @timed("Face Recognition", detection=True)
    def run_recognize_direct(
        self,
        img: np.ndarray,
        kps: np.ndarray,
        similarity_type: str = "Auto",
        arcface_model: str = "Inswapper128ArcFace",
        skip_align: bool = False,
    ) -> Any:
        return self.face_swappers.run_recognize_direct(
            img, kps, similarity_type, arcface_model, skip_align=skip_align
        )

    def findCosineDistance(self, vector1: np.ndarray, vector2: np.ndarray) -> float:
        if vector1 is None or vector2 is None:
            return 0.0
        v1 = np.asarray(vector1, dtype=np.float64).ravel()
        v2 = np.asarray(vector2, dtype=np.float64).ravel()
        if v1.size == 0 or v1.shape != v2.shape:
            return 0.0
        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))
        if (
            not np.isfinite(norm1)
            or not np.isfinite(norm2)
            or norm1 <= 1e-12
            or norm2 <= 1e-12
        ):
            return 0.0
        cos_dist = 1.0 - float(np.dot(v1, v2)) / (norm1 * norm2)
        return float(100.0 - cos_dist * 50.0)

    def reset_face_tracker(self) -> None:
        """Thread-safe facade to reset the face tracking state."""
        self.face_detectors.reset_tracker()

    def copy_face_tracking(self) -> dict[str, Any]:
        return self.face_detectors.copy_tracking()

    def get_last_track_ids(self) -> list[int | None]:
        """Return per-face ByteTrack IDs aligned with the latest ``run_detect`` call."""
        getter = getattr(self.face_detectors, "get_last_track_ids", None)
        if callable(getter):
            return list(getter() or [])
        return list(getattr(self.face_detectors, "last_track_ids", []) or [])

    # --- Frame Enhancer & Utility Wrappers ---

    @timed("Frame Enhancer")
    def enhance_core(self, img: torch.Tensor, control: dict) -> torch.Tensor:
        """Thread-safe facade for frame enhancement."""
        return self.frame_enhancers.enhance_core(img, control=control)

    def set_frame_edits_transforms(
        self, t256_face: Any, interpolation_expression_faceeditor_back: Any
    ) -> None:
        """Thread-safe facade for configuring FrameEdits interpolations."""
        self.frame_edits.set_transforms(
            t256_face, interpolation_expression_faceeditor_back
        )

    # --- Face Swapper Wrappers ---

    def calc_inswapper_latent(self, source_embedding: np.ndarray) -> np.ndarray:
        return self.face_swappers.calc_inswapper_latent(source_embedding)

    def run_inswapper(
        self, image: np.ndarray, embedding: np.ndarray, output: Any
    ) -> None:
        self.face_swappers.run_inswapper(image, embedding, output)

    def run_inswapper_batched(
        self, images: List[np.ndarray], embedding: np.ndarray, output: Any
    ) -> None:
        self.face_swappers.run_inswapper_batched(images, embedding, output)

    def calc_swapper_latent_alphaface(
        self, source_embedding: np.ndarray
    ) -> np.ndarray | None:
        return self.face_swappers.calc_swapper_latent_alphaface(source_embedding)

    def run_swapper_alphaface(
        self, image: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        self.face_swappers.run_swapper_alphaface(image, embedding, output)

    def run_swapper_alphaface_batched(
        self, images: torch.Tensor, embedding: torch.Tensor, output: torch.Tensor
    ) -> None:
        self.face_swappers.run_swapper_alphaface_batched(images, embedding, output)

    def calc_swapper_latent_iss(
        self, source_embedding: np.ndarray, version: str = "A"
    ) -> np.ndarray:
        return self.face_swappers.calc_swapper_latent_iss(source_embedding, version)

    def run_iss_swapper(
        self, image: np.ndarray, embedding: np.ndarray, output: Any, version: str = "A"
    ) -> None:
        self.face_swappers.run_iss_swapper(image, embedding, output, version)

    def calc_swapper_latent_simswap512(
        self, source_embedding: np.ndarray
    ) -> np.ndarray:
        return self.face_swappers.calc_swapper_latent_simswap512(source_embedding)

    def run_swapper_simswap512(
        self, image: np.ndarray, embedding: np.ndarray, output: Any
    ) -> None:
        self.face_swappers.run_swapper_simswap512(image, embedding, output)

    def calc_swapper_latent_ghost(self, source_embedding: np.ndarray) -> np.ndarray:
        return self.face_swappers.calc_swapper_latent_ghost(source_embedding)

    def run_swapper_ghostface(
        self,
        image: np.ndarray,
        embedding: np.ndarray,
        output: Any,
        swapper_model: str = "GhostFace-v2",
    ) -> None:
        self.face_swappers.run_swapper_ghostface(
            image, embedding, output, swapper_model
        )

    def calc_swapper_latent_cscs(self, source_embedding: np.ndarray) -> np.ndarray:
        return self.face_swappers.calc_swapper_latent_cscs(source_embedding)

    def run_swapper_cscs(
        self, image: np.ndarray, embedding: np.ndarray, output: Any
    ) -> None:
        self.face_swappers.run_swapper_cscs(image, embedding, output)

    def manage_dfm_swapper_model_state(self, swapper_model: str) -> None:
        """Thread-safe state management for model switching."""
        with self.mp.model_lock:
            self.face_swappers._manage_model(swapper_model)
            self.face_swappers.current_swapper_model = swapper_model  # type: ignore[assignment]

    # --- Face Editor Wrappers ---

    @timed("Expression Restorer")
    def apply_face_expression_restorer(
        self,
        original_face_512: torch.Tensor,
        swap: torch.Tensor,
        parameters: dict,
        control: dict,
        driving_kps: Any = None,
        target_kps: Any = None,
    ) -> torch.Tensor:
        return self.frame_edits.apply_face_expression_restorer(
            original_face_512,
            swap,
            parameters,
            control,
            driving_kps=driving_kps,
            target_kps=target_kps,
        )

    @timed("Face Editor")
    def swap_edit_face_core(
        self,
        swap: torch.Tensor,
        original_face: torch.Tensor,
        parameters: dict,
        control: dict,
        target_kps: Any = None,
    ) -> torch.Tensor:
        return self.frame_edits.swap_edit_face_core(
            swap, original_face, parameters, control, target_kps=target_kps
        )

    @timed("Face Editor")
    def swap_edit_face_core_makeup(
        self, img: torch.Tensor, kps: np.ndarray, parameters: dict, control: dict
    ) -> torch.Tensor:
        """Thread-safe facade for applying face makeup edits."""
        return self.frame_edits.swap_edit_face_core_makeup(
            img, kps, parameters, control
        )

    def apply_face_makeup(self, img: np.ndarray, parameters: dict) -> np.ndarray:
        return self.face_editors.apply_face_makeup(img, parameters)

    def lp_motion_extractor(
        self, img: np.ndarray, face_editor_type: str = "Human-Face", **kwargs: Any
    ) -> dict:
        return self.face_editors.lp_motion_extractor(img, face_editor_type, **kwargs)

    def lp_appearance_feature_extractor(
        self, img: np.ndarray, face_editor_type: str = "Human-Face"
    ) -> Any:
        return self.face_editors.lp_appearance_feature_extractor(img, face_editor_type)

    def lp_retarget_eye(
        self,
        kp_source: torch.Tensor,
        eye_close_ratio: torch.Tensor,
        face_editor_type: str = "Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_retarget_eye(
            kp_source, eye_close_ratio, face_editor_type
        )

    def lp_retarget_lip(
        self,
        kp_source: torch.Tensor,
        lip_close_ratio: torch.Tensor,
        face_editor_type: str = "Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_retarget_lip(
            kp_source, lip_close_ratio, face_editor_type
        )

    def lp_stitch(
        self,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
        face_editor_type: str = "Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_stitch(kp_source, kp_driving, face_editor_type)

    def lp_stitching(
        self,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
        face_editor_type: str = "Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_stitching(kp_source, kp_driving, face_editor_type)

    def lp_warp_decode(
        self,
        feature_3d: torch.Tensor,
        kp_source: torch.Tensor,
        kp_driving: torch.Tensor,
        face_editor_type: str = "Human-Face",
    ) -> torch.Tensor:
        return self.face_editors.lp_warp_decode(
            feature_3d, kp_source, kp_driving, face_editor_type
        )

    @timed("Face Shaping")
    def apply_face_shaping_gpu(
        self, img: torch.Tensor, kps: np.ndarray, parameters: dict
    ) -> torch.Tensor:
        return self.frame_edits.apply_face_shaping_gpu(img, kps, parameters)

    # --- PerformRecast Wrappers ---

    def perform_recast_prewarm(self) -> None:
        self.perform_recast.prewarm()

    def perform_recast_motion(self, img: torch.Tensor) -> dict:
        return self.perform_recast.motion(img)

    def perform_recast_build_source_info(self, x_s_info: dict) -> dict:
        return self.perform_recast.build_source_info(x_s_info)

    def perform_recast_extract_appearance(self, img: torch.Tensor) -> torch.Tensor:
        return self.perform_recast.extract_appearance(img)

    def perform_recast_compose_driven_keypoints(
        self, source_info: dict, exp_d: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        return self.perform_recast.compose_driven_keypoints(
            source_info, exp_d, **kwargs
        )

    def perform_recast_warp_decode(
        self, f_s: torch.Tensor, x_s: torch.Tensor, x_d_i: torch.Tensor
    ) -> torch.Tensor:
        return self.perform_recast.warp_decode(f_s, x_s, x_d_i)

    @timed("Expression Restorer")
    def apply_perform_recast(
        self,
        original_face_512: torch.Tensor,
        swap: torch.Tensor,
        parameters: dict,
        control: dict,
        driving_kps: Any = None,
        target_kps: Any = None,
    ) -> torch.Tensor:
        return self.frame_edits.apply_perform_recast(
            original_face_512,
            swap,
            parameters,
            control,
            driving_kps=driving_kps,
            target_kps=target_kps,
        )

    # --- Face Mask Wrappers ---

    @timed("Face Parser")
    def get_faceparser_labels(self, img_uint8_3x512x512: torch.Tensor) -> torch.Tensor:
        return self.face_masks._faceparser_labels(img_uint8_3x512x512)

    @timed("Text Masking")
    def run_CLIPs(
        self, img: np.ndarray, CLIPText: str, CLIPAmount: float
    ) -> np.ndarray:
        return self.face_masks.run_CLIPs(img, CLIPText, CLIPAmount)

    @timed("Occlusion Mask")
    def apply_occlusion(
        self,
        img: torch.Tensor | np.ndarray,
        amount: float,
        parameters: Optional[dict] = None,
        original_face_512: Optional[torch.Tensor] = None,
        yaw_deg: Optional[float] = None,
    ) -> torch.Tensor | np.ndarray:
        return self.face_masks.apply_occlusion(
            img,
            amount,
            parameters=parameters,
            original_face_512=original_face_512,
            yaw_deg=yaw_deg,
        )

    @timed("DFL XSeg Mask")
    def apply_dfl_xseg(
        self,
        img: np.ndarray,
        amount: float,
        mouth: Any,
        parameters: dict,
        inner_mouth_mask: Any = None,
        yaw_deg: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.face_masks.apply_dfl_xseg(
            img,
            amount,
            mouth,
            parameters,
            inner_mouth_mask=inner_mouth_mask,
            yaw_deg=yaw_deg,
        )

    @timed("Face Parser")
    def process_masks_and_masks(
        self,
        swap_restorecalc: Any,
        original_face_512: Any,
        parameters: dict,
        control: dict,
        labels_orig: torch.Tensor | None = None,
        skip_face_parser_mask: bool = False,
    ) -> Any:
        return self.face_masks.process_masks_and_masks(
            swap_restorecalc,
            original_face_512,
            parameters,
            control,
            labels_orig=labels_orig,
            skip_face_parser_mask=skip_face_parser_mask,
        )

    @timed("Mouth")
    def get_mouth_overlay(
        self, swap: torch.Tensor, original_face_512: torch.Tensor, parameters: dict
    ) -> Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
        return self.face_masks.get_mouth_overlay(swap, original_face_512, parameters)

    def apply_vgg_mask_simple(
        self,
        swap: torch.Tensor,
        original_face_512: torch.Tensor,
        mask_input_vgg: torch.Tensor,
        center_pct: float,
        softness_pct: float,
        feature_layer: str,
        mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.face_masks.apply_vgg_mask_simple(
            swap,
            original_face_512,
            mask_input_vgg,
            center_pct=center_pct,
            softness_pct=softness_pct,
            feature_layer=feature_layer,
            mode=mode,
        )

    @timed("Differencing")
    def apply_perceptual_diff_onnx(
        self,
        swapped_face_resized: torch.Tensor,
        original_face_resized: torch.Tensor,
        diff_mask_128: torch.Tensor,
        lower_thresh: float,
        placeholder: int,
        upper_thresh: float,
        upper_value: float,
        middle_value: float,
        feature_layer_type: str,
        flag: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.face_masks.apply_perceptual_diff_onnx(
            swapped_face_resized,
            original_face_resized,
            diff_mask_128,
            lower_thresh,
            placeholder,
            upper_thresh,
            upper_value,
            middle_value,
            feature_layer_type,
            flag,
        )

    @timed("Restore Eyes/Mouth")
    def restore_mouth(
        self,
        img_orig: np.ndarray,
        img_swap: np.ndarray,
        kpss_orig: np.ndarray,
        blend_alpha: float = 0.5,
        feather_radius: int = 10,
        size_factor: float = 0.5,
        radius_factor_x: float = 1.0,
        radius_factor_y: float = 1.0,
        x_offset: int = 0,
        y_offset: int = 0,
    ) -> np.ndarray:
        return self.face_masks.restore_mouth(
            img_orig,
            img_swap,
            kpss_orig,
            blend_alpha,
            feather_radius,
            size_factor,
            radius_factor_x,
            radius_factor_y,
            x_offset,
            y_offset,
        )

    @timed("Restore Eyes/Mouth")
    def restore_eyes(
        self,
        img_orig: np.ndarray,
        img_swap: np.ndarray,
        kpss_orig: np.ndarray,
        blend_alpha: float = 0.5,
        feather_radius: int = 10,
        size_factor: float = 3.5,
        radius_factor_x: float = 1.0,
        radius_factor_y: float = 1.0,
        x_offset: int = 0,
        y_offset: int = 0,
        eye_spacing_offset: int = 0,
    ) -> np.ndarray:
        return self.face_masks.restore_eyes(
            img_orig,
            img_swap,
            kpss_orig,
            blend_alpha,
            feather_radius,
            size_factor,
            radius_factor_x,
            radius_factor_y,
            x_offset,
            y_offset,
            eye_spacing_offset,
        )

    # --- Face Denoiser & Ref-LDM Wrappers ---

    def get_kv_map_for_face(
        self, image: Any, unload_after: bool = True
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        return self.face_denoiser.get_kv_map_for_face(image, unload_after)

    def apply_denoiser_unet(
        self,
        image_cxhxw_uint8: torch.Tensor,
        reference_kv_map: Optional[Dict[str, Dict[str, torch.Tensor]]],
        use_reference_exclusive_path: bool,
        denoiser_mode: str = "Single Step (Fast)",
        denoiser_single_step_t: int = 1,
        denoiser_ddim_steps: int = 20,
        denoiser_cfg_scale: float = 1.0,
        denoiser_ddim_eta: float = 0.0,
        base_seed: int = 220,
        latent_sharpening_strength: float = 0.0,
        enable_color_correction: bool = True,
        color_mask: Optional[torch.Tensor] = None,
        coarse_grain_reduction: float = 0.0,
        micro_grain_strength: float = 0.0,
        limited_cfg_enabled: bool = False,
        cfg_interval_end: float = 0.6,
        blend_dst: Optional[np.ndarray] = None,
        denoiser_full_restore_t_start: int = 900,
        denoiser_schedule: str = "Default",
    ) -> torch.Tensor:
        return self.face_denoiser.apply_denoiser_unet(
            image_cxhxw_uint8=image_cxhxw_uint8,
            reference_kv_map=reference_kv_map,
            use_reference_exclusive_path=use_reference_exclusive_path,
            denoiser_mode=denoiser_mode,
            denoiser_single_step_t=denoiser_single_step_t,
            denoiser_ddim_steps=denoiser_ddim_steps,
            denoiser_cfg_scale=denoiser_cfg_scale,
            denoiser_ddim_eta=denoiser_ddim_eta,
            base_seed=base_seed,
            latent_sharpening_strength=latent_sharpening_strength,
            enable_color_correction=enable_color_correction,
            color_mask=color_mask,
            coarse_grain_reduction=coarse_grain_reduction,
            micro_grain_strength=micro_grain_strength,
            limited_cfg_enabled=limited_cfg_enabled,
            cfg_interval_end=cfg_interval_end,
            blend_dst=blend_dst,
            denoiser_full_restore_t_start=denoiser_full_restore_t_start,
            denoiser_schedule=denoiser_schedule,
        )

    def run_vae_encoder(
        self,
        image_srgb_float_minus1_1_batched: torch.Tensor,
        encoded_latent_direct_vae_out_bchw: torch.Tensor,
    ) -> bool:
        return bool(
            self.face_restorers.run_vae_encoder(
                image_srgb_float_minus1_1_batched, encoded_latent_direct_vae_out_bchw
            )
        )

    def run_ref_ldm_unet(
        self,
        x_noisy_plus_lq_latent: torch.Tensor,
        timesteps_tensor: torch.Tensor,
        is_ref_flag_tensor: torch.Tensor,
        use_reference_exclusive_path_globally_tensor: torch.Tensor,
        kv_tensor_map: Dict | None,
        output_unet_tensor: torch.Tensor,
        *,
        prepared_kv_tensors: Optional[Dict[str, torch.Tensor]] = None,
        io_binding: Any = None,
        prebound_io_binding: Any = None,
        prebound_session: Any = None,
    ) -> bool:
        return bool(
            self.face_restorers.run_ref_ldm_unet(
                x_noisy_plus_lq_latent,
                timesteps_tensor,
                is_ref_flag_tensor,
                use_reference_exclusive_path_globally_tensor,
                kv_tensor_map,
                output_unet_tensor,
                prepared_kv_tensors=prepared_kv_tensors,
                io_binding=io_binding,
                prebound_io_binding=prebound_io_binding,
                prebound_session=prebound_session,
            )
        )

    def run_vae_decoder(
        self,
        latent_for_vae_decoder: torch.Tensor,
        decoded_image_normalized_bchw: torch.Tensor,
    ) -> bool:
        return bool(
            self.face_restorers.run_vae_decoder(
                latent_for_vae_decoder, decoded_image_normalized_bchw
            )
        )

    def ensure_denoiser_models_loaded(self) -> None:
        self.face_denoiser.ensure_denoiser_models_loaded()

    @property
    def denoiser_kv_extraction_lock(self):
        """Exposes the KV extraction lock safely for batch processing."""
        return self.face_denoiser.kv_extraction_lock

    def unload_denoiser_models(self) -> None:
        """Thread-safe unload of denoiser UNet and VAEs."""
        with self.mp.model_lock:
            self.face_denoiser.unload_models()

    def unload_denoiser_kv_extractor(self, force_immediate: bool = False) -> None:
        """Thread-safe unload of the KV extractor (preserves kv_extraction_lock -> model_lock order)."""
        self.face_denoiser.unload_kv_extractor(force_immediate=force_immediate)

    # --- Face Restorer Wrappers ---

    @timed(_restorer_name)
    def apply_facerestorer(
        self,
        swapped_face_upscaled: torch.Tensor,
        restorer_det_type: str,
        restorer_type: str,
        restorer_blend: float,
        fidelity_weight: float,
        detect_score: float,
        target_kps: np.ndarray,
        slot_id: int = 1,
        osdface_timestep: int = 399,
        osdface_latent_strength: float = 1.0,
        redetect_reference: bool = False,
        blend_dst: np.ndarray | None = None,
        cached_redetected_kps: np.ndarray | None = None,
        redetect_attempted: bool = False,
    ) -> torch.Tensor:
        return self.face_restorers.apply_facerestorer(
            swapped_face_upscaled,
            restorer_det_type,
            restorer_type,
            restorer_blend,
            fidelity_weight,
            detect_score,
            target_kps,
            slot_id=slot_id,
            osdface_timestep=osdface_timestep,
            osdface_latent_strength=osdface_latent_strength,
            redetect_reference=redetect_reference,
            blend_dst=blend_dst,
            cached_redetected_kps=cached_redetected_kps,
            redetect_attempted=redetect_attempted,
        )

    @timed("Face Re-Aging")
    def apply_reaging(
        self,
        face_chw_uint8: torch.Tensor,
        source_age: int,
        target_age: int,
    ) -> torch.Tensor:
        return self.face_reaging.apply_reaging(face_chw_uint8, source_age, target_age)

    @timed("Face Detailer")
    def apply_face_detailer(
        self,
        img_chw_uint8: torch.Tensor,
        control: dict[str, Any],
    ) -> torch.Tensor:
        """Small-face magnify-and-restore post-pass (see FaceDetailer)."""
        return self.face_detailer.apply(img_chw_uint8, control)

    @timed("Hair Matting")
    def apply_hair_matting(
        self,
        swap_mask: torch.Tensor,
        target_face_crop: torch.Tensor,
        parameters: dict[str, Any],
        labels_orig: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Adjust the swap composite mask around hair via MODNet (see FaceMattings)."""
        return self.face_mattings.apply_hair_matting(
            swap_mask, target_face_crop, parameters, labels_orig=labels_orig
        )

    def compute_semantic_occlusion_gate(
        self,
        original_face_512: torch.Tensor,
        target_shape: tuple[int, int],
        parameters: dict[str, Any],
        control: dict[str, Any] | None = None,
        labels_orig: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute the [1, H, W] semantic visible-face gate from FaceParser labels."""
        return self.face_masks.compute_semantic_occlusion_gate(
            original_face_512,
            target_shape,
            parameters,
            control=control,
            labels_orig=labels_orig,
            device=device,
            dtype=dtype,
        )

    def apply_semantic_occlusion_gate(
        self,
        swap_mask: torch.Tensor,
        original_face_512: torch.Tensor,
        parameters: dict[str, Any],
        control: dict[str, Any] | None = None,
        labels_orig: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gate ``swap_mask`` with original-frame FaceParser face classes (see FaceMasks)."""
        return self.face_masks.apply_semantic_occlusion_gate(
            swap_mask,
            original_face_512,
            parameters,
            control=control,
            labels_orig=labels_orig,
        )
