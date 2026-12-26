import queue
import gc
import sys
import time
import traceback
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Dict, Any

import numpy
import torch
from PySide6.QtCore import QObject, QTimer

from app.processors.restorer_updater import (
    finish_restorer_update,
    is_restorer_update_pending,
)
from app.processors.workers.frame_worker import FrameWorker
from app.helpers.typing_helper import ControlTypes, FacesParametersTypes
from app.processors.video_utils.recovery_session import exit_on_cuda_error

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


class WorkerPoolManager(QObject):
    """
    Encapsulates all Threading, Queue, and VRAM lifecycle management.

    Responsibilities:
    - Maintains the persistent pool of FrameWorkers for continuous video processing.
    - Manages the single-frame asynchronous worker used for timeline scrubbing.
    - Debounces rapid UI scrubbing requests via QTimer to prevent TensorRT context crashes.
    - Strictly controls VRAM garbage collection (torch.cuda.empty_cache) upon thread termination.
    """

    def __init__(self, main_window: "MainWindow"):
        super().__init__()
        self.main_window = main_window

        # --- Persistent Pool State (Video / Webcam) ---
        # The Queue holds tasks: (frame_num, frame_rgb, params, control, bboxes, kpss_5, kpss, kpss_203)
        self.frame_queue: queue.Queue[
            Optional[
                Tuple[
                    int,
                    numpy.ndarray,
                    FacesParametersTypes,
                    ControlTypes,
                    numpy.ndarray,
                    numpy.ndarray,
                    numpy.ndarray,
                    numpy.ndarray,
                ]
            ]
        ] = queue.Queue()
        self.worker_threads: List[FrameWorker] = []

        # --- VRAM OPTIMIZATION: Shared Stream Pool ---
        # Caps PyTorch memory allocations by sharing streams across workers.
        self.worker_streams: List[torch.cuda.Stream] = []
        self._worker_streams_gpu_id: Optional[int] = None

        # --- Single-Frame State (Scrubbing / Image processing) ---
        self.current_single_frame_worker: Optional[FrameWorker] = None

        # Generation tracking prevents out-of-order frames from updating the UI during fast scrubs
        self.single_frame_request_generation: int = 0
        self.active_single_frame_request_generation: int = 0
        self.fit_on_single_frame_request_generation: Optional[int] = None

        self.pending_single_frame_request: Optional[Dict[str, Any]] = None

        # QTimer for debouncing fast slider movements
        self.single_frame_handoff_timer = QTimer(self)
        self.single_frame_handoff_timer.setInterval(15)
        self.single_frame_handoff_timer.timeout.connect(
            self._try_start_pending_single_frame_worker
        )
        # --- VRAM OPTIMIZATION: Debounced Idle Cleanup ---
        self._single_frame_scrub_count: int = 0
        self._vram_idle_cleanup_timer = QTimer(self)
        self._vram_idle_cleanup_timer.setSingleShot(True)
        self._vram_idle_cleanup_timer.setInterval(300)  # 300ms idle delay
        self._vram_idle_cleanup_timer.timeout.connect(
            self._perform_debounced_vram_cleanup
        )

    @staticmethod
    def _run_cuda_cleanup(operation: Callable[[], None]) -> None:
        try:
            operation()
        except Exception as exc:
            exit_on_cuda_error(exc)
            raise

    def recreate_queue(self, maxsize: int) -> None:
        """
        Safely recreates the frame queue with a new maximum size limit.
        Used to bound RAM usage dynamically based on the number of threads.
        """
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
            self.frame_queue.all_tasks_done.notify_all()
            self.frame_queue.not_full.notify_all()
        self.frame_queue = queue.Queue(maxsize=maxsize)

    def start_persistent_pool(self, num_threads: int) -> None:
        """Starts the persistent FrameWorker pool for continuous processing."""
        print(
            f"[INFO] WorkerPoolManager: Starting {num_threads} persistent worker thread(s)..."
        )
        # Disarm any pending single-frame idle GC timer so it cannot fire mid-playback
        # and call bare torch.cuda.empty_cache() concurrently with active GPU workers.
        idle_timer = getattr(self, "_vram_idle_cleanup_timer", None)
        if idle_timer is not None:
            idle_timer.stop()
        self._single_frame_scrub_count = 0
        # N-H33: Preserve any still-alive workers from a previous join timeout in
        # _retiring_worker_threads instead of overwriting worker_threads and orphaning them.
        retiring = getattr(self, "_retiring_worker_threads", None)
        if retiring is None:
            retiring = []
            self._retiring_worker_threads = retiring
        for old_t in list(getattr(self, "worker_threads", []) or []):
            if old_t.is_alive() and old_t not in retiring:
                retiring.append(old_t)
        self._retiring_worker_threads = [t for t in retiring if t.is_alive()]
        self.worker_threads = []
        streamcount: int = int(self.main_window.control.get("nStreamSlider", 1))

        # --- Stream Pool Initialization (Reuse persistent streams to avoid allocator fragmentation) ---
        mp = getattr(self.main_window, "models_processor", None)
        # Ensure optional AdaFace likeness models never remain resident during playback/recording.
        if mp is not None:
            from app.processors.face_likeness import unload_all_adaface_models

            unload_all_adaface_models(mp)
        pause_likeness = getattr(
            self.main_window, "set_face_likeness_playback_paused", None
        )
        if callable(pause_likeness):
            pause_likeness(True)
        device_type = getattr(mp, "device_type", "cuda")
        gpu_id = getattr(mp, "gpu_id", 0)
        if device_type == "cuda" and torch.cuda.is_available():
            # Recreate streams if the target GPU device changed (M-17).
            if self.worker_streams and getattr(
                self, "_worker_streams_gpu_id", None
            ) not in (None, gpu_id):
                self.worker_streams.clear()
            self._worker_streams_gpu_id = gpu_id

            # Streams are shared round-robin across workers. Fewer streams means less
            # VRAM (each stream carries its own allocator pool) but more cross-worker
            # waiting, because a stream sync waits on every worker sharing that stream.
            #
            # The default of 1 matches the pre-pool behaviour, where all workers ran on
            # PyTorch's single global default stream. Raising it trades VRAM for less
            # sync contention; a heavy 1080p workspace already reaches ~15 GB at 3
            # streams, and high-resolution or VR work is far hungrier, so this is
            # deliberately left to the user rather than scaled with thread count.
            #
            # Clamp to >= 1: min(num_threads, 0) would leave the pool empty, and the
            # failsafe in FrameWorker.__init__ would then give every worker its own
            # stream — the exact opposite of what a "0 streams" setting implies.
            num_streams = max(1, min(num_threads, streamcount))
            if len(self.worker_streams) < num_streams:
                self.worker_streams.extend(
                    torch.cuda.Stream(device=gpu_id)
                    for _ in range(num_streams - len(self.worker_streams))
                )
            elif len(self.worker_streams) > num_streams:
                del self.worker_streams[num_streams:]
            print(
                f"[INFO] WorkerPoolManager: Using {num_streams} shared CUDA stream(s) "
                f"across {num_threads} worker(s)."
            )
        else:
            if self.worker_streams:
                self.worker_streams.clear()
            self._worker_streams_gpu_id = None

        for i in range(num_threads):
            # Distribute the streams evenly across the threads using modulo math.
            # E.g., Thread 0->Stream 0, Thread 1->Stream 1, Thread 3->Stream 0.
            assigned_stream = None
            if self.worker_streams:
                assigned_stream = self.worker_streams[i % len(self.worker_streams)]

            worker = FrameWorker(
                frame_queue=self.frame_queue,
                main_window=self.main_window,
                worker_id=i,
                worker_stream=assigned_stream,  # Inject the stream into the worker
            )
            worker.start()
            self.worker_threads.append(worker)

    def has_live_workers(self) -> bool:
        """Return True if any active OR retiring pool worker thread is still alive."""
        active = getattr(self, "worker_threads", None) or []
        retiring = getattr(self, "_retiring_worker_threads", None) or []
        return any(getattr(t, "is_alive", lambda: False)() for t in active) or any(
            getattr(t, "is_alive", lambda: False)() for t in retiring
        )

    def _join_retiring_workers(self, timeout_each: float = 0.5) -> None:
        retiring = getattr(self, "_retiring_worker_threads", None)
        if not retiring:
            return
        remaining_retiring = []
        for rt in retiring:
            if rt.is_alive():
                try:
                    rt.join(timeout=timeout_each)
                except Exception:
                    pass
            if rt.is_alive():
                remaining_retiring.append(rt)
        self._retiring_worker_threads = remaining_retiring

    def join_and_clear_threads(self, clear_module_caches: bool = True) -> None:
        """
        Stops and waits for all pool worker threads to finish.
        Sends poison pills to wake blocked workers and enforces strict VRAM cleanup.

        Args:
            clear_module_caches: If True, clears module-level VR and tensor caches. Set to
                                 False during mid-job pool restarts to keep caches warm.
        """
        active_threads: List[FrameWorker] = list(self.worker_threads)
        self._join_retiring_workers(timeout_each=0.5)

        if not active_threads:
            if clear_module_caches and not self.has_live_workers():
                self._clear_module_vram_caches()
                fw = getattr(self.main_window, "function_worker", None)
                if fw is not None and hasattr(fw, "request_ort_arena_shrink"):
                    fw.request_ort_arena_shrink()
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    self._run_cuda_cleanup(torch.cuda.empty_cache)
            return

        print(
            f"[INFO] WorkerPoolManager: Signaling {len(active_threads)} active worker(s) to stop..."
        )

        # 1. Set stop event for all workers in the pool
        for thread in active_threads:
            if hasattr(thread, "stop_event") and not thread.stop_event.is_set():
                try:
                    thread.stop_event.set()
                except Exception as e:
                    print(
                        f"[WARN] Error setting stop_event on thread {thread.name}: {e}"
                    )

        # 2. Wake up any workers blocked on queue.get() by sending a "poison pill" (None).
        # Clear the queue first so pills are never lost when the queue is full, and reset
        # unfinished_tasks + notify producers cleanly (N-H32).
        if hasattr(self.frame_queue, "mutex"):
            with self.frame_queue.mutex:
                if hasattr(self.frame_queue, "queue"):
                    self.frame_queue.queue.clear()
                if hasattr(self.frame_queue, "unfinished_tasks"):
                    self.frame_queue.unfinished_tasks = 0
                if hasattr(self.frame_queue, "not_full"):
                    self.frame_queue.not_full.notify_all()
                if hasattr(self.frame_queue, "all_tasks_done"):
                    self.frame_queue.all_tasks_done.notify_all()

        pills_deadline = time.monotonic() + 2.0
        for _ in active_threads:
            if time.monotonic() >= pills_deadline:
                break
            while True:
                if not any(t.is_alive() for t in active_threads):
                    break
                try:
                    self.frame_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if time.monotonic() >= pills_deadline:
                        break
                    continue
                except Exception as e:
                    print(f"[WARN] Error putting poison pill in queue: {e}")
                    break

        # 3. Join all threads safely using a shared deadline so heavy frames can finish
        # cleanly without being orphaned, while still bounding shutdown wait time.
        join_deadline = time.monotonic() + 10.0
        still_alive: List[FrameWorker] = []
        for thread in active_threads:
            try:
                if thread.is_alive():
                    remaining = max(0.2, join_deadline - time.monotonic())
                    thread.join(timeout=remaining)
                    if thread.is_alive():
                        print(f"[WARN] Thread {thread.name} did not join gracefully.")
                        still_alive.append(thread)
                        tid = getattr(thread, "ident", None)
                        if tid is not None:
                            try:
                                frame = sys._current_frames().get(tid)
                                if frame is not None:
                                    stack_txt = "".join(traceback.format_stack(frame))
                                    print(
                                        f"[WARN] Stack trace for stuck {thread.name}:\n{stack_txt}"
                                    )
                            except Exception:
                                pass
            except Exception as e:
                print(f"[WARN] Error joining thread {thread.name}: {e}")

        # 4. Keep any unjoined workers tracked (including previously retiring ones)
        # so subsequent joins can still wait on them, and keep worker_streams persistent.
        self._join_retiring_workers(timeout_each=0.5)
        self.worker_threads = still_alive
        any_live = self.has_live_workers()

        # 5. Release module-level VR and pipeline tensor caches BEFORE running allocator cleanup
        if clear_module_caches and not any_live:
            self._clear_module_vram_caches()
            # The ORT arenas keep what these workers used: release it on the next runs.
            fw = getattr(self.main_window, "function_worker", None)
            if fw is not None and hasattr(fw, "request_ort_arena_shrink"):
                fw.request_ort_arena_shrink()

        # 6. Strict VRAM Garbage Collection
        # Synchronize streams and empty_cache ONLY when all workers (active + retiring)
        # exited cleanly: calling torch.cuda.empty_cache() (cudaFree) while live/wedged
        # workers still own GPU streams forces an implicit device-wide CUDA sync on the
        # GUI thread and hangs the UI.
        mp = getattr(self.main_window, "models_processor", None)
        gpu_id = getattr(mp, "gpu_id", 0)
        if not any_live:
            if (
                getattr(mp, "device_type", "cuda") == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                for stream in self.worker_streams:
                    try:
                        stream.synchronize()
                    except Exception as e:
                        exit_on_cuda_error(e)
                self._run_cuda_cleanup(lambda: torch.cuda.synchronize(gpu_id))

            gc.collect()
            # PROTECTED: Only empty cache if CUDA is already awake.
            # Calling empty_cache() on an asleep GPU forces a 2GB context initialization.
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                self._run_cuda_cleanup(torch.cuda.empty_cache)

    def _clear_module_vram_caches(self) -> None:
        """Purges all module-level LRU tensor caches and external VR reprojection tables."""
        try:
            from app.processors.external.Equirec2Perspec_vr import clear_persp_cache

            clear_persp_cache()
        except Exception:
            pass

        try:
            from app.processors.external.Perspec2Equirec_vr import clear_p2e_caches

            clear_p2e_caches()
        except Exception:
            pass

        try:
            from app.processors.utils import platform_support

            device_type: str = str(
                getattr(self.main_window.models_processor, "device_type", "cuda")
            )
            platform_support.clear_all_vram_caches(device_type)
        except Exception as e:
            exit_on_cuda_error(e)
            print(f"[WARN] WorkerPoolManager: Error clearing module VRAM caches: {e}")

    def _trigger_smart_single_frame_gc(self) -> None:
        """
        Manages VRAM cleanup during timeline scrubbing without causing frame stutter.

        - During active slider dragging: Postpones GC/empty_cache until scrubbing pauses for 300ms.
        - Safety Valve: If continuous dragging exceeds 25 frames without a pause, triggers a cleanup
          pass to prevent Out-Of-Memory (OOM) accumulation.
        """
        self._single_frame_scrub_count += 1

        # Safety Valve: Force cleanup every 25 continuous scrubs if the user doesn't pause
        if self._single_frame_scrub_count >= 25:
            self._perform_debounced_vram_cleanup()
        else:
            # Debounce: Restart the 300ms idle timer
            self._vram_idle_cleanup_timer.start(300)

    def _perform_debounced_vram_cleanup(self) -> None:
        """Executes full Python garbage collection and flushes the PyTorch CUDA memory cache."""
        self._vram_idle_cleanup_timer.stop()
        self._single_frame_scrub_count = 0

        # Never run CUDA cache reclamation while playback, recording, or workers are active.
        vp = getattr(self.main_window, "video_processor", None)
        if vp is not None and (
            getattr(vp, "processing", False)
            or getattr(vp, "recording", False)
            or getattr(vp, "is_processing_segments", False)
            or getattr(vp, "_finalizing_depth", 0) > 0
        ):
            return

        active_pool = getattr(self, "worker_threads", None) or []
        if any(getattr(t, "is_alive", lambda: False)() for t in active_pool):
            return

        sf_worker = getattr(self, "current_single_frame_worker", None)
        if sf_worker is not None and getattr(sf_worker, "is_alive", lambda: False)():
            return

        fw = getattr(self.main_window, "function_worker", None)
        safe_empty = (
            getattr(fw, "safe_empty_cuda_cache", None) if fw is not None else None
        )
        if callable(safe_empty):
            safe_empty(run_gc=True)
            return

        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            self._run_cuda_cleanup(torch.cuda.empty_cache)

    def _launch_async_single_frame_worker(
        self, frame_number: int, frame: numpy.ndarray, generation: int
    ) -> FrameWorker:
        """Launches a one-shot worker explicitly for UI single-frame processing."""
        worker = FrameWorker(
            frame=frame,
            main_window=self.main_window,
            frame_number=frame_number,
            frame_queue=None,
            is_single_frame=True,
            worker_id=-1,
        )
        worker.preview_generation = generation
        self.current_single_frame_worker = worker
        worker.start()
        return worker

    def _try_start_pending_single_frame_worker(self) -> None:
        """Timer callback: Launches the pending frame if the previous worker has finished."""
        vp = getattr(self.main_window, "video_processor", None)
        if vp is not None and (
            getattr(vp, "processing", False)
            or getattr(vp, "recording", False)
            or getattr(vp, "is_processing_segments", False)
            or getattr(vp, "_finalizing_depth", 0) > 0
        ):
            self.pending_single_frame_request = None
            self.single_frame_handoff_timer.stop()
            return

        if self.pending_single_frame_request is None:
            self.single_frame_handoff_timer.stop()
            return

        current_worker = self.current_single_frame_worker
        if current_worker is not None and current_worker.is_alive():
            return  # Still busy, wait for the next timer tick
        if is_restorer_update_pending(self.main_window):
            self.single_frame_handoff_timer.setInterval(15)
            return  # The old restorer is still in VRAM

        request = self.pending_single_frame_request
        self.pending_single_frame_request = None
        self.single_frame_handoff_timer.stop()

        # Explicitly release references on the finished worker instance before dropping it
        if current_worker is not None:
            current_worker.frame = None
            current_worker.parameters = {}

        self.current_single_frame_worker = None

        # Smart VRAM Management: Replace heavy synchronous GC with debounced idle cleanup
        self._trigger_smart_single_frame_gc()

        started = request.get("image_queued_at")
        if started is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"[TIMING] target_image.preview_queue ms={elapsed_ms:.1f}")
        self._launch_async_single_frame_worker(
            request["frame_number"],
            request["frame"],
            request["generation"],
        )

    def cancel_single_frame_preview_state(
        self, wait: bool = True, *, schedule_gc: bool = True
    ) -> None:
        """Immediately aborts any active or pending UI single-frame scrubs."""
        self.single_frame_request_generation += 1
        self.active_single_frame_request_generation = (
            self.single_frame_request_generation
        )
        self.pending_single_frame_request = None
        self.single_frame_handoff_timer.stop()
        self.fit_on_single_frame_request_generation = None
        if not schedule_gc:
            idle_timer = getattr(self, "_vram_idle_cleanup_timer", None)
            if idle_timer is not None:
                idle_timer.stop()
            self._single_frame_scrub_count = 0

        worker = self.current_single_frame_worker
        if worker is not None:
            if worker.is_alive():
                worker.stop_event.set()
                if not wait:
                    # Let the worker finish asynchronously; _try_start_pending_single_frame_worker
                    # or a subsequent blocking cancel will clean it up once is_alive() is False.
                    if schedule_gc:
                        self._trigger_smart_single_frame_gc()
                    return
                worker.join(timeout=2.0)
                if worker.is_alive():
                    print("[WARN] Single-frame preview worker did not join gracefully.")
                    return
            # Explicitly wipe heavy references to allow fast Python ref-count deletion
            worker.frame = None
            worker.parameters = {}

        self.current_single_frame_worker = None

        # Smart VRAM Management: Replace heavy synchronous GC with debounced idle cleanup
        if schedule_gc:
            self._trigger_smart_single_frame_gc()

    def start_single_frame_worker(
        self,
        frame_number: int,
        frame: numpy.ndarray,
        is_single_frame: bool = False,
        synchronous: bool = False,
        fit_on_complete: bool = False,
        *,
        debounce: bool = True,
    ) -> Optional[FrameWorker]:
        """
        Manages the execution of a single frame outside the main video pool.
        Crucial for thread safety during fast UI scrubbing (debouncing).
        """
        # Stop any previous single-frame worker before starting a new one to prevent
        # concurrent TensorRT inference crashes.
        prev = self.current_single_frame_worker

        if synchronous:
            self.pending_single_frame_request = None
            self.single_frame_handoff_timer.stop()
            # N-H33: Bound GUI-thread join and advance generation so stale async signals
            # from `prev` can never overwrite the synchronous frame result.
            self.single_frame_request_generation += 1
            sync_gen = self.single_frame_request_generation
            self.active_single_frame_request_generation = sync_gen
            if prev is not None and prev.is_alive():
                prev.stop_event.set()
                prev.join(timeout=2.0)
                if prev.is_alive():
                    print(
                        "[WARN] Previous single-frame preview worker did not exit within 2.0s before sync frame."
                    )
            self.current_single_frame_worker = None
            finish_restorer_update(self.main_window)

            worker = FrameWorker(
                frame=frame,
                main_window=self.main_window,
                frame_number=frame_number,
                frame_queue=None,
                is_single_frame=is_single_frame,
                worker_id=-1,
            )

            self.fit_on_single_frame_request_generation = (
                sync_gen if fit_on_complete else None
            )
            worker.preview_generation = sync_gen
            worker.run()  # Blocking execution
            return worker

        else:
            # Asynchronous Execution (Debounced)
            self.single_frame_request_generation += 1
            self.active_single_frame_request_generation = (
                self.single_frame_request_generation
            )

            self.fit_on_single_frame_request_generation = (
                self.single_frame_request_generation if fit_on_complete else None
            )

            request = {
                "frame_number": frame_number,
                "frame": frame,
                "generation": self.single_frame_request_generation,
            }

            if prev is not None and prev.is_alive():
                prev.stop_event.set()

            if (
                getattr(
                    getattr(self.main_window, "video_processor", None),
                    "_target_image_timing_started_at",
                    None,
                )
                is not None
            ):
                request["image_queued_at"] = time.perf_counter()
            self.pending_single_frame_request = request

            if not debounce:
                # A new source image should start as soon as the previous worker exits.
                self._try_start_pending_single_frame_worker()
                if self.pending_single_frame_request is not None:
                    self.single_frame_handoff_timer.start(15)
                return prev

            # Dynamically fetch user-defined delay
            frameworker_delay = max(
                int(
                    self.main_window.control.get("FrameWorkerDelayDecimalSlider", 0.3)
                    * 1000
                ),
                15,
            )
            self.single_frame_handoff_timer.setInterval(frameworker_delay)
            self.single_frame_handoff_timer.start()

            return prev
