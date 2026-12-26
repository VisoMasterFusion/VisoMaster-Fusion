import traceback
import threading
import queue
import copy
import contextlib
import gc
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import torch
from skimage import transform as trans

from torchvision.transforms import v2
import torchvision

import numpy as np

from app.processors.utils import faceutil
from app.processors.utils import platform_support

from app.helpers.miscellaneous import (
    ParametersDict,
    assign_faces_to_targets,
    find_best_target_match,
    get_scaling_transforms,
)
from app.processors.video_utils.sequential_detector import FrameDetections
from app.processors.workers.frame_worker_vr import VRProcessor
from app.processors.workers.frame_worker_standard import StandardProcessor
from app.processors.workers.frame_worker_pipeline import PipelineProcessor
from app.helpers.typing_helper import ParametersTypes

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

torchvision.disable_beta_transforms_warning()


class FrameWorker(threading.Thread):
    """
    Worker thread responsible for processing a single video frame or image.
    Can operate in two modes:
    1. Pool Worker: Persistently runs, fetching tasks from a queue.
    2. Single Frame Worker: Runs once for a specific frame (e.g., UI preview).

    Handles the entire pipeline: Detection -> Swapping -> Enhancement -> Post-processing.
    """

    # FW-QUAL-10: frozenset of GhostFace model names for cleaner membership tests
    GHOSTFACE_MODELS: frozenset[str] = frozenset(
        {"GhostFace-v1", "GhostFace-v2", "GhostFace-v3"}
    )
    # Swappers that use the centered symmetric 0.8877x crop template (matching
    # InStyleSwapper256's native framing, FFHQ restorer eye scale, and full chin
    # coverage inside the default 10% border mask). SimSwap512 stays on canonical
    # 1.00x arcface128.
    INSWAPPER_TEMPLATE_MODELS: frozenset[str] = frozenset(
        {
            "Inswapper128",
            "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C",
            "DeepFaceLive (DFM)",
        }
    )

    # Q-IMP-01: interpolation mode constants for face alignment
    _BICUBIC_INTERP: str = "bicubic"
    _BILINEAR_INTERP: str = "bilinear"

    # Q-IMP-04: minimum face bounding-box side length (pixels) to process
    _MIN_FACE_PIXELS: int = 20
    preview_generation: int

    def __init__(
        self,
        main_window: "MainWindow",
        # Pool worker args (frame_queue is a task queue)
        frame_queue: queue.Queue | None = None,
        worker_id: int = -1,
        worker_stream: torch.cuda.Stream | None = None,
        # Single-frame worker args
        frame: np.ndarray | torch.Tensor | None = None,
        frame_number: int = -1,
        is_single_frame: bool = False,
    ) -> None:
        """
        Initialises a FrameWorker thread.

        The worker operates in one of two modes:
          - **Pool mode** (frame_queue is not None, worker_id >= 0): runs continuously,
            pulling (frame_number, frame, params, control) tasks from the shared queue.
          - **Single-frame mode** (frame_queue is None): processes one frame supplied at
            construction time and then exits.

        Args:
            main_window:    Application MainWindow — provides access to models, parameters,
                            target faces, and control settings.
            frame_queue:    Shared task queue for pool-mode workers; ``None`` in single-frame mode.
            worker_id:      Integer identifier used to name the thread; ``-1`` in single-frame mode.
            worker_stream:  Explicitly injected CUDA stream for VRAM pooling and task scheduling.
            frame:          Pre-read frame (RGB ndarray) for single-frame mode; ``None`` in pool mode.
            frame_number:   Frame index corresponding to *frame*; ``-1`` in pool mode.
            is_single_frame: ``True`` when this is a one-shot single-frame worker.
        """
        super().__init__()
        # This event will be used to signal the thread to stop
        self.stop_event = threading.Event()

        # Instantiate the decoupled VR Processor
        self.vr_processor = VRProcessor(self)

        # Instantiate the decoupled Standard Processor
        self.standard_processor = StandardProcessor(self)

        # Instantiate the decoupled Pipeline Processor (Swap_Core)
        self.pipeline_processor = PipelineProcessor(self)

        # Scaling transforms (initialized in set_scaling_transforms)
        self.t512: v2.Resize | None = None
        self.t384: v2.Resize | None = None
        self.t256: v2.Resize | None = None
        self.t128: v2.Resize | None = None
        self.interpolation_get_cropped_face_kps: v2.InterpolationMode | None = None
        self.interpolation_original_face_128_384: v2.InterpolationMode | None = None
        self.interpolation_original_face_512: v2.InterpolationMode | None = None
        self.interpolation_Untransform: v2.InterpolationMode | None = None
        self.interpolation_scaleback: v2.InterpolationMode | None = None
        self.t256_face: v2.Resize | None = None
        self.interpolation_expression_faceeditor_back: v2.InterpolationMode | None = (
            None
        )
        self.interpolation_block_shift: v2.InterpolationMode | None = None

        # FW-PERF-5: promote frequently-used inline Resize objects to instance
        # attributes so they are not reconstructed on every swap_core call
        self.t512_mask: v2.Resize | None = None
        self.t128_mask: v2.Resize | None = None
        self.t256_near: v2.Resize | None = None

        # FW-MEM-02: resize-object cache — bounded LRU to avoid accumulating
        # v2.Resize instances for every unique (H, W, interp) combination seen
        # across variable-resolution inputs.
        self._resize_cache: OrderedDict[tuple, v2.Resize] = OrderedDict()
        self._RESIZE_CACHE_MAX: int = 16

        # --- Architecture References ---
        self.main_window = main_window
        self.models_processor = main_window.models_processor
        self.video_processor = main_window.video_processor
        self.function_worker = main_window.function_worker

        # Mode-specific args
        self.frame_queue = frame_queue  # This is now the TASK queue
        self.worker_id = worker_id

        # Single-frame data
        self.frame = frame  # Will be None in pool mode until a task is dequeued
        self.frame_number = (
            frame_number  # Will be -1 in pool mode until a task is dequeued
        )
        self.is_single_frame = is_single_frame
        self.preview_generation = 0
        self._likeness_samples: list[Any] = []
        self._likeness_seen_face_ids: set[str] = set()

        # Determine mode & Thread Name
        self.is_pool_worker = (frame_queue is not None) and (worker_id != -1)

        if self.is_pool_worker:
            self.name = f"FrameWorker-Pool-{worker_id}"
        else:
            self.name = f"FrameWorker-Single-{frame_number}"

        self.parameters: dict[
            str, ParametersTypes
        ] = {}  # Will be populated from main_window.parameters or task

        self.last_processed_frame_number: int = -1
        self.last_detected_faces: list[dict[str, Any]] = []

        self.is_view_face_compare: bool = False
        self.is_view_face_mask: bool = False
        self.lock = threading.Lock()
        self._tracker_lock = threading.Lock()  # BT-06: guard self.tracker access

        # FW-ROBUST-05: initialize feeder state dict so worker-thread reads never see NameError
        self.local_control_state_from_feeder: dict[str, Any] = {}
        self.precomputed_embeddings: tuple[str, list[np.ndarray | None]] | None = None
        self.precomputed_face_metadata: list[dict[str, Any]] | None = None
        self.precomputed_head_bboxes: np.ndarray | None = None
        self.precomputed_all_bboxes: np.ndarray | None = None
        self.precomputed_all_kpss_5: np.ndarray | None = None
        self._single_frame_ui_snapshot: dict[str, bool] = {}
        if not self.is_pool_worker:
            try:
                self._single_frame_ui_snapshot = {
                    "swap_enabled": bool(main_window.swapfacesButton.isChecked()),
                    "edit_enabled": bool(main_window.editFacesButton.isChecked()),
                    "is_view_face_compare": bool(
                        main_window.faceCompareCheckBox.isChecked()
                    ),
                    "is_view_face_mask": bool(main_window.faceMaskCheckBox.isChecked()),
                }
            except Exception:
                self._single_frame_ui_snapshot = {}

        # Dirty-check cache for set_scaling_transforms (FW-PERF-07)
        self._last_scaling_control: dict[str, Any] | None = None

        # Precalculater bboxes and kps from the video_processor in chronological order
        self.precomputed_bboxes: list[np.ndarray] | None = None
        self.precomputed_kpss_5: list[np.ndarray] | None = None
        self.precomputed_kpss: list[np.ndarray] | None = None
        self.precomputed_kpss_203: list[np.ndarray] | None = None

        # --- ISOLATED CUDA STREAM (VRAM OPTIMIZED) ---
        # The WorkerPoolManager now explicitly passes the shared stream
        self.worker_stream = worker_stream

        if (
            getattr(self.models_processor, "device_type", "cuda") == "cuda"
            and torch.cuda.is_available()
            and self.is_pool_worker
            and self.worker_stream is None
        ):
            # Failsafe fallback just in case the orchestrator failed to pass one
            self.worker_stream = torch.cuda.Stream(
                device=getattr(self.models_processor, "gpu_id", 0)
            )

    def set_scaling_transforms(self, control_params: dict[str, Any]) -> None:
        """Initializes the torchvision transforms based on user interpolation settings."""
        (
            self.t512,
            self.t384,
            self.t256,
            self.t128,
            self.interpolation_get_cropped_face_kps,
            self.interpolation_original_face_128_384,
            self.interpolation_original_face_512,
            self.interpolation_Untransform,
            self.interpolation_scaleback,
            self.t256_face,
            self.interpolation_expression_faceeditor_back,
            self.interpolation_block_shift,
        ) = get_scaling_transforms(control_params)

        # Pass relevant transforms to FrameEdits helper via the thread-safe facade
        self.function_worker.set_frame_edits_transforms(
            self.t256_face, self.interpolation_expression_faceeditor_back
        )

        # FW-PERF-5: initialize promoted inline transforms once here
        # Removed antialias=True from mask transforms to prevent ringing artifacts
        # and sub-pixel haloing when multiplied against the swapped face.
        self.t512_mask = v2.Resize(
            (512, 512), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
        )
        self.t128_mask = v2.Resize(
            (128, 128), interpolation=v2.InterpolationMode.BILINEAR, antialias=False
        )
        self.t256_near = v2.Resize(
            (256, 256), interpolation=v2.InterpolationMode.NEAREST, antialias=False
        )

    def swap_core(self, *args, **kwargs):
        """Delegates heavy rendering inference to the PipelineProcessor."""
        return self.pipeline_processor.swap_core(*args, **kwargs)

    def _apply_auto_mouth(self, *args, **kwargs):
        """Delegates mouth occlusion analysis to the PipelineProcessor."""
        return self.pipeline_processor._apply_auto_mouth(*args, **kwargs)

    def get_border_mask(self, *args, **kwargs):
        """Delegates border mask generation to the PipelineProcessor."""
        return self.pipeline_processor.get_border_mask(*args, **kwargs)

    def run(self) -> None:
        """
        Main thread execution loop.
        - In Pool Mode: Loops, gets tasks from self.frame_queue, calls process_and_emit_task().
        - In Single-Frame Mode: Calls process_and_emit_task() just once.
        """
        mp = getattr(self, "models_processor", None)
        gpu_id = getattr(mp, "gpu_id", 0)
        if getattr(mp, "device_type", "cuda") == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.set_device(gpu_id)
            except Exception:
                pass
        if self.is_pool_worker:
            # --- Pool Worker Mode ---

            # FW-MYPY-FIX: Assert the queue exists for static typing and runtime safety.
            # If the worker is a pool worker, the orchestrator MUST provide a queue.
            assert self.frame_queue is not None, (
                "Pool worker initialized without a frame_queue."
            )

            # VRAM check throttling state
            vram_check_counter: int = 0

            while not self.stop_event.is_set():
                task = None  # Ensure task is defined for 'finally'
                # True once get() returned an item (a task OR the poison pill): every
                # item taken from the queue must be matched by exactly one task_done().
                got_item = False
                try:
                    # Block until a task is available or a poison pill is received
                    # Use a timeout to periodically check the stop_event
                    task = self.frame_queue.get(timeout=1.0)
                    got_item = True

                    if task is None:
                        # Poison pill received: Exit the loop
                        print(f"[INFO] {self.name} received poison pill. Exiting.")
                        break  # 'finally' will call task_done()

                    if self.stop_event.is_set():
                        # Stopped while waiting, discard task
                        break  # 'finally' will call task_done()

                    # Unpack the task: supports typed 5-element FrameDetections bundle
                    # as well as legacy 8-, 9-, and 10-element tuples.
                    if len(task) == 5:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            detections_bundle,
                        ) = task
                        if isinstance(detections_bundle, FrameDetections):
                            self.precomputed_bboxes = detections_bundle.bboxes
                            self.precomputed_kpss_5 = detections_bundle.kpss_5
                            self.precomputed_kpss = detections_bundle.kpss
                            self.precomputed_kpss_203 = detections_bundle.kpss_203
                            self.precomputed_embeddings = detections_bundle.embeddings
                            self.precomputed_face_metadata = (
                                detections_bundle.face_metadata
                            )
                            self.precomputed_head_bboxes = detections_bundle.head_bboxes
                            self.precomputed_all_bboxes = (
                                detections_bundle.all_detected_bboxes
                            )
                            self.precomputed_all_kpss_5 = (
                                detections_bundle.all_detected_kpss_5
                            )
                        else:
                            self.precomputed_bboxes = None
                            self.precomputed_kpss_5 = None
                            self.precomputed_kpss = None
                            self.precomputed_kpss_203 = None
                            self.precomputed_embeddings = None
                            self.precomputed_face_metadata = None
                            self.precomputed_head_bboxes = None
                            self.precomputed_all_bboxes = None
                            self.precomputed_all_kpss_5 = None
                    elif len(task) >= 10:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            self.precomputed_kpss_203,
                            self.precomputed_embeddings,
                            self.precomputed_face_metadata,
                        ) = task[:10]
                        self.precomputed_head_bboxes = None
                        self.precomputed_all_bboxes = None
                        self.precomputed_all_kpss_5 = None
                    elif len(task) >= 9:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            self.precomputed_kpss_203,
                            self.precomputed_embeddings,
                        ) = task[:9]
                        self.precomputed_face_metadata = None
                        self.precomputed_head_bboxes = None
                        self.precomputed_all_bboxes = None
                        self.precomputed_all_kpss_5 = None
                    else:
                        (
                            self.frame_number,
                            self.frame,
                            local_params_from_feeder,
                            local_control_from_feeder,
                            self.precomputed_bboxes,
                            self.precomputed_kpss_5,
                            self.precomputed_kpss,
                            self.precomputed_kpss_203,
                        ) = task
                        self.precomputed_embeddings = None
                        self.precomputed_face_metadata = None
                        self.precomputed_head_bboxes = None
                        self.precomputed_all_bboxes = None
                        self.precomputed_all_kpss_5 = None

                    # Store them locally in the worker
                    self.parameters = local_params_from_feeder
                    self.local_control_state_from_feeder = local_control_from_feeder

                    # --- Prevent Unified Memory Thrashing (VRAM Paging) ---
                    # Throttled VRAM Probe: Query driver every 8th frame per worker.
                    vram_check_counter += 1
                    should_check_vram: bool = vram_check_counter % 8 == 0

                    if (
                        should_check_vram
                        and getattr(mp, "device_type", "cuda") == "cuda"
                        and torch.cuda.is_available()
                        and torch.cuda.is_initialized()
                    ):
                        device_id = gpu_id
                        free_vram_os, total_vram = torch.cuda.mem_get_info(device_id)

                        # CACHING ALLOCATOR TRAP: OS reports VRAM as "used" even if PyTorch is just
                        # caching it for reuse. We MUST add PyTorch's cached memory back to the true free count.
                        pytorch_cached_free = torch.cuda.memory_reserved(
                            device_id
                        ) - torch.cuda.memory_allocated(device_id)
                        actual_free_vram = free_vram_os + max(0, pytorch_cached_free)

                        # Dynamic operational headroom: 3% of total VRAM or at least 384 MB
                        min_required_vram: int = max(int(total_vram * 0.03), 402653184)

                        if actual_free_vram < min_required_vram:
                            fw = getattr(self, "function_worker", None)
                            if fw is not None and callable(
                                getattr(fw, "request_low_vram_purge", None)
                            ):
                                did_purge, actual_free_vram = fw.request_low_vram_purge(
                                    device_id, min_required_vram
                                )
                            else:
                                did_purge = True
                                gc.collect()
                                if (
                                    torch.cuda.is_available()
                                    and torch.cuda.is_initialized()
                                ):
                                    torch.cuda.empty_cache()
                                if fw is not None and hasattr(
                                    fw, "request_ort_arena_shrink"
                                ):
                                    fw.request_ort_arena_shrink()
                                free_vram_os, _ = torch.cuda.mem_get_info(device_id)
                                pytorch_cached_free = torch.cuda.memory_reserved(
                                    device_id
                                ) - torch.cuda.memory_allocated(device_id)
                                actual_free_vram = free_vram_os + max(
                                    0, pytorch_cached_free
                                )

                            if did_purge and actual_free_vram < min_required_vram:
                                print(
                                    f"[WARN] {self.name}: Free VRAM low after active purge "
                                    f"({actual_free_vram / (1024**2):.1f} MB free, "
                                    f"threshold: {min_required_vram / (1024**2):.1f} MB). "
                                    f"Proceeding without blocking pipeline."
                                )

                    if not self.stop_event.is_set():
                        # Process the frame
                        self.process_and_emit_task()

                except queue.Empty:
                    # Timeout occurred, just loop again to check stop_event
                    continue
                except Exception as e:
                    # An error happened *during* processing
                    print(
                        f"[ERROR] Error in {self.name} (frame {self.frame_number}): {e}"
                    )
                    traceback.print_exc()

                finally:
                    # This block executes *no matter what* (success, exception, or break).
                    # The poison pill (None) counts too: skipping it left unfinished_tasks
                    # at the number of workers, so the recording tail-drain waited for
                    # TAIL_PENDING_STALL_TIMEOUT_SEC (8 s) before forcing finalization.
                    if got_item and self.frame_queue is not None:
                        try:
                            self.frame_queue.task_done()
                        except ValueError:
                            # Safe to ignore if queue was cleared externally
                            pass
                    # --- FIX RAM LEAK: Clear heavy objects while thread sleeps ---
                    self.frame = None
                    self.precomputed_bboxes = None
                    self.precomputed_kpss_5 = None
                    self.precomputed_kpss = None
                    self.precomputed_kpss_203 = None
                    self.precomputed_embeddings = None
                    self.precomputed_face_metadata = None
                    self.precomputed_head_bboxes = None
                    self.precomputed_all_bboxes = None
                    self.precomputed_all_kpss_5 = None
                    self.parameters = {}
                    self.local_control_state_from_feeder = {}
                    task = None

            # --- Break Circular References & Clear Caches ---
            self._cleanup_worker_caches()

        else:
            # --- Single-Frame Mode ---
            if self.stop_event.is_set():
                print(f"[WARN] {self.name} cancelled before start.")
                self._cleanup_worker_caches()
                return
            try:
                # Single-Frame worker MUST use the *current* global state
                # to reflect immediate UI changes.
                with self.main_window.models_processor.model_lock:
                    local_parameters_copy = copy.deepcopy(self.main_window.parameters)
                    local_control_copy = copy.deepcopy(self.main_window.control)

                # Ensure parameter dicts exist (failsafe for new faces)
                active_target_face_ids = list(self.main_window.target_faces.keys())
                for face_id_key in active_target_face_ids:
                    if str(face_id_key) not in local_parameters_copy:
                        local_parameters_copy[str(face_id_key)] = (
                            self.main_window.default_parameters.copy()
                        )

                # Store locally (merge GUI-thread button snapshot for single-frame mode)
                if self._single_frame_ui_snapshot:
                    local_control_copy.update(self._single_frame_ui_snapshot)
                self.parameters = local_parameters_copy
                self.local_control_state_from_feeder = local_control_copy

                # Run once
                self.process_and_emit_task()
            except Exception as e:
                print(f"[ERROR] Error in {self.name}: {e}")
                traceback.print_exc()
            finally:
                self._cleanup_worker_caches()

    def _cleanup_worker_caches(self) -> None:
        """Clears per-worker PyTorch GPU tensor caches and breaks circular references."""
        if hasattr(self, "pipeline_processor"):
            if hasattr(self.pipeline_processor, "_drift_cache"):
                self.pipeline_processor._drift_cache.clear()
            if hasattr(self.pipeline_processor, "_gabor_kernels_cache"):
                self.pipeline_processor._gabor_kernels_cache.clear()
            if hasattr(self.pipeline_processor, "_gabor_kernels_expanded_cache"):
                self.pipeline_processor._gabor_kernels_expanded_cache.clear()
            if hasattr(self.pipeline_processor, "_vr_last_color_stats_ema"):
                self.pipeline_processor._vr_last_color_stats_ema.clear()
            if hasattr(self.pipeline_processor, "_border_mask_cache"):
                self.pipeline_processor._border_mask_cache.clear()
            self.pipeline_processor._kernel_lap = None
            self.pipeline_processor._kernel_sobel_x = None
            self.pipeline_processor._kernel_sobel_y = None
            self.pipeline_processor._kernel_lap_sobel = None
        if hasattr(self, "vr_processor"):
            self.vr_processor._vr_converter = None
            self.vr_processor._vr_p2e_converter = None
        if hasattr(self, "_resize_cache"):
            self._resize_cache.clear()
        self._d2h_pinned_buf = None
        self.frame = None
        self.precomputed_embeddings = None
        self.precomputed_face_metadata = None
        self.precomputed_head_bboxes = None
        self.precomputed_all_bboxes = None
        self.precomputed_all_kpss_5 = None
        self.parameters = {}
        self.local_control_state_from_feeder = {}

    def _gpu_rgb_chw_to_cpu_bgr_hwc(self, tensor_rgb_chw: torch.Tensor) -> np.ndarray:
        """Converts RGB [3, H, W] uint8 tensor to C-contiguous CPU BGR [H, W, 3] ndarray.

        Uses ``flip(0)`` (zero-copy channel view) and a reusable per-worker page-locked
        CPU staging buffer for fast DMA D2H transfers on CUDA, returning an owned copy
        so downstream queues never alias subsequent worker frames.
        """
        bgr_hwc = tensor_rgb_chw.flip(0).permute(1, 2, 0).contiguous()
        if bgr_hwc.is_cuda:
            try:
                pinned = getattr(self, "_d2h_pinned_buf", None)
                if (
                    pinned is None
                    or pinned.shape != bgr_hwc.shape
                    or pinned.dtype != bgr_hwc.dtype
                ):
                    pinned = torch.empty(
                        bgr_hwc.shape, dtype=bgr_hwc.dtype, pin_memory=True
                    )
                    self._d2h_pinned_buf = pinned
                pinned.copy_(bgr_hwc, non_blocking=False)
                return pinned.numpy().copy()
            except (RuntimeError, MemoryError, OSError):
                self._d2h_pinned_buf = None
                return np.ascontiguousarray(bgr_hwc.cpu().numpy())
        return bgr_hwc.numpy().copy()

    def is_likeness_capture_active(self, control: dict[str, Any] | None = None) -> bool:
        """True only on single-frame preview when the Face Likeness Meter is enabled."""
        if not self.is_single_frame:
            return False
        ctrl = (
            control
            if isinstance(control, dict)
            else getattr(self, "local_control_state_from_feeder", None)
        )
        if isinstance(ctrl, dict) and "is_face_likeness_enabled" in ctrl:
            return bool(ctrl["is_face_likeness_enabled"])
        return bool(getattr(self.main_window, "view_face_likeness_enabled", False))

    def capture_likeness_crop(
        self, img_chw: torch.Tensor, kps_5: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Capture a tiny 112x112 RGB uint8 face crop + normalized kps for likeness scoring."""
        if not self.is_single_frame or kps_5 is None:
            return None
        try:
            from app.processors.face_likeness import align_tensor_to_112_rgb

            return align_tensor_to_112_rgb(img_chw, kps_5)
        except Exception:
            return None

    def record_likeness_sample(
        self,
        target_face_id: str,
        swapped_img_chw: torch.Tensor,
        swapped_kps_5: np.ndarray | None,
        *,
        orig_aligned: tuple[np.ndarray, np.ndarray] | None = None,
        orig_img_chw: torch.Tensor | None = None,
        orig_kps_5: np.ndarray | None = None,
        swap_model_name: str = "",
    ) -> None:
        """Record one swapped face sample (deduplicated per target_face_id) for likeness scoring."""
        if not self.is_single_frame or swapped_kps_5 is None:
            return
        fid = str(target_face_id)
        seen = getattr(self, "_likeness_seen_face_ids", None)
        if seen is None:
            seen = set()
            self._likeness_seen_face_ids = seen
        samples = getattr(self, "_likeness_samples", None)
        if samples is None:
            samples = []
            self._likeness_samples = samples
        if fid in seen:
            return
        try:
            from app.processors.face_likeness import (
                FaceLikenessSample,
                align_tensor_to_112_rgb,
            )

            swapped_aligned = align_tensor_to_112_rgb(swapped_img_chw, swapped_kps_5)
            if swapped_aligned is None:
                return
            if (
                orig_aligned is None
                and orig_img_chw is not None
                and orig_kps_5 is not None
            ):
                orig_aligned = align_tensor_to_112_rgb(orig_img_chw, orig_kps_5)
            seen.add(fid)
            samples.append(
                FaceLikenessSample(
                    target_face_id=fid,
                    swapped_crop_rgb_112=swapped_aligned[0],
                    swapped_kps_norm=swapped_aligned[1],
                    orig_crop_rgb_112=(
                        orig_aligned[0] if orig_aligned is not None else None
                    ),
                    orig_kps_norm=(
                        orig_aligned[1] if orig_aligned is not None else None
                    ),
                    swap_model_name=str(swap_model_name or ""),
                )
            )
        except Exception as exc:
            print(f"[WARN] Failed to capture Face Likeness sample: {exc}")

    def process_and_emit_task(self) -> None:
        """
        Processes self.frame using the configured parameters and emits the result signal.
        Does NOT interact with the task queue.
        """
        if self.frame is None:
            print(f"[WARN] {self.name} received an empty frame. Skipping.")
            return

        self._likeness_samples = []
        self._likeness_seen_face_ids = set()

        # Snapshot original RGB frame BEFORE the try block so the except handler
        # always has a valid fallback regardless of where the exception is thrown.
        _fallback_frame_rgb = self.frame
        try:
            # Setup the dedicated asynchronous context for HPC parallel processing
            stream_context = (
                torch.cuda.stream(self.worker_stream)
                if self.worker_stream
                else contextlib.nullcontext()
            )

            with stream_context:
                local_control_state = self.local_control_state_from_feeder

                # FW-RACE-04 / M-03: prefer producer/GUI-snapshotted toggle states;
                # fall back to Qt widgets only when absent (e.g., unit-test mocks).
                if "is_view_face_compare" in local_control_state:
                    is_view_face_compare = bool(
                        local_control_state["is_view_face_compare"]
                    )
                else:
                    is_view_face_compare = (
                        self.main_window.faceCompareCheckBox.isChecked()
                    )
                    local_control_state["is_view_face_compare"] = is_view_face_compare

                if "is_view_face_mask" in local_control_state:
                    is_view_face_mask = bool(local_control_state["is_view_face_mask"])
                else:
                    is_view_face_mask = self.main_window.faceMaskCheckBox.isChecked()
                    local_control_state["is_view_face_mask"] = is_view_face_mask

                # Keep instance attrs consistent so downstream helpers that still reference
                # them (e.g. swap_core) see the same values.
                self.is_view_face_compare = is_view_face_compare
                self.is_view_face_mask = is_view_face_mask

                if "swap_enabled" not in local_control_state:
                    local_control_state["swap_enabled"] = (
                        self.main_window.swapfacesButton.isChecked()
                    )
                if "edit_enabled" not in local_control_state:
                    local_control_state["edit_enabled"] = (
                        self.main_window.editFacesButton.isChecked()
                    )
                if "is_face_likeness_enabled" not in local_control_state:
                    local_control_state["is_face_likeness_enabled"] = bool(
                        getattr(self.main_window, "view_face_likeness_enabled", False)
                    )

                # Keep the processed output tensor directly in VRAM when NVENC GPU
                # encoding is active (eliminating full-frame GPU->CPU PCIe download).
                is_export_active = bool(
                    self.video_processor.recording
                    or self.video_processor.is_processing_segments
                )
                encoder = getattr(self.video_processor, "encoder", None)
                keep_output_on_gpu = (
                    not self.is_single_frame
                    and self.video_processor.file_type != "webcam"
                    and is_export_active
                    and bool(getattr(encoder, "is_gpu_encoder", False))
                    and not local_control_state.get(
                        "SendVirtCamFramesEnableToggle", False
                    )
                )

                # Determine if processing is needed
                needs_processing = (
                    local_control_state.get("swap_enabled", True)
                    or local_control_state.get("edit_enabled", True)
                    or local_control_state.get("FrameEnhancerEnableToggle", False)
                    or local_control_state.get(
                        "VR180ModeEnableToggle", False
                    )  # Always processes in this mode
                    or local_control_state.get("ShowAllDetectedFacesBBoxToggle", False)
                    or local_control_state.get("ShowByteTrackBBoxToggle", False)
                    or local_control_state.get("ShowLandmarksEnableToggle", False)
                    or local_control_state.get("ShowYawNetRingToggle", False)
                    or is_view_face_compare
                    or is_view_face_mask
                )

                if needs_processing:
                    # Ensure CPU input frame is C-contiguous for PyTorch/OpenCV compatibility
                    if (
                        isinstance(self.frame, np.ndarray)
                        and not self.frame.flags["C_CONTIGUOUS"]
                    ):
                        self.frame = np.ascontiguousarray(self.frame)

                    # Process Frame: returns CUDA [3, H, W] RGB uint8 when keep_output_on_gpu,
                    # otherwise CPU C-contiguous BGR uint8 numpy array.
                    processed_out = self.process_frame(
                        local_control_state,
                        self.stop_event,
                        keep_output_on_gpu=keep_output_on_gpu,
                    )

                    if isinstance(processed_out, torch.Tensor):
                        self.frame = processed_out
                    else:
                        self.frame = np.ascontiguousarray(processed_out)
                else:
                    if isinstance(self.frame, torch.Tensor):
                        if not keep_output_on_gpu:
                            # Convert GPU RGB [3, H, W] -> CPU BGR [H, W, 3] via pinned staging
                            self.frame = self._gpu_rgb_chw_to_cpu_bgr_hwc(self.frame)
                    else:
                        # If no processing on CPU frame, convert RGB to BGR for display
                        self.frame = self.frame[..., ::-1]
                        self.frame = np.ascontiguousarray(self.frame)

                # Sync thread before returning to cpu.
                # Non-spinning wait: this fires once per frame, so the event
                # wake-up cost is noise against the frame itself.
                if self.worker_stream:
                    platform_support.blocking_stream_sync(self.worker_stream)

            # Check stop event again
            if self.stop_event.is_set():
                print(f"[WARN] {self.name} cancelled during process_frame.")
                return

            # Emit Signals directly with numpy.ndarray (JIT QPixmap creation is now handled by the GUI Thread)
            if self.video_processor.file_type == "webcam" and not self.is_single_frame:
                self.video_processor.webcam_frame_processed_signal.emit(self.frame)
            elif not self.is_single_frame:
                media_pipeline = getattr(self.video_processor, "media_pipeline", None)
                if (
                    media_pipeline is not None
                    and hasattr(media_pipeline, "is_recording_writer_active")
                    and media_pipeline.is_recording_writer_active()
                ):
                    media_pipeline.enqueue_recording_frame(
                        self.frame_number, self.frame
                    )
                else:
                    marked = False
                    if media_pipeline is not None and hasattr(
                        media_pipeline, "mark_frame_signal_queued"
                    ):
                        media_pipeline.mark_frame_signal_queued()
                        marked = True
                    try:
                        self.video_processor.frame_processed_signal.emit(
                            self.frame_number, self.frame
                        )
                    except Exception:
                        if (
                            marked
                            and media_pipeline is not None
                            and hasattr(media_pipeline, "unmark_frame_signal_queued")
                        ):
                            media_pipeline.unmark_frame_signal_queued()
                        raise
            else:  # Single frame processing (image or paused video)
                preview_gen = getattr(self, "preview_generation", 0)
                self.video_processor.single_frame_processed_signal.emit(
                    preview_gen,
                    self.frame_number,
                    self.frame,
                    None,
                )
                if (
                    local_control_state.get("is_face_likeness_enabled", False)
                    and not self.stop_event.is_set()
                ):
                    try:
                        from app.processors.face_likeness import evaluate_frame_likeness

                        likeness_result = evaluate_frame_likeness(
                            self._likeness_samples,
                            frame_number=self.frame_number,
                            main_window=self.main_window,
                            control=local_control_state,
                            stop_event=self.stop_event,
                        )
                        if not self.stop_event.is_set() and hasattr(
                            self.video_processor, "face_likeness_updated_signal"
                        ):
                            self.video_processor.face_likeness_updated_signal.emit(
                                preview_gen,
                                likeness_result,
                            )
                    except Exception as likeness_err:
                        print(f"[WARN] Face Likeness evaluation failed: {likeness_err}")
                    finally:
                        self._likeness_samples = []
                        self._likeness_seen_face_ids = set()
                else:
                    self._likeness_samples = []
                    self._likeness_seen_face_ids = set()

        except Exception as e:
            # N-H34: Distinguish recoverable OOM errors from fatal CUDA context corruption,
            # and ensure worker_stream is synced before any fallback download on default stream.
            _err_msg = str(e)
            _err_lower = _err_msg.lower()
            _oom_tokens = (
                "out of memory",
                "cudamalloc",
                "failed to allocate memory",
                "bfc_arena",
                "available memory of",
            )
            _is_oom_error = isinstance(e, torch.cuda.OutOfMemoryError) or any(
                tok in _err_lower for tok in _oom_tokens
            )
            _is_cuda_error = (not _is_oom_error) and (
                "cuda" in _err_lower
                or "tensorrt" in _err_lower
                or e.__class__.__name__ == "AcceleratorError"
            )
            if _is_oom_error:
                print(
                    f"[WARN] Recoverable CUDA OOM in {self.name} (frame {self.frame_number}): {e}"
                )
                try:
                    import gc

                    fw = getattr(self, "function_worker", None)
                    if fw is not None and hasattr(fw, "request_ort_arena_shrink"):
                        fw.request_ort_arena_shrink()
                    if fw is not None and callable(
                        getattr(fw, "safe_empty_cuda_cache", None)
                    ):
                        fw.safe_empty_cuda_cache(run_gc=True)
                    else:
                        gc.collect()
                        if torch.cuda.is_available() and torch.cuda.is_initialized():
                            torch.cuda.empty_cache()
                except Exception:
                    pass
            elif _is_cuda_error:
                print(
                    f"[FATAL] CUDA error in {self.name} (frame {self.frame_number}): {e}"
                )
                print(
                    "[FATAL] CUDA context may be corrupted. If this persists, open "
                    "Launcher → Update / Maintenance → switch provider (TensorRT ↔ CUDA) "
                    "or rebuild the TensorRT engines."
                )
                from app.processors.video_utils.recovery_session import (
                    exit_on_cuda_error,
                )

                exit_on_cuda_error(e)
                try:
                    self.video_processor.fatal_processing_error_signal.emit(
                        f"{self.name} frame {self.frame_number}: {e}"
                    )
                except Exception:
                    pass
            else:
                print(f"[ERROR] Error in {self.name} (frame {self.frame_number}): {e}")
            traceback.print_exc()
            # Sync worker_stream before touching fallback tensors on the default stream
            if self.worker_stream and not _is_cuda_error:
                try:
                    platform_support.blocking_stream_sync(self.worker_stream)
                except Exception:
                    pass
            # Emit the original (unprocessed) frame as a fallback so the recording
            # metronome is never blocked waiting for a frame that will never arrive.
            # Only do this for pool/video mode AND webcam mode — single-frame has its
            # own error recovery path.
            if (
                not self.stop_event.is_set()
                and not self.is_single_frame
                and isinstance(_fallback_frame_rgb, (np.ndarray, torch.Tensor))
            ):
                try:
                    if isinstance(_fallback_frame_rgb, torch.Tensor):
                        fallback_bgr = self._gpu_rgb_chw_to_cpu_bgr_hwc(
                            _fallback_frame_rgb
                        )
                    else:
                        fallback_bgr = np.ascontiguousarray(
                            _fallback_frame_rgb[..., ::-1]
                        )
                    if self.video_processor.file_type == "webcam":
                        self.video_processor.webcam_frame_processed_signal.emit(
                            fallback_bgr
                        )
                    else:
                        media_pipeline = getattr(
                            self.video_processor, "media_pipeline", None
                        )
                        if (
                            media_pipeline is not None
                            and hasattr(media_pipeline, "is_recording_writer_active")
                            and media_pipeline.is_recording_writer_active()
                        ):
                            media_pipeline.enqueue_recording_frame(
                                self.frame_number, fallback_bgr
                            )
                        else:
                            marked = False
                            if media_pipeline is not None and hasattr(
                                media_pipeline, "mark_frame_signal_queued"
                            ):
                                media_pipeline.mark_frame_signal_queued()
                                marked = True
                            try:
                                self.video_processor.frame_processed_signal.emit(
                                    self.frame_number, fallback_bgr
                                )
                            except Exception:
                                if (
                                    marked
                                    and media_pipeline is not None
                                    and hasattr(
                                        media_pipeline, "unmark_frame_signal_queued"
                                    )
                                ):
                                    media_pipeline.unmark_frame_signal_queued()
                                raise
                except Exception as fb_err:
                    print(
                        f"[WARN] Fallback emit also failed for frame "
                        f"{self.frame_number}: {fb_err}"
                    )

    def _find_best_target_match(
        self,
        detected_embedding_np,
        control_global,
        target_faces_snapshot: dict | None = None,
        is_sequentially_tracked: bool = False,
        default_params_snapshot: Mapping[str, Any] | None = None,
        rescued_target_id: str | None = None,
    ):
        """Finds the best matching source face for a detected target face.

        Args:
            detected_embedding_np: ArcFace embedding of the detected face.
            control_global: Global control dict.
            target_faces_snapshot: Optional pre-snapshotted copy of target_faces dict
                taken under self.lock.  If None, falls back to reading the live dict
                (single-frame / legacy callers).
            default_params_snapshot: Optional pre-snapshotted copy of default_parameters.data
                taken once per frame to avoid per-face vp_state_lock acquisition.
            rescued_target_id: When a face was temporally rescued by SequentialDetector,
                only THIS specific target face may bypass SimilarityThresholdSlider
                so other targets never steal a rescued face.
        """
        vp = getattr(self, "video_processor", None)
        vp_state_lock = getattr(vp, "state_lock", None) or self.lock

        # FW-RACE-01: use the snapshot when available; otherwise fall back to live dict.
        if target_faces_snapshot is not None:
            faces_to_iterate = dict(target_faces_snapshot)
        else:
            with vp_state_lock:
                faces_to_iterate = dict(self.main_window.target_faces)

        # FW-RACE-05: reuse per-frame default_parameters snapshot when provided
        if default_params_snapshot is not None:
            default_params_dict = dict(default_params_snapshot)
        else:
            with vp_state_lock:
                default_params_dict = dict(self.main_window.default_parameters.data)

        # Targeted rescue isolation: only lower SimilarityThresholdSlider for the
        # single rescued_target_id (never wiping thresholds across all targets).
        current_params: Mapping[str, Any]
        if is_sequentially_tracked and rescued_target_id is not None:
            rescued_id_str = str(rescued_target_id)
            tracked_params: dict[str, Any] = {}
            for face_id, p in self.parameters.items():
                if str(face_id) == rescued_id_str and isinstance(p, Mapping):
                    p_copy = p.copy() if hasattr(p, "copy") else dict(p)
                    p_copy["SimilarityThresholdSlider"] = 0.0
                    tracked_params[face_id] = p_copy
                else:
                    tracked_params[face_id] = p
            if rescued_id_str not in {str(k) for k in tracked_params}:
                rescued_copy = dict(default_params_dict)
                rescued_copy["SimilarityThresholdSlider"] = 0.0
                tracked_params[rescued_id_str] = rescued_copy
            current_params = tracked_params
        else:
            current_params = self.parameters

        return find_best_target_match(
            detected_embedding_np,
            self.function_worker,
            faces_to_iterate,
            current_params,
            cast(dict, default_params_dict),
            str(control_global["RecognitionModelSelection"]),
        )

    def _assign_faces_to_targets(
        self,
        detected_embeddings: list[np.ndarray | None],
        control_global: dict,
        target_faces_snapshot: dict | None = None,
        only_best_match: bool = False,
        preferred_target_ids: list[str | None] | None = None,
        rescued_target_ids: list[str | None] | None = None,
        default_params_snapshot: Mapping[str, Any] | None = None,
    ) -> list[tuple[Any | None, ParametersDict | None, float]]:
        """Assign all detected faces in a frame to target faces via 1-to-1 Hungarian matching."""
        vp = getattr(self, "video_processor", None)
        vp_state_lock = getattr(vp, "state_lock", None) or self.lock

        if target_faces_snapshot is not None:
            faces_to_iterate = dict(target_faces_snapshot)
        else:
            with vp_state_lock:
                faces_to_iterate = dict(self.main_window.target_faces)

        if default_params_snapshot is not None:
            default_params_dict = dict(default_params_snapshot)
        else:
            with vp_state_lock:
                default_params_dict = dict(self.main_window.default_parameters.data)

        return assign_faces_to_targets(
            detected_embeddings,
            self.function_worker,
            faces_to_iterate,
            self.parameters,
            cast(dict, default_params_dict),
            str(control_global["RecognitionModelSelection"]),
            only_best_match=only_best_match,
            preferred_target_ids=preferred_target_ids,
            rescued_target_ids=rescued_target_ids,
        )

    def process_frame(
        self,
        control: dict,
        stop_event: threading.Event,
        keep_output_on_gpu: bool = False,
    ):
        """
        Routing method:
        - Checks inputs (either CUDA [3, H, W] RGB uint8 tensor or CPU [H, W, 3] RGB uint8 ndarray).
        - Sets up transforms.
        - Dispatches to either VR180 or Standard processing logic.
        - Applies common global enhancers.
        - When ``keep_output_on_gpu=True``, returns the CUDA [3, H, W] RGB uint8 tensor directly
          for zero-copy NVENC encoding; otherwise returns a CPU BGR uint8 numpy array.
        """
        # Check 1: At the very beginning
        if stop_event.is_set():
            assert self.frame is not None
            if isinstance(self.frame, torch.Tensor):
                if keep_output_on_gpu:
                    return self.frame
                return self._gpu_rgb_chw_to_cpu_bgr_hwc(self.frame)
            return self.frame[..., ::-1]  # Return original BGR frame

        # Keep last frame number for reference (this is the single-frame path read; pool
        # workers update last_processed_frame_number under lock in _process_frame_standard)
        self.last_processed_frame_number = self.frame_number

        # FW-PERF-07: dirty-check — only rebuild scaling transforms when interpolation
        # settings actually change (the underlying get_scaling_transforms has its own
        # module-level cache but calling set_scaling_transforms also rebuilds the mask
        # transform objects, so we guard it too).
        _scaling_keys = {
            k: control.get(k)
            for k in (
                "get_cropped_face_kpsTypeSelection",
                "original_face_128_384TypeSelection",
                "original_face_512TypeSelection",
                "UntransformTypeSelection",
                "ScalebackFrameTypeSelection",
                "expression_faceeditor_t256TypeSelection",
                "expression_faceeditor_backTypeSelection",
                "block_shiftTypeSelection",
                "AntialiasTypeSelection",
            )
        }
        if self._last_scaling_control != _scaling_keys:
            self.set_scaling_transforms(control)
            self._last_scaling_control = _scaling_keys

        input_frame = self.frame
        assert input_frame is not None, "frame must be set before processing"
        input_is_gpu_tensor = isinstance(input_frame, torch.Tensor)

        compare_mode_active = self.is_view_face_mask or self.is_view_face_compare
        if input_is_gpu_tensor:
            img_h, img_w = int(input_frame.shape[1]), int(input_frame.shape[2])
            img_numpy_rgb_uint8: np.ndarray | None = None
        else:
            img_h, img_w = int(input_frame.shape[0]), int(input_frame.shape[1])
            img_numpy_rgb_uint8 = input_frame

        yawnet_enabled = bool(
            control.get("LandmarkDetectToggle", True)
            and control.get("YawNetEnableToggle", False)
        )
        # Only use the CPU-ROI path when the input frame actually starts on CPU
        # AND we don't want to keep the full output in VRAM for NVENC encoding.
        can_use_cpu_roi_path = (
            not input_is_gpu_tensor
            and not keep_output_on_gpu
            and getattr(self.models_processor, "device_type", "cpu") == "cuda"
            and img_h >= 512
            and img_w >= 512
            and not control.get("VR180ModeEnableToggle", False)
            and not control.get("FrameEnhancerEnableToggle", False)
            and not control.get("FaceDetailerEnableToggle", False)
            and not control.get("ManualRotationEnableToggle", False)
            and not yawnet_enabled
            and not compare_mode_active
            and not control.get("ShowAllDetectedFacesBBoxToggle", False)
            and not control.get("ShowByteTrackBBoxToggle", False)
            and not control.get("ShowLandmarksEnableToggle", False)
            and not control.get("ShowYawNetRingToggle", False)
        )

        if can_use_cpu_roi_path and img_numpy_rgb_uint8 is not None:
            # Keep the full HD/4K frame on CPU; upload/download only tight face ROIs.
            return self.standard_processor.process_standard_frame_roi_cpu(
                img_numpy_rgb_uint8, control, stop_event
            )

        # Full-frame GPU path (zero-copy when decoded via PyNvVideoCodec NVDEC!)
        if input_is_gpu_tensor:
            target_device = torch.device(self.models_processor.device)
            if input_frame.device != target_device:
                processed_tensor_rgb_uint8 = input_frame.to(
                    target_device, non_blocking=True
                )
            else:
                # Clone so in-place swap_core mutations never corrupt _fallback_frame_rgb
                # (self.frame) if an exception occurs mid-frame.
                processed_tensor_rgb_uint8 = input_frame.clone()
        else:
            assert img_numpy_rgb_uint8 is not None
            # Preserve pinned host DMA transfer instead of copying via CPU transpose.
            processed_tensor_rgb_uint8 = (
                torch.from_numpy(img_numpy_rgb_uint8)
                .to(self.models_processor.device, non_blocking=True)
                .permute(2, 0, 1)
                .contiguous()
            )

        # --- ROUTING LOGIC ---
        if control.get("VR180ModeEnableToggle", False):
            # Delegate entirely to the VR Worker
            processed_tensor_rgb_uint8 = self.vr_processor.process_frame_vr180(
                processed_tensor_rgb_uint8, img_numpy_rgb_uint8, control, stop_event
            )
        else:
            # Delegate entirely to the Standard Worker
            processed_tensor_rgb_uint8 = self.standard_processor.process_standard_frame(
                processed_tensor_rgb_uint8, control, stop_event
            )

        # --- Common Post-Processing (Enhancers, etc.) ---
        if control.get("FrameEnhancerEnableToggle", False) and not compare_mode_active:
            # Check 5: Before final heavy operation
            if stop_event.is_set():
                if keep_output_on_gpu:
                    return processed_tensor_rgb_uint8
                return self._gpu_rgb_chw_to_cpu_bgr_hwc(processed_tensor_rgb_uint8)

            processed_tensor_rgb_uint8 = self.function_worker.enhance_core(
                processed_tensor_rgb_uint8, control=control
            )

        if keep_output_on_gpu:
            return processed_tensor_rgb_uint8.contiguous()

        # Convert RGB [3, H, W] -> BGR [H, W, 3] on GPU before pinned D2H download (skips CPU cvtColor).
        return self._gpu_rgb_chw_to_cpu_bgr_hwc(processed_tensor_rgb_uint8).astype(
            np.uint8, copy=False
        )

    def get_swapper_canonical_template(self, swapper_model: str) -> np.ndarray:
        """Return the canonical frontal 5-point template in 512x512 crop space for *swapper_model*.

        Used both by ``get_face_similarity_tform`` (for single-template swappers) and by
        FaceRestorer ``Blend`` mode so the crop-to-FFHQ alignment matches the actual
        swapper framing instead of assuming hardcoded 1.00x arcface128.
        """
        if swapper_model == "CSCS":
            return np.asarray(self.models_processor.FFHQ_kps, dtype=np.float32)
        if swapper_model in self.INSWAPPER_TEMPLATE_MODELS:
            return np.squeeze(
                faceutil.get_arcface_template(image_size=512, mode="inswapper128")
            )
        if swapper_model == "AlphaFace":
            dst = faceutil.get_arcface_template(image_size=512, mode="arcfacemap")
            frontal = dst[2].copy() * (112.0 / 128.0)
            frontal[:, 0] += (512.0 / 128.0) * 8.0
            return frontal
        if swapper_model in self.GHOSTFACE_MODELS:
            dst = faceutil.get_arcface_template(image_size=512, mode="arcfacemap")
            return dst[2].copy()
        return np.squeeze(
            faceutil.get_arcface_template(image_size=512, mode="arcface128")
        )

    def get_face_similarity_tform(
        self, swapper_model: str, kps_5: np.ndarray
    ) -> trans.SimilarityTransform:
        """
        Computes the similarity transform that maps the detected 5-point keypoints
        to the canonical face template for the given *swapper_model*.

        Different swapper architectures use different alignment templates
        (centered symmetric inswapper128 crop, canonical ArcFace 128 crop,
        pose-aware ArcFace map crop, or FFHQ-aligned crop).

        Args:
            swapper_model: The name of the active swapper (e.g. ``"Inswapper128"``).
            kps_5:         Detected 5-point keypoints, shape [5, 2].

        Returns:
            Fitted ``skimage.transform.SimilarityTransform``.

        Raises:
            ValueError: If the transform estimation fails (degenerate face geometry).
        """
        # FW-QUAL-10: use GHOSTFACE_MODELS frozenset instead of chained != comparisons
        uses_pose_aware_template = (
            swapper_model in self.GHOSTFACE_MODELS or swapper_model == "AlphaFace"
        )
        if not uses_pose_aware_template and swapper_model != "CSCS":
            template_mode = (
                "inswapper128"
                if swapper_model in self.INSWAPPER_TEMPLATE_MODELS
                else "arcface128"
            )
            dst = faceutil.get_arcface_template(image_size=512, mode=template_mode)
            dst = np.squeeze(dst)
            # Use instance initialization + .estimate() for older skimage versions
            if hasattr(trans.SimilarityTransform, "from_estimate"):
                tform = trans.SimilarityTransform.from_estimate(kps_5, dst)
                if np.any(np.isnan(tform.params)) or np.any(np.isinf(tform.params)):
                    raise ValueError(
                        "Similarity transform estimation produced NaN/Inf (degenerate face geometry)"
                    )
            else:
                tform = trans.SimilarityTransform()
                # FW-ROBUST-11: check return value of tform.estimate()
                if not tform.estimate(kps_5, dst):
                    raise ValueError("Similarity transform estimation failed for face")
            tform._swapper_template_dst = np.asarray(dst, dtype=np.float32).copy()  # type: ignore[attr-defined]
        elif swapper_model == "CSCS":
            # Use instance initialization + .estimate() for older skimage versions
            if hasattr(trans.SimilarityTransform, "from_estimate"):
                tform = trans.SimilarityTransform.from_estimate(
                    kps_5, self.models_processor.FFHQ_kps
                )
                if np.any(np.isnan(tform.params)) or np.any(np.isinf(tform.params)):
                    raise ValueError(
                        "Similarity transform estimation produced NaN/Inf (degenerate face geometry)"
                    )
            else:
                tform = trans.SimilarityTransform()
                # FW-ROBUST-11: check return value
                if not tform.estimate(kps_5, self.models_processor.FFHQ_kps):
                    raise ValueError(
                        "Similarity transform estimation failed for CSCS face"
                    )
            tform._swapper_template_dst = np.asarray(  # type: ignore[attr-defined]
                self.models_processor.FFHQ_kps, dtype=np.float32
            ).copy()
        else:
            # FW-QUAL-10: swapper_model in GHOSTFACE_MODELS, or AlphaFace
            tform = trans.SimilarityTransform()
            dst = faceutil.get_arcface_template(image_size=512, mode="arcfacemap")
            if swapper_model == "AlphaFace":
                # AlphaFace only matches the five yaw templates. The two trailing
                # pitch templates can select a noticeably different crop scale for
                # near-profile faces, which pops between frames.
                dst = dst[:5]
                # Scale the 112-based templates to match the 128-based Inswapper crop.
                # This zooms the crop out.
                dst = dst * (112.0 / 128.0)
                # Re-center the face horizontally by shifting X coordinates
                dst[:, :, 0] += (512.0 / 128.0) * 8.0

            M, pose_idx = faceutil.estimate_norm_arcface_template(kps_5, src=dst)
            if M is None or np.any(np.isnan(M)) or np.any(np.isinf(M)):
                raise ValueError(
                    f"{swapper_model} transform estimation failed "
                    "(degenerate face geometry)"
                )
            tform.params[0:2] = M
            tform._swapper_template_dst = np.asarray(  # type: ignore[attr-defined]
                dst[pose_idx], dtype=np.float32
            ).copy()
        return tform

    @torch.no_grad()
    def get_transformed_and_scaled_faces(
        self, tform, img, interp_mode: str = "bilinear", only_256: bool = False
    ):
        """
        Applies the similarity transform to extract aligned face crops at four resolutions.
        OPTIMIZED: GPU warping directly from transformation matrix using warp_affine_fast.

        Args:
            tform:       Fitted ``SimilarityTransform`` from ``get_face_similarity_tform``.
            img:         Full-frame CHW uint8 tensor.
            interp_mode: Interpolation mode for warp_affine (e.g. "bilinear" or "bicubic").
            only_256:    Skip the 384px and 128px resizes and alias those slots onto
                         the 512px/256px crops. Inswapper128 is the only swapper that
                         reads those two crops, so this is safe for any other model
                         (currently used by AlphaFace).

        Returns:
            Tuple ``(face_512, face_384, face_256, face_128)``, all CHW uint8 tensors.
        """
        M_np = cast(np.ndarray, tform.params)[0:2]
        roi_info = faceutil.compute_forward_warp_roi(
            M_np, int(img.shape[-2]), int(img.shape[-1]), 512, 512, pad=4
        )
        if roi_info is not None:
            rx1, ry1, rx2, ry2, M_roi = roi_info
            src_slice = (
                img[:, ry1:ry2, rx1:rx2]
                if img.dim() == 3
                else img[:, :, ry1:ry2, rx1:rx2]
            )
            img_b = src_slice.unsqueeze(0) if src_slice.dim() == 3 else src_slice
            M_warp = M_roi
        else:
            img_b = img.unsqueeze(0) if img.dim() == 3 else img
            M_warp = M_np

        # Cast only the localized face ROI to float32 for grid_sample
        img_b_float = img_b.float()

        original_face_512 = faceutil.warp_affine_fast(
            img_b_float,
            M_warp,
            dsize=(512, 512),
            mode=interp_mode,
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)

        # Convert back to original dtype (uint8) before passing to torchvision resizers.
        # Round and clamp first so bicubic overshoot never wraps modulo 256 and
        # floor-truncation never introduces a systematic -0.5 LSB darkening bias.
        if img.dtype == torch.uint8:
            original_face_512 = original_face_512.round_().clamp_(0.0, 255.0)
        original_face_512 = original_face_512.to(img.dtype)

        assert self.t256 is not None, (
            "t256 must be initialized via set_scaling_transforms"
        )
        original_face_256 = self.t256(original_face_512)
        if only_256:
            return (
                original_face_512,
                original_face_512,
                original_face_256,
                original_face_256,
            )

        assert self.t384 is not None, (
            "t384 must be initialized via set_scaling_transforms"
        )
        assert self.t128 is not None, (
            "t128 must be initialized via set_scaling_transforms"
        )
        original_face_384 = self.t384(original_face_512)
        original_face_128 = self.t128(original_face_256)
        return (
            original_face_512,
            original_face_384,
            original_face_256,
            original_face_128,
        )
