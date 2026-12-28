import os
from bisect import bisect_right
from collections import deque
import time
import math
import threading
import queue
import subprocess
import cv2
import psutil
import numpy
import torch
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, List, Union, cast

# --- QT & FFmpeg Logger Suppression ---
# Silences the internal C++ demuxer probe data (Input #0...) from bleeding into the python console.
os.environ["QT_LOGGING_RULES"] = "qt.multimedia.*=false"
os.environ["FFMPEG_LOG_LEVEL"] = "quiet"
os.environ["AV_LOG_LEVEL"] = "quiet"

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot, QUrl
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput

from app.helpers.typing_helper import ControlTypes, FacesParametersTypes
import app.helpers.miscellaneous as misc_helpers
from app.processors.utils import grouped_launch
from app.processors.utils import platform_support
from app.ui.widgets.actions import (
    graphics_view_actions,
    video_control_actions,
    common_actions as common_widget_actions,
)
from app.processors.video_utils.detection_prefetch import (
    LANDMARK_FRAMES,
    LOOKAHEAD,
    DetectionPrefetcher,
    settings_key,
)
from app.processors.video_utils.sequential_detector import FrameDetections

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow
    from app.processors.video_processor import VideoProcessor

# Constants used for handling media tails and read errors
TAIL_TOLERANCE = 30
MAX_CONSECUTIVE_ERRORS = 300
TAIL_READ_ATTEMPTS = 3
RECORDING_READ_RETRY_SECONDS = 2.0
TAIL_PENDING_STALL_TIMEOUT_SEC = 8.0


def fast_state_copy(obj: Any) -> Any:
    """
    Custom fast deepcopy for HPC video pipelines.
    Isolates dictionaries and lists to guarantee temporal independence for each frame worker,
    but strictly passes heavy arrays (PyTorch Tensors, NumPy arrays) by reference
    to prevent RAM and VRAM memory leaks.
    """
    if isinstance(obj, misc_helpers.ParametersDict):
        return misc_helpers.ParametersDict(
            {k: fast_state_copy(v) for k, v in obj.data.items()},
            obj._default_parameters,
        )
    elif isinstance(obj, dict):
        new_dict = type(obj)()
        for k, v in obj.items():
            new_dict[k] = fast_state_copy(v)
        return new_dict
    elif isinstance(obj, Mapping):
        return {k: fast_state_copy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [fast_state_copy(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(fast_state_copy(v) for v in obj)
    elif isinstance(obj, set):
        return {fast_state_copy(v) for v in obj}
    elif isinstance(obj, (numpy.ndarray, torch.Tensor)):
        # STRIKE WARNING: Do NOT duplicate heavy machine learning tensors. Pass by reference.
        return obj
    else:
        # Pass immutable basic types as-is
        if isinstance(obj, (int, float, str, bool, bytes, type(None))):
            return obj
        import copy

        return copy.copy(obj)


# Steady display when the workers are slower than the video.
_READY_TIMES = 24  # frames over which the pace of the workers is measured
_STEADY_FRAMES = 6  # frames ready in advance above which the display goes faster
_LATE_FRAME_MS = 4  # wait before looking again for a frame that is not ready
_FIRST_FRAMES = 2  # frames given to the workers before one is ready
_START_LIMIT_SEC = 1.5  # after that they get all they can take, whatever happens


class MediaPipeline(QObject):
    """
    Manages the Producer/Consumer flow of the Video Processing Engine.

    Responsibilities:
    - Producer: Reads raw frames (cv2/ffmpeg), isolates UI state, runs Sequential Detection, and feeds the WorkerPool.
    - Consumer: The Metronome (QTimer) pulls finished frames, syncs audio (ffplay), and updates the UI/FFmpeg outputs.
    - Safety: Strictly guards the UI state using Locks and `fast_state_copy` to prevent Thread Bleed.
    """

    recording_preview_signal = Signal(int, int, int, object)
    recording_drain_complete_signal = Signal(int, bool)

    # Replaced for each pipeline in __init__.
    _ready_times: deque[float] = deque(maxlen=_READY_TIMES)
    _frame_was_late: bool = False
    _frames_ready: int = 0

    def __init__(self, vp: "VideoProcessor", main_window: "MainWindow"):
        super().__init__()
        self.vp = vp
        self.main_window = main_window

        # --- Pipeline State ---
        self.feeder_thread: Optional[threading.Thread] = None
        self.detector_thread: Optional[threading.Thread] = None

        # --- Audio State (Native Qt) ---
        self.audio_output: Optional[QAudioOutput] = None
        self.media_player: Optional[QMediaPlayer] = None
        # Set only when Accurate Audio-Video Sync is enabled for a preview.
        self.live_sound_seek_time: Optional[float] = None
        self._audio_session_id: int = 0
        self._pending_audio_seek_ms: Optional[int] = None
        self._pending_audio_seek_session: int = 0
        self._metronome_start_session_id: int = 0

        # --- Timers (Consumer) ---
        self.preroll_timer = QTimer(self)
        self.precise_metronome = QTimer(self)
        self.precise_metronome.setTimerType(Qt.TimerType.PreciseTimer)
        self.precise_metronome.setSingleShot(True)
        self.precise_metronome.timeout.connect(self.display_next_frame)

        # --- State Lock & Feeder dictionaries (Producer) ---
        self.state_lock = threading.Lock()
        self._recording_cv = threading.Condition(self.state_lock)
        self._recording_writer_thread: Optional[threading.Thread] = None
        self._recording_writer_stop = threading.Event()
        self._recording_writer_active: bool = False
        self._recording_session_id: int = 0
        self._last_recording_ui_update_sec: float = 0.0
        self.recording_preview_signal.connect(self._on_recording_preview_update)
        self.recording_drain_complete_signal.connect(self._on_recording_drain_complete)
        self.feeder_parameters: Optional[FacesParametersTypes] = None
        self.feeder_control: Optional[ControlTypes] = None
        self.ui_state_is_dirty: bool = True

        # --- Buffers ---
        # Holds either CPU BGR numpy arrays (playback/fallback) or CUDA [3, H, W] RGB
        # tensors (zero-copy NVENC recording path, tightly VRAM-bounded).
        self.frames_to_display: Dict[int, Union[numpy.ndarray, torch.Tensor]] = {}
        self.webcam_frames_to_display: queue.Queue[numpy.ndarray] = queue.Queue()
        self.max_frames_to_display_size: int = 8
        self._wrap_frame_target: int = -1  # Used to synchronize seamless looping
        self._last_gpu_preview_update_sec: float = 0.0
        # Counts pool-worker frames emitted via Qt QueuedConnection that have not
        # yet been delivered to store_frame_to_display() on the GUI thread.
        self._pending_display_signals: int = 0

        # --- Intermediate Stage 1 to Stage 2 Buffer (Decoder to Detector) ---
        dynamic_raw_queue_size: int = max(5, self.vp.num_threads // 2)
        self.raw_frame_queue: queue.Queue[
            Optional[Tuple[int, Union[numpy.ndarray, torch.Tensor]]]
        ] = queue.Queue(maxsize=dynamic_raw_queue_size)

        # --- Segment Playback State ---
        self.segment_jumps: Dict[int, int] = {}

        # --- Timing & Metrics ---
        self.last_display_schedule_time_sec: float = 0.0
        self.target_delay_sec: float = 1.0 / 30.0
        # When each of the last frames was ready, for a steady display.
        self._ready_times = deque(maxlen=_READY_TIMES)
        self._frame_was_late = False
        self._frames_ready = 0  # since the start of the producers
        self.playback_started: bool = False
        self.playback_display_start_time: float = 0.0
        self.heartbeat_frame_counter: int = 0
        self._fps_window_start_sec: float = 0.0
        self._fps_window_frames: int = 0
        self._display_fps_ema: float = 0.0

        # --- Error & Skip Tracking ---
        self.skipped_frames: set[int] = set()
        self.consecutive_read_errors: int = 0
        self.total_skipped_frames: int = 0
        self.manual_dropped_skip_count: int = 0
        self.read_error_skip_count: int = 0
        self.stopped_by_error_limit: bool = False
        self._preserve_skip_counts_on_start: bool = False
        self._last_applied_display_marker_key: Optional[int] = None

        self.recording_input_eof: bool | None = None
        self.recording_tail_shortfall = 0

        # --- Persistent CUDA Stream & Pinned Ring Buffers ---
        self._detector_stream: Optional[torch.cuda.Stream] = None
        self._video_pinned_ring_buffer: List[numpy.ndarray] = []
        self._video_pinned_ring_shape: Optional[Tuple[int, ...]] = None
        self._video_pinned_ring_idx: int = 0
        self._webcam_pinned_ring_buffer: List[numpy.ndarray] = []
        self._webcam_pinned_ring_shape: Optional[Tuple[int, ...]] = None
        self._webcam_pinned_ring_idx: int = 0

    def release_pinned_ring_buffers(self) -> None:
        """Releases page-locked CUDA host ring buffers once producer & worker threads stop."""
        self._video_pinned_ring_buffer.clear()
        self._video_pinned_ring_shape = None
        self._video_pinned_ring_idx = 0
        self._webcam_pinned_ring_buffer.clear()
        self._webcam_pinned_ring_shape = None
        self._webcam_pinned_ring_idx = 0

    # --- BUFFER MANAGEMENT ---

    def _get_dynamic_max_buffer_size(
        self,
        frame_shape: Optional[Tuple[int, ...]] = None,
        is_gpu_frame: bool = False,
    ) -> int:
        """Calculates an adaptive maximum buffer limit based on RAM/VRAM and frame dimensions.

        Prevents high-resolution media (4K, 8K, VR180) from consuming excessive memory while ensuring
        worker threads are never starved of tasks.
        """
        num_threads: int = self.vp.num_threads
        default_max_buffer: int = self.vp.max_display_buffer_size

        if is_gpu_frame:
            # Tighter depth when frames live in VRAM so 4K/8K/VR180 never exhaust GPU memory.
            min_required_buffer: int = max(num_threads + 2, 4)
        else:
            # Minimum required buffer depth to prevent 5-frame worker thread starvation
            min_required_buffer = max(num_threads * 2, 8)

        if not frame_shape or len(frame_shape) < 2:
            return default_max_buffer

        height: int = frame_shape[0]
        width: int = frame_shape[1]
        channels: int = frame_shape[2] if len(frame_shape) > 2 else 3
        frame_bytes: int = height * width * channels

        if frame_bytes <= 0:
            return default_max_buffer

        if is_gpu_frame:
            budget_bytes: int = 768 * 1024 * 1024  # 768 MB VRAM cap for queued frames
            mp = getattr(self.main_window, "models_processor", None)
            device_type = getattr(mp, "device_type", "cuda")
            gpu_id = getattr(mp, "gpu_id", 0)
            if (
                device_type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()
            ):
                try:
                    free_vram, _ = torch.cuda.mem_get_info(gpu_id)
                    budget_bytes = min(
                        budget_bytes, max(256 * 1024 * 1024, int(free_vram * 0.20))
                    )
                except Exception:
                    pass
        else:
            # Budget 2.5 GB specifically for the uncompressed frame buffer queue
            budget_bytes = 2500 * 1024 * 1024  # 2.5 GB

        # Compute max capacity based on resolution
        dynamic_cap: int = int(budget_bytes / frame_bytes)

        # Clamp between min_required_buffer (prevents stutter) and default_max_buffer (prevents memory bloat)
        return max(min_required_buffer, min(dynamic_cap, default_max_buffer))

    def mark_frame_signal_queued(self) -> None:
        """Records a pool frame emitted to the Qt event queue for backpressure tracking."""
        with self.state_lock:
            self._pending_display_signals += 1

    def unmark_frame_signal_queued(self) -> None:
        """Rolls back a pending-signal increment if signal emission fails."""
        with self.state_lock:
            if self._pending_display_signals > 0:
                self._pending_display_signals -= 1

    def reset_playback_buffers_state(self) -> None:
        """Resets transient playback navigation/backpressure state between runs."""
        with self.state_lock:
            self._pending_display_signals = 0
            self._wrap_frame_target = -1
            self.segment_jumps.clear()
            self._consecutive_write_failures = 0
            self._last_applied_display_marker_key = None
            self._pending_preceding_marker_sync = False
            self._webcam_consecutive_read_errors = 0
        self._metronome_start_session_id += 1
        self.precise_metronome.stop()

    def store_frame_to_display(
        self,
        frame_number: int,
        frame: Union[numpy.ndarray, torch.Tensor],
        *,
        from_signal: bool = True,
    ) -> None:
        """Stores a processed video/image frame from a worker thread into the consumer dictionary."""
        if from_signal:
            with self.state_lock:
                if self._pending_display_signals > 0:
                    self._pending_display_signals -= 1

        if not self.vp.processing and not self.vp.is_processing_segments:
            del frame
            return

        # Intercept wrongly arriving frames from the webcam feed
        if self.vp.file_type == "webcam":
            self.store_webcam_frame_to_display(frame)
            return

        draining_tail: bool = self.is_draining_tail()

        # --- STALE-FRAME DETECTION (NEVER EVICT VALID FUTURE FRAMES) ---
        # In normal linear playback (no pending wrap/segment jumps), every frame
        # >= curr is a valid future frame that the decoder has already moved past.
        # Evicting a future frame would permanently stall display_next_frame()
        # once next_frame_to_display reaches that frame number.
        curr: int = self.vp.next_frame_to_display
        if (
            draining_tail
            and getattr(self.vp, "rolling_recording", None) is not None
            and frame_number < curr
        ):
            # A frame arriving after the recording cursor advanced is stale.
            return
        has_nonlinear_path: bool = False
        valid_future_path: set[int] = set()
        linear_tail_start: Optional[int] = None

        if self.vp.file_type == "video":
            with self.state_lock:
                curr = self.vp.next_frame_to_display
                wrap_target: int = self._wrap_frame_target
                jumps: dict[int, int] = self.segment_jumps.copy()

            has_nonlinear_path = wrap_target != -1 or bool(jumps)
            if not has_nonlinear_path:
                # Linear playback: only frames strictly behind the playhead are stale.
                if frame_number < curr:
                    del frame
                    return
            else:
                # Non-linear playback (seamless loop wrap or segment jumps):
                # trace the exact upcoming playhead path with sufficient lookahead
                # to cover all buffered frames without evicting future ones.
                lookahead: int = max(120, len(self.frames_to_display) + 64)
                if (
                    not hasattr(self, "_cached_valid_future_path")
                    or getattr(self, "_cached_path_next_frame", -1) != curr
                    or getattr(self, "_cached_path_wrap", -1) != wrap_target
                    or getattr(self, "_cached_path_jumps", None) != jumps
                    or getattr(self, "_cached_path_lookahead", 0) < lookahead
                ):
                    new_path: set[int] = set()
                    sim_curr: int = curr
                    for _ in range(lookahead):
                        new_path.add(sim_curr)
                        if sim_curr in jumps:
                            sim_curr = jumps[sim_curr]
                        elif wrap_target != -1 and sim_curr == wrap_target:
                            sim_curr = 0
                        else:
                            sim_curr += 1

                    # If no jump or wrap target lies at/ahead of sim_curr, any
                    # frame >= sim_curr is also on the linear tail of the future path.
                    has_ahead_branch = (
                        wrap_target != -1 and wrap_target >= sim_curr
                    ) or any(jump_src >= sim_curr for jump_src in jumps)
                    self._cached_valid_future_path = new_path
                    self._cached_path_next_frame = curr
                    self._cached_path_wrap = wrap_target
                    self._cached_path_jumps = jumps
                    self._cached_path_lookahead = lookahead
                    self._cached_path_linear_tail = (
                        None if has_ahead_branch else sim_curr
                    )

                valid_future_path = self._cached_valid_future_path
                linear_tail_start = getattr(self, "_cached_path_linear_tail", None)

                # Early discard of stale frames completely outside the upcoming path
                if (
                    frame_number not in valid_future_path
                    and (linear_tail_start is None or frame_number < linear_tail_start)
                    and frame_number < curr
                ):
                    del frame
                    return

        with self.state_lock:
            if not (self.vp.processing or self.vp.is_processing_segments):
                del frame
                return
            if self.vp.file_type == "video" and not has_nonlinear_path:
                curr = self.vp.next_frame_to_display
                if frame_number < curr:
                    del frame
                    return
            self.frames_to_display[frame_number] = frame
            self._ready_times.append(time.perf_counter())
            self._frames_ready += 1

            # Evict only genuinely stale frames when the buffer exceeds the soft cap.
            if (
                len(self.frames_to_display) > self.max_frames_to_display_size
                and not draining_tail
            ):
                # Phase 4c: Compute stale keys ONCE outside the eviction loop to achieve O(N) removal
                stale_keys: list[int] = []
                if self.vp.file_type == "video" and has_nonlinear_path:
                    stale_keys = [
                        k
                        for k in self.frames_to_display.keys()
                        if k not in valid_future_path
                        and (linear_tail_start is None or k < linear_tail_start)
                    ]
                else:
                    stale_keys = [k for k in self.frames_to_display.keys() if k < curr]

                while (
                    len(self.frames_to_display) > self.max_frames_to_display_size
                    and stale_keys
                ):
                    oldest: int = min(stale_keys)
                    stale_keys.remove(oldest)
                    if oldest in self.frames_to_display:
                        arr: Union[numpy.ndarray, torch.Tensor] = (
                            self.frames_to_display.pop(oldest)
                        )
                        del arr

            if getattr(self, "_recording_writer_active", False):
                self._recording_cv.notify_all()

    def is_recording_writer_active(self) -> bool:
        """Returns True while the dedicated off-GUI recording writer thread is active."""
        return bool(getattr(self, "_recording_writer_active", False))

    def enqueue_recording_frame(
        self, frame_number: int, frame: Union[numpy.ndarray, torch.Tensor]
    ) -> None:
        """Hands a processed frame directly from a worker thread to the recording writer thread."""
        with self.state_lock:
            if (
                not self._recording_writer_active
                or not (self.vp.processing or self.vp.is_processing_segments)
                or frame_number < self.vp.next_frame_to_display
            ):
                del frame
                return
            self.frames_to_display[frame_number] = frame
            self._recording_cv.notify_all()

    def store_webcam_frame_to_display(self, frame: numpy.ndarray) -> None:
        """Stores a processed webcam frame. Overwrites stale frames so the UI is always real-time."""
        while not self.webcam_frames_to_display.empty():
            try:
                stale_frame = self.webcam_frames_to_display.get_nowait()
                del stale_frame
            except queue.Empty:
                break

        self.webcam_frames_to_display.put(frame)

    # --- PRODUCER (FEEDER THREAD) ---

    def reset_skip_tracking(self) -> None:
        """Clears per-run/per-segment skipped frame counters and tracking set."""
        lock = getattr(self, "state_lock", None)
        if lock is not None:
            with lock:
                self.consecutive_read_errors = 0
                self.skipped_frames.clear()
                self.total_skipped_frames = 0
                self.manual_dropped_skip_count = 0
                self.read_error_skip_count = 0
        else:
            self.consecutive_read_errors = 0
            self.skipped_frames.clear()
            self.total_skipped_frames = 0
            self.manual_dropped_skip_count = 0
            self.read_error_skip_count = 0

    def start_feeder(
        self, mode: str, recording: bool, preserve_skip_counts: bool = False
    ) -> None:
        """Initializes and starts the feeder background thread(s)."""
        print(
            f"[INFO] Starting feeder pipeline (Mode: {mode}, Recording: {recording})..."
        )

        self._preserve_skip_counts_on_start = bool(preserve_skip_counts)

        with self.state_lock:
            self._pending_display_signals = 0
            self._wrap_frame_target = -1
            self.segment_jumps.clear()
            self._consecutive_write_failures = 0
            self._last_applied_display_marker_key = None
            self._pending_preceding_marker_sync = False
            self._webcam_consecutive_read_errors = 0

            self._capped_markers = {}
            if getattr(self.vp, "_used_ffmpeg_cap", False):
                for source_frame in sorted(self.main_window.markers):
                    output_frame = math.ceil(
                        source_frame * self.vp.fps / self.vp.recording_source_fps
                    )
                    self._capped_markers[output_frame] = source_frame
            self._capped_marker_frames = list(self._capped_markers)

        if self.vp.file_type == "webcam":
            # Single stage for real-time webcam (I/O bound to sensor framerate)
            self.feeder_thread = threading.Thread(target=self._feed_webcam, daemon=True)
            self.feeder_thread.start()
        else:
            # Decoupled 2-stage pipeline for video/segments

            # --- DYNAMIC RAW QUEUE SIZING (RAM / VRAM OPTIMIZED) ---
            is_gpu_decode = not self.vp.ffmpeg_input_sp and bool(
                getattr(self.vp.media_capture, "is_gpu_backed", False)
            )
            if is_gpu_decode:
                dynamic_raw_queue_size: int = max(2, min(4, self.vp.num_threads))
            else:
                dynamic_raw_queue_size = max(5, self.vp.num_threads // 2)
            self._last_gpu_preview_update_sec = 0.0

            # Safely reset the intermediate queue AND update its maxsize in-place
            # This prevents reference-bleeding because we never destroy the original queue object.
            with self.raw_frame_queue.mutex:
                self.raw_frame_queue.queue.clear()
                self.raw_frame_queue.maxsize = dynamic_raw_queue_size

                # Unblock any stale threads that might have been waiting during a previous run
                self.raw_frame_queue.not_empty.notify_all()
                self.raw_frame_queue.not_full.notify_all()
                self.raw_frame_queue.all_tasks_done.notify_all()

            self.detector_thread = threading.Thread(
                target=self._detector_loop, daemon=True
            )
            self.detector_thread.start()

            self.feeder_thread = threading.Thread(target=self._decode_loop, daemon=True)
            self.feeder_thread.start()

    def _get_decoder_control(self, key: str, default=None):
        """Read a control value from the thread-safe feeder_control snapshot."""
        lock = getattr(self, "state_lock", None)
        if lock is not None:
            with lock:
                fc = getattr(self.vp, "feeder_control", None)
                if isinstance(fc, dict):
                    return fc.get(key, default)
        else:
            fc = getattr(self.vp, "feeder_control", None)
            if isinstance(fc, dict):
                return fc.get(key, default)
        ctrl = getattr(self.main_window, "control", None)
        if isinstance(ctrl, dict):
            return ctrl.get(key, default)
        return default

    def _open_verified_software_tail(self, frame_number, anchor, target_height):
        """Resume at a tail index only after verifying the preceding decoded frame."""
        path = getattr(self.vp, "media_path", None)
        if not path:
            return None
        capture = cv2.VideoCapture(
            str(path),
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                2000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                1000,
            ],
        )
        verified = False
        try:
            if not capture.isOpened():
                return None
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            previous = frame_number - 1
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, previous):
                return None
            ok, reference = misc_helpers.read_frame(
                capture, self.vp.media_rotation, preview_target_height=target_height
            )
            if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != frame_number:
                return None
            if isinstance(anchor, torch.Tensor):
                if tuple(anchor.shape[1:]) != reference.shape[:2]:
                    return None
            elif anchor.shape != reference.shape:
                return None
            stride = max(1, min(reference.shape[:2]) // 48)
            reference = reference[::stride, ::stride]
            if isinstance(anchor, torch.Tensor):
                anchor = (
                    anchor[:, ::stride, ::stride]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()[..., ::-1]
                )
            else:
                anchor = anchor[::stride, ::stride]
            difference = numpy.abs(reference.astype(numpy.int16) - anchor)
            # The decoders can round RGB conversion slightly differently.
            if numpy.mean(difference) > 6 or numpy.quantile(difference, 0.95) > 20:
                return None
            verified = True
            return capture
        finally:
            if not verified:
                misc_helpers.release_capture(capture)

    def _decode_loop(self) -> None:
        """
        STAGE 1: Dedicated Decoder Thread.
        Reads raw frames from disk/FFmpeg as fast as possible and pushes them to the raw_frame_queue.
        Completely decoupled from the heavy AI inference workers and slider thread limits.
        """
        grouped_launch.ignore_recordings()
        is_segment_mode = self.vp.is_processing_segments
        checkpointed_segment = (
            is_segment_mode and getattr(self.vp, "segment_checkpoint", None) is not None
        )
        checkpointed_recording = getattr(self.vp, "rolling_recording", None) is not None
        expected_end: int = self.vp.max_frame_number if checkpointed_recording else 0
        self.recording_input_eof = None
        self.recording_tail_shortfall = 0
        read_failure_deadline = None
        failed_native_frames: list[int] = []
        capture_positioned = True
        tail_anchor = None
        software_tail = None
        tail_probe_attempted = False
        rolling = getattr(self.vp, "rolling_recording", None)
        grid_fps = float(getattr(rolling, "fps", 0))
        recovery_state = getattr(self.vp, "recovery_state", None)
        fps_grid = (
            rolling.checkpoint
            if rolling is not None
            and self.vp.ffmpeg_input_sp
            and grid_fps.is_integer()
            and grid_fps > 0
            and rolling.checkpoint.data["segments"][0][0] == 0
            and (recovery_state or {}).get("capped_video_offset", 0) == 0
            else None
        )
        is_playing_segments = getattr(self.vp, "is_playing_segments", False)

        def stop_flag_check():
            return (
                self.vp.is_processing_segments
                if is_segment_mode
                else self.vp.processing
            )

        print(
            f"[INFO] Decoder Thread: Starting video read loop (Mode: {'Segment' if is_segment_mode else 'Standard'})."
        )

        self.consecutive_read_errors = 0
        if not getattr(self, "_preserve_skip_counts_on_start", False):
            self.reset_skip_tracking()
        self._preserve_skip_counts_on_start = False

        freeze_input_height = bool(
            getattr(self.vp, "recording", False) or is_segment_mode
        )
        cached_resize_key = (
            self._get_decoder_control("GlobalInputResizeToggle", False),
            self._get_decoder_control("GlobalInputResizeSizeSelection"),
        )
        cached_target_height = self.vp._get_target_input_height()

        # N-M29: Under FFmpeg FPS-cap, current_frame_number is in output-frame space
        # while main_window.dropped_frames stores source-frame indices.
        raw_dropped = set(getattr(self.main_window, "dropped_frames", set()) or set())
        if (
            getattr(self.vp, "_used_ffmpeg_cap", False)
            and hasattr(self.vp, "source_to_output_frame")
            and self.vp.fps > 0
            and self.vp.recording_source_fps > 0
        ):
            dropped_frames_set = {
                int(self.vp.source_to_output_frame(int(f))) for f in raw_dropped
            }
        else:
            dropped_frames_set = {int(f) for f in raw_dropped}

        while stop_flag_check():
            try:
                # 1. Mode-specific stop logic
                if is_segment_mode:
                    if self.vp.current_segment_end_frame is None:
                        time.sleep(0.01)
                        continue
                    if self.vp.current_frame_number > self.vp.current_segment_end_frame:
                        print(
                            f"[INFO] Decoder Thread: Reached end of segment {self.vp.current_segment_index + 1}. Stopping feed."
                        )
                        break
                elif is_playing_segments:
                    # --- Segment Playback Jump Logic ---
                    if self.vp.current_segment_end_frame is None:
                        time.sleep(0.01)
                        continue
                    if self.vp.current_frame_number > self.vp.current_segment_end_frame:
                        next_idx = self.vp.current_segment_index + 1
                        is_playback_loop_enabled = self._get_decoder_control(
                            "VideoPlaybackLoopToggle", False
                        )

                        if next_idx < len(self.vp.segments_to_process):
                            next_start, next_end = self.vp.segments_to_process[next_idx]
                        elif is_playback_loop_enabled:
                            next_idx = 0
                            next_start, next_end = self.vp.segments_to_process[next_idx]
                        else:
                            print(
                                "[INFO] Decoder Thread: Reached end of final playback segment. Stopping feed."
                            )
                            break

                        jump_from = self.vp.current_segment_end_frame
                        jump_to = next_start

                        with self.state_lock:
                            self.segment_jumps[jump_from] = jump_to

                            # Reuse wrap logic to protect frames from buffer eviction during backward jumps
                            if jump_to < jump_from:
                                self._wrap_frame_target = jump_from

                            self.vp.current_segment_index = next_idx
                            self.vp.current_segment_end_frame = next_end
                            self.vp.current_frame_number = jump_to

                        print(
                            f"[INFO] Decoder Thread: Segment jump registered ({jump_from} -> {jump_to})."
                        )
                        misc_helpers.seek_frame(self.vp.media_capture, jump_to)
                        self.consecutive_read_errors = 0
                        continue
                else:
                    if (
                        not checkpointed_recording
                        and self.vp.current_frame_number > self.vp.max_frame_number
                    ):
                        is_playback_loop_enabled = self._get_decoder_control(
                            "VideoPlaybackLoopToggle", False
                        )
                        if is_playback_loop_enabled and not self.vp.recording:
                            print(
                                "[INFO] Decoder Thread: End of media, flowing seamlessly back to start."
                            )
                            with self.state_lock:
                                self._wrap_frame_target = (
                                    self.vp.current_frame_number - 1
                                )
                            self.vp.current_frame_number = 0
                            misc_helpers.seek_frame(self.vp.media_capture, 0)
                            continue
                        else:
                            break

                # 2. Native capture can coalesce consecutive manual drops into one seek.
                drop_current_frame = (
                    is_segment_mode or self.vp.recording
                ) and self.vp.current_frame_number in dropped_frames_set
                if drop_current_frame and not self.vp.ffmpeg_input_sp:
                    # Coalesce consecutive dropped frames into a single seek_frame() call
                    end_limit = (
                        self.vp.current_segment_end_frame
                        if is_segment_mode
                        and self.vp.current_segment_end_frame is not None
                        else math.inf
                        if checkpointed_recording
                        else self.vp.max_frame_number
                    )
                    while (
                        stop_flag_check()
                        and self.vp.current_frame_number in dropped_frames_set
                        and self.vp.current_frame_number <= end_limit
                    ):
                        self._mark_skipped_frame(
                            self.vp.current_frame_number, "manual_drop"
                        )
                        self.vp.current_frame_number += 1
                    if self.vp.current_frame_number <= end_limit:
                        capture = (
                            software_tail
                            if software_tail is not None
                            else self.vp.media_capture
                        )
                        seek_ok = misc_helpers.seek_frame(
                            capture, self.vp.current_frame_number
                        )
                        if checkpointed_recording:
                            capture_positioned = bool(seek_ok)
                    continue

                # 3. Determine Input Resolution (frozen during recording/segment export so
                # FFmpeg rawvideo frame dimensions never change mid-stream)
                if not freeze_input_height:
                    current_resize_key = (
                        self._get_decoder_control("GlobalInputResizeToggle", False),
                        self._get_decoder_control("GlobalInputResizeSizeSelection"),
                    )
                    if current_resize_key != cached_resize_key:
                        cached_resize_key = current_resize_key
                        cached_target_height = self.vp._get_target_input_height()
                target_height = cached_target_height

                # 4. Read Frame (PyNvVideoCodec VRAM path when available, OpenCV/FFmpeg CPU fallback)
                if self.vp.ffmpeg_input_sp:
                    ret, frame_raw = self.vp._read_frame_from_ffmpeg_input_stream()
                    if ret and drop_current_frame:
                        self._mark_skipped_frame(
                            self.vp.current_frame_number, "manual_drop"
                        )
                        self.vp.current_frame_number += 1
                        continue
                elif capture_positioned:
                    capture = (
                        software_tail
                        if software_tail is not None
                        else self.vp.media_capture
                    )
                    ret, frame_raw = misc_helpers.read_frame_gpu(
                        capture,
                        self.vp.media_rotation,
                        preview_target_height=target_height,
                    )
                else:
                    ret, frame_raw = False, None

                if checkpointed_recording and not self.vp.ffmpeg_input_sp and not ret:
                    current = self.vp.current_frame_number
                    remaining = expected_end - current + 1
                    if (
                        not tail_probe_attempted
                        and not failed_native_frames
                        and 0 < remaining <= TAIL_TOLERANCE
                        and tail_anchor is not None
                        and tail_anchor[0] == current - 1
                    ):
                        tail_probe_attempted = True
                        try:
                            software_tail = self._open_verified_software_tail(
                                current, tail_anchor[1], target_height
                            )
                        except (cv2.error, OSError) as exc:
                            print(
                                f"[WARN] Decoder Thread: software tail check failed: {exc}"
                            )
                        tail_anchor = None
                        if software_tail is not None:
                            print(
                                "[INFO] Decoder Thread: software decoder matched the preceding "
                                f"frame; checking the tail from frame {current}."
                            )
                            capture_positioned = True
                            ret, frame_raw = misc_helpers.read_frame(
                                software_tail,
                                self.vp.media_rotation,
                                preview_target_height=target_height,
                            )
                # 5. Handle Read Errors and EOF
                if not ret:
                    if self.vp.ffmpeg_input_sp:
                        planned_end = (
                            expected_end
                            if checkpointed_recording
                            else self.vp.max_frame_number
                        )
                        remaining_frames = (
                            planned_end - self.vp.current_frame_number + 1
                        )
                        if checkpointed_recording:
                            try:
                                exit_code = self.vp.ffmpeg_input_sp.wait(timeout=0.25)
                            except subprocess.TimeoutExpired:
                                exit_code = None
                            clean_eof = (
                                exit_code == 0
                                and not getattr(
                                    self.vp, "ffmpeg_input_read_failed", False
                                )
                                and remaining_frames <= 1
                            )
                        else:
                            exit_code = None
                            clean_eof = (
                                drop_current_frame and not checkpointed_segment
                            ) or remaining_frames <= MAX_CONSECUTIVE_ERRORS + 1
                        if clean_eof:
                            print(
                                "[INFO] Decoder Thread: FFmpeg input stream EOF reached "
                                f"at output frame {self.vp.current_frame_number} "
                                f"(expected end={planned_end})."
                            )
                        else:
                            self.consecutive_read_errors += 1
                            self._mark_skipped_frame(
                                self.vp.current_frame_number, "read_error"
                            )
                            self.stopped_by_error_limit = True
                            print(
                                "[WARN] Decoder Thread: FFmpeg input stopped "
                                f"at frame {self.vp.current_frame_number}, expected through "
                                f"{planned_end} (exit={exit_code}, "
                                f"remaining={remaining_frames})."
                            )
                        fn = self.vp.current_frame_number
                        with self.state_lock:
                            last_read = fn - 1
                            if not checkpointed_recording:
                                last_read = max(
                                    self.vp.next_frame_to_display - 1, last_read
                                )
                            # The cap is a stream. Its actual EOF defines the final
                            # frame, and the consumer must still drain queued frames.
                            if (
                                is_segment_mode
                                and self.vp.current_segment_end_frame is not None
                            ):
                                self.vp.current_segment_end_frame = min(
                                    self.vp.current_segment_end_frame, last_read
                                )
                            else:
                                self.vp.max_frame_number = (
                                    last_read
                                    if checkpointed_recording
                                    else min(self.vp.max_frame_number, last_read)
                                )
                            self.recording_input_eof = clean_eof
                        break

                    fn = self.vp.current_frame_number
                    if checkpointed_recording:
                        failed_native_frames.append(fn)
                        first_failure = failed_native_frames[0]
                        now = time.monotonic()
                        if read_failure_deadline is None:
                            read_failure_deadline = now + RECORDING_READ_RETRY_SECONDS
                        self.consecutive_read_errors += 1
                        attempt_limit = (
                            TAIL_READ_ATTEMPTS
                            if first_failure >= expected_end - TAIL_TOLERANCE
                            else MAX_CONSECUTIVE_ERRORS
                        )
                        if (
                            self.consecutive_read_errors >= attempt_limit
                            or now >= read_failure_deadline
                        ):
                            shortfall = expected_end - first_failure + 1
                            accepted_tail = (
                                software_tail is not None
                                and 0 < shortfall <= TAIL_TOLERANCE
                            )
                            clean_eof = first_failure > expected_end or accepted_tail
                            with self.state_lock:
                                self.vp.max_frame_number = first_failure - 1
                                self.recording_input_eof = clean_eof
                                self.recording_tail_shortfall = (
                                    shortfall if accepted_tail else 0
                                )
                                self.stopped_by_error_limit = not clean_eof
                            if clean_eof:
                                self.consecutive_read_errors = 0
                                if accepted_tail:
                                    print(
                                        f"[INFO] Decoder Thread: accepting verified short tail at frame "
                                        f"{first_failure}; estimated shortfall={shortfall} "
                                        f"(tolerance={TAIL_TOLERANCE})."
                                    )
                                else:
                                    print(
                                        f"[INFO] Decoder Thread: reached input end at frame {first_failure}."
                                    )
                            else:
                                print(
                                    "[WARN] Decoder Thread: recording stopped after failed reads "
                                    f"at frame {first_failure} (expected end={expected_end})."
                                )
                            break
                        self.vp.current_frame_number += 1
                        capture = (
                            software_tail
                            if software_tail is not None
                            else self.vp.media_capture
                        )
                        capture_positioned = bool(
                            misc_helpers.seek_frame(
                                capture, self.vp.current_frame_number
                            )
                        )
                        continue
                    if (
                        is_playing_segments
                        or (is_segment_mode and not checkpointed_segment)
                    ) and self.vp.current_segment_end_frame is not None:
                        if fn >= self.vp.current_segment_end_frame - TAIL_TOLERANCE:
                            if is_playing_segments:
                                print(
                                    f"[INFO] Decoder Thread: Read failure near playback segment tail (frame={fn}). Forcing segment jump."
                                )
                                next_idx = self.vp.current_segment_index + 1
                                is_playback_loop_enabled = self._get_decoder_control(
                                    "VideoPlaybackLoopToggle", False
                                )
                                if next_idx < len(self.vp.segments_to_process):
                                    next_start, next_end = self.vp.segments_to_process[
                                        next_idx
                                    ]
                                elif (
                                    is_playback_loop_enabled
                                    and self.vp.segments_to_process
                                ):
                                    next_idx = 0
                                    next_start, next_end = self.vp.segments_to_process[
                                        next_idx
                                    ]
                                else:
                                    with self.state_lock:
                                        clamped_end = max(
                                            self.vp.next_frame_to_display - 1, fn - 1
                                        )
                                        self.vp.current_segment_end_frame = min(
                                            self.vp.current_segment_end_frame,
                                            clamped_end,
                                        )
                                        self.vp.max_frame_number = min(
                                            self.vp.max_frame_number, clamped_end
                                        )
                                    break

                                jump_to = next_start
                                with self.state_lock:
                                    # M-01: Single atomic lock so display_next_frame cannot advance
                                    # past jump_from in between. If next_frame_to_display >= fn,
                                    # jump_from failed to decode and will never enter frames_to_display,
                                    # so mark it skipped so display_next_frame fires the jump immediately.
                                    jump_from = max(
                                        self.vp.next_frame_to_display, fn - 1
                                    )
                                    self.segment_jumps[jump_from] = jump_to
                                    if jump_from >= fn:
                                        self.skipped_frames.add(jump_from)
                                    if jump_to < jump_from:
                                        self._wrap_frame_target = jump_from
                                    self.vp.current_segment_index = next_idx
                                    self.vp.current_segment_end_frame = next_end
                                    self.vp.current_frame_number = jump_to
                                misc_helpers.seek_frame(self.vp.media_capture, jump_to)
                                self.consecutive_read_errors = 0
                                continue
                            else:
                                with self.state_lock:
                                    clamped_end = max(
                                        self.vp.next_frame_to_display - 1, fn - 1
                                    )
                                    self.vp.current_segment_end_frame = min(
                                        self.vp.current_segment_end_frame, clamped_end
                                    )
                                    self.vp.current_frame_number = clamped_end + 1
                                print(
                                    f"[INFO] Decoder Thread: Treat read failure near segment tail as EOF (frame={fn})."
                                )
                                break

                    if (
                        not is_segment_mode
                        and fn >= self.vp.max_frame_number - TAIL_TOLERANCE
                    ):
                        is_playback_loop_enabled = self._get_decoder_control(
                            "VideoPlaybackLoopToggle", False
                        )
                        if (
                            is_playback_loop_enabled
                            and not self.vp.recording
                            and fn > 0
                        ):
                            print(
                                f"[INFO] Decoder Thread: Read failure near file end (frame={fn}/{self.vp.max_frame_number}), flowing seamlessly to start."
                            )
                            with self.state_lock:
                                self._wrap_frame_target = fn - 1
                            self.vp.current_frame_number = 0
                            misc_helpers.seek_frame(self.vp.media_capture, 0)
                            self.consecutive_read_errors = 0
                            continue
                        else:
                            print(
                                f"[INFO] Decoder Thread: Read failure near file end (frame={fn}/{self.vp.max_frame_number}), treating as EOF."
                            )
                            with self.state_lock:
                                clamped_end = max(
                                    self.vp.next_frame_to_display - 1, fn - 1
                                )
                                self.vp.max_frame_number = min(
                                    self.vp.max_frame_number, clamped_end
                                )
                            break

                    self.consecutive_read_errors += 1
                    self._mark_skipped_frame(self.vp.current_frame_number, "read_error")

                    if self.consecutive_read_errors > MAX_CONSECUTIVE_ERRORS:
                        print(
                            f"[INFO] Decoder Thread: Too many consecutive read errors ({self.consecutive_read_errors}). Stopping."
                        )
                        try:
                            near_eof = fn >= self.vp.max_frame_number - TAIL_TOLERANCE
                        except Exception:
                            near_eof = False

                        if not near_eof:
                            self.stopped_by_error_limit = True

                        with self.state_lock:
                            clamped_end = max(self.vp.next_frame_to_display - 1, fn - 1)
                            if (
                                is_segment_mode
                                and self.vp.current_segment_end_frame is not None
                            ):
                                self.vp.current_segment_end_frame = min(
                                    self.vp.current_segment_end_frame, clamped_end
                                )
                            else:
                                self.vp.max_frame_number = min(
                                    self.vp.max_frame_number, clamped_end
                                )

                        # Do NOT clear is_processing_segments here: current_segment_end_frame
                        # was clamped above so breaking triggers clean tail drain -> _incomplete.
                        break

                    print(
                        f"[WARN] Decoder Thread: Skipping unreadable frame {self.vp.current_frame_number}."
                    )
                    self.vp.current_frame_number += 1
                    misc_helpers.seek_frame(
                        self.vp.media_capture, self.vp.current_frame_number
                    )
                    continue

                if frame_raw is None:
                    continue

                if failed_native_frames:
                    for frame in failed_native_frames:
                        self._mark_skipped_frame(frame, "read_error")
                    failed_native_frames.clear()
                self.consecutive_read_errors = 0
                read_failure_deadline = None
                frame_num_to_process = self.vp.current_frame_number
                if (
                    checkpointed_recording
                    and not self.vp.ffmpeg_input_sp
                    and not tail_probe_attempted
                    and frame_num_to_process >= expected_end - TAIL_TOLERANCE
                ):
                    tail_anchor = (frame_num_to_process, frame_raw)
                if fps_grid is not None and frame_num_to_process % int(grid_fps) == 0:
                    try:
                        fps_grid.remember_fps_frame(frame_num_to_process, frame_raw)
                    except OSError as exc:
                        print(
                            f"[WARN] Recovery: could not save FPS grid signature: {exc}"
                        )
                        fps_grid = None
                if (
                    checkpointed_recording
                    and frame_num_to_process > self.vp.max_frame_number
                ):
                    with self.state_lock:
                        self.vp.max_frame_number = frame_num_to_process

                # 6. Push to Intermediate Queue
                # We use a loop with timeout so the thread can gracefully exit if stop_flag_check() becomes False
                while stop_flag_check():
                    try:
                        self.raw_frame_queue.put(
                            (frame_num_to_process, frame_raw), timeout=0.5
                        )
                        self.vp.current_frame_number += 1
                        break
                    except queue.Full:
                        continue

            except Exception as e:
                from app.processors.video_utils.recovery_session import (
                    exit_on_cuda_error,
                )

                exit_on_cuda_error(e)
                print(
                    f"[ERROR] Error in _decode_loop (Mode: {'Segment' if is_segment_mode else 'Standard'}): {e}"
                )
                fatal_sig = getattr(self.vp, "fatal_processing_error_signal", None)
                if fatal_sig is not None and hasattr(fatal_sig, "emit"):
                    try:
                        fatal_sig.emit(f"Video decoder loop failed: {e}")
                    except Exception:
                        pass
                break

        # --- SHUTDOWN & CLEANUP ---
        if software_tail is not None:
            misc_helpers.release_capture(software_tail)
        print("[INFO] Decoder Thread finished.")

        if self.total_skipped_frames > 0:
            print(
                f"[INFO] Decoder Thread skipped a total of {self.total_skipped_frames} frames."
            )

        # Emit Poison Pill to safely shut down the Detector Thread
        while True:
            det_thread = getattr(self.vp, "detector_thread", None)
            if det_thread is not None and not det_thread.is_alive():
                break
            # If the user pressed stop, immediately purge the queue to push the poison pill instantly,
            # bypassing the natural backpressure mechanism.
            if not stop_flag_check():
                with self.raw_frame_queue.mutex:
                    self.raw_frame_queue.queue.clear()
                    if hasattr(self.raw_frame_queue, "unfinished_tasks"):
                        self.raw_frame_queue.unfinished_tasks = 0
                    if hasattr(self.raw_frame_queue, "not_full"):
                        self.raw_frame_queue.not_full.notify_all()

            try:
                self.raw_frame_queue.put(None, timeout=0.5)
                break
            except queue.Full:
                if not stop_flag_check():
                    break
                continue

    def _mark_skipped_frame(self, frame_number: int, reason: str) -> None:
        """Tracks corrupted/skipped frames to ensure the PostProcessor can perfectly sync the audio later."""
        lock = getattr(self, "state_lock", None)
        if lock is not None:
            with lock:
                self.skipped_frames.add(frame_number)
                self.total_skipped_frames += 1
                if reason == "manual_drop":
                    self.manual_dropped_skip_count += 1
                elif reason == "read_error":
                    self.read_error_skip_count += 1
                if getattr(self, "_recording_writer_active", False):
                    self._recording_cv.notify_all()
        else:
            self.skipped_frames.add(frame_number)
            self.total_skipped_frames += 1
            if reason == "manual_drop":
                self.manual_dropped_skip_count += 1
            elif reason == "read_error":
                self.read_error_skip_count += 1

    def _allocate_ring_buffer(
        self, frame_shape: Tuple[int, ...], count: int
    ) -> list[numpy.ndarray]:
        """Allocates a ring buffer of uint8 frames, falling back to pageable RAM if pinned allocation fails."""
        mp = getattr(self.main_window, "models_processor", None)
        device_type = getattr(mp, "device_type", "cuda")
        use_pinned = (
            device_type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        )
        buffers: list[numpy.ndarray] = []
        warned_pinned_fallback = False
        for _ in range(count):
            if use_pinned:
                try:
                    t = torch.empty(frame_shape, dtype=torch.uint8).pin_memory()
                    buffers.append(t.numpy())
                    continue
                except (RuntimeError, MemoryError, OSError) as e:
                    use_pinned = False
                    if not warned_pinned_fallback:
                        warned_pinned_fallback = True
                        print(
                            f"[WARN] Pinned memory allocation failed for shape {frame_shape} ({e}); "
                            "falling back to pageable host RAM for remaining ring buffer slots."
                        )
            buffers.append(numpy.empty(frame_shape, dtype=numpy.uint8))
        return buffers

    def _pull_ahead(
        self,
        prefetcher: DetectionPrefetcher,
        frames: "deque[tuple]",
        limit: int = LOOKAHEAD,
    ) -> None:
        """Takes the next frames from the decoder, without waiting if one is there."""
        while len(frames) < limit and (not frames or frames[-1][0] is not None):
            try:
                item = self.raw_frame_queue.get(
                    block=not frames, timeout=None if frames else 0.2
                )
            except queue.Empty:
                return
            search = None
            if item is not None:
                with self.state_lock:
                    control = fast_state_copy(self.feeder_control)
                swapping = control is not None and (
                    control.get("swap_enabled", True)
                    or control.get("edit_enabled", False)
                )
                if swapping and len(self.main_window.target_faces) > 0:
                    search = prefetcher.submit(item[1], control)
            frames.append((item, search))
            if search is None:
                return  # Nothing to gain by keeping more frames in memory

    @staticmethod
    def _result_ahead(search: Any) -> Any:
        """The faces found in advance, or None: the frame is then searched as usual."""
        if search is None:
            return None
        try:
            return search.result()
        except Exception as error:
            print(f"[WARN] Face search in advance failed: {error}")
            return None

    def _detector_loop(self) -> None:
        """
        STAGE 2: Dedicated Detector Thread.
        Pulls raw frames from the raw_frame_queue, checks RAM/VRAM safety limits,
        isolates UI state, runs Sequential Detection, and feeds the WorkerPool.
        This isolates GPU-bound detection from I/O-bound decoding.
        """
        grouped_launch.ignore_recordings()
        is_segment_mode = self.vp.is_processing_segments

        def stop_flag_check():
            return (
                self.vp.is_processing_segments
                if is_segment_mode
                else self.vp.processing
            )

        print(
            f"[INFO] Detector Thread: Starting detection loop (Mode: {'Segment' if is_segment_mode else 'Standard'})."
        )

        # --- ISOLATED PERSISTENT CUDA STREAM (M-17 multi-GPU safe) ---
        mp = getattr(self.main_window, "models_processor", None)
        device_type = getattr(mp, "device_type", "cuda")
        gpu_id = getattr(mp, "gpu_id", 0)
        detector_stream: Optional[torch.cuda.Stream] = None
        if device_type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.set_device(gpu_id)
            except Exception:
                pass
            if (
                self._detector_stream is None
                or getattr(self, "_detector_stream_gpu_id", None) != gpu_id
            ):
                self._detector_stream = torch.cuda.Stream(device=gpu_id)
                self._detector_stream_gpu_id = gpu_id
            detector_stream = self._detector_stream
            torch.cuda.set_stream(detector_stream)

        last_marker_key: Optional[int] = None
        last_marker_obj_id: Optional[int] = None
        prev_frame_num: Optional[int] = None
        rolling = getattr(self.vp, "rolling_recording", None)
        resume_at = rolling.next_frame if rolling is not None else None
        restore_preceding_marker = (
            rolling is not None
            and resume_at is not None
            and resume_at > rolling.checkpoint.data["segments"][0][0]
        )
        self.ui_state_is_dirty = True
        current_frame_shape: Optional[Tuple[int, ...]] = None

        min_safe_buffer: int = max(self.vp.num_threads * 2, 6)
        MIN_FREE_RAM_BYTES: int = 2500 * 1024 * 1024  # 2.5 GB
        last_mem_check_time: float = 0.0
        is_ram_safe: bool = True
        is_vram_safe: bool = True
        cached_shape_for_limit: Optional[Tuple[Tuple[int, ...], bool]] = None
        dynamic_buffer_limit: int = self.vp.max_display_buffer_size

        def current_settings() -> Any:
            control = self.feeder_control
            return settings_key(control) if isinstance(control, Mapping) else None

        prefetcher = DetectionPrefetcher(
            self.vp.sequential_detector, device_type, gpu_id, current_settings
        )
        frames_ahead: deque[tuple[Any, Any]] = deque()
        # Tracked frames that wait for their landmarks: (task, steps, future, resets).
        unfinished: deque[tuple[tuple, Any, Any, int]] = deque()
        last_settings: Any = None
        search_limit = 0

        handed_over = 0
        first_hand_over = 0.0
        ready_before = self._frames_ready
        starting = self.vp.file_type == "video" and not (
            self.vp.recording or self.vp.is_processing_segments
        )

        def hand_over(task: tuple) -> None:
            nonlocal handed_over, first_hand_over, starting
            # Playback starts with a few frames, then more and more: given all at once,
            # they share the card and the first one is ready as late as the last.
            first_hand_over = first_hand_over or time.perf_counter()
            while starting and stop_flag_check():
                ready = self._frames_ready - ready_before
                starting = (
                    ready < self.vp.num_threads
                    and time.perf_counter() - first_hand_over < _START_LIMIT_SEC
                )
                if handed_over < _FIRST_FRAMES + 2 * ready:
                    break
                time.sleep(0.002)
            handed_over += 1
            # Wrapped in a timeout loop to allow thread shutdown during queue backpressure
            while stop_flag_check():
                try:
                    self.vp.frame_queue.put(task, timeout=0.5)
                    return
                except queue.Full:
                    continue

        def finish_frames(keep: int) -> None:
            """Smooths and hands over the frames whose landmarks are there; waits for
            them while more than ``keep`` frames are unfinished."""
            detector = self.vp.sequential_detector
            while unfinished and stop_flag_check():
                task, steps, landmarks, tracked_at = unfinished[0]
                if len(unfinished) <= keep and not landmarks.done():
                    return
                unfinished.popleft()
                landmarks.result()
                detector.remember_frame(
                    self.vp.media_path, task[0], task[3], detector.SMOOTHING_STATE
                )
                bundle = detector.smoothing_step(steps, tracked_at)
                hand_over((*task, bundle))

        while stop_flag_check():
            try:
                # 0. Guard: feeder_parameters must be initialised
                if self.feeder_parameters is None:
                    time.sleep(0.005)
                    continue

                # 1. Pull from Stage 1 (Decoder), and look for the faces of the next
                # frames meanwhile
                finish_frames(LANDMARK_FRAMES - 1)
                # One more at each frame: the first one gets the card for itself, so
                # playback starts at once.
                search_limit = min(LOOKAHEAD, search_limit + 1)
                self._pull_ahead(prefetcher, frames_ahead, search_limit)
                if not frames_ahead:
                    finish_frames(0)
                    continue
                raw_item, search = frames_ahead.popleft()
                if raw_item is None:
                    finish_frames(0)

                # Poison Pill from Decoder indicates EOF or Stop
                if raw_item is None:
                    print("[INFO] Detector Thread: Received poison pill. Exiting loop.")
                    break

                frame_num_to_process, frame_raw = raw_item
                is_non_contiguous = (
                    prev_frame_num is not None
                    and frame_num_to_process != prev_frame_num + 1
                )
                if is_non_contiguous:
                    finish_frames(0)  # they belong to the pictures before the jump
                    self.vp.sequential_detector.reset_state()
                    from app.processors import iris_color

                    iris_color.reset_temporal_states(self.vp.main_window)
                prev_frame_num = frame_num_to_process
                is_gpu_frame = isinstance(frame_raw, torch.Tensor)
                if is_gpu_frame:
                    # GPU decoded tensor is [C, H, W] RGB uint8; normalize shape to (H, W, C) for budget math
                    current_frame_shape = (
                        int(frame_raw.shape[1]),
                        int(frame_raw.shape[2]),
                        int(frame_raw.shape[0]),
                    )
                else:
                    current_frame_shape = frame_raw.shape

                # 2. Buffer control (Adaptive VRAM & RAM Safety Net)
                shape_limit_key = (current_frame_shape, is_gpu_frame)
                if shape_limit_key != cached_shape_for_limit:
                    cached_shape_for_limit = shape_limit_key
                    dynamic_buffer_limit = self._get_dynamic_max_buffer_size(
                        current_frame_shape,
                        is_gpu_frame=is_gpu_frame,
                    )

                while stop_flag_check():
                    pending_worker_tasks = (
                        self.vp._safe_unfinished_tasks()
                        if hasattr(self.vp, "_safe_unfinished_tasks")
                        else self.vp.frame_queue.qsize()
                    )
                    with self.state_lock:
                        pending_signals = self._pending_display_signals
                    in_flight_frames: int = (
                        len(self.frames_to_display)
                        + pending_worker_tasks
                        + pending_signals
                    )

                    # Dynamic Enqueue limit (Lightweight integer comparison, checked every 20ms)
                    if in_flight_frames >= dynamic_buffer_limit:
                        time.sleep(0.02)
                        continue

                    # Memory Emergency Guards (Heavyweight OS/Driver calls, throttled to 2Hz)
                    if in_flight_frames > min_safe_buffer:
                        current_time = time.perf_counter()

                        # Only query psutil and CUDA driver every 0.5 seconds across all frames
                        if current_time - last_mem_check_time > 0.5:
                            is_ram_safe = (
                                psutil.virtual_memory().available >= MIN_FREE_RAM_BYTES
                            )

                            if (
                                device_type == "cuda"
                                and torch.cuda.is_available()
                                and torch.cuda.is_initialized()
                            ):
                                free_vram_os, _ = torch.cuda.mem_get_info(gpu_id)
                                pytorch_cached_free = max(
                                    0,
                                    torch.cuda.memory_reserved(gpu_id)
                                    - torch.cuda.memory_allocated(gpu_id),
                                )
                                is_vram_safe = (
                                    free_vram_os + pytorch_cached_free
                                ) >= 1073741824

                            last_mem_check_time = current_time

                        if not is_ram_safe or not is_vram_safe:
                            search_limit = 0  # starts again with one frame
                            time.sleep(0.05)
                            continue

                    break  # Safe to proceed

                if not stop_flag_check():
                    break

                local_params_for_worker: FacesParametersTypes
                local_control_for_worker: ControlTypes

                # 3. State Isolation (Preventing Thread Bleed)
                with self.state_lock:
                    # N-H30 / N-H31: On backwards wrap or non-contiguous jump, reset
                    # applied marker tracking and resolve nearest preceding marker.
                    if is_non_contiguous:
                        last_marker_key = None
                        last_marker_obj_id = None
                    marker_key = self._resolve_marker_frame(
                        frame_num_to_process,
                        include_preceding=is_non_contiguous or restore_preceding_marker,
                    )
                    restore_preceding_marker = False
                    marker_data = (
                        self.main_window.markers.get(marker_key)
                        if marker_key is not None
                        else None
                    )
                    if marker_data is not None and (
                        marker_key != last_marker_key
                        or id(marker_data) != last_marker_obj_id
                    ):
                        print(
                            f"[INFO] Frame {frame_num_to_process} applying marker (key={marker_key}). Updating feeder state."
                        )
                        active_face_ids = [
                            str(fid)
                            for fid in getattr(
                                self.main_window, "target_faces", {}
                            ).keys()
                        ]
                        self.feeder_parameters, self.feeder_control = (
                            video_control_actions.merge_marker_state(
                                self.feeder_parameters
                                if self.feeder_parameters is not None
                                else cast(FacesParametersTypes, {}),
                                self.feeder_control
                                if self.feeder_control is not None
                                else cast(ControlTypes, {}),
                                marker_data,
                                getattr(self.main_window, "parameter_widgets", None),
                                getattr(self.main_window, "default_parameters", {}),
                                active_face_ids,
                            )
                        )
                        last_marker_key = marker_key
                        last_marker_obj_id = id(marker_data)
                        self.ui_state_is_dirty = True

                    if getattr(self, "ui_state_is_dirty", True) or not hasattr(
                        self, "_cached_params"
                    ):
                        self._cached_params = fast_state_copy(self.feeder_parameters)
                        self._cached_control = fast_state_copy(self.feeder_control)
                        self.ui_state_is_dirty = False
                        print("[INFO] Global State changed : Dirty flag cleared")

                    if isinstance(self._cached_control, dict):
                        local_control_for_worker = cast(
                            ControlTypes, self._cached_control.copy()
                        )
                    elif isinstance(self._cached_control, Mapping):
                        local_control_for_worker = cast(
                            ControlTypes, dict(self._cached_control)
                        )
                    else:
                        local_control_for_worker = fast_state_copy(self._cached_control)

                    local_params_for_worker = cast(FacesParametersTypes, {})
                    if self._cached_params is not None:
                        for face_id, face_data in self._cached_params.items():
                            if isinstance(
                                face_data, (dict, misc_helpers.ParametersDict)
                            ):
                                local_params_for_worker[face_id] = cast(
                                    Any, face_data.copy()
                                )
                            elif isinstance(face_data, Mapping):
                                local_params_for_worker[face_id] = cast(
                                    Any, dict(face_data)
                                )
                            else:
                                local_params_for_worker[face_id] = face_data

                cross_gpu_copied = False
                if is_gpu_frame:
                    # Zero-copy VRAM path: ensure frame tensor lives on models_processor.device
                    # so multi-GPU setups never hit cross-device errors in SequentialDetector.
                    mp = getattr(self.main_window, "models_processor", None)
                    mp_device = getattr(mp, "device", None)
                    if mp_device is not None:
                        try:
                            target_dev = torch.device(mp_device)
                            if frame_raw.device != target_dev:
                                frame_raw = frame_raw.to(target_dev, non_blocking=True)
                                cross_gpu_copied = True
                        except Exception:
                            pass
                    frame_for_worker: Union[numpy.ndarray, torch.Tensor] = frame_raw
                    frame_rgb_cpu: Optional[numpy.ndarray] = None
                    frame_tensor_gpu: Optional[torch.Tensor] = frame_raw
                else:
                    # CPU fallback path: Zero-copy pinned RGB ring buffer for fast CPU->GPU DMA transfers
                    required_ring_len = (
                        dynamic_buffer_limit
                        + self.vp.num_threads
                        + 6
                        + LANDMARK_FRAMES
                    )
                    if (
                        not hasattr(self, "_video_pinned_ring_buffer")
                        or getattr(self, "_video_pinned_ring_shape", None)
                        != current_frame_shape
                        or len(getattr(self, "_video_pinned_ring_buffer", []))
                        < required_ring_len
                    ):
                        self._video_pinned_ring_shape = current_frame_shape
                        if hasattr(self, "_video_pinned_ring_buffer") and isinstance(
                            self._video_pinned_ring_buffer, list
                        ):
                            self._video_pinned_ring_buffer.clear()
                        self._video_pinned_ring_buffer = self._allocate_ring_buffer(
                            current_frame_shape, required_ring_len
                        )
                        self._video_pinned_ring_idx = 0

                    frame_rgb_cpu = self._video_pinned_ring_buffer[
                        self._video_pinned_ring_idx
                    ]
                    self._video_pinned_ring_idx = (
                        self._video_pinned_ring_idx + 1
                    ) % len(self._video_pinned_ring_buffer)
                    cv2.cvtColor(frame_raw, cv2.COLOR_BGR2RGB, dst=frame_rgb_cpu)
                    frame_for_worker = frame_rgb_cpu
                    frame_tensor_gpu = None

                # 4. Sequential Detection Check & M-03 UI toggle snapshot (plain Python bools only; never touch Qt widgets off GUI thread)
                is_swap_active = (
                    bool(local_control_for_worker["swap_enabled"])
                    if "swap_enabled" in local_control_for_worker
                    else bool(getattr(self.main_window, "swap_faces_enabled", True))
                )
                is_edit_active = (
                    bool(local_control_for_worker["edit_enabled"])
                    if "edit_enabled" in local_control_for_worker
                    else bool(getattr(self.main_window, "edit_faces_enabled", False))
                )
                local_control_for_worker["swap_enabled"] = is_swap_active
                local_control_for_worker["edit_enabled"] = is_edit_active
                if "is_view_face_compare" not in local_control_for_worker:
                    local_control_for_worker["is_view_face_compare"] = bool(
                        getattr(self.main_window, "view_face_compare_enabled", False)
                    )
                if "is_view_face_mask" not in local_control_for_worker:
                    local_control_for_worker["is_view_face_mask"] = bool(
                        getattr(self.main_window, "view_face_mask_enabled", False)
                    )

                show_bboxes = bool(
                    local_control_for_worker.get(
                        "ShowAllDetectedFacesBBoxToggle", False
                    )
                    or local_control_for_worker.get("ShowByteTrackBBoxToggle", False)
                )

                detections_bundle: FrameDetections | None = None
                if (
                    len(self.main_window.target_faces) > 0
                    and (is_swap_active or is_edit_active)
                ) or show_bboxes:
                    self.vp._video_had_targets = True
                    run_bundle_fn = getattr(
                        self.vp.sequential_detector, "run_bundle", None
                    )
                    ahead = self._result_ahead(search)
                    settings = settings_key(local_control_for_worker)
                    if (
                        ahead is not None
                        and frame_tensor_gpu is None
                        and settings == ahead.settings == last_settings
                    ):
                        detector = self.vp.sequential_detector
                        detector.remember_frame(
                            self.vp.media_path,
                            frame_num_to_process,
                            local_control_for_worker,
                            detector.TRACKING_STATE,
                        )
                        tracked_at = detector.resets
                        steps = detector.track_step(
                            frame_rgb=frame_rgb_cpu,
                            local_control_for_worker=local_control_for_worker,
                            local_params_for_worker=local_params_for_worker,
                            is_master_edit_active=is_edit_active,
                            frame_number=frame_num_to_process,
                            ahead=ahead,
                        )
                        unfinished.append(
                            (
                                (
                                    frame_num_to_process,
                                    frame_for_worker,
                                    local_params_for_worker,
                                    local_control_for_worker,
                                ),
                                steps,
                                prefetcher.submit_landmarks(steps),
                                tracked_at,
                            )
                        )
                        continue
                    # New settings, or nothing found in advance: one frame at a time.
                    finish_frames(0)
                    last_settings = settings
                    if callable(run_bundle_fn):
                        self.vp.sequential_detector.remember_frame(
                            self.vp.media_path,
                            frame_num_to_process,
                            local_control_for_worker,
                        )
                        detections_bundle = run_bundle_fn(
                            frame_rgb=frame_rgb_cpu,
                            local_control_for_worker=local_control_for_worker,
                            local_params_for_worker=local_params_for_worker,
                            is_master_edit_active=is_edit_active,
                            frame_tensor=frame_tensor_gpu,
                            frame_number=frame_num_to_process,
                            ahead=ahead,
                        )
                    else:
                        bboxes, kpss_5, kpss, kpss_203 = (
                            self.vp.sequential_detector.run(
                                frame_rgb=frame_rgb_cpu,
                                local_control_for_worker=local_control_for_worker,
                                local_params_for_worker=local_params_for_worker,
                                is_master_edit_active=is_edit_active,
                                frame_tensor=frame_tensor_gpu,
                                frame_number=frame_num_to_process,
                            )
                        )
                        if bboxes is not None:
                            detections_bundle = FrameDetections(
                                bboxes=bboxes,
                                kpss_5=kpss_5,
                                kpss=kpss,
                                kpss_203=kpss_203,
                                embeddings=getattr(
                                    self.vp.sequential_detector,
                                    "_last_frame_face_embeddings",
                                    None,
                                ),
                                face_metadata=list(
                                    getattr(
                                        self.vp.sequential_detector,
                                        "_last_frame_face_metadata",
                                        None,
                                    )
                                    or []
                                ),
                                head_bboxes=getattr(
                                    self.vp.sequential_detector,
                                    "_last_frame_head_bboxes",
                                    None,
                                ),
                            )
                else:
                    finish_frames(0)
                    # N-H34: When SequentialDetector is skipped after an async cross-GPU
                    # copy on detector_stream, sync before handing frame_raw to FrameWorker.
                    if cross_gpu_copied and detector_stream is not None:
                        detector_stream.synchronize()
                    detections_bundle = FrameDetections(
                        bboxes=numpy.empty((0, 4), dtype=numpy.float32),
                        kpss_5=numpy.empty((0, 5, 2), dtype=numpy.float32),
                        kpss=numpy.empty((0, 68, 2), dtype=numpy.float32),
                        kpss_203=numpy.empty((0, 203, 2), dtype=numpy.float32),
                    )

                    if self.vp._video_had_targets:
                        self.vp.sequential_detector.reset_state()
                        from app.processors import iris_color

                        iris_color.reset_temporal_states(self.vp.main_window)
                        self.vp._video_had_targets = False

                if cross_gpu_copied and detector_stream is not None:
                    detector_stream.synchronize()

                task = (
                    frame_num_to_process,
                    frame_for_worker,
                    local_params_for_worker,
                    local_control_for_worker,
                    detections_bundle,
                )

                # 5. Feed WorkerPool
                hand_over(task)

            except Exception as e:
                from app.processors.video_utils.recovery_session import (
                    exit_on_cuda_error,
                )

                exit_on_cuda_error(e)
                print(
                    f"[ERROR] Error in _detector_loop (Mode: {'Segment' if is_segment_mode else 'Standard'}): {e}"
                )
                fatal_sig = getattr(self.vp, "fatal_processing_error_signal", None)
                if fatal_sig is not None and hasattr(fatal_sig, "emit"):
                    try:
                        fatal_sig.emit(f"Video detector loop failed: {e}")
                    except Exception:
                        pass
                break

        frames_ahead.clear()
        prefetcher.close()
        unfinished.clear()

        # --- Reliable End-of-Loop Cleanup (Unblock workers) ---
        # N-H32: On forced stop, clear the queue ONCE before inserting poison pills
        # (re-clearing inside the loop previously erased prior pills), and reset
        # unfinished_tasks + notify producers. On natural EOF, break if no workers
        # remain alive so a full queue never deadlocks shutdown.
        worker_threads = list(
            getattr(self.vp.worker_pool_manager, "worker_threads", []) or []
        )
        if not stop_flag_check():
            with self.vp.frame_queue.mutex:
                self.vp.frame_queue.queue.clear()
                self.vp.frame_queue.unfinished_tasks = 0
                self.vp.frame_queue.not_full.notify_all()
                self.vp.frame_queue.all_tasks_done.notify_all()

        pills_needed = len(worker_threads)
        for _ in range(pills_needed):
            while True:
                if not any(t.is_alive() for t in worker_threads):
                    break
                try:
                    self.vp.frame_queue.put(None, timeout=0.5)
                    break
                except queue.Full:
                    if not stop_flag_check():
                        # Forced stop while queue filled again — avoid spinning forever
                        break
                    continue

        # --- Synchronize & Restore Default CUDA Stream (keep _detector_stream persistent) ---
        if (
            device_type == "cuda"
            and torch.cuda.is_available()
            and detector_stream is not None
        ):
            try:
                detector_stream.synchronize()
                torch.cuda.set_stream(torch.cuda.default_stream(gpu_id))
            except Exception as exc:
                from app.processors.video_utils.recovery_session import (
                    exit_on_cuda_error,
                )

                exit_on_cuda_error(exc)
                print(f"[WARN] Detector stream synchronization failed: {exc}")

        print("[INFO] Detector Thread finished.")

    def _feed_webcam(self) -> None:
        """Continuous extraction loop for Live Webcam hardware."""
        grouped_launch.ignore_recordings()
        mp = getattr(self.main_window, "models_processor", None)
        if getattr(mp, "device_type", "cuda") == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.set_device(getattr(mp, "gpu_id", 0))
            except Exception:
                pass
        self.ui_state_is_dirty = True
        aborted_on_error = False
        webcam_frame_counter = 0
        try:
            while self.vp.processing:
                try:
                    pending_worker_tasks = (
                        self.vp._safe_unfinished_tasks()
                        if hasattr(self.vp, "_safe_unfinished_tasks")
                        else self.vp.frame_queue.qsize()
                    )
                    in_flight_frames = (
                        len(self.webcam_frames_to_display.queue) + pending_worker_tasks
                    )
                    if in_flight_frames >= self.vp.max_display_buffer_size:
                        time.sleep(0.02)  # Increased to 20ms to drop CPU spin usage
                        continue

                    consecutive_webcam_errors = getattr(
                        self, "_webcam_consecutive_read_errors", 0
                    )
                    ret, frame_bgr = misc_helpers.read_frame(
                        self.vp.media_capture, 0, preview_target_height=None
                    )

                    # Explicit Mypy guard for frame_bgr
                    if not ret or frame_bgr is None:
                        consecutive_webcam_errors += 1
                        self._webcam_consecutive_read_errors = consecutive_webcam_errors
                        print(
                            f"[WARN] Feeder: Failed to read webcam frame ({consecutive_webcam_errors}/30)."
                        )
                        if consecutive_webcam_errors >= 30:
                            print(
                                "[ERROR] Feeder: Exceeded consecutive webcam read error limit. Stopping."
                            )
                            # H-07: Do NOT pre-clear vp.processing before emitting fatal signal;
                            # stop_processing() needs was_active=True to perform full teardown.
                            aborted_on_error = True
                            fatal_sig = getattr(
                                self.vp, "fatal_processing_error_signal", None
                            )
                            if fatal_sig is not None and hasattr(fatal_sig, "emit"):
                                try:
                                    fatal_sig.emit(
                                        "Webcam disconnected: exceeded 30 consecutive read errors."
                                    )
                                except Exception:
                                    pass
                            else:
                                self.vp.processing = False
                            break
                        time.sleep(0.05)
                        continue
                    self._webcam_consecutive_read_errors = 0
                    webcam_frame_counter += 1

                    # --- ZERO-COPY PINNED RING BUFFER (BGR -> RGB) ---
                    current_shape = frame_bgr.shape
                    buffer_count = (
                        self.vp.max_display_buffer_size + self.vp.num_threads + 6
                    )
                    if (
                        not hasattr(self, "_webcam_pinned_ring_buffer")
                        or getattr(self, "_webcam_pinned_ring_shape", None)
                        != current_shape
                        or len(getattr(self, "_webcam_pinned_ring_buffer", []))
                        < buffer_count
                    ):
                        self._webcam_pinned_ring_shape = current_shape
                        if hasattr(self, "_webcam_pinned_ring_buffer") and isinstance(
                            self._webcam_pinned_ring_buffer, list
                        ):
                            self._webcam_pinned_ring_buffer.clear()
                        self._webcam_pinned_ring_buffer = self._allocate_ring_buffer(
                            current_shape, buffer_count
                        )
                        self._webcam_pinned_ring_idx = 0
                        print(
                            f"[INFO] Webcam: Initialized Zero-Copy RGB Ring Buffer for shape {current_shape} ({buffer_count} frames)"
                        )

                    pinned_dst = self._webcam_pinned_ring_buffer[
                        self._webcam_pinned_ring_idx
                    ]
                    self._webcam_pinned_ring_idx = (
                        self._webcam_pinned_ring_idx + 1
                    ) % len(self._webcam_pinned_ring_buffer)

                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=pinned_dst)
                    frame_rgb = pinned_dst

                    with self.main_window.models_processor.model_lock:
                        if getattr(self, "ui_state_is_dirty", True) or not hasattr(
                            self, "_webcam_cached_params"
                        ):
                            self._webcam_cached_params = fast_state_copy(
                                self.main_window.parameters
                            )
                            self._webcam_cached_control = fast_state_copy(
                                self.main_window.control
                            )
                            self.ui_state_is_dirty = False
                            print("[INFO] Global State changed : Dirty flag cleared")

                        local_params_for_worker = fast_state_copy(
                            self._webcam_cached_params
                        )
                        local_control_for_worker = fast_state_copy(
                            self._webcam_cached_control
                        )

                    # 5. Sequential Detection Check & M-03 UI toggle snapshot (plain Python bools only)
                    is_swap_active = (
                        bool(local_control_for_worker["swap_enabled"])
                        if "swap_enabled" in local_control_for_worker
                        else bool(getattr(self.main_window, "swap_faces_enabled", True))
                    )
                    is_edit_active = (
                        bool(local_control_for_worker["edit_enabled"])
                        if "edit_enabled" in local_control_for_worker
                        else bool(
                            getattr(self.main_window, "edit_faces_enabled", False)
                        )
                    )
                    local_control_for_worker["swap_enabled"] = is_swap_active
                    local_control_for_worker["edit_enabled"] = is_edit_active
                    if "is_view_face_compare" not in local_control_for_worker:
                        local_control_for_worker["is_view_face_compare"] = bool(
                            getattr(
                                self.main_window, "view_face_compare_enabled", False
                            )
                        )
                    if "is_view_face_mask" not in local_control_for_worker:
                        local_control_for_worker["is_view_face_mask"] = bool(
                            getattr(self.main_window, "view_face_mask_enabled", False)
                        )

                    show_bboxes = bool(
                        local_control_for_worker.get(
                            "ShowAllDetectedFacesBBoxToggle", False
                        )
                        or local_control_for_worker.get(
                            "ShowByteTrackBBoxToggle", False
                        )
                    )

                    detections_bundle_wc: FrameDetections | None = None
                    if (
                        len(self.main_window.target_faces) > 0
                        and (is_swap_active or is_edit_active)
                    ) or show_bboxes:
                        self.vp._webcam_had_targets = True
                        run_bundle_wc = getattr(
                            self.vp.sequential_detector, "run_bundle", None
                        )
                        if callable(run_bundle_wc):
                            detections_bundle_wc = run_bundle_wc(
                                frame_rgb=frame_rgb,
                                local_control_for_worker=local_control_for_worker,
                                local_params_for_worker=local_params_for_worker,
                                is_master_edit_active=is_edit_active,
                                frame_number=webcam_frame_counter,
                            )
                        else:
                            bboxes, kpss_5, kpss, kpss_203 = (
                                self.vp.sequential_detector.run(
                                    frame_rgb=frame_rgb,
                                    local_control_for_worker=local_control_for_worker,
                                    local_params_for_worker=local_params_for_worker,
                                    is_master_edit_active=is_edit_active,
                                    frame_number=webcam_frame_counter,
                                )
                            )
                            if bboxes is not None:
                                detections_bundle_wc = FrameDetections(
                                    bboxes=bboxes,
                                    kpss_5=kpss_5,
                                    kpss=kpss,
                                    kpss_203=kpss_203,
                                    embeddings=getattr(
                                        self.vp.sequential_detector,
                                        "_last_frame_face_embeddings",
                                        None,
                                    ),
                                    face_metadata=list(
                                        getattr(
                                            self.vp.sequential_detector,
                                            "_last_frame_face_metadata",
                                            None,
                                        )
                                        or []
                                    ),
                                    head_bboxes=getattr(
                                        self.vp.sequential_detector,
                                        "_last_frame_head_bboxes",
                                        None,
                                    ),
                                )
                    else:
                        detections_bundle_wc = FrameDetections(
                            bboxes=numpy.empty((0, 4), dtype=numpy.float32),
                            kpss_5=numpy.empty((0, 5, 2), dtype=numpy.float32),
                            kpss=numpy.empty((0, 68, 2), dtype=numpy.float32),
                            kpss_203=numpy.empty((0, 203, 2), dtype=numpy.float32),
                        )

                        if self.vp._webcam_had_targets:
                            self.vp.sequential_detector.reset_state()
                            from app.processors import iris_color

                            iris_color.reset_temporal_states(self.vp.main_window)
                            self.vp._webcam_had_targets = False

                    task = (
                        webcam_frame_counter,
                        frame_rgb,
                        local_params_for_worker,
                        local_control_for_worker,
                        detections_bundle_wc,
                    )
                    while self.vp.processing:
                        try:
                            self.vp.frame_queue.put(task, timeout=0.2)
                            break
                        except queue.Full:
                            continue

                except Exception as e:
                    print(f"[ERROR] Error in _feed_webcam loop: {e}")
                    aborted_on_error = True
                    fatal_sig = getattr(self.vp, "fatal_processing_error_signal", None)
                    if fatal_sig is not None and hasattr(fatal_sig, "emit"):
                        try:
                            fatal_sig.emit(f"Webcam feeder failed: {e}")
                        except Exception:
                            pass
                    else:
                        self.vp.processing = False
                    break
        finally:
            # H-07: Emit poison pills on webcam feeder exit so pool workers do not hang
            wpm = getattr(self.vp, "worker_pool_manager", None)
            worker_threads = list(getattr(wpm, "worker_threads", []) or [])
            if (aborted_on_error or not self.vp.processing) and hasattr(
                self.vp.frame_queue, "mutex"
            ):
                with self.vp.frame_queue.mutex:
                    if hasattr(self.vp.frame_queue, "queue"):
                        self.vp.frame_queue.queue.clear()
                    if hasattr(self.vp.frame_queue, "unfinished_tasks"):
                        self.vp.frame_queue.unfinished_tasks = 0
                    if hasattr(self.vp.frame_queue, "not_full"):
                        self.vp.frame_queue.not_full.notify_all()
                    if hasattr(self.vp.frame_queue, "all_tasks_done"):
                        self.vp.frame_queue.all_tasks_done.notify_all()
            for _ in worker_threads:
                while any(t.is_alive() for t in worker_threads):
                    try:
                        self.vp.frame_queue.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        if aborted_on_error or not self.vp.processing:
                            break
                        continue

    # --- CONSUMER (METRONOME) ---

    def _resolve_marker_frame(
        self, frame_num: int, *, include_preceding: bool = False
    ) -> Optional[int]:
        """Map an output frame number to a source marker key (nearest-preceding when FPS-capped or jumping)."""
        markers = getattr(self.main_window, "markers", None)
        if not markers:
            return None
        rolling = getattr(self.vp, "rolling_recording", None)
        first_frame = (
            rolling.checkpoint.data["segments"][0][0] if rolling is not None else 0
        )
        if frame_num < first_frame:
            return None
        if (
            self.vp._used_ffmpeg_cap
            and self.vp.fps > 0
            and self.vp.recording_source_fps > 0
        ):
            if rolling is not None:
                marker_frames = self._capped_marker_frames
                index = bisect_right(marker_frames, frame_num) - 1
                if index >= 0 and marker_frames[index] >= first_frame:
                    return self._capped_markers[marker_frames[index]]
                return None
            source_frame = self.vp.output_to_source_frame(frame_num)
            if source_frame in markers:
                return source_frame
            preceding = [
                m for m in markers.keys() if isinstance(m, int) and m <= source_frame
            ]
            return max(preceding) if preceding else None
        if frame_num in markers:
            return frame_num
        if include_preceding:
            preceding = [
                m
                for m in markers.keys()
                if isinstance(m, int) and first_frame <= m <= frame_num
            ]
            return max(preceding) if preceding else None
        return None

    def _source_video_fps(self) -> float:
        source_fps = float(getattr(self.vp, "recording_source_fps", 0.0) or 0.0)
        if source_fps > 0.0:
            return source_fps
        return float(getattr(self.vp, "fps", 0.0) or 0.0)

    def _set_playback_fps_text(self, playback_fps: float) -> None:
        fps_widget = getattr(self.main_window, "videoFpsLineEdit", None)
        if fps_widget is None:
            return

        source_fps = max(0, round(self._source_video_fps()))
        measured_fps = max(0, round(playback_fps))
        fps_widget.setText(f"{source_fps}/{measured_fps}")

    def _reset_playback_fps_display(self, now_sec: float | None = None) -> None:
        self._fps_window_start_sec = (
            time.perf_counter() if now_sec is None else float(now_sec)
        )
        self._fps_window_frames = 0
        self._display_fps_ema = 0.0
        self._set_playback_fps_text(0.0)

    def _update_playback_fps_display(
        self, now_sec: float | None = None, *, increment: bool = True
    ) -> None:
        """Counts displayed frames and refreshes the readout ~1.3x per second.

        Measuring over a window (rather than per-frame deltas) keeps the number
        readable while a single slow frame is being swapped, and the EMA stops it
        from flickering between adjacent integers.
        """
        now = time.perf_counter() if now_sec is None else float(now_sec)
        measured_fps: float | None = None
        lock = getattr(self, "state_lock", None)
        if lock is not None:
            with lock:
                if self._fps_window_start_sec <= 0.0:
                    self._fps_window_start_sec = now
                if increment:
                    self._fps_window_frames += 1
                elapsed = now - self._fps_window_start_sec
                if elapsed >= 0.75:
                    measured_fps = self._fps_window_frames / max(elapsed, 1e-6)
                    self._fps_window_start_sec = now
                    self._fps_window_frames = 0
        else:
            if self._fps_window_start_sec <= 0.0:
                self._fps_window_start_sec = now
            if increment:
                self._fps_window_frames += 1
            elapsed = now - self._fps_window_start_sec
            if elapsed >= 0.75:
                measured_fps = self._fps_window_frames / max(elapsed, 1e-6)
                self._fps_window_start_sec = now
                self._fps_window_frames = 0

        if measured_fps is None:
            return

        if self._display_fps_ema > 0.0:
            self._display_fps_ema = 0.65 * self._display_fps_ema + 0.35 * measured_fps
        else:
            self._display_fps_ema = measured_fps

        self._set_playback_fps_text(self._display_fps_ema)

    def start_recording_writer(self, is_first_start: bool = True) -> None:
        """Starts the dedicated off-GUI recording writer thread for zero-Qt-overhead encoding."""
        self.stop_recording_writer()
        self._reset_playback_fps_display()

        gpu_timer = getattr(self.vp, "gpu_memory_update_timer", None)
        if gpu_timer is not None and hasattr(gpu_timer, "start"):
            gpu_timer.start(5000)

        if is_first_start:
            sig = getattr(self.vp, "processing_started_signal", None)
            if sig is not None:
                sig.emit()
            self.playback_display_start_time = time.perf_counter()
            self.absolute_frames_processed = 0

        self.last_display_schedule_time_sec = time.perf_counter()
        self.heartbeat_frame_counter = 0
        self._last_gpu_preview_update_sec = 0.0
        self._last_recording_ui_update_sec = 0.0
        self._consecutive_write_failures = 0

        self._recording_writer_stop.clear()
        with self.state_lock:
            self._recording_session_id = getattr(self, "_recording_session_id", 0) + 1
            session_id = self._recording_session_id
            self._recording_writer_active = True
        writer_thread = threading.Thread(
            target=self._recording_writer_loop,
            args=(session_id,),
            name="RecordingWriterThread",
            daemon=True,
        )
        self._recording_writer_thread = writer_thread
        writer_thread.start()

    def stop_recording_writer(self, timeout: float = 10.0) -> None:
        """Signals and joins the dedicated recording writer thread cleanly."""
        self._recording_writer_stop.set()
        with self.state_lock:
            self._recording_session_id = getattr(self, "_recording_session_id", 0) + 1
            self._recording_writer_active = False
            self._recording_cv.notify_all()
        writer_thread = self._recording_writer_thread
        if (
            writer_thread is not None
            and writer_thread.is_alive()
            and threading.current_thread() is not writer_thread
        ):
            writer_thread.join(timeout=timeout)
            if writer_thread.is_alive():
                print(
                    f"[WARN] RecordingWriterThread did not exit within {timeout:.1f}s timeout."
                )
        self._recording_writer_thread = None

    def _recording_writer_loop(self, session_id: int = 0) -> None:
        """Background consumer draining ordered frames directly to FFmpeg/NVENC off the GUI thread."""
        grouped_launch.ignore_recordings()
        while not self._recording_writer_stop.is_set() and (
            self.vp.processing or self.vp.is_processing_segments
        ):
            frame = None
            frame_number_to_display = 0
            should_emit_drain_complete = False
            is_segment_mode = False
            fatal_error_msg: Optional[str] = None

            with self.state_lock:
                if not self._recording_writer_active:
                    return
                is_segment_mode = bool(self.vp.is_processing_segments)

                # 1. End-of-media / end-of-segment check
                hit_eof = False
                if is_segment_mode:
                    if (
                        self.vp.current_segment_end_frame is not None
                        and self.vp.next_frame_to_display
                        > self.vp.current_segment_end_frame
                    ):
                        hit_eof = True
                else:
                    if MediaPipeline._past_last_input_frame(self):
                        hit_eof = True

                if hit_eof:
                    pending_tasks = self.vp._safe_unfinished_tasks()
                    pending_signals = getattr(self, "_pending_display_signals", 0)
                    if not self.frames_to_display and MediaPipeline._tail_work_finished(
                        self, pending_tasks, pending_signals
                    ):
                        self._recording_writer_active = False
                        should_emit_drain_complete = True

                if not should_emit_drain_complete:
                    draining_tail = self.is_draining_tail()
                    frame_number_to_display = self.vp.next_frame_to_display
                    if (
                        draining_tail
                        and self.frames_to_display
                        and frame_number_to_display not in self.frames_to_display
                    ):
                        pending_signals_now = getattr(
                            self, "_pending_display_signals", 0
                        )
                        if MediaPipeline._tail_work_finished(
                            self, self.vp._safe_unfinished_tasks(), pending_signals_now
                        ):
                            frame_number_to_display = min(self.frames_to_display)

                    original_frame = frame_number_to_display
                    upper_bound = (
                        self.vp.current_segment_end_frame
                        if (
                            is_segment_mode
                            and self.vp.current_segment_end_frame is not None
                        )
                        else self.vp.max_frame_number
                    )
                    while (
                        frame_number_to_display in self.skipped_frames
                        and frame_number_to_display <= upper_bound
                    ):
                        frame_number_to_display += 1
                    if frame_number_to_display > original_frame:
                        self.vp.next_frame_to_display = frame_number_to_display

                    if frame_number_to_display not in self.frames_to_display:
                        if draining_tail:
                            pending_tasks = self.vp._safe_unfinished_tasks()
                            pending_signals = getattr(
                                self, "_pending_display_signals", 0
                            )
                            has_work_in_flight = (pending_tasks > 0) or (
                                pending_signals > 0
                            )
                            still_waiting = False
                            if (
                                has_work_in_flight
                                and not self.vp.tail_force_finalize_due_to_stall
                            ):
                                now_sec = time.perf_counter()
                                if self.vp.tail_pending_stall_start_sec <= 0.0:
                                    self.vp.tail_pending_stall_start_sec = now_sec
                                    still_waiting = True
                                elif (
                                    now_sec - self.vp.tail_pending_stall_start_sec
                                    >= TAIL_PENDING_STALL_TIMEOUT_SEC
                                ):
                                    self.vp.tail_force_finalize_due_to_stall = True
                                    self.vp.tail_pending_stall_start_sec = 0.0
                                    print(
                                        f"[WARN] Tail-drain stalled for too long ({TAIL_PENDING_STALL_TIMEOUT_SEC:.1f}s). Forcing finalization."
                                    )
                                else:
                                    still_waiting = True
                            else:
                                self.vp.tail_pending_stall_start_sec = 0.0

                            if still_waiting or pending_signals:
                                self._recording_cv.wait(timeout=0.05)
                                continue
                            if self.frames_to_display:
                                frame_number_to_display = min(self.frames_to_display)
                            elif frame_number_to_display > upper_bound or hit_eof:
                                self._recording_writer_active = False
                                should_emit_drain_complete = True
                            else:
                                # Producer threads exited before reaching upper_bound (e.g. mid-video crash).
                                fatal_error_msg = (
                                    "Processing pipeline stopped before producing required frame "
                                    f"{frame_number_to_display} of {upper_bound}; "
                                    f"pending_tasks={pending_tasks}."
                                )
                                self.vp.last_processing_error = fatal_error_msg
                                self._recording_writer_active = False
                                if (
                                    getattr(self.vp, "rolling_recording", None)
                                    is not None
                                    and self.recording_input_eof is True
                                ):
                                    should_emit_drain_complete = True
                        else:
                            feeder_alive = bool(
                                self.feeder_thread and self.feeder_thread.is_alive()
                            )
                            detector_alive = bool(
                                self.detector_thread and self.detector_thread.is_alive()
                            )
                            pending_signals = getattr(
                                self, "_pending_display_signals", 0
                            )
                            wpm = getattr(self.vp, "worker_pool_manager", None)
                            workers = list(getattr(wpm, "worker_threads", []) or [])
                            workers_alive = bool(
                                workers and any(w.is_alive() for w in workers)
                            )
                            if (
                                not feeder_alive
                                and not detector_alive
                                and self.vp.frame_queue.qsize() == 0
                                and pending_signals == 0
                                and not workers_alive
                            ):
                                pending_tasks = self.vp._safe_unfinished_tasks()
                                fatal_error_msg = (
                                    "Processing pipeline stopped before producing required frame "
                                    f"{frame_number_to_display}; pending_tasks={pending_tasks}."
                                )
                                self.vp.last_processing_error = fatal_error_msg
                                self._recording_writer_active = False
                            else:
                                self._recording_cv.wait(timeout=0.05)
                                continue

                    if not should_emit_drain_complete and fatal_error_msg is None:
                        frame = self.frames_to_display.pop(frame_number_to_display)
                        self.vp.next_frame_to_display = max(
                            self.vp.next_frame_to_display + 1,
                            frame_number_to_display + 1,
                        )
                        self.vp.tail_pending_stall_start_sec = 0.0

            if should_emit_drain_complete:
                if is_segment_mode:
                    print(
                        f"[INFO] Segment {self.vp.current_segment_index + 1} end frame ({self.vp.current_segment_end_frame}) reached."
                    )
                else:
                    print("[INFO] End of media reached.")
                self.recording_drain_complete_signal.emit(session_id, is_segment_mode)
                return

            if fatal_error_msg is not None:
                print(f"[ERROR] {fatal_error_msg}")
                if hasattr(self.vp, "fatal_processing_error_signal"):
                    self.vp.fatal_processing_error_signal.emit(fatal_error_msg)
                return

            if frame is None:
                continue

            # 2. Encode frame OUTSIDE state_lock so workers enqueue in parallel
            is_gpu_output_tensor = isinstance(frame, torch.Tensor)
            log_prefix = (
                f"segment {self.vp.current_segment_index + 1}"
                if is_segment_mode
                else "recording"
            )
            if (
                getattr(self.vp, "rolling_recording", None) is not None
                or getattr(self.vp, "segment_checkpoint", None) is not None
            ):
                if not self._write_recording_frame(
                    frame, frame_number_to_display, session_id=session_id
                ):
                    return
            elif self.vp.encoder.is_running():
                if self.vp.encoder.write_frame(frame):
                    self._consecutive_write_failures = 0
                    with self.state_lock:
                        self.vp.frames_written += 1
                        self.vp.last_displayed_frame = frame_number_to_display
                else:
                    self._consecutive_write_failures = (
                        getattr(self, "_consecutive_write_failures", 0) + 1
                    )
                    print(
                        f"[WARN] Error writing frame {frame_number_to_display} to video encoder during {log_prefix} ({self._consecutive_write_failures}/5)."
                    )
                    if self._consecutive_write_failures >= 5:
                        err_msg = (
                            f"Video encoder failed {self._consecutive_write_failures} consecutive times "
                            f"during {log_prefix} (last frame {frame_number_to_display}). Aborting recording."
                        )
                        print(f"[ERROR] {err_msg}")
                        with self.state_lock:
                            self._recording_writer_active = False
                        del frame
                        if hasattr(self.vp, "fatal_processing_error_signal"):
                            self.vp.fatal_processing_error_signal.emit(err_msg)
                        return
            else:
                err_msg = (
                    f"Video encoder stopped unexpectedly during {log_prefix} "
                    f"at frame {frame_number_to_display}. Aborting recording."
                )
                print(f"[ERROR] {err_msg}")
                with self.state_lock:
                    self._recording_writer_active = False
                del frame
                if hasattr(self.vp, "fatal_processing_error_signal"):
                    self.vp.fatal_processing_error_signal.emit(err_msg)
                return

            if hasattr(self, "absolute_frames_processed"):
                self.absolute_frames_processed += 1
            else:
                self.absolute_frames_processed = 1

            with self.state_lock:
                self._fps_window_frames += 1

            self.heartbeat_frame_counter += 1
            if self.heartbeat_frame_counter >= 500:
                self.heartbeat_frame_counter = 0
                if hasattr(self.vp, "processing_heartbeat_signal"):
                    self.vp.processing_heartbeat_signal.emit()

            if not is_gpu_output_tensor and getattr(self.vp, "virtcam", None):
                self.vp.send_frame_to_virtualcam(frame)

            slider_display_frame = frame_number_to_display
            if (
                self.vp._used_ffmpeg_cap
                and self.vp.fps > 0
                and self.vp.recording_source_fps > 0
            ):
                slider_display_frame = self.vp.output_to_source_frame(
                    frame_number_to_display
                )

            # 3. Throttled ~10 Hz preview / UI progress signal (<= 960p)
            now_preview = time.perf_counter()
            should_refresh_preview = (
                self._last_gpu_preview_update_sec <= 0.0
                or (now_preview - self._last_gpu_preview_update_sec) >= 0.10
            )
            if should_refresh_preview:
                self._last_gpu_preview_update_sec = now_preview
                self._last_recording_ui_update_sec = now_preview
                if is_gpu_output_tensor:
                    preview_tensor = frame
                    if int(preview_tensor.shape[1]) > 960:
                        from app.processors.video_utils.nv_video_codec import (
                            resize_gpu_chw,
                        )

                        preview_tensor = resize_gpu_chw(preview_tensor, 960)
                    preview_bgr = platform_support.copy_to_cpu(
                        preview_tensor.flip(0).permute(1, 2, 0).contiguous()
                    ).numpy()
                else:
                    if frame.shape[0] > 960:
                        new_w = max(
                            1, int(round(frame.shape[1] * (960.0 / frame.shape[0])))
                        )
                        preview_bgr = cv2.resize(
                            frame, (new_w, 960), interpolation=cv2.INTER_AREA
                        )
                    else:
                        preview_bgr = frame.copy()
                self.recording_preview_signal.emit(
                    session_id,
                    frame_number_to_display,
                    slider_display_frame,
                    preview_bgr,
                )

            del frame

    @Slot(int, int, int, object)
    def _on_recording_preview_update(
        self,
        session_id: int,
        frame_number: int,
        slider_display_frame: int,
        preview_bgr: Any,
    ) -> None:
        """GUI-thread slot handling throttled preview, slider, FPS readout, and deferred unloads."""
        if session_id != getattr(self, "_recording_session_id", 0):
            return
        if not (self.vp.processing or self.vp.is_processing_segments):
            return

        slider = getattr(self.main_window, "videoSeekSlider", None)
        if slider is not None:
            slider_display_frame = min(slider_display_frame, slider.maximum())

        if preview_bgr is not None:
            self.vp.current_frame = preview_bgr
            pixmap = common_widget_actions.get_pixmap_from_frame(
                self.main_window, preview_bgr
            )
            graphics_view_actions.update_graphics_view(
                self.main_window, pixmap, slider_display_frame
            )
        else:
            if slider is not None and slider.value() != slider_display_frame:
                slider.blockSignals(True)
                slider.setValue(slider_display_frame)
                slider.blockSignals(False)
            line_edit = getattr(self.main_window, "videoSeekLineEdit", None)
            if line_edit is not None and line_edit.text() != str(slider_display_frame):
                line_edit.setText(str(slider_display_frame))
            video_control_actions.update_video_time_line_edit(
                self.main_window, slider_display_frame
            )

        self._update_playback_fps_display(increment=False)
        mp = getattr(self.main_window, "models_processor", None)
        if mp is not None and hasattr(mp, "check_deferred_unloads"):
            mp.check_deferred_unloads(frame_number)

    @Slot(int, bool)
    def _on_recording_drain_complete(self, session_id: int, is_segment: bool) -> None:
        """GUI-thread slot finalizing a completed recording or advancing to the next segment."""
        if session_id != getattr(self, "_recording_session_id", 0):
            return
        if getattr(self.vp, "_finalizing_depth", 0) > 0:
            return
        if is_segment:
            if self.vp.is_processing_segments:
                self.vp.stop_current_segment()
        else:
            if self.vp.recording and self.vp.processing:
                self.vp._finalize_default_style_recording()

    def start_metronome(self, target_fps: float, is_first_start: bool = True) -> None:
        """Starts the hyper-precise Qt Timer that pulls completed frames and updates the UI."""
        if target_fps <= 0:
            target_fps = 30.0
        if target_fps > 9000:
            self.target_delay_sec = 0.005
        else:
            self.target_delay_sec = 1.0 / target_fps

        self._reset_playback_fps_display()
        with self.state_lock:
            self._ready_times.clear()
        self._frame_was_late = False

        self.vp.gpu_memory_update_timer.start(5000)

        if is_first_start:
            self.vp.processing_started_signal.emit()
            self.playback_display_start_time = time.perf_counter()
            # NEW: Initialize the absolute frame counter for accurate FPS tracking
            self.absolute_frames_processed = 0

        self.last_display_schedule_time_sec = time.perf_counter()
        self.heartbeat_frame_counter = 0
        self.display_next_frame()

    def _check_preroll_and_start_playback(self) -> None:
        """Checks if the internal producer buffer has enough frames to start smooth metronome playback."""
        if not self.vp.processing:
            self.preroll_timer.stop()
            return
        if self.playback_started:
            self.preroll_timer.stop()
            return

        is_feeder_done = (
            not self.feeder_thread.is_alive() if self.feeder_thread else True
        ) and (not self.detector_thread.is_alive() if self.detector_thread else True)

        # Query the dynamic target directly from the VideoProcessor
        if len(self.frames_to_display) >= self.vp.preroll_target or is_feeder_done:
            self.preroll_timer.stop()
            self.playback_started = True
            print(
                f"[INFO] Preroll buffer ready ({len(self.frames_to_display)} frames). Starting playback components..."
            )
            self._start_synchronized_playback()
        else:
            print(
                f"[INFO] Buffering... {len(self.frames_to_display)} / {self.vp.preroll_target}"
            )

    def _past_last_input_frame(self) -> bool:
        return self.vp.next_frame_to_display > self.vp.max_frame_number and (
            getattr(self.vp, "rolling_recording", None) is None
            or self.recording_input_eof is not None
        )

    def _tail_work_finished(self, pending_tasks: int, pending_signals: int) -> bool:
        return pending_signals == 0 and (
            pending_tasks == 0 or self.vp.tail_force_finalize_due_to_stall
        )

    def is_draining_tail(self) -> bool:
        """Checks if the file is finished reading and we are just waiting for the final worker threads to finish encoding."""
        if not (self.vp.recording or self.vp.is_processing_segments):
            return False

        # The pipeline is draining if the producers have completely shut down,
        # meaning no new frames will arrive, and we must flush whatever is left.
        return (
            (self.feeder_thread is not None)
            and (not self.feeder_thread.is_alive())
            and (not self.detector_thread.is_alive() if self.detector_thread else True)
        )

    def _handle_tail_drain_wait(self, frame_number_to_display: int) -> bool:
        """Safeguard to prevent the encoding from hanging infinitely if a worker thread dies at the end of a video.

        Returns True while in-flight work remains and the stall timeout has not elapsed;
        returns False once waiting is over so display_next_frame() flushes or finalizes.
        """
        if frame_number_to_display in self.frames_to_display:
            self.vp.tail_pending_stall_start_sec = 0.0
            return False

        pending_tasks = self.vp._safe_unfinished_tasks()
        with self.state_lock:
            pending_signals = getattr(self, "_pending_display_signals", 0)
        has_work_in_flight = (pending_tasks > 0) or (pending_signals > 0)

        if not has_work_in_flight or self.vp.tail_force_finalize_due_to_stall:
            self.vp.tail_pending_stall_start_sec = 0.0
            return False

        now_sec = time.perf_counter()
        if self.vp.tail_pending_stall_start_sec <= 0.0:
            self.vp.tail_pending_stall_start_sec = now_sec
            return True

        if (
            now_sec - self.vp.tail_pending_stall_start_sec
            >= TAIL_PENDING_STALL_TIMEOUT_SEC
        ):
            self.vp.tail_force_finalize_due_to_stall = True
            self.vp.tail_pending_stall_start_sec = 0.0
            print(
                f"[WARN] Tail-drain stalled for too long ({TAIL_PENDING_STALL_TIMEOUT_SEC:.1f}s). Forcing finalization."
            )
            return False

        return True

    def _abort_if_pipeline_cannot_produce_frame(
        self, frame_number_to_display: int
    ) -> bool:
        is_export = bool(self.vp.recording or self.vp.is_processing_segments)

        feeder_alive = bool(self.feeder_thread and self.feeder_thread.is_alive())
        detector_alive = bool(self.detector_thread and self.detector_thread.is_alive())

        if feeder_alive or detector_alive or self.vp.frame_queue.qsize() > 0:
            return False

        lock = getattr(self, "state_lock", None)
        if lock is not None:
            with lock:
                pending_signals = getattr(self, "_pending_display_signals", 0)
        else:
            pending_signals = getattr(self, "_pending_display_signals", 0)
        if pending_signals > 0:
            return False

        workers = list(self.vp.worker_pool_manager.worker_threads)
        if workers and any(worker.is_alive() for worker in workers):
            return False

        if not is_export:
            future_keys = [
                k for k in self.frames_to_display.keys() if k > frame_number_to_display
            ]
            if future_keys:
                next_avail = min(future_keys)
                for stale_k in [
                    k
                    for k in list(self.frames_to_display.keys())
                    if k < frame_number_to_display
                ]:
                    self.frames_to_display.pop(stale_k, None)
                print(
                    f"[WARN] Playback pipeline stopped before producing frame "
                    f"{frame_number_to_display}; advancing to buffered frame {next_avail}."
                )
                self.vp.next_frame_to_display = next_avail
                return False
            print(
                f"[WARN] Playback pipeline stopped before producing frame "
                f"{frame_number_to_display}; stopping playback."
            )
            self.vp.stop_processing()
            return True

        pending_tasks = self.vp._safe_unfinished_tasks()
        error_msg = (
            "Processing pipeline stopped before producing required frame "
            f"{frame_number_to_display}; pending_tasks={pending_tasks}."
        )
        self.vp.last_processing_error = error_msg
        self.vp.stop_processing()
        return True

    def _recording_write_failed(
        self, error: str, session_id: int | None, *, tail=False
    ) -> bool:
        print(f"[ERROR] {error}")
        self.vp.last_processing_error = error
        if session_id is None:
            if tail:
                self.vp._finalize_default_style_recording()
            else:
                self.vp.stop_processing()
        else:
            with self.state_lock:
                self._recording_writer_active = False
            if tail:
                self.recording_drain_complete_signal.emit(session_id, False)
            else:
                self.vp.fatal_processing_error_signal.emit(error)
        return False

    def _write_recording_frame(
        self, frame, frame_number: int, *, session_id: int | None = None
    ) -> bool:
        rolling = getattr(self.vp, "rolling_recording", None)
        if rolling is not None:
            try:
                rolling.write(frame, frame_number)
            except Exception as exc:
                from app.processors.video_utils.recovery_session import (
                    exit_on_cuda_error,
                )

                exit_on_cuda_error(exc)
                error = f"Recording checkpoint failed at frame {frame_number}: {exc}"
                return MediaPipeline._recording_write_failed(
                    self,
                    error,
                    session_id,
                    tail=(
                        getattr(self, "recording_input_eof", None) is True
                        and frame_number >= self.vp.max_frame_number - TAIL_TOLERANCE
                    ),
                )
            self.vp.frames_written += 1
            self.vp.last_displayed_frame = frame_number
            return True
        checkpoint = getattr(self.vp, "segment_checkpoint", None)
        try:
            if checkpoint is not None:
                previous = self.vp.last_displayed_frame
                if previous is None:
                    previous = (
                        self.vp.segments_to_process[self.vp.current_segment_index][0]
                        - 1
                    )
                checkpoint.record_gap(previous + 1, frame_number - 1)
            encoder_running = self.vp.encoder.is_running()
            written = encoder_running and self.vp.encoder.write_frame(frame)
        except Exception as exc:
            if checkpoint is None:
                raise
            from app.processors.video_utils.recovery_session import exit_on_cuda_error

            exit_on_cuda_error(exc)
            error = f"Video encoder failed to write frame {frame_number}: {exc}"
            return MediaPipeline._recording_write_failed(self, error, session_id)
        if written:
            self.vp.frames_written += 1
            self.vp.last_displayed_frame = frame_number
            if self.vp.frames_written == 1:
                print(
                    f"[INFO] Recording: first frame submitted to encoder, frame={frame_number}.",
                    flush=True,
                )
            return True

        mode = (
            f"segment {self.vp.current_segment_index + 1}"
            if self.vp.is_processing_segments
            else "recording"
        )
        if checkpoint is None:
            if encoder_running:
                print(
                    f"[WARN] Error writing frame {frame_number} to video encoder during {mode}."
                )
            else:
                print(
                    f"[WARN] Video encoder not available for {mode} when trying to write frame {frame_number}."
                )
            return True
        error = f"Video encoder failed to write frame {frame_number} during {mode}."
        return MediaPipeline._recording_write_failed(self, error, session_id)

    def _display_delay_sec(self) -> float:
        """Time between two frames on screen.

        The workers finish several frames at almost the same time. When they are slower
        than the video, showing each group at the speed of the video and then waiting
        for the next one is jerky: the frames are shown at the pace of the workers.
        """
        if (
            self.vp.file_type != "video"
            or self.vp.recording
            or self.vp.is_processing_segments
        ):
            return self.target_delay_sec
        with self.state_lock:
            times = tuple(self._ready_times)
            waiting = len(self.frames_to_display)
        if len(times) < _READY_TIMES // 2:
            return self.target_delay_sec
        pace = (times[-1] - times[0]) / (len(times) - 1)
        if waiting > _STEADY_FRAMES:
            pace *= _STEADY_FRAMES / waiting
        return max(self.target_delay_sec, min(pace, 0.5))

    def display_next_frame(self) -> None:
        """
        The Core Consumer Loop.
        Pulls a finished frame, updates PySide6 GUI, and writes to FFmpeg.
        Audio plays independently via QMediaPlayer to prevent stuttering.
        """
        if not self.vp.processing:
            return

        is_playback_loop_enabled = self.main_window.control.get(
            "VideoPlaybackLoopToggle", False
        )
        should_stop_playback = False
        should_finalize_default_recording = False
        is_playing_segments = getattr(self.vp, "is_playing_segments", False)

        # 0. Check End-of-Media First
        if self.vp.file_type == "video":
            hit_eof = False
            with self.state_lock:
                if self.vp.is_processing_segments:
                    if (
                        self.vp.current_segment_end_frame is not None
                        and self.vp.next_frame_to_display
                        > self.vp.current_segment_end_frame
                    ):
                        hit_eof = True
                else:
                    if (
                        self._wrap_frame_target != -1
                        and self.vp.next_frame_to_display > self._wrap_frame_target
                    ):
                        hit_eof = True
                    elif MediaPipeline._past_last_input_frame(self):
                        hit_eof = True
                    elif is_playing_segments and self.vp.segments_to_process:
                        final_segment_end = self.vp.segments_to_process[-1][1]
                        if self.vp.next_frame_to_display > final_segment_end:
                            hit_eof = True

            if hit_eof:
                # Check worker pool state to prevent premature truncation
                pending_tasks = self.vp._safe_unfinished_tasks()
                with self.state_lock:
                    pending_signals = getattr(self, "_pending_display_signals", 0)
                is_drain_complete = (
                    not self.frames_to_display
                    and MediaPipeline._tail_work_finished(
                        self, pending_tasks, pending_signals
                    )
                )

                if self.vp.is_processing_segments:
                    if is_drain_complete:
                        print(
                            f"[INFO] Segment {self.vp.current_segment_index + 1} end frame ({self.vp.current_segment_end_frame}) reached."
                        )
                        self.vp.stop_current_segment()
                        return
                    # If drain is not complete, the loop bypasses this block and safely continues to pull min(self.frames_to_display) below.
                else:
                    if self.vp.recording:
                        if is_drain_complete:
                            print("[INFO] End of media reached.")
                            should_finalize_default_recording = True
                    elif is_playback_loop_enabled:
                        print(
                            "[INFO] Metronome: End of media reached. Seamless loop wrapping active."
                        )
                        with self.state_lock:
                            if is_playing_segments and self.vp.segments_to_process:
                                self.vp.next_frame_to_display = (
                                    self.vp.segments_to_process[0][0]
                                )
                                self.vp.current_segment_index = 0
                                self.vp.current_segment_end_frame = (
                                    self.vp.segments_to_process[0][1]
                                )
                            else:
                                self.vp.next_frame_to_display = 0
                            self._wrap_frame_target = -1
                        self._pending_preceding_marker_sync = True

                        self.main_window.videoSeekSlider.blockSignals(True)
                        self.main_window.videoSeekSlider.setValue(
                            self.vp.next_frame_to_display
                        )
                        self.main_window.videoSeekSlider.blockSignals(False)

                        self.stop_live_sound()
                        # The loop/segment wrap continues video at its exact
                        # target frame, so it must not reuse the initial
                        # keyframe origin selected for preview startup.
                        self.live_sound_seek_time = None
                        if self.main_window.liveSoundButton.isChecked():
                            self.start_live_sound()
                    else:
                        print("[INFO] End of media reached.")
                        should_stop_playback = True

            if should_finalize_default_recording:
                self.vp._finalize_default_style_recording()
                return
            elif should_stop_playback:
                self.vp.stop_processing()
                return

        if not self.vp.processing:
            return

        # 1. Metronome Timing Math
        now_sec = time.perf_counter()
        delay_sec = self._display_delay_sec()
        if self._frame_was_late:
            self._frame_was_late = False
            self.last_display_schedule_time_sec = now_sec
        self.last_display_schedule_time_sec += delay_sec
        if self.last_display_schedule_time_sec < now_sec:
            self.last_display_schedule_time_sec = now_sec + 0.001

        wait_time_sec = self.last_display_schedule_time_sec - now_sec
        # Recording and segment export run the metronome at 9999 fps, so
        # target_delay_sec collapses to 5ms and this floor decides the real tick rate.
        # At 1ms a Qt PreciseTimer raises the global Windows timer resolution and wakes
        # the GUI thread up to 1000x/s for the whole job. Nothing is being watched at
        # that rate - the metronome only drains finished frames to the encoder, and
        # nobody is looking at the preview - so back it off. Playback keeps the 1ms
        # floor, where the tick rate is the frame rate and smoothness is visible.
        is_export = bool(self.vp.recording or self.vp.is_processing_segments)
        wait_ms = max(4 if is_export else 1, int(wait_time_sec * 1000))

        if self.vp.processing:
            self.precise_metronome.start(wait_ms)

        # 2. Extract Frame from Buffer
        frame = None
        frame_number_to_display = 0

        if self.vp.file_type == "webcam":
            if self.webcam_frames_to_display.empty():
                return
            frame = self.webcam_frames_to_display.get()
        else:
            draining_tail = self.is_draining_tail()
            frame_number_to_display = self.vp.next_frame_to_display
            if (
                draining_tail
                and self.frames_to_display
                and frame_number_to_display not in self.frames_to_display
                and MediaPipeline._tail_work_finished(
                    self,
                    self.vp._safe_unfinished_tasks(),
                    getattr(self, "_pending_display_signals", 0),
                )
            ):
                # The next frame will not come (lost or skipped): flush what is
                # left. Wait for both the workers and their queued GUI signals
                # before treating a missing frame as a gap.
                frame_number_to_display = min(self.frames_to_display)
                if getattr(self.vp, "rolling_recording", None) is not None:
                    self.vp.next_frame_to_display = frame_number_to_display

            original_frame = frame_number_to_display
            skipped_jump_target = None
            while (
                frame_number_to_display in self.skipped_frames
                and frame_number_to_display <= self.vp.max_frame_number
            ):
                # M-01: If a segment jump originates on a skipped frame, execute the
                # jump instead of advancing past jump_from to jump_from + 1 (deadlock).
                with self.state_lock:
                    if (
                        hasattr(self, "segment_jumps")
                        and frame_number_to_display in self.segment_jumps
                    ):
                        skipped_jump_target = self.segment_jumps.pop(
                            frame_number_to_display
                        )
                        self.vp.next_frame_to_display = skipped_jump_target
                        if self._wrap_frame_target == frame_number_to_display:
                            self._wrap_frame_target = -1
                        break
                frame_number_to_display += 1

            if skipped_jump_target is not None:
                print(
                    f"[INFO] Metronome: Executing segment jump from skipped frame {frame_number_to_display} to {skipped_jump_target}."
                )
                self._pending_preceding_marker_sync = True
                frame_number_to_display = skipped_jump_target
                if hasattr(self.main_window, "videoSeekSlider"):
                    self.main_window.videoSeekSlider.blockSignals(True)
                    self.main_window.videoSeekSlider.setValue(skipped_jump_target)
                    self.main_window.videoSeekSlider.blockSignals(False)
                if hasattr(self, "stop_live_sound"):
                    self.stop_live_sound()
                self.live_sound_seek_time = None
                live_btn = getattr(self.main_window, "liveSoundButton", None)
                if (
                    live_btn is not None
                    and live_btn.isChecked()
                    and hasattr(self, "start_live_sound")
                ):
                    self.start_live_sound()
            elif frame_number_to_display > original_frame:
                skipped_count = frame_number_to_display - original_frame
                print(
                    f"[INFO] Display: Advancing past {skipped_count} skipped frame(s), jumping to frame {frame_number_to_display}"
                )
                self.vp.next_frame_to_display = frame_number_to_display
                self._pending_preceding_marker_sync = True

            if frame_number_to_display not in self.frames_to_display:
                if draining_tail:
                    if self._handle_tail_drain_wait(frame_number_to_display):
                        if (
                            getattr(self.vp, "rolling_recording", None) is not None
                            and self.recording_input_eof is True
                            and frame_number_to_display <= self.vp.max_frame_number
                            and MediaPipeline._tail_work_finished(
                                self,
                                self.vp._safe_unfinished_tasks(),
                                self._pending_display_signals,
                            )
                        ):
                            self.vp.last_processing_error = f"Recording ended before producing tail frame {frame_number_to_display}."
                            self.vp._finalize_default_style_recording()
                        return
                    # Tail drain finished (no work in flight or stall timeout forced).
                    # Flush any remaining buffered future frames, or finalize immediately.
                    if self.frames_to_display:
                        frame_number_to_display = min(self.frames_to_display)
                    else:
                        self.precise_metronome.stop()
                        if self.vp.is_processing_segments:
                            self.vp.stop_current_segment()
                        elif self.vp.recording:
                            if (
                                getattr(self.vp, "rolling_recording", None) is not None
                                and self.recording_input_eof is True
                                and frame_number_to_display <= self.vp.max_frame_number
                            ):
                                self.vp.last_processing_error = f"Recording ended before producing tail frame {frame_number_to_display}."
                            self.vp._finalize_default_style_recording()
                        else:
                            self.vp.stop_processing()
                        return
                elif self._abort_if_pipeline_cannot_produce_frame(
                    frame_number_to_display
                ):
                    return
                else:
                    if not is_export:
                        # Shown as soon as it is ready, not one full tick later.
                        self._frame_was_late = True
                        self.precise_metronome.start(_LATE_FRAME_MS)
                    return

            frame = self.frames_to_display.pop(frame_number_to_display)
            self.vp.tail_pending_stall_start_sec = 0.0

        # 3. Output to System (UI, Encoder, VirtualCam)
        is_gpu_output_tensor = isinstance(frame, torch.Tensor)
        if not is_gpu_output_tensor:
            self.vp.current_frame = frame

        # Increment absolute counter strictly upon frame display
        if hasattr(self, "absolute_frames_processed"):
            self.absolute_frames_processed += 1

        if self.vp.file_type != "webcam":
            self.heartbeat_frame_counter += 1
            if self.heartbeat_frame_counter >= 500:
                self.heartbeat_frame_counter = 0
                self.vp.processing_heartbeat_signal.emit()

        if not is_gpu_output_tensor:
            self.vp.send_frame_to_virtualcam(frame)

        if self.vp.is_processing_segments or self.vp.recording:
            if (
                getattr(self.vp, "rolling_recording", None) is not None
                or getattr(self.vp, "segment_checkpoint", None) is not None
            ):
                if not self._write_recording_frame(frame, frame_number_to_display):
                    return
            else:
                log_prefix = (
                    f"segment {self.vp.current_segment_index + 1}"
                    if self.vp.is_processing_segments
                    else "recording"
                )
                if self.vp.encoder.is_running():
                    if self.vp.encoder.write_frame(frame):
                        self._consecutive_write_failures = 0
                        with self.state_lock:
                            self.vp.frames_written += 1
                            self.vp.last_displayed_frame = frame_number_to_display
                    else:
                        self._consecutive_write_failures = (
                            getattr(self, "_consecutive_write_failures", 0) + 1
                        )
                        print(
                            f"[WARN] Error writing frame {frame_number_to_display} to video encoder during {log_prefix} ({self._consecutive_write_failures}/5)."
                        )
                        if self._consecutive_write_failures >= 5:
                            err_msg = (
                                f"Video encoder failed {self._consecutive_write_failures} consecutive times "
                                f"during {log_prefix} (last frame {frame_number_to_display}). Aborting recording."
                            )
                            print(f"[ERROR] {err_msg}")
                            if hasattr(self.vp, "fatal_processing_error_signal"):
                                self.vp.fatal_processing_error_signal.emit(err_msg)
                            return
                else:
                    err_msg = (
                        f"Video encoder stopped unexpectedly during {log_prefix} "
                        f"at frame {frame_number_to_display}. Aborting recording."
                    )
                    print(f"[ERROR] {err_msg}")
                    if hasattr(self.vp, "fatal_processing_error_signal"):
                        self.vp.fatal_processing_error_signal.emit(err_msg)
                    return

        if self.vp.file_type != "webcam":
            use_preceding_marker = bool(
                getattr(self, "_pending_preceding_marker_sync", False)
            )
            if use_preceding_marker:
                self._pending_preceding_marker_sync = False
            marker_key = self._resolve_marker_frame(
                frame_number_to_display, include_preceding=use_preceding_marker
            )
            if marker_key is not None and (
                use_preceding_marker
                or not self.vp._used_ffmpeg_cap
                or marker_key != getattr(self, "_last_applied_display_marker_key", None)
            ):
                self._last_applied_display_marker_key = marker_key
                with self.main_window.models_processor.model_lock:
                    video_control_actions.update_parameters_and_control_from_marker(
                        self.main_window, marker_key
                    )
                video_control_actions.update_widget_values_from_markers(
                    self.main_window, marker_key
                )

        slider_display_frame = frame_number_to_display
        if (
            self.vp._used_ffmpeg_cap
            and self.vp.fps > 0
            and self.vp.recording_source_fps > 0
        ):
            src_slider_max = self.main_window.videoSeekSlider.maximum()
            slider_display_frame = min(
                self.vp.output_to_source_frame(frame_number_to_display), src_slider_max
            )

        if is_gpu_output_tensor:
            # Zero-copy VRAM recording: throttle Qt preview downloads to ~10 Hz and
            # downscale in VRAM (<= 960p) so full 4K/8K frames never cross PCIe.
            now_preview = time.perf_counter()
            should_refresh_preview = (
                self._last_gpu_preview_update_sec <= 0.0
                or (now_preview - self._last_gpu_preview_update_sec) >= 0.10
            )
            if should_refresh_preview:
                self._last_gpu_preview_update_sec = now_preview
                preview_tensor = frame
                if int(preview_tensor.shape[1]) > 960:
                    from app.processors.video_utils.nv_video_codec import (
                        resize_gpu_chw,
                    )

                    preview_tensor = resize_gpu_chw(preview_tensor, 960)
                preview_bgr = (
                    preview_tensor.flip(0).permute(1, 2, 0).contiguous().cpu().numpy()
                )
                self.vp.current_frame = preview_bgr
                pixmap = common_widget_actions.get_pixmap_from_frame(
                    self.main_window, preview_bgr
                )
                graphics_view_actions.update_graphics_view(
                    self.main_window, pixmap, slider_display_frame
                )
            else:
                # Keep slider and timestamp responsive every frame with zero GPU->CPU copy
                if self.main_window.videoSeekSlider.value() != slider_display_frame:
                    self.main_window.videoSeekSlider.blockSignals(True)
                    self.main_window.videoSeekSlider.setValue(slider_display_frame)
                    self.main_window.videoSeekSlider.blockSignals(False)
                if self.main_window.videoSeekLineEdit.text() != str(
                    slider_display_frame
                ):
                    self.main_window.videoSeekLineEdit.setText(
                        str(slider_display_frame)
                    )
                video_control_actions.update_video_time_line_edit(
                    self.main_window, slider_display_frame
                )
            # Release VRAM frame reference immediately after NVENC + optional preview
            del frame
        else:
            if self.vp.recording or self.vp.is_processing_segments:
                # Throttle CPU recording previews to ~10 Hz and <= 960p
                now_preview = time.perf_counter()
                should_refresh_preview = (
                    self._last_gpu_preview_update_sec <= 0.0
                    or (now_preview - self._last_gpu_preview_update_sec) >= 0.10
                )
                if should_refresh_preview:
                    self._last_gpu_preview_update_sec = now_preview
                    preview_frame = frame
                    if (
                        isinstance(frame, numpy.ndarray)
                        and frame.ndim == 3
                        and frame.shape[0] > 960
                    ):
                        new_w = max(
                            1, int(round(frame.shape[1] * (960.0 / frame.shape[0])))
                        )
                        preview_frame = cv2.resize(
                            frame, (new_w, 960), interpolation=cv2.INTER_AREA
                        )
                    pixmap = common_widget_actions.get_pixmap_from_frame(
                        self.main_window, preview_frame
                    )
                    graphics_view_actions.update_graphics_view(
                        self.main_window, pixmap, slider_display_frame
                    )
                else:
                    if self.main_window.videoSeekSlider.value() != slider_display_frame:
                        self.main_window.videoSeekSlider.blockSignals(True)
                        self.main_window.videoSeekSlider.setValue(slider_display_frame)
                        self.main_window.videoSeekSlider.blockSignals(False)
                    if self.main_window.videoSeekLineEdit.text() != str(
                        slider_display_frame
                    ):
                        self.main_window.videoSeekLineEdit.setText(
                            str(slider_display_frame)
                        )
                    video_control_actions.update_video_time_line_edit(
                        self.main_window, slider_display_frame
                    )
            else:
                # CREATE QPIXMAP JUST-IN-TIME (GUI Thread safety)
                pixmap = common_widget_actions.get_pixmap_from_frame(
                    self.main_window, frame
                )
                graphics_view_actions.update_graphics_view(
                    self.main_window, pixmap, slider_display_frame
                )
        self._update_playback_fps_display()

        self.main_window.models_processor.check_deferred_unloads(
            frame_number_to_display
        )
        if self.vp.file_type != "webcam":
            jump_occurred = False
            next_f = None
            with self.state_lock:
                if (
                    hasattr(self, "segment_jumps")
                    and frame_number_to_display in self.segment_jumps
                ):
                    next_f = self.segment_jumps.pop(frame_number_to_display)
                    self.vp.next_frame_to_display = next_f
                    if self._wrap_frame_target == frame_number_to_display:
                        self._wrap_frame_target = -1
                    jump_occurred = True

            if jump_occurred and next_f is not None:
                print(f"[INFO] Metronome: Executing segment jump to frame {next_f}.")
                self._pending_preceding_marker_sync = True
                self.main_window.videoSeekSlider.blockSignals(True)
                self.main_window.videoSeekSlider.setValue(next_f)
                self.main_window.videoSeekSlider.blockSignals(False)

                self.stop_live_sound()
                # The feeder continues from the exact segment boundary; do
                # not reuse an earlier keyframe selected for initial playback.
                self.live_sound_seek_time = None
                if self.main_window.liveSoundButton.isChecked():
                    self.start_live_sound()

            if not jump_occurred:
                with self.state_lock:
                    self.vp.next_frame_to_display = max(
                        self.vp.next_frame_to_display + 1,
                        frame_number_to_display + 1,
                    )

    # --- AUDIO SYNCHRONIZATION ---
    def resolve_live_preview_start(
        self, requested_frame: int, source_fps: float
    ) -> tuple[int, float]:
        """Return the preceding video keyframe used as the preview origin."""
        requested_frame = max(0, int(requested_frame))
        if not self.vp.media_path or source_fps <= 0:
            return requested_frame, requested_frame / max(source_fps, 1.0)

        requested_time = requested_frame / float(source_fps)
        args = [
            "ffprobe",
            "-v",
            "error",
            "-read_intervals",
            f"{requested_time:.6f}%+0.25",
            "-select_streams",
            "v:0",
            "-skip_frame",
            "nokey",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            self.vp.media_path,
        ]
        try:
            run_kwargs: Dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "timeout": 15,
                "check": False,
            }
            if os.name == "nt":
                run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            result = subprocess.run(args, **run_kwargs)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or "ffprobe failed")

            keyframe_times: list[float] = []
            for line in result.stdout.splitlines():
                try:
                    timestamp = float(line.split(",", 1)[0].strip())
                except ValueError:
                    continue
                if 0 <= timestamp <= requested_time + (1.0 / source_fps):
                    keyframe_times.append(timestamp)
            if not keyframe_times:
                raise RuntimeError("no preceding video keyframe returned")

            keyframe_time = max(keyframe_times)
            keyframe_frame = min(
                requested_frame,
                max(0, int(round(keyframe_time * source_fps))),
            )
            print(
                "[INFO] Live preview keyframe alignment: "
                f"requested frame {requested_frame} ({requested_time:.3f}s) -> "
                f"frame {keyframe_frame} ({keyframe_time:.3f}s)."
            )
            return keyframe_frame, keyframe_time
        except Exception as e:
            print(
                "[WARN] Could not resolve a live-preview keyframe; "
                f"using requested frame {requested_frame}: {e}"
            )
            return requested_frame, requested_time

    def start_live_sound(self) -> None:
        """Starts QMediaPlayer audio synced exactly to the current metronome frame."""
        if not self.vp.media_capture:
            print("[WARN] start_live_sound: media_capture is None, cannot start audio.")
            return

        fps = self.vp.media_capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        # Default mode keeps the requested-frame seek. Accurate-sync mode uses
        # the keyframe timestamp resolved before the feeder starts.
        seek_time = self.live_sound_seek_time
        if seek_time is None:
            seek_time = self.vp.next_frame_to_display / fps
        seek_time_ms = int(seek_time * 1000)

        playback_rate = 1.0
        if (
            self.main_window.control.get("VideoPlaybackCustomFpsToggle", False)
            and not self.vp.recording
        ):
            fpscust = self.main_window.control.get("VideoPlaybackCustomFpsSlider", fps)
            if fps > 0 and fpscust > 0:
                playback_rate = fpscust / fps

        # SAFETY: Qt does not support negative rates or exactly 0.0.
        if playback_rate < 0.01:
            playback_rate = 0.01

        # 0. Lazy load QtMultimedia to save VRAM on idle workspaces
        if self.media_player is None:
            self.audio_output = QAudioOutput(self)
            self.media_player = QMediaPlayer(self)
            self.media_player.setAudioOutput(self.audio_output)
            self.media_player.mediaStatusChanged.connect(
                self._on_media_player_status_changed
            )

        self._audio_session_id += 1
        session_id = self._audio_session_id

        # 1. Prevent reloading the same source to keep the media in memory
        media_url = QUrl.fromLocalFile(str(self.vp.media_path))
        is_new_source = self.media_player.source() != media_url

        # Keep pending seek disarmed while calling setSource() so a synchronous
        # mediaStatusChanged(LoadedMedia) fired before play() never consumes it.
        self._pending_audio_seek_ms = None
        if is_new_source:
            if (
                self.media_player.playbackState()
                != QMediaPlayer.PlaybackState.StoppedState
            ):
                self.media_player.stop()
            self.media_player.setSource(media_url)

        # Set volume (Qt handles volume linearly from 0.0 to 1.0)
        volume = float(
            self.main_window.control.get("LiveSoundVolumeDecimalSlider", 1.0)
        )
        if self.audio_output:
            self.audio_output.setVolume(volume)

        # Set speed
        self.media_player.setPlaybackRate(playback_rate)

        # 2. Start the media player engine to transition its state
        self.media_player.play()

        # 3. Attempt immediate seek
        self.media_player.setPosition(seek_time_ms)

        # 4. ASYNC SAFETY NET FOR FIRST LOAD (armed AFTER play() so synchronous
        #    LoadedMedia during setSource() cannot clear it prematurely)
        if is_new_source:
            self._pending_audio_seek_ms = seek_time_ms
            self._pending_audio_seek_session = session_id
            QTimer.singleShot(
                40,
                lambda sid=session_id: self._apply_pending_audio_seek(sid),
            )

        print(
            f"[INFO] Native audio started at {seek_time_ms}ms with {playback_rate:.2f}x speed."
        )

    def _on_media_player_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        """Applies deferred audio seek once a newly loaded source is buffered and playing."""
        if status == QMediaPlayer.MediaStatus.BufferedMedia:
            self._apply_pending_audio_seek(self._audio_session_id)

    def _apply_pending_audio_seek(self, session_id: int) -> None:
        """Seeks QMediaPlayer for an active newly-loaded audio session once ready."""
        if (
            self._pending_audio_seek_ms is None
            or session_id != self._audio_session_id
            or session_id != self._pending_audio_seek_session
            or not self.vp.processing
            or self.media_player is None
        ):
            return
        if self.media_player.mediaStatus() in (
            QMediaPlayer.MediaStatus.NoMedia,
            QMediaPlayer.MediaStatus.LoadingMedia,
        ):
            # Still probing; leave pending seek armed for mediaStatusChanged(BufferedMedia).
            return
        if self.media_player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            return
        target_ms = self._pending_audio_seek_ms
        self._pending_audio_seek_ms = None
        self.media_player.setPosition(target_ms)

    def _start_synchronized_playback(self) -> None:
        """Triggered when the preroll buffer is full. Starts audio and video simultaneously."""
        self._metronome_start_session_id += 1
        start_session_id = self._metronome_start_session_id

        if self.main_window.liveSoundButton.isChecked() and not self.vp.recording:
            print("[INFO] Starting native audio playback (QMediaPlayer)...")
            self.start_live_sound()

            # A 50ms micro-delay is plenty for the Qt audio buffer to initialize.
            AUDIO_STARTUP_LATENCY_MS = 50
            print(
                f"[INFO] Waiting {AUDIO_STARTUP_LATENCY_MS}ms for audio buffer to initialize..."
            )

            QTimer.singleShot(
                int(AUDIO_STARTUP_LATENCY_MS),
                lambda sid=start_session_id: (
                    self._start_video_metronome_after_audio_delay(sid)
                ),
            )
        else:
            print("[INFO] No audio. Starting video metronome immediately.")
            self.start_metronome(self.vp.fps, is_first_start=True)

    @Slot()
    def _start_video_metronome_after_audio_delay(
        self, session_id: Optional[int] = None
    ) -> None:
        """Slot invoked by the QTimer to start the metronome after the audio delay."""
        if not self.vp.processing:
            return
        if session_id is not None and session_id != self._metronome_start_session_id:
            return
        print("[INFO] Audio startup delay complete. Starting video metronome.")
        self.start_metronome(self.vp.fps, is_first_start=True)

    def stop_live_sound(self) -> None:
        """Stops the native Qt audio playback cleanly without zombie processes."""
        self._audio_session_id += 1
        self._pending_audio_seek_ms = None
        if (
            self.media_player
            and self.media_player.playbackState()
            != QMediaPlayer.PlaybackState.StoppedState
        ):
            self.media_player.stop()
            print("[INFO] Native audio playback stopped cleanly.")

    def release_live_sound_source(self) -> None:
        """Releases the loaded QMediaPlayer source when switching or closing media."""
        self.stop_live_sound()
        if self.media_player is not None and not self.media_player.source().isEmpty():
            self.media_player.setSource(QUrl())
