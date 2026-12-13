import threading
import os
import subprocess as sp
import gc
import json
import re
import sys
import tempfile
import time
import traceback
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from typing import Dict, TYPE_CHECKING, Any, Optional
from packaging import version
import numpy as np

try:
    import onnxruntime
except ImportError as _ort_err:
    print("\n" + "=" * 70)
    print("[FATAL] onnxruntime failed to import.")
    print(f"  Error: {_ort_err}")
    print()
    print("  COMMON FIXES:")
    print("  1. Install Visual C++ Redistributable 2019 (x64) from Microsoft.")
    print("     Download: https://aka.ms/vs/17/release/vc_redist.x64.exe")
    print("  2. Ensure CUDA 12.x runtime DLLs are present (cudart64_12.dll etc.).")
    print(
        "     Install CUDA Toolkit 12.x from https://developer.nvidia.com/cuda-downloads"
    )
    print("  3. On Windows 10 older than 1903: update Windows or install KB4571756.")
    print("  4. Portable install: run 'Check / Update Dependencies' in the Launcher.")
    print("=" * 70 + "\n")
    raise

import torch
import onnx
from torchvision.transforms import v2

from app.processors.utils import faceutil
from app.processors.utils import gpu_memory
from app.processors.utils import platform_support

from PySide6 import QtCore

# TENSORRT IMPORT
try:
    import tensorrt as trt

    TENSORRT_AVAILABLE = True
except (ImportError, OSError):
    print("[WARN] No TensorRT Found")
    TENSORRT_AVAILABLE = False
    trt = None

from app.processors.utils.dfm_model import DFMModel
from app.helpers.build_progress import BuildTimeStore, StageTracker
from app.processors.models_data import (
    models_dir,
    models_list,
    arcface_mapping_model_dict,
    compound_models_mapping,
    landmark_model_mapping,
    restorer_model_mapping,
    fp16_safe_models_list,
    trt_context_memory_sharing_models,
    tensorrt_shape_infer_models,
    ARCFACE_DST,
    FFHQ_KPS,
    LANDMARKS_SUBSET_IDXS,
)

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# --- Global Configuration ---

onnxruntime.set_default_logger_severity(4)
onnxruntime.set_default_logger_verbosity(0)


# --- Isolated Process Worker ---
# The ONNX/TensorRT engine-build probe lives in
# app/processors/onnx_probe_runner.py and is launched as a subprocess with
# piped output (see _run_build_probe), so the build log can be streamed to
# the progress dialog while the build runs.


class ModelsProcessor(QtCore.QObject):
    """
    Central hub for managing AI models (ONNX, TensorRT, PyTorch).
    Handles:
    - Model Loading/Unloading (Thread-safe)
    - TensorRT Engine compilation and caching
    - Inference wrapper methods for various tasks (detection, swapping, restoration)
    - GPU memory management
    """

    processing_complete = QtCore.Signal()
    model_loaded = QtCore.Signal()  # Signal emitted with Onnx InferenceSession

    # Signal to request the GUI thread to show the build dialog
    # Arguments: (str: window_title, str: label_text)
    show_build_dialog = QtCore.Signal(str, str)
    # Signal to request the GUI thread to hide the build dialog
    hide_build_dialog = QtCore.Signal()

    # Rich TensorRT engine-build progress dialog (app/ui/widgets/trt_build_dialog.py).
    # Emitted from arbitrary worker threads and connected to the internal
    # slots below; because this QObject has GUI-thread affinity, the slots run
    # in the GUI thread and are the only place the dialog is touched.
    # Arguments: (window_title, model_label, expected_build_seconds, build_number)
    build_dialog_show = QtCore.Signal(str, str, float, int)
    build_dialog_log = QtCore.Signal(str)  # one streamed probe log line
    build_dialog_stage = QtCore.Signal(str)  # human-readable build phase
    build_dialog_hide = QtCore.Signal()

    def __init__(self, main_window: "MainWindow", device: str = "") -> None:
        """
        Initialises the ModelsProcessor.

        Sets up all model dictionaries, TensorRT options, provider lists,
        and helper state (locks, sync vectors). Sub-processors are managed externally.

        Args:
            main_window: The application's MainWindow, used to access UI controls and signals.
            device: Torch/ONNX device string — ``"cuda"``, ``"mps"`` or ``"cpu"``.
                Defaults to the best backend this machine actually has.
        """
        super().__init__()
        self.main_window = main_window
        self.gpu_id = getattr(main_window, "gpu_id", 0)
        self._nvidia_smi_missing = False
        device = device or platform_support.default_torch_device()
        self.provider_name = platform_support.default_execution_provider()

        # NOTE: internal_deep_copied_kv_map / internal_kv_map_source_filename were
        # placeholder attributes for a planned per-session KV-map cache.  They are
        # currently unused (never written after __init__).  If a future feature
        # populates them, ensure a matching cleanup path is added to the force-unload
        # path (delete_models_dfm / force_unload path) so the tensors are freed.
        self.internal_deep_copied_kv_map: Dict[str, Dict[str, torch.Tensor]] | None = (
            None
        )
        self.internal_kv_map_source_filename: str | None = None
        # `device` may arrive bare ("cuda") from a caller or already indexed
        # ("cuda:0") from default_torch_device(); normalise before use.
        # device_type must stay bare: it is handed straight to ONNX Runtime as
        # io_binding(device_type=...), which rejects "cuda:0".
        device_type = device.split(":", 1)[0]
        # Only CUDA has addressable per-index devices; "mps" and "cpu" are bare.
        self.device = (
            f"{device_type}:{self.gpu_id}" if device_type == "cuda" else device_type
        )
        self.device_type = device_type
        if self.gpu_id != 0 and device_type == "cuda":
            torch.cuda.set_device(self.gpu_id)
        self.model_lock = threading.RLock()  # Reentrant lock for model access

        self.cuda_graph_capture_lock = threading.Lock()

        # --- TENSORRT WORKSPACE ---
        MIN_WORKSPACE_SIZE = 1073741824  # 1 GB
        FALLBACK_WORKSPACE_SIZE = 2147483648  # 2 GB

        workspace_size = FALLBACK_WORKSPACE_SIZE

        # Prevent silent C++ driver crashes by ensuring CUDA is requested
        # and physically available before querying device properties.
        if self.device_type == "cuda" and torch.cuda.is_available():
            try:
                # Get total GPU memory in bytes
                total_vram = torch.cuda.get_device_properties(self.gpu_id).total_memory
                # Safely allocate 20% of total VRAM for TensorRT workspace
                calculated_workspace = int(total_vram * 0.20)
                # Enforce a minimum of 1 GB to avoid compilation failures on very low-end GPUs
                workspace_size = max(calculated_workspace, MIN_WORKSPACE_SIZE)
            except Exception as e:
                print(f"[WARN] Failed to retrieve CUDA properties: {e}")
                workspace_size = FALLBACK_WORKSPACE_SIZE

        # Default TensorRT options
        self.trt_ep_options: Dict[str, Any] = {
            "device_id": self.gpu_id,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "tensorrt-engines",
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": "tensorrt-engines",
            "trt_dump_ep_context_model": True,
            "trt_ep_context_file_path": "tensorrt-engines",
            "trt_layer_norm_fp32_fallback": True,
            "trt_max_workspace_size": workspace_size,
            "trt_builder_optimization_level": 5,
            "trt_auxiliary_streams": 0,
        }

        # Default CUDA fallback / execution options
        self.cuda_ep_options: Dict[str, Any] = {
            "device_id": self.gpu_id,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": 0,
        }

        # Tracks id(session) for TRT sessions sharing the execution context buffer
        self.trt_shared_context_sessions: set[int] = set()
        # Strong references to per-session dedicated CUDA streams passed to ORT as
        # user_compute_stream; kept alive until AFTER session teardown + cuda sync.
        self._session_cuda_streams: Dict[int, Any] = {}
        # Backoff deadline (monotonic sec) after an nvidia-smi failure/timeout
        self._nvidia_smi_backoff_until: float = 0.0
        # Serializes async deferred-unload worker threads dispatched off the GUI thread
        self._deferred_unload_lock = threading.Lock()
        # Shared cross-worker AutoColor EMA history (initialized once to avoid worker init races)
        self._shared_color_stats_ema: OrderedDict[Any, dict[str, Any]] = OrderedDict()
        self._shared_color_stats_ema_lock = threading.Lock()

        # Default CoreML options (macOS). MLProgram is the modern model format and
        # is required for fp16 compute; ALL lets CoreML place ops on the Neural
        # Engine / GPU / CPU as it sees fit.
        #
        # RequireStaticInputShapes is not optional. Several models here (RetinaFace
        # / det_10g among them) have dynamic dimensions, and CoreML silently
        # produces wrong-shaped outputs for those subgraphs — inference fails with
        # "Invalid shape for output feature". Restricting CoreML to statically
        # shaped subgraphs makes it hand the dynamic ones back to the CPU EP, which
        # is both correct and, for those specific graphs, no slower.
        self.coreml_ep_options: Dict[str, Any] = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "ALL",
            "RequireStaticInputShapes": "1",
            "AllowLowPrecisionAccumulationOnGPU": "1",
        }

        # A set to keep track of models that have been loaded but
        # have not had their engine built (lazy build).
        self.models_pending_build: set = set()

        # --- TENSORRT BUILD PROGRESS STATE ---
        # The dialog is created lazily on first show, always in the GUI thread.
        self._trt_build_dialog: Any = None
        # Set by the dialog's Cancel button; polled by the probe wait loop.
        self._build_cancel_event = threading.Event()
        # In-flight model loads (guards against GUI-thread re-entrancy while
        # processEvents() pumps during modal TensorRT engine builds).
        self._models_loading: set[str] = set()
        self._model_load_events: Dict[str, threading.Event] = {}
        self._trt_build_gate = threading.Lock()
        self._gui_loading_models: set[str] = set()
        self._gui_trt_build_active: bool = False
        self._model_clear_epoch: int = 0
        self._model_unload_epochs: Dict[str, int] = {}
        self._force_unload_depth: int = 0
        # How many engine builds were triggered this session (dialog counter).
        self._trt_build_session_count = 0
        # Remembers past per-model build durations for the dialog's estimate.
        self._build_time_store = BuildTimeStore(
            os.path.join(str(models_dir), "trt_build_times.json")
        )
        self.build_dialog_show.connect(
            self._on_build_dialog_show, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self.build_dialog_log.connect(
            self._on_build_dialog_log, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self.build_dialog_stage.connect(
            self._on_build_dialog_stage, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self.build_dialog_hide.connect(
            self._on_build_dialog_hide, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self.providers: list = self._default_providers()
        self.syncvec = torch.empty((1, 1), dtype=torch.float32, device=self.device)
        self.nThreads = 1

        # Initialize models and models_path dictionaries
        self.models: Dict[str, Any] = {}
        self.models_path: Dict[str, str] = {}
        self.models_data: Dict[str, Dict[str, Any]] = {}

        for model_data in models_list:
            model_name, model_path = model_data["model_name"], model_data["local_path"]
            self.models[model_name] = None  # Model Instance placeholder
            self.models_path[model_name] = model_path
            self.models_data[model_name] = {
                "local_path": model_data["local_path"],
                "hash": model_data["hash"],
                "url": model_data.get("url"),
            }

        # Register bundled local MouthActionDetector so it shares provider/GPU/VRAM lifecycle.
        _mouth_action_path = str(models_dir / "mouth_action_detector" / "model.onnx")
        if "MouthActionDetector" not in self.models_path:
            self.models["MouthActionDetector"] = None
            self.models_path["MouthActionDetector"] = _mouth_action_path
            self.models_data["MouthActionDetector"] = {
                "local_path": _mouth_action_path,
                "hash": "",
                "url": None,
            }

        self.dfm_models: Dict[str, DFMModel] = {}
        self.dfm_inference_lock = threading.Lock()
        self.force_unload_in_progress = False

        # --- SMART UNLOAD STATE ---
        self.deferred_unloads: Dict[str, Dict[str, Any]] = {}

        # Initialize Mask Latent
        self.lp_mask_crop_latent = faceutil.create_faded_inner_mask(
            size=(64, 64),
            border_thickness=3,
            fade_thickness=8,
            blur_radius=3,
            device=self.device,
        )
        self.lp_mask_crop_latent = torch.unsqueeze(
            self.lp_mask_crop_latent, 0
        )  # Shape: [1, 64, 64]

        # Initialize Clip
        self.clip_session: list = []

        # --- Face Analysis Constants (ArcFace/Landmarks) ---
        self.arcface_dst: np.ndarray = ARCFACE_DST
        self.FFHQ_kps: np.ndarray = FFHQ_KPS
        self.LandmarksSubsetIdxs: list[int] = LANDMARKS_SUBSET_IDXS
        self.mean_lmk: list = []
        self.anchors: list = []
        self.emap: list[Any] | np.ndarray = []
        self.face_denoiser: Any = None

        self.normalize = v2.Normalize(
            mean=[0.0, 0.0, 0.0], std=[1 / 1.0, 1 / 1.0, 1 / 1.0]
        )

    @property
    def binding_device_id(self) -> int:
        return self.gpu_id if self.device_type != "cpu" else 0

    # --- TensorRT build progress dialog plumbing ---
    # These slots are connected in __init__ and, thanks to this QObject's
    # GUI-thread affinity, always execute in the GUI thread no matter which
    # worker thread emitted the signal.

    @QtCore.Slot(str, str, float, int)
    def _on_build_dialog_show(
        self, title: str, model_label: str, expected_seconds: float, build_number: int
    ) -> None:
        if self._trt_build_dialog is None:
            # Imported here so that importing this module never requires a
            # running QApplication (unit tests construct ModelsProcessor
            # headlessly).
            from app.ui.widgets.trt_build_dialog import TrtBuildDialog

            self._trt_build_dialog = TrtBuildDialog(self.main_window)
            self._trt_build_dialog.cancel_requested.connect(
                self._build_cancel_event.set
            )
        self._build_cancel_event.clear()
        self._trt_build_dialog.start_build(
            title, model_label, expected_seconds, build_number
        )

    @QtCore.Slot(str)
    def _on_build_dialog_log(self, line: str) -> None:
        if self._trt_build_dialog is not None:
            self._trt_build_dialog.append_log_line(line)

    @QtCore.Slot(str)
    def _on_build_dialog_stage(self, stage_label: str) -> None:
        if self._trt_build_dialog is not None:
            self._trt_build_dialog.set_stage(stage_label)

    @QtCore.Slot()
    def _on_build_dialog_hide(self) -> None:
        if self._trt_build_dialog is not None:
            self._trt_build_dialog.finish()

    @staticmethod
    def _terminate_probe(probe_process) -> None:
        """Terminate a probe subprocess, escalating to kill() if needed."""
        probe_process.terminate()
        try:
            probe_process.wait(timeout=10)
        except sp.TimeoutExpired:
            probe_process.kill()
            try:
                probe_process.wait(timeout=10)
            except sp.TimeoutExpired:
                pass

    def _run_build_probe(
        self,
        onnx_path: str,
        providers_list: list,
        trt_options: Dict[str, Any],
        session_options_dict: Dict[str, Any],
        model_name: str,
        timeout_seconds: int = 900,
    ) -> int:
        """Run the isolated engine-build probe as a subprocess.

        Returns the probe's exit code (0 = cache built). While the probe runs,
        its output is streamed line by line to the console (as before) *and*
        into the progress dialog, and the wait loop keeps the UI responsive
        and honours the dialog's Cancel button.
        """
        config = {
            "model_path": onnx_path,
            "providers": providers_list,
            "trt_options": trt_options,
            "session_options": session_options_dict,
        }

        config_path = None
        probe_process = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                prefix="vm_probe_",
                delete=False,
                encoding="utf-8",
            ) as handle:
                json.dump(config, handle)
                config_path = handle.name

            runner_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "onnx_probe_runner.py"
            )
            # -u: unbuffered output, so build log lines reach the dialog
            # immediately instead of accumulating in the pipe buffer.
            probe_process = sp.Popen(
                [sys.executable, "-u", runner_path, config_path],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            # Dedicated reader thread: echo lines to the console (previous
            # behavior), feed the dialog's log tail, and advance the build
            # stage label when a known phase marker scrolls by.
            stage_tracker = StageTracker()

            def _pump_output() -> None:
                assert probe_process.stdout is not None
                for line in probe_process.stdout:
                    stripped = line.rstrip("\r\n")
                    # Only echo actual errors to the console; still feed all lines
                    # to StageTracker and the GUI build dialog so progress works.
                    if "[E:" in stripped or "[F:" in stripped or "ERROR" in stripped:
                        print(stripped, flush=True)
                    self.build_dialog_log.emit(stripped)
                    new_stage = stage_tracker.update(stripped)
                    if new_stage is not None:
                        self.build_dialog_stage.emit(new_stage)

            reader = threading.Thread(target=_pump_output, daemon=True)
            reader.start()

            deadline = time.monotonic() + timeout_seconds
            app = QtCore.QCoreApplication.instance()
            on_gui_thread = (
                app is not None and QtCore.QThread.currentThread() == app.thread()
            )
            while probe_process.poll() is None:
                if self._build_cancel_event.is_set():
                    print(f"[INFO] Engine build for {model_name} cancelled by user.")
                    self._terminate_probe(probe_process)
                    self._clean_tensorrt_cache(onnx_path, trt_options)
                    raise RuntimeError("TensorRT engine build cancelled by user.")
                if time.monotonic() > deadline:
                    # Recover if the compiler locks up.
                    print(
                        f"[ERROR] Probe process for {model_name} timed out! Terminating."
                    )
                    self._terminate_probe(probe_process)
                    # Clean up corrupted caches caused by the timeout.
                    print(
                        f"[INFO] Cleaning up corrupted TensorRT cache for {model_name} due to timeout..."
                    )
                    self._clean_tensorrt_cache(onnx_path, trt_options)
                    raise RuntimeError("TensorRT Engine build timed out.")
                if on_gui_thread:
                    # load_model is sometimes called synchronously from the GUI
                    # thread; keep the event loop pumping so Windows never
                    # marks the window "Not Responding" during long builds.
                    QtCore.QCoreApplication.processEvents()
                time.sleep(0.1)

            reader.join(timeout=5)
            if self._build_cancel_event.is_set():
                print(f"[INFO] Engine build for {model_name} cancelled by user.")
                self._clean_tensorrt_cache(onnx_path, trt_options)
                raise RuntimeError("TensorRT engine build cancelled by user.")
            return (
                probe_process.returncode if probe_process.returncode is not None else 1
            )
        finally:
            if probe_process is not None and probe_process.poll() is None:
                self._terminate_probe(probe_process)
            if config_path:
                try:
                    os.remove(config_path)
                except OSError:
                    pass

    def _ensure_trt_ready_onnx(self, model_name: str, onnx_path: str) -> str:
        """Return an ONNX path that the TensorRT EP can build an engine from.

        Some models (see ``tensorrt_shape_infer_models``) contain ops — notably
        5-D ``GridSample`` in the PerformRecast warping module — whose output
        tensors carry no static shape. The TensorRT EP refuses such graphs with
        "has no shape specified. Please run shape inference on the onnx model
        first." We fix this once by pinning the batch dimension to 1 (the app
        always feeds a single face) and running ONNX Runtime's symbolic shape
        inference, then caching the result next to the original as
        ``*.trtshape.onnx``. The cached file is reused unless the source ONNX is
        newer. For models not in the list, the original path is returned as-is.
        """
        if model_name not in tensorrt_shape_infer_models:
            return onnx_path
        if not onnx_path.lower().endswith(".onnx"):
            return onnx_path

        sidecar_path = onnx_path[: -len(".onnx")] + ".trtshape.onnx"
        try:
            if os.path.exists(sidecar_path) and (
                os.path.getmtime(sidecar_path) >= os.path.getmtime(onnx_path)
            ):
                return sidecar_path

            print(
                f"[INFO] Preparing TensorRT-ready (shape-inferred) ONNX for {model_name}..."
            )
            # This shape-inference pass can take a noticeable amount of time for
            # large graphs (the PerformRecast warping module is ~200 MB) and runs
            # *before* the engine-build probe, so without a dialog the UI looks
            # frozen with no indication of what is happening. Surface a dialog for
            # this preprocessing step too. It is only paid once (result cached).
            self.show_build_dialog.emit(
                "Preparing TensorRT Model",
                f"Running shape inference for:\n{model_name}\n\n"
                f"This one-time step prepares the model for the TensorRT engine "
                f"build and may take a moment.",
            )
            try:
                from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed
                from onnxruntime.tools.symbolic_shape_infer import (
                    SymbolicShapeInference,
                )

                model = onnx.load(onnx_path)
                # Pin the dynamic 'batch' axis to 1 so symbolic dims (e.g.
                # "50*batch") resolve to concrete values the TensorRT builder
                # accepts.
                try:
                    make_dim_param_fixed(model.graph, "batch", 1)
                except Exception as dim_err:
                    # Not fatal — symbolic shape inference may still add shapes.
                    print(f"[WARN] Could not pin batch dim for {model_name}: {dim_err}")
                model = SymbolicShapeInference.infer_shapes(
                    model, auto_merge=True, guess_output_rank=True
                )
                tmp_sidecar_path = sidecar_path + ".tmp"
                try:
                    onnx.save(model, tmp_sidecar_path)
                    os.replace(tmp_sidecar_path, sidecar_path)
                except Exception:
                    try:
                        if os.path.exists(tmp_sidecar_path):
                            os.remove(tmp_sidecar_path)
                    except OSError:
                        pass
                    raise
                del model
                gc.collect()
            finally:
                self.hide_build_dialog.emit()
            print(f"[INFO] Wrote shape-inferred ONNX: {os.path.basename(sidecar_path)}")
            return sidecar_path
        except Exception as e:
            print(
                f"[WARN] Shape-inference preprocessing failed for {model_name} ({e}). "
                f"Falling back to the original ONNX."
            )
            traceback.print_exc()
            return onnx_path

    def _is_base_onnx_name_unique(self, base_onnx_name: str) -> bool:
        """Return True if at most one registered model uses ``base_onnx_name``."""
        models_path = getattr(self, "models_path", None) or {}
        if models_path:
            matching = {
                name
                for name, path in models_path.items()
                if path
                and os.path.splitext(os.path.basename(path))[0] == base_onnx_name
            }
        else:
            matching = {
                m["model_name"]
                for m in models_list
                if os.path.splitext(os.path.basename(m.get("local_path", "")))[0]
                == base_onnx_name
            }
        return len(matching) <= 1

    @staticmethod
    def _extract_engine_names(content: bytes) -> list[str]:
        """Extract all unique .engine filenames referenced in a TRT context ONNX file."""
        raw_matches = re.findall(rb"[A-Za-z0-9_. -]+\.engine", content)
        return list(
            dict.fromkeys(m.decode("utf-8").strip() for m in raw_matches if m.strip())
        )

    @classmethod
    def _extract_engine_names_from_ctx(cls, ctx_file_path: str) -> list[str]:
        """Extract .engine filenames via onnx.load EPContext attributes (H-17), with regex fallback."""
        engine_names: list[str] = []
        try:
            import onnx

            model = onnx.load(ctx_file_path, load_external_data=False)
            for node in model.graph.node:
                if node.op_type != "EPContext":
                    continue
                for attr in node.attribute:
                    if attr.name == "ep_cache_context" and attr.s:
                        val = attr.s.decode("utf-8", errors="ignore").strip()
                        if val.lower().endswith(".engine"):
                            base = os.path.basename(val)
                            if base:
                                engine_names.append(base)
            if engine_names:
                return list(dict.fromkeys(engine_names))
        except Exception:
            pass

        with open(ctx_file_path, "rb") as f:
            content = f.read()
        return cls._extract_engine_names(content)

    @staticmethod
    def _engine_belongs_to_model(
        engine_name: str,
        model_prefix: Optional[str],
        allow_legacy: bool,
    ) -> bool:
        """Check whether an extracted .engine filename belongs to ``model_prefix``."""
        if model_prefix and (
            engine_name.startswith(f"{model_prefix}_")
            or engine_name == f"{model_prefix}.engine"
            or engine_name.startswith(f"{model_prefix}.")
        ):
            return True
        if allow_legacy and engine_name.startswith("TensorrtExecutionProvider_"):
            return True
        return False

    @staticmethod
    def _engine_matches_precision(engine_name: str, expected_fp16: bool) -> bool:
        """Check whether an ONNX Runtime TensorRT .engine filename matches FP16/FP32."""
        lower = engine_name.lower()
        # Match ORT TRT precision suffix right before _sm<CC>[_<flags>].engine so base
        # model names containing '_fp16_' (e.g. codeformer_fp16) never false-match.
        if re.search(r"_fp16_sm\d+(?:_[a-z0-9]+)*\.engine$", lower):
            return expected_fp16
        if re.search(r"_sm\d+(?:_[a-z0-9]+)*\.engine$", lower):
            return not expected_fp16
        if "_fp16_" in lower:
            return expected_fp16
        return True

    @staticmethod
    def _read_onnx_io_names_fast(
        path: str,
    ) -> tuple[list[str], list[str]] | None:
        """Read ordered runtime (input_names, output_names) from an ONNX protobuf
        without deserializing weights (seeks directly past tensor/node blobs)."""
        try:
            def _read_varint(f) -> int:
                val = 0
                shift = 0
                while True:
                    b = f.read(1)
                    if not b:
                        raise EOFError
                    byte = b[0]
                    val |= (byte & 0x7F) << shift
                    if not (byte & 0x80):
                        return val
                    shift += 7
                    if shift > 63:
                        raise ValueError("varint too long")

            def _skip_field(f, wire_type: int) -> None:
                if wire_type == 0:
                    _read_varint(f)
                elif wire_type == 1:
                    f.seek(8, 1)
                elif wire_type == 2:
                    ln = _read_varint(f)
                    f.seek(ln, 1)
                elif wire_type == 5:
                    f.seek(4, 1)
                else:
                    raise ValueError(f"Unsupported protobuf wire type {wire_type}")

            def _read_string_field(f, end: int, target_field: int) -> str | None:
                result: str | None = None
                while f.tell() < end:
                    tag = _read_varint(f)
                    fn, wt = tag >> 3, tag & 7
                    if fn == target_field and wt == 2:
                        ln = _read_varint(f)
                        result = f.read(ln).decode("utf-8", errors="replace")
                    else:
                        _skip_field(f, wt)
                return result

            inputs: list[str] = []
            outputs: list[str] = []
            initializers: set[str] = set()
            with open(path, "rb") as f:
                f.seek(0, 2)
                file_size = f.tell()
                f.seek(0)
                while f.tell() < file_size:
                    tag = _read_varint(f)
                    fn, wt = tag >> 3, tag & 7
                    if fn == 7 and wt == 2:  # ModelProto.graph
                        g_len = _read_varint(f)
                        g_end = min(file_size, f.tell() + g_len)
                        while f.tell() < g_end:
                            gtag = _read_varint(f)
                            gfn, gwt = gtag >> 3, gtag & 7
                            if gfn == 11 and gwt == 2:  # GraphProto.input (ValueInfoProto.name = 1)
                                ln = _read_varint(f)
                                name = _read_string_field(f, f.tell() + ln, 1)
                                if name:
                                    inputs.append(name)
                            elif gfn == 12 and gwt == 2:  # GraphProto.output (ValueInfoProto.name = 1)
                                ln = _read_varint(f)
                                name = _read_string_field(f, f.tell() + ln, 1)
                                if name:
                                    outputs.append(name)
                            elif gfn == 5 and gwt == 2:  # GraphProto.initializer (TensorProto.name = 8)
                                ln = _read_varint(f)
                                name = _read_string_field(f, f.tell() + ln, 8)
                                if name:
                                    initializers.add(name)
                            else:
                                _skip_field(f, gwt)
                    else:
                        _skip_field(f, wt)
            runtime_inputs = [n for n in inputs if n not in initializers]
            return runtime_inputs, outputs
        except Exception:
            return None

    def _is_ep_context_safe_for_direct_load(
        self,
        ctx_path: str,
        onnx_path: str,
        engine_dir: str | None,
    ) -> bool:
        """Return True ONLY when ``ctx_path`` is a complete, single-subgraph EPContext
        model whose ordered input and output names exactly match ``onnx_path``.

        Partially-partitioned models (e.g. PerformRecastWarpingModule and
        LivePortraitWarpingSpade, whose 5D GridSample falls back to CUDA EP) emit a
        ``*_ctx.onnx`` containing only one TRT subgraph, and multi-output models
        (e.g. RetinaFace, YawNet, FaceLandmark478) may have reordered outputs in
        their ``*_ctx.onnx``. Loading ``onnx_path`` directly for those models still
        reuses all cached ``.engine`` files via ``trt_engine_cache_enable`` while
        preserving full graph execution and exact positional output ordering.
        """
        engine_names = self._extract_engine_names_from_ctx(ctx_path)
        if not engine_names:
            return False

        # Reject multi-subgraph TRT models (e.g. <prefix>_<hash>_0_... alongside _1_, _2_).
        if engine_dir and os.path.isdir(engine_dir):
            try:
                dir_entries = os.listdir(engine_dir)
            except OSError:
                dir_entries = []
            for eng_name in engine_names:
                m = re.match(r"^(.+_\d+)_(\d+)(_.+\.engine)$", eng_name)
                if not m:
                    continue
                stem, sub_idx = m.group(1), m.group(2)
                stem_prefix = f"{stem}_"
                for other in dir_entries:
                    if not other.endswith(".engine") or not other.startswith(
                        stem_prefix
                    ):
                        continue
                    om = re.match(r"^(.+_\d+)_(\d+)(_.+\.engine)$", other)
                    if om and om.group(1) == stem and om.group(2) != sub_idx:
                        return False

        onnx_io = self._read_onnx_io_names_fast(onnx_path)
        ctx_io = self._read_onnx_io_names_fast(ctx_path)
        if onnx_io is None or ctx_io is None:
            return False
        onnx_inputs, onnx_outputs = onnx_io
        ctx_inputs, ctx_outputs = ctx_io
        if not onnx_inputs or not onnx_outputs:
            return False
        return ctx_inputs == onnx_inputs and ctx_outputs == onnx_outputs

    def _resolve_valid_tensorrt_cache(
        self, model_name: str, onnx_path: str
    ) -> tuple[str | None, str | None, str | None]:
        """
        Checks if a valid TensorRT cache (ctx and precision-matching engine files)
        exists for the given model and resolves the directory holding the engines.

        Returns:
            (cache_state, matched_ctx_path, matched_engine_dir) where cache_state is
            "LEGACY", "EXPLICIT", or None.
        """
        try:
            cache_dir = getattr(self, "trt_ep_options", {}).get(
                "trt_engine_cache_path", "tensorrt-engines"
            )
            norm_cache_dir = os.path.normpath(cache_dir)
            base_onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]
            base_is_unique = self._is_base_onnx_name_unique(base_onnx_name)
            engine_subdirectory_name = os.path.basename(norm_cache_dir)
            nested_cache_dir = (
                os.path.join(norm_cache_dir, engine_subdirectory_name)
                if engine_subdirectory_name
                else norm_cache_dir
            )
            expected_fp16 = model_name in fp16_safe_models_list

            # Check per-model ctx first, then base_onnx_name ctx (verifying ownership).
            safe_prefix = re.sub(r'[<>:"/\\|?*]', "_", model_name)
            possible_prefixes = list(
                dict.fromkeys([safe_prefix, model_name, base_onnx_name])
            )

            for prefix in possible_prefixes:
                ctx_file_name = f"{prefix}_ctx.onnx"
                ctx_file_path = os.path.join(norm_cache_dir, ctx_file_name)

                if not (
                    os.path.exists(ctx_file_path) and os.path.isfile(ctx_file_path)
                ):
                    continue

                engine_names = self._extract_engine_names_from_ctx(ctx_file_path)
                if not engine_names:
                    continue

                is_base_fallback = prefix not in (safe_prefix, model_name)
                if is_base_fallback:
                    if not all(
                        self._engine_belongs_to_model(
                            eng, model_name, allow_legacy=base_is_unique
                        )
                        for eng in engine_names
                    ):
                        continue

                # Reject stale engines built with the opposite FP16/FP32 precision
                # so load_model triggers the isolated build probe + progress dialog
                # instead of silently recompiling synchronously on the GUI thread.
                if not all(
                    self._engine_matches_precision(eng, expected_fp16)
                    for eng in engine_names
                ):
                    continue

                matched_engine_dir: str | None = None
                if all(
                    os.path.exists(os.path.join(nested_cache_dir, eng))
                    for eng in engine_names
                ):
                    matched_engine_dir = nested_cache_dir
                elif all(
                    os.path.exists(os.path.join(norm_cache_dir, eng))
                    for eng in engine_names
                ):
                    matched_engine_dir = norm_cache_dir

                if matched_engine_dir is not None:
                    if all(
                        eng.startswith("TensorrtExecutionProvider_")
                        for eng in engine_names
                    ):
                        return "LEGACY", ctx_file_path, matched_engine_dir
                    return "EXPLICIT", ctx_file_path, matched_engine_dir

            return None, None, None  # No valid engine found after checking all prefixes

        except Exception as e:
            print(f"[ERROR] Failed TensorRT cache state check for {model_name}: {e}")
            return None, None, None

    def _find_valid_tensorrt_cache(
        self, model_name: str, onnx_path: str
    ) -> tuple[str | None, str | None]:
        """
        Checks if a valid TensorRT cache (ctx and precision-matching engine files)
        exists for the given model.

        Returns:
            (cache_state, matched_ctx_path) where cache_state is "LEGACY", "EXPLICIT", or None.
        """
        cache_state, matched_ctx_path, _ = self._resolve_valid_tensorrt_cache(
            model_name, onnx_path
        )
        return cache_state, matched_ctx_path

    def _check_tensorrt_cache_state(
        self, model_name: str, onnx_path: str
    ) -> str | None:
        """
        Checks if a valid TensorRT cache (ctx and engine file) exists for the given model.

        Returns:
            "LEGACY": if a valid legacy cache (generic TensorrtExecutionProvider_ naming) is found.
            "EXPLICIT": if a valid explicit cache (custom model_name prefix) is found.
            None: if no valid cache is found.
        """
        cache_state, _ = self._find_valid_tensorrt_cache(model_name, onnx_path)
        return cache_state

    def _clean_tensorrt_cache(
        self, onnx_path: str, trt_options: Dict[str, Any]
    ) -> None:
        """
        Cleans up potentially corrupted TensorRT cache files for a specific model.
        Safely handles both legacy (generic ORT naming) and explicit prefixed caches
        without deleting sibling models' caches that share a base ONNX filename.

        Args:
            onnx_path (str): The local path to the ONNX model.
            trt_options (Dict[str, Any]): The TensorRT options dictionary.
        """
        raw_cache_dir = trt_options.get("trt_engine_cache_path", "tensorrt-engines")
        explicit_ctx = trt_options.get("trt_ep_context_file_path")
        if (
            isinstance(explicit_ctx, str)
            and explicit_ctx.lower().endswith(".onnx")
            and os.path.isabs(explicit_ctx)
            and not os.path.isabs(raw_cache_dir)
        ):
            cache_dir = os.path.normpath(os.path.dirname(explicit_ctx))
        else:
            cache_dir = os.path.normpath(raw_cache_dir)
        base_onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]
        target_prefix = trt_options.get("trt_engine_cache_prefix")
        base_is_unique = self._is_base_onnx_name_unique(base_onnx_name)
        engine_subdirectory_name = os.path.basename(cache_dir)

        candidate_ctx_paths: list[tuple[str, bool]] = []
        if isinstance(explicit_ctx, str) and explicit_ctx.lower().endswith(".onnx"):
            candidate_ctx_paths.append((explicit_ctx, False))
        if target_prefix:
            candidate_ctx_paths.append(
                (os.path.join(cache_dir, f"{target_prefix}_ctx.onnx"), False)
            )
        candidate_ctx_paths.append(
            (
                os.path.join(cache_dir, f"{base_onnx_name}_ctx.onnx"),
                base_onnx_name != target_prefix,
            )
        )

        # Deduplicate while preserving order
        seen_ctx: set[str] = set()
        deduped_ctx: list[tuple[str, bool]] = []
        for path, is_shared_candidate in candidate_ctx_paths:
            norm = os.path.normcase(os.path.normpath(path))
            if norm not in seen_ctx:
                seen_ctx.add(norm)
                deduped_ctx.append((path, is_shared_candidate))

        engine_file_paths_to_check: list[str] = []

        # 1. Read context files to extract referenced engine paths and delete only our own
        for ctx_file_path, is_base_fallback in deduped_ctx:
            if not (os.path.exists(ctx_file_path) and os.path.isfile(ctx_file_path)):
                continue

            engine_names: list[str] = []
            try:
                engine_names = self._extract_engine_names_from_ctx(ctx_file_path)
            except Exception as e:
                print(
                    f"[WARN] Could not read context file {ctx_file_path} to find engine name: {e}"
                )

            if is_base_fallback and target_prefix:
                # Never delete a sibling model's ctx or engine files
                if engine_names and not all(
                    self._engine_belongs_to_model(
                        eng, target_prefix, allow_legacy=base_is_unique
                    )
                    for eng in engine_names
                ):
                    continue
                if not engine_names and not base_is_unique:
                    continue

            for engine_name in engine_names:
                if target_prefix and not self._engine_belongs_to_model(
                    engine_name, target_prefix, allow_legacy=base_is_unique
                ):
                    continue
                engine_file_paths_to_check.extend(
                    [
                        os.path.join(cache_dir, engine_name),
                        os.path.join(cache_dir, engine_subdirectory_name, engine_name),
                    ]
                )

            # 2. Delete context file safely
            try:
                os.remove(ctx_file_path)
                print(f"[INFO] Deleted TensorRT context file: {ctx_file_path}")
            except Exception as e:
                print(
                    f"[WARN] Failed to delete {ctx_file_path} (locked or missing): {e}"
                )

        # 3. Delete referenced engine files
        for engine_path in set(engine_file_paths_to_check):
            if (
                engine_path
                and os.path.exists(engine_path)
                and os.path.isfile(engine_path)
            ):
                try:
                    os.remove(engine_path)
                    print(f"[INFO] Deleted TensorRT engine file: {engine_path}")
                except Exception as e:
                    print(f"[WARN] Failed to delete engine file {engine_path}: {e}")

        # 4. Clean up auxiliary / profile / timing cache files in root and nested cache dir
        aux_prefixes: list[str] = []
        if target_prefix:
            aux_prefixes.append(target_prefix)
        if base_is_unique:
            aux_prefixes.append(base_onnx_name)
        aux_prefixes = list(dict.fromkeys(aux_prefixes))

        # H-21: Exclude filenames that belong to another registered model whose
        # base_onnx_name extends our base_onnx_name via '_' (e.g. "stitching" vs
        # "stitching_eye", "ddcolor" vs "ddcolor_artistic").
        other_base_prefixes: list[str] = []
        if base_is_unique and base_onnx_name:
            models_path_map = getattr(self, "models_path", None) or {}
            for other_path in models_path_map.values():
                if not isinstance(other_path, str):
                    continue
                other_base = os.path.splitext(os.path.basename(other_path))[0]
                if (
                    other_base
                    and other_base != base_onnx_name
                    and other_base.startswith(base_onnx_name + "_")
                ):
                    other_base_prefixes.append(other_base)
            other_base_prefixes = list(dict.fromkeys(other_base_prefixes))

        dirs_to_scan = [
            cache_dir,
            os.path.join(cache_dir, engine_subdirectory_name),
        ]
        for scan_dir in dirs_to_scan:
            if not (os.path.exists(scan_dir) and os.path.isdir(scan_dir)):
                continue
            try:
                for file_name in os.listdir(scan_dir):
                    matches_other_model = any(
                        file_name.startswith(op)
                        and (
                            len(file_name) == len(op)
                            or file_name[len(op)] in ("_", ".", "-")
                        )
                        for op in other_base_prefixes
                    )
                    is_model_specific = (
                        not matches_other_model
                        and any(
                            file_name.startswith(p)
                            and (
                                len(file_name) == len(p)
                                or file_name[len(p)] in ("_", ".", "-")
                            )
                            for p in aux_prefixes
                        )
                        and (
                            file_name.endswith(".profile")
                            or file_name.endswith(".cache")
                            or file_name.endswith(".timing")
                            or file_name.endswith(".engine")
                        )
                    )

                    is_generic_timing = file_name == "timing.cache"

                    is_ort_global_timing = file_name.startswith(
                        "TensorrtExecutionProvider_"
                    ) and (
                        file_name.endswith(".timing") or file_name.endswith(".profile")
                    )

                    if is_model_specific or is_generic_timing or is_ort_global_timing:
                        target_path = os.path.join(scan_dir, file_name)
                        if os.path.isfile(target_path):
                            try:
                                os.remove(target_path)
                                print(
                                    f"[INFO] Deleted TensorRT auxiliary file: {target_path}"
                                )
                            except Exception as e:
                                print(
                                    f"[WARN] Failed to delete auxiliary file {target_path}: {e}"
                                )
            except Exception as e:
                print(f"[WARN] Failed to clean auxiliary files in {scan_dir}: {e}")

    @contextmanager
    def _force_unload_scope(self):
        """Reference-counted force-unload scope safe under concurrent rollbacks/clears."""
        with self.model_lock:
            depth = getattr(self, "_force_unload_depth", 0)
            prev_manual = (
                bool(getattr(self, "force_unload_in_progress", False))
                if depth == 0
                else False
            )
            if depth == 0:
                self._force_unload_prev_manual = prev_manual
            self._force_unload_depth = depth + 1
            self.force_unload_in_progress = True
        try:
            yield
        finally:
            with self.model_lock:
                self._force_unload_depth = max(
                    0, getattr(self, "_force_unload_depth", 1) - 1
                )
                if self._force_unload_depth == 0:
                    self.force_unload_in_progress = bool(
                        getattr(self, "_force_unload_prev_manual", False)
                    )

    def load_model(
        self,
        model_name: str | tuple[str, ...] | list[str],
        session_options: Any = None,
    ) -> Any | None:
        """
        Loads an AI model (ONNX) with thread safety.
        Handles checking for existing TensorRT caches and launching the build probe if needed.
        Recursively delegates compound pipelines (e.g. OSDFace) or sequences to their constituent sub-models.
        """
        # Defensive recursion: unpack sequence collections
        if isinstance(model_name, (tuple, list, set, frozenset)):
            compound_sessions: Dict[str, Any] = {}
            all_successful: bool = True
            for sub_name in model_name:
                sub_session = self.load_model(sub_name, session_options=session_options)
                if sub_session is None:
                    all_successful = False
                compound_sessions[sub_name] = sub_session
            return compound_sessions if all_successful else None

        canonical_name: str = restorer_model_mapping.get(model_name, model_name)

        # Decompose compound pipelines into atomic ONNX sessions
        if canonical_name in compound_models_mapping:
            compound_sessions = {}
            newly_loaded: list[str] = []
            all_successful = True
            for sub_model_name in compound_models_mapping[canonical_name]:
                with self.model_lock:
                    was_loaded = self.models.get(sub_model_name) is not None
                sub_session = self.load_model(
                    sub_model_name, session_options=session_options
                )
                if sub_session is None:
                    all_successful = False
                    print(
                        f"[WARN] Sub-model '{sub_model_name}' of compound '{canonical_name}' failed to load."
                    )
                    break
                if not was_loaded:
                    newly_loaded.append(sub_model_name)
                compound_sessions[sub_model_name] = sub_session

            if not all_successful:
                if newly_loaded:
                    with self._force_unload_scope():
                        for sub_model_name in newly_loaded:
                            self.unload_model(sub_model_name, force_immediate=True)
                return None

            # Purge non-active restorers once the entire compound pipeline is safely resident
            self.purge_unused_restorers(exclude={canonical_name})

            return compound_sessions

        # Lock-free fast path for already-loaded single models (avoids model_lock contention
        # across worker threads on every frame; unload_model unpublishes via None assignment).
        cached_session = self.models.get(canonical_name)
        if cached_session is not None:
            return cached_session

        # Lazy-init concurrency helpers so __new__-constructed test instances work safely.
        def _ensure_load_sync_attrs():
            if not hasattr(self, "_models_loading") or self._models_loading is None:
                self._models_loading = set()
            if (
                not hasattr(self, "_model_load_events")
                or self._model_load_events is None
            ):
                self._model_load_events = {}
            if not hasattr(self, "_trt_build_gate") or self._trt_build_gate is None:
                self._trt_build_gate = threading.Lock()
            if (
                not hasattr(self, "_gui_loading_models")
                or self._gui_loading_models is None
            ):
                self._gui_loading_models = set()
            if not hasattr(self, "_gui_trt_build_active"):
                self._gui_trt_build_active = False
            if not hasattr(self, "_model_clear_epoch"):
                self._model_clear_epoch = 0
            if (
                not hasattr(self, "_model_unload_epochs")
                or self._model_unload_epochs is None
            ):
                self._model_unload_epochs = {}
            if not hasattr(self, "_force_unload_depth"):
                self._force_unload_depth = 0

        app = QtCore.QCoreApplication.instance()
        on_gui_thread = (
            app is not None and QtCore.QThread.currentThread() == app.thread()
        )

        # --- PHASE A: Fast check & claim under model_lock ---
        my_event: Optional[threading.Event] = None
        onnx_path: Optional[str] = None
        for _claim_attempt in range(2):
            wait_event: Optional[threading.Event] = None
            wait_clear_epoch = 0
            wait_unload_epoch = 0
            with self.model_lock:
                _ensure_load_sync_attrs()
                if self.models.get(canonical_name):
                    return self.models[canonical_name]

                existing_event = self._model_load_events.get(canonical_name)
                if existing_event is not None:
                    if on_gui_thread and canonical_name in self._gui_loading_models:
                        print(
                            f"[INFO] Load already in progress on GUI thread for '{canonical_name}'; skipping re-entrant load request."
                        )
                        return self.models.get(canonical_name)
                    if on_gui_thread and getattr(self, "_gui_trt_build_active", False):
                        print(
                            f"[WARN] Skipping GUI wait on '{canonical_name}' while another GUI TRT build holds the build gate to avoid AB-BA deadlock."
                        )
                        return None
                    wait_event = existing_event
                    wait_clear_epoch = self._model_clear_epoch
                    wait_unload_epoch = self._model_unload_epochs.get(canonical_name, 0)
                elif canonical_name in self._models_loading:
                    print(
                        f"[INFO] Load already in progress for '{canonical_name}'; skipping re-entrant load request."
                    )
                    return self.models.get(canonical_name)
                else:
                    onnx_path = self.models_path.get(canonical_name)
                    if not onnx_path:
                        print(
                            f"[ERROR] Model path for '{canonical_name}' not found in models_data."
                        )
                        return None
                    my_event = threading.Event()
                    self._model_load_events[canonical_name] = my_event
                    self._models_loading.add(canonical_name)
                    if on_gui_thread:
                        self._gui_loading_models.add(canonical_name)
                    providers_snapshot = list(self.providers)
                    trt_ep_options_snapshot = dict(self.trt_ep_options)
                    provider_name_snapshot = getattr(self, "provider_name", None)
                    device_type_snapshot = getattr(self, "device_type", None)
                    gpu_id_snapshot = getattr(self, "gpu_id", 0)
                    trt_sharing_enabled = self.is_trt_context_memory_sharing_enabled()
                    clear_epoch_snapshot = self._model_clear_epoch
                    model_unload_epoch_snapshot = self._model_unload_epochs.get(
                        canonical_name, 0
                    )
                    original_onnx_path = onnx_path

            # If another thread is already loading this model, wait OUTSIDE model_lock.
            if wait_event is not None:
                if on_gui_thread:
                    while not wait_event.is_set():
                        dlg = getattr(self, "_trt_build_dialog", None)
                        if dlg is not None and dlg.isVisible():
                            QtCore.QCoreApplication.processEvents()
                        else:
                            QtCore.QCoreApplication.processEvents(
                                QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                            )
                        wait_event.wait(0.02)
                else:
                    wait_event.wait()
                with self.model_lock:
                    loaded_model = self.models.get(canonical_name)
                    if loaded_model is not None:
                        return loaded_model
                    # If provider/unload epoch advanced while waiting (old-provider load
                    # was discarded as stale), retry claiming once under the new provider.
                    epoch_changed = (
                        self._model_clear_epoch != wait_clear_epoch
                        or self._model_unload_epochs.get(canonical_name, 0)
                        != wait_unload_epoch
                    )
                    if not epoch_changed or _claim_attempt > 0:
                        return None
                continue
            break

        # --- PHASE B: Heavy I/O, TRT probe & session creation OUTSIDE model_lock ---
        model_instance = None
        build_was_triggered = (
            False  # Tracks whether a TRT probe build ran for this load
        )
        build_dialog_shown = (
            False  # MP-05: tracks whether build_dialog_hide still needs emitting
        )
        build_gate_acquired = False
        try:
            if onnx_path is None:
                return None
            is_tensorrt_load = any(
                (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
                for p in providers_snapshot
            )

            # Some models need a shape-inferred graph before the TensorRT EP can
            # build an engine. Only run this preprocessing for TensorRT loads;
            # the original path stays untouched for download/integrity checks.
            if is_tensorrt_load:
                onnx_path = self._ensure_trt_ready_onnx(canonical_name, onnx_path)

            # --- DYNAMIC PRECISION CONFIGURATION (WHITELIST FP16) ---
            model_trt_options = dict(trt_ep_options_snapshot)
            cache_dir = model_trt_options.get(
                "trt_engine_cache_path", "tensorrt-engines"
            )
            norm_cache_dir = os.path.normpath(cache_dir)
            engine_subdirectory_name = (
                os.path.basename(norm_cache_dir) or "tensorrt-engines"
            )
            nested_cache_dir = os.path.join(norm_cache_dir, engine_subdirectory_name)

            def _detect_trt_cache() -> tuple[str | None, str | None, str | None]:
                if "_check_tensorrt_cache_state" in self.__dict__:
                    state = self._check_tensorrt_cache_state(canonical_name, onnx_path)
                    return state, None, None
                return self._resolve_valid_tensorrt_cache(canonical_name, onnx_path)

            # --- DETECT TRT CACHE STATE (single disk pass — N-M14) ---
            if is_tensorrt_load:
                cache_state, matched_ctx_path, matched_engine_dir = _detect_trt_cache()
            else:
                cache_state, matched_ctx_path, matched_engine_dir = None, None, None
            safe_prefix = re.sub(r'[<>:"/\\|?*]', "_", canonical_name)
            model_trt_options["trt_timing_cache_path"] = norm_cache_dir

            def _configure_trt_cache_options(state, eng_dir):
                if state is None:
                    # Brand new build (or rebuild): dump _ctx.onnx into root cache_dir and
                    # pass a relative trt_engine_cache_path so ORT writes .engine/.profile
                    # into the nested subfolder (e.g. tensorrt-engines/tensorrt-engines).
                    model_trt_options["trt_dump_ep_context_model"] = True
                    model_trt_options["trt_engine_cache_prefix"] = canonical_name
                    model_trt_options["trt_ep_context_file_path"] = os.path.join(
                        norm_cache_dir, f"{safe_prefix}_ctx.onnx"
                    )
                    model_trt_options["trt_engine_cache_path"] = (
                        engine_subdirectory_name
                        if os.path.isabs(norm_cache_dir)
                        else norm_cache_dir
                    )
                else:
                    # Valid cache hit: disable ctx dumping and point trt_engine_cache_path
                    # directly at the directory holding the cached .engine/.profile files
                    # (ORT ignores trt_ep_context_file_path when dumping is disabled).
                    model_trt_options["trt_dump_ep_context_model"] = False
                    model_trt_options.pop("trt_ep_context_file_path", None)
                    model_trt_options["trt_engine_cache_path"] = (
                        eng_dir or nested_cache_dir
                    )
                    if state == "LEGACY":
                        print(
                            f"[INFO] Legacy TRT cache detected for {canonical_name}. Bypassing explicit prefix."
                        )
                        # Remove prefix so ONNX Runtime loads generic TensorrtExecutionProvider_ files
                        model_trt_options.pop("trt_engine_cache_prefix", None)
                    else:
                        # For EXPLICIT caches, strictly set custom prefix
                        model_trt_options["trt_engine_cache_prefix"] = canonical_name

            _configure_trt_cache_options(cache_state, matched_engine_dir)

            # Check if the model is explicitly marked as safe for FP16 in models_data.py
            if canonical_name in fp16_safe_models_list:
                model_trt_options["trt_fp16_enable"] = True
                print(f"[INFO] FP16 Acceleration ENABLED for {canonical_name}")
            else:
                model_trt_options["trt_fp16_enable"] = False

            # Hybrid TRT context memory sharing: when enabled, heavy models share one
            # activation buffer while lightweight models keep private contexts.
            # When disabled, all TRT models use private contexts for full multithreaded concurrency.
            if (
                trt_sharing_enabled
                and canonical_name in trt_context_memory_sharing_models
            ):
                model_trt_options["trt_context_memory_sharing_enable"] = True
            else:
                model_trt_options["trt_context_memory_sharing_enable"] = False

            # Reconstruct the providers with model-specific options
            model_providers = []
            for p in providers_snapshot:
                if isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider":
                    model_providers.append(
                        ("TensorrtExecutionProvider", model_trt_options)
                    )
                elif p == "TensorrtExecutionProvider":
                    model_providers.append(
                        ("TensorrtExecutionProvider", model_trt_options)
                    )
                else:
                    model_providers.append(p)

            if onnx_path.lower().endswith(".onnx"):
                # Only run the isolated probe if TensorRT is the target provider
                if is_tensorrt_load:
                    cache_is_valid = cache_state is not None

                    # If no engine config file or cache file exists run the probe
                    if not cache_is_valid:
                        # Serialize TensorRT builds non-reentrantly so two concurrent
                        # builds never clobber _trt_build_dialog / _build_cancel_event.
                        if on_gui_thread:
                            if self._gui_trt_build_active:
                                print(
                                    f"[WARN] Another TensorRT engine build is already active on the GUI thread; skipping re-entrant build for '{canonical_name}'."
                                )
                                return None
                            while not self._trt_build_gate.acquire(blocking=False):
                                # Keep repaint/timer events responsive without allowing
                                # re-entrant user input clicks while waiting on the build gate.
                                QtCore.QCoreApplication.processEvents(
                                    QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                                )
                                time.sleep(0.05)
                            build_gate_acquired = True
                            self._gui_trt_build_active = True
                        else:
                            self._trt_build_gate.acquire()
                            build_gate_acquired = True

                        # Re-check cache after acquiring the build gate (single disk pass)
                        cache_state, matched_ctx_path, matched_engine_dir = (
                            _detect_trt_cache()
                        )
                        if cache_state is not None:
                            _configure_trt_cache_options(
                                cache_state, matched_engine_dir
                            )
                            cache_is_valid = True

                    if not cache_is_valid:
                        print(
                            f"[INFO] TensorRT load detected for {canonical_name}. Running isolated probe..."
                        )
                        # Clean any stale/opposite-precision _ctx.onnx before rebuilding (N-M14)
                        stale_ctx = model_trt_options.get("trt_ep_context_file_path")
                        legacy_base_name = os.path.splitext(
                            os.path.basename(onnx_path)
                        )[0]
                        legacy_stale_ctx = (
                            os.path.join(norm_cache_dir, f"{legacy_base_name}_ctx.onnx")
                            if self._is_base_onnx_name_unique(legacy_base_name)
                            else None
                        )
                        if (stale_ctx and os.path.exists(stale_ctx)) or (
                            legacy_stale_ctx and os.path.exists(legacy_stale_ctx)
                        ):
                            self._clean_tensorrt_cache(onnx_path, model_trt_options)

                        try:
                            if norm_cache_dir:
                                os.makedirs(norm_cache_dir, exist_ok=True)
                            # The trt engine build worker process use this SessionOptions
                            # to use only 1 thread for building engines
                            sess_options_dict = {"intra_op_num_threads": 1}

                            self._trt_build_session_count += 1
                            expected_seconds = (
                                self._build_time_store.expected_seconds(canonical_name)
                                or -1.0
                            )

                            # Clear any stale cancel flag synchronously before emitting
                            # the queued GUI signal so the probe does not immediately abort.
                            self._build_cancel_event.clear()

                            # Ask the GUI thread to show the progress dialog.
                            self.build_dialog_show.emit(
                                "Building TensorRT Cache",
                                "Building TensorRT engine cache for:\n"
                                f"{os.path.basename(onnx_path)}",
                                float(expected_seconds),
                                self._trt_build_session_count,
                            )
                            _qapp_show = QtCore.QCoreApplication.instance()
                            if (
                                _qapp_show is not None
                                and QtCore.QThread.currentThread()
                                == _qapp_show.thread()
                            ):
                                _qapp_show.processEvents()
                            build_was_triggered = True
                            build_dialog_shown = True

                            probe_successful = False
                            last_exit_code = None
                            max_retries = 3

                            for attempt in range(max_retries):
                                print(
                                    f"[INFO] Probe attempt {attempt + 1} of {max_retries} for {canonical_name}..."
                                )
                                if attempt > 0:
                                    self.build_dialog_stage.emit(
                                        f"Retrying the build (attempt {attempt + 1} of {max_retries})..."
                                    )

                                build_started = time.monotonic()
                                # Pass the full providers list (with tuples) so the
                                # probe can reconstruct them with device_id options.
                                # Timeout of 15 minutes recovers from compiler lockups;
                                # the dialog's Cancel button aborts via RuntimeError.
                                exitcode = self._run_build_probe(
                                    onnx_path,
                                    list(model_providers),
                                    model_trt_options,
                                    sess_options_dict,
                                    canonical_name,
                                    timeout_seconds=900,
                                )
                                last_exit_code = exitcode

                                if exitcode == 0:
                                    # Remember how long the build took so the
                                    # dialog can estimate remaining time on
                                    # the next rebuild of this model.
                                    self._build_time_store.record(
                                        canonical_name, time.monotonic() - build_started
                                    )
                                    print(
                                        f"[INFO] Probe successful for {canonical_name}. Cache should be built."
                                    )
                                    probe_successful = True
                                    break  # Exit the retry loop on success
                                else:
                                    print(
                                        f"[WARN] Probe attempt {attempt + 1} failed with exit code {exitcode}."
                                    )

                                    # Wipe corrupted artifacts before attempting the next retry
                                    print(
                                        f"[INFO] Cleaning up potentially corrupted TensorRT cache for {canonical_name}..."
                                    )
                                    self._clean_tensorrt_cache(
                                        onnx_path, model_trt_options
                                    )

                                    if attempt < max_retries - 1:
                                        print("[INFO] Retrying in 2 seconds...")
                                        if on_gui_thread:
                                            backoff_deadline = time.monotonic() + 2.0
                                            cancelled_wait = False
                                            while time.monotonic() < backoff_deadline:
                                                if self._build_cancel_event.is_set():
                                                    cancelled_wait = True
                                                    break
                                                QtCore.QCoreApplication.processEvents()
                                                if self._build_cancel_event.wait(
                                                    timeout=0.05
                                                ):
                                                    cancelled_wait = True
                                                    break
                                        else:
                                            cancelled_wait = (
                                                self._build_cancel_event.wait(
                                                    timeout=2.0
                                                )
                                            )
                                        if cancelled_wait:
                                            print(
                                                f"[INFO] TensorRT build retry cancelled for {canonical_name}."
                                            )
                                            break

                            if not probe_successful:
                                raise RuntimeError(
                                    f"[ERROR] ONNX/TensorRT probe process failed after {max_retries} attempts. Last exit code: {last_exit_code}"
                                )

                        except Exception:
                            print(
                                f"[ERROR] Isolated probe failed for {canonical_name}."
                            )
                            print(
                                "[ERROR] The model will not be loaded. This is likely a fatal TensorRT/CUDA error."
                            )
                            traceback.print_exc()
                            with self.model_lock:
                                if self.models.get(canonical_name) is None:
                                    self.models[canonical_name] = (
                                        None  # Ensure it's marked as not loaded
                                    )
                            return None  # Abort the load

            # Now, proceed with the *actual* load outside model_lock.
            try:
                # MP-01: Double-checked load in case another thread populated it.
                with self.model_lock:
                    if self.models.get(canonical_name):
                        print(
                            f"[INFO] Skipped loading: {canonical_name} is already loaded in memory (post-probe check)."
                        )
                        return self.models.get(canonical_name)

                if session_options is None:
                    session_options = onnxruntime.SessionOptions()

                # Force log_severity_level to 3 (ERROR) for the actual load as well, to suppress non-critical warnings from ONNX Runtime that can clutter the console.
                session_options.log_severity_level = 3
                self._configure_session_options(session_options, model_providers)

                # Issue #387: Keep static model initializers off the shrinkable CUDA
                # BFC arena so enable_memory_arena_shrinkage can reclaim transient VRAM.
                is_cuda_requested = any(
                    (p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider"
                    for p in model_providers
                )
                if is_cuda_requested and hasattr(
                    session_options, "add_session_config_entry"
                ):
                    try:
                        session_options.add_session_config_entry(
                            "session.use_device_allocator_for_initializers", "1"
                        )
                    except Exception:
                        pass

                if build_was_triggered:
                    if self._build_cancel_event.is_set():
                        self._clean_tensorrt_cache(onnx_path, model_trt_options)
                        raise RuntimeError("TensorRT engine build cancelled by user.")
                    post_state, post_ctx_path, post_engine_dir = (
                        self._resolve_valid_tensorrt_cache(canonical_name, onnx_path)
                    )
                    if post_state is not None:
                        matched_ctx_path = post_ctx_path
                        if post_engine_dir:
                            model_trt_options["trt_dump_ep_context_model"] = False
                            model_trt_options.pop("trt_ep_context_file_path", None)
                            model_trt_options["trt_engine_cache_path"] = post_engine_dir
                    self.build_dialog_stage.emit(
                        "Loading the built engine into the app..."
                    )

                # Phase 4A: Direct EPContext (*_ctx.onnx) load on TRT cache hit skips
                # full ONNX graph parsing/partitioning ONLY when the ctx model is a
                # complete single-subgraph match with identical ordered inputs & outputs
                # (partial subgraphs and reordered multi-output graphs load onnx_path
                # directly, which still reuses all cached .engine files via TRT cache).
                # Also skip direct EPContext load when trt_context_memory_sharing_enable
                # is True: ORT's EPContext path creates the TRT execution context without
                # device memory but leaves the shared context buffer null, causing
                # setDeviceMemory(nullptr) / enqueueV3 failures on the first run.
                session_load_path = onnx_path
                if (
                    is_tensorrt_load
                    and not model_trt_options.get("trt_dump_ep_context_model", False)
                    and not model_trt_options.get(
                        "trt_context_memory_sharing_enable", False
                    )
                    and matched_ctx_path
                    and os.path.isfile(matched_ctx_path)
                    and self._is_ep_context_safe_for_direct_load(
                        matched_ctx_path, onnx_path, matched_engine_dir
                    )
                ):
                    session_load_path = matched_ctx_path

                # Phase 4A: Attach a dedicated per-session CUDA stream + async EP mode
                # ONLY for actual in-process CUDA/TRT loads (never for _run_build_probe).
                session_cuda_stream: Any = None
                session_providers: list[Any] = list(model_providers)
                if (
                    device_type_snapshot == "cuda"
                    and (is_tensorrt_load or is_cuda_requested)
                    and torch.cuda.is_available()
                    and hasattr(session_options, "add_session_config_entry")
                ):
                    try:
                        session_cuda_stream = torch.cuda.Stream(device=gpu_id_snapshot)
                        stream_handle_str = str(int(session_cuda_stream.cuda_stream))
                        cloned_providers: list[Any] = []
                        for p in model_providers:
                            if isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider":
                                opts_copy = dict(p[1])
                                opts_copy["user_compute_stream"] = stream_handle_str
                                cloned_providers.append(
                                    ("TensorrtExecutionProvider", opts_copy)
                                )
                            elif isinstance(p, tuple) and p[0] == "CUDAExecutionProvider":
                                opts_copy = dict(p[1])
                                opts_copy["user_compute_stream"] = stream_handle_str
                                opts_copy.setdefault("do_copy_in_default_stream", 0)
                                cloned_providers.append(
                                    ("CUDAExecutionProvider", opts_copy)
                                )
                            elif p == "CUDAExecutionProvider":
                                cloned_providers.append(
                                    (
                                        "CUDAExecutionProvider",
                                        {
                                            "device_id": gpu_id_snapshot,
                                            "user_compute_stream": stream_handle_str,
                                            "do_copy_in_default_stream": 0,
                                        },
                                    )
                                )
                            else:
                                cloned_providers.append(p)
                        try:
                            session_options.add_session_config_entry(
                                "session.disable_synchronize_execution_providers", "1"
                            )
                        except Exception as cfg_err:
                            if "already exists" not in str(cfg_err).lower():
                                raise
                        session_providers = cloned_providers
                    except Exception as stream_err:
                        print(
                            f"[WARN] Could not attach dedicated CUDA stream for {canonical_name}: {stream_err}"
                        )
                        session_cuda_stream = None
                        session_providers = list(model_providers)

                def _create_ort_session() -> tuple[Any, Any]:
                    nonlocal session_cuda_stream
                    try:
                        return (
                            onnxruntime.InferenceSession(
                                session_load_path,
                                sess_options=session_options,
                                providers=session_providers,
                            ),
                            session_cuda_stream,
                        )
                    except Exception as primary_err:
                        if session_load_path != onnx_path:
                            print(
                                f"[WARN] Direct EPContext load failed for {canonical_name} "
                                f"({os.path.basename(session_load_path)}); falling back to original ONNX: {primary_err}"
                            )
                            try:
                                return (
                                    onnxruntime.InferenceSession(
                                        onnx_path,
                                        sess_options=session_options,
                                        providers=session_providers,
                                    ),
                                    session_cuda_stream,
                                )
                            except Exception as onnx_err:
                                primary_err = onnx_err
                        if session_cuda_stream is not None:
                            print(
                                f"[WARN] Dedicated CUDA stream load failed for {canonical_name}; "
                                f"retrying with default ORT synchronization: {primary_err}"
                            )
                            session_cuda_stream = None
                            fallback_opts = onnxruntime.SessionOptions()
                            fallback_opts.log_severity_level = 3
                            self._configure_session_options(
                                fallback_opts, model_providers
                            )
                            if is_cuda_requested and hasattr(
                                fallback_opts, "add_session_config_entry"
                            ):
                                try:
                                    fallback_opts.add_session_config_entry(
                                        "session.use_device_allocator_for_initializers",
                                        "1",
                                    )
                                except Exception:
                                    pass
                            return (
                                onnxruntime.InferenceSession(
                                    onnx_path,
                                    sess_options=fallback_opts,
                                    providers=model_providers,
                                ),
                                None,
                            )
                        raise

                # Deserializing a TensorRT engine cache can take several seconds
                # for large models. When loading on the GUI thread, run the session
                # creation in a worker thread and pump the event loop so Windows
                # never marks the window "Not Responding".
                if (build_was_triggered or is_tensorrt_load) and on_gui_thread:
                    load_outcome: Dict[str, Any] = {}

                    def _load_session_worker() -> None:
                        try:
                            inst, stream_obj = _create_ort_session()
                            load_outcome["instance"] = inst
                            load_outcome["stream"] = stream_obj
                        except BaseException as load_err:
                            load_outcome["error"] = load_err

                    load_thread = threading.Thread(
                        target=_load_session_worker, daemon=True
                    )
                    load_thread.start()
                    while load_thread.is_alive():
                        if build_was_triggered:
                            QtCore.QCoreApplication.processEvents()
                        else:
                            QtCore.QCoreApplication.processEvents(
                                QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                            )
                        time.sleep(0.05)
                    load_thread.join()
                    if "error" in load_outcome:
                        raise load_outcome["error"]
                    model_instance = load_outcome.get("instance")
                    session_cuda_stream = load_outcome.get("stream")
                else:
                    model_instance, session_cuda_stream = _create_ort_session()

                # Hide build dialog BEFORE releasing _trt_build_gate so another thread
                # cannot open a new TrtBuildDialog before this thread hides its own.
                if build_dialog_shown:
                    self.build_dialog_hide.emit()
                    build_dialog_shown = False
                if build_gate_acquired:
                    if on_gui_thread:
                        self._gui_trt_build_active = False
                    self._trt_build_gate.release()
                    build_gate_acquired = False

                # Issue #228 / N-H21: Detect silent GPU->CPU provider fallback while
                # device_type == "cuda". Never cache a CPU session under "cuda" (it
                # crashes every downstream CUDA io_binding call); fail fast and notify.
                if (
                    model_instance is not None
                    and (is_tensorrt_load or is_cuda_requested)
                    and getattr(self, "device_type", None) == "cuda"
                    and hasattr(model_instance, "get_providers")
                ):
                    active_providers = model_instance.get_providers()
                    if active_providers == ["CPUExecutionProvider"]:
                        err_msg = (
                            f"Model '{canonical_name}' fell back to CPUExecutionProvider "
                            f"even though GPU execution ({provider_name_snapshot}) was requested. "
                            "Check that NVIDIA CUDA/TensorRT runtime DLLs and GPU drivers are installed."
                        )
                        print(f"[ERROR] {err_msg}")
                        del model_instance
                        with self.model_lock:
                            if self.models.get(canonical_name) is None:
                                self.models[canonical_name] = None
                        try:
                            sig = getattr(
                                self.main_window, "display_messagebox_signal", None
                            )
                            if sig is not None:
                                sig.emit(
                                    "GPU Provider Fallback Error",
                                    err_msg,
                                    self.main_window,
                                )
                        except Exception:
                            pass
                        return None

                # This ensures the CUDA context is synchronized after a new TRT
                # engine build, before we try to load it.
                needs_lazy_build_mark = False
                if build_was_triggered:
                    if torch.cuda.is_available() and torch.cuda.is_initialized():
                        # Only synchronise current stream on the configured GPU
                        torch.cuda.current_stream(gpu_id_snapshot).synchronize()

                    # Check cache AGAIN.
                    # If the probe succeeded BUT the cache STILL doesn't exist,
                    # it's a "Lazy Build" model.
                    if (
                        self._check_tensorrt_cache_state(canonical_name, onnx_path)
                        is None
                    ):
                        print(
                            f"[INFO] Model {canonical_name} requires a lazy build (engine not found after probe)."
                        )
                        needs_lazy_build_mark = True

                # Extract Inswapper128 emap outside model_lock before Phase C commit
                # so no concurrent caller ever observes self.models["Inswapper128"]
                # populated before self.emap is initialized.
                extracted_emap = None
                if canonical_name == "Inswapper128" and model_instance is not None:
                    graph = onnx.load(original_onnx_path).graph
                    emap_initializer = None
                    for initializer in graph.initializer:
                        if initializer.name == "emap":
                            emap_initializer = initializer
                            break

                    if emap_initializer:
                        extracted_emap = onnx.numpy_helper.to_array(emap_initializer)
                    else:
                        extracted_emap = onnx.numpy_helper.to_array(
                            graph.initializer[-1]
                        )
                    # MP-17: release large ONNX graph object after emap extraction
                    del graph
                    gc.collect()

                # --- PHASE C: Commit under model_lock if provider/settings/epochs did not change ---
                discard_stale_session: Any = None
                discard_stale_stream: Any = None
                discard_stale_is_stale_load = False
                return_existing: Any = None
                with self.model_lock:
                    stale_load = (
                        getattr(self, "provider_name", None) != provider_name_snapshot
                        or getattr(self, "device_type", None) != device_type_snapshot
                        or getattr(self, "gpu_id", 0) != gpu_id_snapshot
                        or self.is_trt_context_memory_sharing_enabled()
                        != trt_sharing_enabled
                        or getattr(self, "_model_clear_epoch", 0)
                        != clear_epoch_snapshot
                        or getattr(self, "_model_unload_epochs", {}).get(
                            canonical_name, 0
                        )
                        != model_unload_epoch_snapshot
                    )
                    if stale_load:
                        print(
                            f"[INFO] Discarding loaded session for '{canonical_name}' because provider/settings changed or memory was cleared mid-load."
                        )
                        discard_stale_session = model_instance
                        discard_stale_stream = session_cuda_stream
                        discard_stale_is_stale_load = True
                        model_instance = None
                        session_cuda_stream = None
                    else:
                        existing_loaded = self.models.get(canonical_name)
                        if existing_loaded is not None:
                            if (
                                model_instance is not None
                                and model_instance is not existing_loaded
                            ):
                                discard_stale_session = model_instance
                                discard_stale_stream = session_cuda_stream
                                model_instance = None
                                session_cuda_stream = None
                            return_existing = existing_loaded
                        else:
                            if needs_lazy_build_mark:
                                self.models_pending_build.add(canonical_name)

                            if is_tensorrt_load and model_trt_options.get(
                                "trt_context_memory_sharing_enable", False
                            ):
                                self.trt_shared_context_sessions.add(id(model_instance))
                                try:
                                    setattr(
                                        model_instance, "_vm_trt_shared_context", True
                                    )
                                except (AttributeError, TypeError):
                                    pass
                            if (
                                session_cuda_stream is not None
                                and model_instance is not None
                            ):
                                streams = getattr(self, "_session_cuda_streams", None)
                                if streams is None:
                                    streams = {}
                                    self._session_cuda_streams = streams
                                streams[id(model_instance)] = session_cuda_stream
                                # Tie stream lifetime to model_instance GC so cudaStreamDestroy
                                # never invalidates an in-flight worker holding a session ref.
                                try:
                                    def _release_stream_on_gc(
                                        _stream=session_cuda_stream,
                                        _gid=gpu_id_snapshot,
                                    ) -> None:
                                        try:
                                            if (
                                                torch.cuda.is_available()
                                                and torch.cuda.is_initialized()
                                            ):
                                                _stream.synchronize()
                                        except Exception:
                                            pass

                                    weakref.finalize(
                                        model_instance, _release_stream_on_gc
                                    )
                                except TypeError:
                                    pass
                            if extracted_emap is not None:
                                self.emap = extracted_emap
                            self.models[canonical_name] = model_instance
                            print(
                                f"[INFO] Loading model: {canonical_name} with provider: {getattr(self, 'provider_name', None)}"
                            )

                if discard_stale_session is not None or discard_stale_is_stale_load:
                    if discard_stale_session is not None:
                        fw_disc = getattr(self.main_window, "function_worker", None)
                        gate_disc = (
                            getattr(fw_disc, "_ort_inference_gate", None)
                            if fw_disc is not None
                            else None
                        )
                        with ExitStack() as disc_stack:
                            if callable(gate_disc):
                                disc_stack.enter_context(gate_disc(exclusive=True))
                            if (
                                discard_stale_stream is not None
                                and torch.cuda.is_available()
                                and torch.cuda.is_initialized()
                            ):
                                torch.cuda.synchronize(gpu_id_snapshot)
                            del discard_stale_session
                            discard_stale_session = None
                            del discard_stale_stream
                            discard_stale_stream = None
                            gc.collect()
                            if (
                                discard_stale_is_stale_load
                                and torch.cuda.is_available()
                                and torch.cuda.is_initialized()
                            ):
                                torch.cuda.empty_cache()
                    if discard_stale_is_stale_load:
                        return None
                    return return_existing

                if return_existing is not None:
                    return return_existing

                # If an atomic restorer was loaded, purge any previously loaded restorers that are no longer active
                if canonical_name in restorer_model_mapping.values():
                    self.purge_unused_restorers(exclude={canonical_name})

                return model_instance

            except Exception:
                print(
                    f"[ERROR] Failed to load model {canonical_name} (even after probe)."
                )
                traceback.print_exc()
                if model_instance is not None:
                    del model_instance
                    gc.collect()
                with self.model_lock:
                    if self.models.get(canonical_name) is None:
                        self.models[canonical_name] = None
                return None

        finally:
            # MP-05: Only emit hide_build_dialog when the dialog is still open.
            if build_dialog_shown:
                self.build_dialog_hide.emit()
            if build_gate_acquired:
                if on_gui_thread:
                    self._gui_trt_build_active = False
                self._trt_build_gate.release()
            with self.model_lock:
                self._models_loading.discard(canonical_name)
                if on_gui_thread:
                    self._gui_loading_models.discard(canonical_name)
                if my_event is not None:
                    if self._model_load_events.get(canonical_name) is my_event:
                        self._model_load_events.pop(canonical_name, None)
                    my_event.set()

    def get_session_cuda_stream(self, session: Any) -> Any:
        """Returns the dedicated torch.cuda.Stream attached to an ORT session, if any."""
        streams = getattr(self, "_session_cuda_streams", None)
        if not streams or session is None:
            return None
        return streams.get(id(session))

    def _configure_session_options(
        self, session_options: Any, provider_list: Any
    ) -> Any:
        """Tunes ORT thread pools and spinning to prevent multi-model CPU oversubscription."""
        provider_names = {
            (p[0] if isinstance(p, (tuple, list)) else p)
            for p in (provider_list or ())
        }
        has_gpu_ep = bool(
            provider_names
            & {
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CoreMLExecutionProvider",
            }
        )
        try:
            session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        except Exception:
            pass
        if has_gpu_ep:
            try:
                session_options.intra_op_num_threads = 1
                session_options.inter_op_num_threads = 1
            except Exception:
                pass
            if hasattr(session_options, "add_session_config_entry"):
                for cfg_key in (
                    "session.intra_op.allow_spinning",
                    "session.inter_op.allow_spinning",
                ):
                    try:
                        session_options.add_session_config_entry(cfg_key, "0")
                    except Exception:
                        pass
        else:
            mw = getattr(self, "main_window", None)
            ctrl = getattr(mw, "control", None) if mw is not None else None
            n_workers = (
                max(1, int(ctrl.get("ThreadsSlider", 1) or 1))
                if isinstance(ctrl, Mapping)
                else 1
            )
            try:
                session_options.intra_op_num_threads = max(
                    1, (os.cpu_count() or 4) // n_workers
                )
                session_options.inter_op_num_threads = 1
            except Exception:
                pass
        return session_options

    def check_and_clear_pending_build(self, model_name: str) -> bool:
        """
        Checks if a model is pending its first-run lazy build.
        If it is, it clears the flag and returns True.
        """
        pending = getattr(self, "models_pending_build", None)
        if not pending or model_name not in pending:
            return False
        with self.model_lock:
            if model_name in self.models_pending_build:
                print(
                    f"[INFO] Model '{model_name}' is triggering its first-run lazy build."
                )
                # MP-08: use discard for atomic, safe removal (no KeyError)
                self.models_pending_build.discard(model_name)
                return True
        return False

    def load_dfm_model(self, dfm_model):
        """Loads a DeepFaceLab model instance without holding model_lock across slow ORT/TRT init."""
        import copy

        evicted_instances = []
        load_event = None
        while True:
            wait_event = None
            with self.model_lock:
                existing = self.dfm_models.get(dfm_model)
                if existing:
                    return existing

                dfm_events = getattr(self, "_dfm_load_events", None)
                if dfm_events is None:
                    dfm_events = {}
                    self._dfm_load_events = dfm_events
                in_flight = dfm_events.get(dfm_model)
                if in_flight is not None:
                    wait_event = in_flight
                else:
                    load_event = threading.Event()
                    dfm_events[dfm_model] = load_event

                    max_models_to_keep = self.main_window.control["MaxDFMModelsSlider"]
                    # Ensure max_models_to_keep > 0 to avoid evicting when set to 0 (unlimited)
                    while (
                        max_models_to_keep > 0
                        and len(self.dfm_models) >= max_models_to_keep
                    ):
                        print("[INFO] Clearing DFM Model (max capacity reached)")
                        model_name, _ = next(iter(self.dfm_models.items()))
                        evicted = self.dfm_models.pop(model_name, None)
                        if evicted is not None:
                            evicted_instances.append(evicted)

                    providers_snapshot = copy.deepcopy(self.providers)
                    device_snapshot = self.device
                    gpu_id_snapshot = getattr(self, "gpu_id", 0)
                    clear_epoch = getattr(self, "_dfm_clear_epoch", 0)
                    unload_epoch = getattr(self, "_dfm_unload_epochs", {}).get(
                        dfm_model, 0
                    )
                    break
            if wait_event is not None:
                wait_event.wait()

        fw = getattr(self.main_window, "function_worker", None)
        gate_fn = getattr(fw, "_ort_inference_gate", None) if fw is not None else None

        def _dispose_dfm_instances(instances):
            if not instances:
                return
            # Lock order: dfm_inference_lock BEFORE _ort_inference_gate(exclusive=True)
            # to match worker inference (frame_worker_pipeline -> dfm_model -> ORT gate).
            with ExitStack() as stack:
                stack.enter_context(self.dfm_inference_lock)
                if callable(gate_fn):
                    stack.enter_context(gate_fn(exclusive=True))
                for inst in instances:
                    sess = getattr(inst, "_sess", None)
                    if (
                        sess is not None
                        and fw is not None
                        and hasattr(fw, "synchronize_and_release_session")
                    ):
                        try:
                            fw.synchronize_and_release_session(id(sess))
                        except Exception:
                            pass
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize(gpu_id_snapshot)
                instances.clear()
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

        self.main_window.model_loading_signal.emit()
        new_dfm = None
        result = None
        discard_instances = []
        try:
            if evicted_instances:
                _dispose_dfm_instances(evicted_instances)

            # --- Isolate TensorRT cache and bypass DFM internal garbage names ---
            dfm_providers = providers_snapshot

            if (
                dfm_providers
                and isinstance(dfm_providers[0], tuple)
                and dfm_providers[0][0] == "TensorrtExecutionProvider"
            ):
                trt_options = dict(dfm_providers[0][1])

                # 1. Clean the filename to create a safe string
                safe_name = re.sub(r"[^A-Za-z0-9_.-]", "", dfm_model)
                if safe_name.lower().endswith(".dfm"):
                    safe_name = safe_name[:-4]

                # 2. Use absolute paths for the dedicated cache directory to avoid OS pathing bugs
                cache_base = os.path.abspath("tensorrt-engines")
                dedicated_cache_dir = os.path.join(
                    cache_base, "dfm_caches", safe_name
                )
                os.makedirs(dedicated_cache_dir, exist_ok=True)

                # 3. Route cache paths (trt_timing_cache_path expects a directory)
                trt_options["trt_engine_cache_path"] = dedicated_cache_dir
                trt_options["trt_timing_cache_path"] = dedicated_cache_dir

                # 4. Override the internal ONNX model name.
                trt_options["trt_engine_cache_prefix"] = safe_name

                # 5. Disable Context dumping for DFM.
                trt_options["trt_dump_ep_context_model"] = False
                if "trt_ep_context_file_path" in trt_options:
                    del trt_options["trt_ep_context_file_path"]

                dfm_providers[0] = ("TensorrtExecutionProvider", trt_options)

            model_path = self.main_window.dfm_model_manager.get_models_data()[dfm_model]
            new_dfm = DFMModel(
                model_path,
                dfm_providers,
                device_snapshot,
                gpu_id_snapshot,
                function_worker=fw,
            )

            with self.model_lock:
                stale = (
                    getattr(self, "_dfm_clear_epoch", 0) != clear_epoch
                    or getattr(self, "_dfm_unload_epochs", {}).get(dfm_model, 0)
                    != unload_epoch
                )
                current = self.dfm_models.get(dfm_model)
                if stale:
                    discard_instances.append(new_dfm)
                    new_dfm = None
                    result = None
                elif current is not None:
                    discard_instances.append(new_dfm)
                    new_dfm = None
                    result = current
                else:
                    self.dfm_models[dfm_model] = new_dfm
                    result = new_dfm
        except Exception:
            print(f"[ERROR] Failed to load DFM model {dfm_model}.")
            traceback.print_exc()
            result = None
        finally:
            # Release local strong ref before disposal so _dispose_dfm_instances actually destroys it.
            if discard_instances:
                new_dfm = None
                try:
                    _dispose_dfm_instances(discard_instances)
                except Exception:
                    pass
            with self.model_lock:
                dfm_events = getattr(self, "_dfm_load_events", None)
                if (
                    isinstance(dfm_events, dict)
                    and dfm_events.get(dfm_model) is load_event
                ):
                    dfm_events.pop(dfm_model, None)
            if load_event is not None:
                load_event.set()
            self.main_window.model_loaded_signal.emit()

        return result

    def delete_models(self):
        """Unloads all ONNX models."""
        with self.model_lock:
            self._model_clear_epoch = getattr(self, "_model_clear_epoch", 0) + 1
            if hasattr(self, "models_pending_build"):
                self.models_pending_build.clear()
            model_names_to_unload = list(self.models.keys())
        for model_name in model_names_to_unload:
            self.unload_model(model_name)
        if not self.force_unload_in_progress:
            control = getattr(self.main_window, "control", None)
            if isinstance(control, Mapping) and control.get(
                "KeepModelsAliveToggle", False
            ):
                return
        self.unload_clip_session(force_immediate=True)

    def delete_models_dfm(self):
        """Unloads all DFM models."""
        with self.model_lock:
            self._dfm_clear_epoch = getattr(self, "_dfm_clear_epoch", 0) + 1
            model_names_to_unload = list(self.dfm_models.keys())
        for model_name in model_names_to_unload:
            self.unload_dfm_model(model_name)

    def unload_dfm_model(self, model_name_to_unload, force_immediate=False):
        """
        Unloads a single DFM model instance from memory.

        Respects the KeepModelsAliveToggle control unless a force-unload is in progress.
        Frees the Python object, runs gc.collect(), and clears the CUDA cache.
        """
        # Check if unloading should be skipped
        if not self.force_unload_in_progress:
            if self.main_window.control.get("KeepModelsAliveToggle", False):
                return  # Skip unloading

        # --- SMART UNLOAD: Intercept if video is playing ---
        if not force_immediate and not self.force_unload_in_progress:
            vp = getattr(self.main_window, "video_processor", None)
            if vp and getattr(vp, "processing", False):
                # Video is playing, get the feeder's current frame and defer
                target_frame = getattr(vp, "current_frame_number", 0) + 1
                with self.model_lock:
                    self.deferred_unloads[model_name_to_unload] = {
                        "type": "dfm",
                        "target_frame": target_frame,
                    }
                print(
                    f"[INFO] Smart Unload: Deferring DFM '{model_name_to_unload}' unload after frame {target_frame}"
                )
                return

        model_instance = None
        gpu_id = getattr(self, "gpu_id", 0)
        with self.model_lock:
            dfm_unload_epochs = getattr(self, "_dfm_unload_epochs", None)
            if dfm_unload_epochs is None:
                dfm_unload_epochs = {}
                self._dfm_unload_epochs = dfm_unload_epochs
            if model_name_to_unload:
                dfm_unload_epochs[model_name_to_unload] = (
                    dfm_unload_epochs.get(model_name_to_unload, 0) + 1
                )
            if (
                model_name_to_unload
                and model_name_to_unload in self.dfm_models
                and self.dfm_models.get(model_name_to_unload) is not None
            ):
                model_instance = self.dfm_models.pop(model_name_to_unload, None)

        if model_instance is not None:
            print(f"[INFO] Unloading DFM model: {model_name_to_unload}")
            fw = getattr(self.main_window, "function_worker", None)
            gate_fn = (
                getattr(fw, "_ort_inference_gate", None) if fw is not None else None
            )
            # Lock order: dfm_inference_lock BEFORE _ort_inference_gate(exclusive=True)
            # to prevent AB-BA deadlock with DFM inference workers.
            with ExitStack() as stack:
                stack.enter_context(self.dfm_inference_lock)
                if callable(gate_fn):
                    stack.enter_context(gate_fn(exclusive=True))
                sess = getattr(model_instance, "_sess", None)
                if (
                    sess is not None
                    and fw is not None
                    and hasattr(fw, "synchronize_and_release_session")
                ):
                    try:
                        fw.synchronize_and_release_session(id(sess))
                    except Exception:
                        pass
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize(gpu_id)
                del model_instance
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

    def unload_model(
        self,
        model_name_to_unload: str | tuple[str, ...] | list[str],
        force_immediate: bool = False,
        expected_session_id: int | None = None,
    ) -> None:
        """
        Unloads a single ONNX model, collection of models, or compound pipeline from memory.
        Canonicalizes UI display names and decomposes compound multi-model architectures.
        """
        # Defensive recursion: unpack sequence collections
        if isinstance(model_name_to_unload, (tuple, list, set, frozenset)):
            for sub_name in model_name_to_unload:
                self.unload_model(sub_name, force_immediate=force_immediate)
            return

        if not self.force_unload_in_progress:
            if self.main_window.control.get("KeepModelsAliveToggle", False):
                return  # Skip unloading

        canonical_name: str = restorer_model_mapping.get(
            model_name_to_unload, model_name_to_unload
        )

        # Decompose compound pipelines into atomic sub-models
        if canonical_name in compound_models_mapping:
            if not force_immediate and not self.force_unload_in_progress:
                vp = getattr(self.main_window, "video_processor", None)
                if vp and getattr(vp, "processing", False):
                    target_frame = getattr(vp, "current_frame_number", 0) + 1
                    with self.model_lock:
                        self.deferred_unloads[canonical_name] = {
                            "type": "onnx",
                            "target_frame": target_frame,
                        }
                    print(
                        f"[INFO] Smart Unload: Deferring compound '{canonical_name}' unload after frame {target_frame}"
                    )
                    return

            for sub_name in compound_models_mapping[canonical_name]:
                self.unload_model(sub_name, force_immediate=force_immediate)
            return

        # Smart Unload: Intercept if video is playing
        if not force_immediate and not self.force_unload_in_progress:
            vp = getattr(self.main_window, "video_processor", None)
            if vp and getattr(vp, "processing", False):
                target_frame = getattr(vp, "current_frame_number", 0) + 1
                with self.model_lock:
                    self.deferred_unloads[canonical_name] = {
                        "type": "onnx",
                        "target_frame": target_frame,
                    }
                print(
                    f"[INFO] Smart Unload: Deferring ONNX '{canonical_name}' unload after frame {target_frame}"
                )
                return

        model_instance = None
        session_id = None
        uses_shared_trt = False
        gpu_id = getattr(self, "gpu_id", 0)
        with self.model_lock:
            unload_epochs = getattr(self, "_model_unload_epochs", None)
            if unload_epochs is None:
                unload_epochs = {}
                self._model_unload_epochs = unload_epochs
            if canonical_name:
                unload_epochs[canonical_name] = unload_epochs.get(canonical_name, 0) + 1
                if hasattr(self, "models_pending_build"):
                    self.models_pending_build.discard(canonical_name)

            if canonical_name and canonical_name in self.models:
                candidate = self.models[canonical_name]
                if (
                    expected_session_id is not None
                    and candidate is not None
                    and id(candidate) != expected_session_id
                ):
                    # A newer session was loaded since this deferred unload was queued.
                    return
                model_instance = candidate
                # MP-06: unpublish first under model_lock so no new caller can grab this session
                self.models[canonical_name] = None
                if model_instance is not None:
                    session_id = id(model_instance)
                    uses_shared_trt = bool(
                        getattr(model_instance, "_vm_trt_shared_context", False)
                        or session_id in self.trt_shared_context_sessions
                    )
                    self.trt_shared_context_sessions.discard(session_id)

        if model_instance is not None:
            print(f"[INFO] Unloading ONNX model: {canonical_name}")
            if canonical_name == "MouthActionDetector":
                try:
                    from app.processors.mouth_action_detector import MouthActionDetector

                    MouthActionDetector.detach_session(model_instance)
                except Exception:
                    pass

            fw = getattr(self.main_window, "function_worker", None)
            gate_fn = (
                getattr(fw, "_ort_inference_gate", None) if fw is not None else None
            )
            # Perform CUDA sync, session teardown, and empty_cache outside model_lock
            # under the exclusive ORT gate so other model_lock callers are not stalled
            # and concurrent TRT/ORT inference is drained before cudaFree/destruction.
            with ExitStack() as stack:
                if callable(gate_fn):
                    stack.enter_context(gate_fn(exclusive=True))
                if fw is not None and hasattr(fw, "synchronize_and_release_session"):
                    fw.synchronize_and_release_session(
                        session_id, uses_shared_trt_context=uses_shared_trt
                    )
                elif fw is not None and hasattr(fw, "release_session_tracking"):
                    fw.release_session_tracking(session_id)
                streams = getattr(self, "_session_cuda_streams", None)
                session_stream = (
                    streams.get(session_id)
                    if (streams is not None and session_id is not None)
                    else None
                )
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize(gpu_id)
                del model_instance
                # Release dedicated CUDA stream ONLY AFTER GPU sync and ORT session destruction.
                if streams is not None and session_id is not None:
                    streams.pop(session_id, None)
                del session_stream
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

    def unload_clip_session(self, force_immediate: bool = False) -> None:
        """Unloads the PyTorch CLIPSeg session (RD64ClipText) safely, supporting Smart Unload."""
        if not self.force_unload_in_progress:
            control = getattr(self.main_window, "control", None)
            if isinstance(control, Mapping) and control.get(
                "KeepModelsAliveToggle", False
            ):
                return

        if not force_immediate and not self.force_unload_in_progress:
            vp = getattr(self.main_window, "video_processor", None)
            if vp and getattr(vp, "processing", False):
                target_frame = getattr(vp, "current_frame_number", 0) + 1
                with self.model_lock:
                    self.deferred_unloads["RD64ClipText"] = {
                        "type": "clip",
                        "target_frame": target_frame,
                    }
                print(
                    f"[INFO] Smart Unload: Deferring CLIP session unload after frame {target_frame}"
                )
                return

        fw = getattr(self.main_window, "function_worker", None)
        face_masks = getattr(fw, "face_masks", None) if fw is not None else None
        clip_lock = getattr(face_masks, "_clip_load_lock", None)
        gate_fn = getattr(fw, "_ort_inference_gate", None) if fw is not None else None

        unloaded = False
        # Acquire clip_lock WITHOUT holding model_lock so CLIP load/inference
        # never stalls unrelated ONNX model_lock callers.
        if clip_lock is not None:
            clip_lock.acquire()
        try:
            if getattr(self, "clip_session", None):
                print("[INFO] Unloading PyTorch CLIP session (RD64ClipText)")
                with ExitStack() as stack:
                    if callable(gate_fn):
                        stack.enter_context(gate_fn(exclusive=True))
                    if torch.cuda.is_available() and torch.cuda.is_initialized():
                        torch.cuda.synchronize(getattr(self, "gpu_id", 0))
                    del self.clip_session
                    self.clip_session = []
                    unloaded = True
        finally:
            if clip_lock is not None:
                clip_lock.release()

        if unloaded:
            safe_empty = (
                getattr(fw, "safe_empty_cuda_cache", None) if fw is not None else None
            )
            if callable(safe_empty):
                safe_empty(run_gc=True)
            else:
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

    def is_trt_context_memory_sharing_enabled(self) -> bool:
        """Returns whether hybrid TensorRT context memory sharing is enabled in settings."""
        control = getattr(self.main_window, "control", None)
        if isinstance(control, Mapping):
            return bool(control.get("TrtContextMemorySharingToggle", False))
        return False

    def has_mismatched_trt_shared_context_models(self, enabled: bool) -> bool:
        """Returns True if any loaded heavy TRT model does not match `enabled`."""
        if self.provider_name not in ("TensorRT", "TensorRT-Engine"):
            return False
        target_shared = bool(enabled)
        with self.model_lock:
            return any(
                (session := self.models.get(name)) is not None
                and bool(
                    getattr(session, "_vm_trt_shared_context", False)
                    or id(session) in self.trt_shared_context_sessions
                )
                != target_shared
                for name in trt_context_memory_sharing_models
            )

    def unload_mismatched_trt_shared_context_models(self, enabled: bool) -> list[str]:
        """Force-unloads loaded heavy TRT models whose context sharing state differs from `enabled`."""
        if self.provider_name not in ("TensorRT", "TensorRT-Engine"):
            return []

        target_shared = bool(enabled)
        with self.model_lock:
            mismatched = [
                name
                for name in trt_context_memory_sharing_models
                if (session := self.models.get(name)) is not None
                and bool(
                    getattr(session, "_vm_trt_shared_context", False)
                    or id(session) in self.trt_shared_context_sessions
                )
                != target_shared
            ]

        if not mismatched:
            return []

        mode_str = "enabled" if target_shared else "disabled"
        print(
            f"[INFO] TensorRT context memory sharing {mode_str}. "
            f"Unloading {len(mismatched)} heavy TensorRT model(s) to apply setting: {', '.join(mismatched)}"
        )

        with self._force_unload_scope():
            for name in mismatched:
                self.unload_model(name, force_immediate=True)

        return mismatched

    def purge_unused_restorers(self, exclude: Optional[set[str]] = None) -> None:
        """
        Scans all loaded face restorer models against current UI state and unloads any that
        are not actively selected in Slot 1 or Slot 2 across any face or global configuration.
        """
        all_restorers = set(restorer_model_mapping.values())
        with self.model_lock:
            for canonical_name in all_restorers:
                if not isinstance(canonical_name, str):
                    continue
                if exclude and canonical_name in exclude:
                    continue

                if canonical_name in compound_models_mapping:
                    is_loaded = any(
                        self.models.get(sub) is not None
                        for sub in compound_models_mapping[canonical_name]
                    )
                else:
                    is_loaded = self.models.get(canonical_name) is not None

                if is_loaded and not self.is_model_active_in_ui(canonical_name):
                    vp = getattr(self.main_window, "video_processor", None)
                    is_playing = bool(vp and getattr(vp, "processing", False))
                    print(
                        f"[INFO] Restorer '{canonical_name}' is no longer active in UI. "
                        f"{'Deferring purge until playback stops.' if is_playing else 'Purging from VRAM.'}"
                    )
                    self.unload_model(canonical_name, force_immediate=not is_playing)

    def is_model_active_in_ui(
        self, model_name: str | tuple[str, ...] | list[str]
    ) -> bool:
        """
        Live Verification JIT: Checks UI state dynamically before a deferred unload or purge.
        Accurately inspects default_parameters, current_widget_parameters, markers,
        per-face parameters, and control dicts.
        """
        from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP

        # Defensive recursion: if a collection of model names is passed, check if any is active
        if isinstance(model_name, (tuple, list, set, frozenset)):
            return any(self.is_model_active_in_ui(m) for m in model_name)

        default_params: Dict[str, Any] = {}
        if hasattr(self.main_window, "default_parameters"):
            dp = getattr(self.main_window, "default_parameters")
            if hasattr(dp, "data") and isinstance(dp.data, dict):
                default_params = dict(dp.data)
            elif isinstance(dp, dict):
                default_params = dict(dp)

        try:
            params = dict(getattr(self.main_window, "parameters", {}))
            ctrl = dict(getattr(self.main_window, "control", {}))
        except Exception:
            params = getattr(self.main_window, "parameters", {})
            ctrl = getattr(self.main_window, "control", {})

        current_widget_params = getattr(
            self.main_window, "current_widget_parameters", None
        )
        markers = getattr(self.main_window, "markers", None)

        control_mappings: list[Any] = []
        if hasattr(ctrl, "get"):
            control_mappings.append(ctrl)

        face_param_mappings: list[Any] = []
        if hasattr(params, "values"):
            has_nested_face_dicts = False
            for face_params in params.values():
                if hasattr(face_params, "get"):
                    face_param_mappings.append(face_params)
                    has_nested_face_dicts = True
            if not has_nested_face_dicts and hasattr(params, "get") and params:
                # Flat parameter dict used by minimal unit-test stubs
                face_param_mappings.append(params)

        if hasattr(current_widget_params, "get") and current_widget_params:
            face_param_mappings.append(current_widget_params)

        if isinstance(markers, Mapping):
            for marker_data in markers.values():
                if not isinstance(marker_data, Mapping):
                    continue
                marker_ctrl = marker_data.get("control")
                if hasattr(marker_ctrl, "get"):
                    control_mappings.append(marker_ctrl)
                marker_params = marker_data.get("parameters")
                if marker_params is not None and hasattr(marker_params, "values"):
                    has_nested_marker_faces = False
                    for face_params in marker_params.values():
                        if hasattr(face_params, "get"):
                            face_param_mappings.append(face_params)
                            has_nested_marker_faces = True
                    if (
                        not has_nested_marker_faces
                        and hasattr(marker_params, "get")
                        and marker_params
                    ):
                        face_param_mappings.append(marker_params)
                elif hasattr(marker_params, "get") and marker_params:
                    face_param_mappings.append(marker_params)

        # Only fall back to default_params when no per-face/widget/marker parameters
        # exist; in the real app default_parameters always holds SwapModelSelection=Inswapper128
        # and each face's ParametersDict already resolves unset keys from default_parameters.
        if not face_param_mappings and default_params:
            face_param_mappings.append(default_params)

        def _is_truthy(val: Any) -> bool:
            if isinstance(val, str):
                return val.lower() in ("true", "1", "yes", "on")
            return bool(val)

        # 0. KVExtractor is a one-shot offline/on-demand extractor, never active per-frame.
        if model_name == "KVExtractor":
            return False

        all_mappings: list[Any] = control_mappings + face_param_mappings

        # 1. SPECIAL CASE: FACE RESTORERS (Canonical & Compound Resolution)
        expected_combo: Optional[str] = None

        if model_name in compound_models_mapping:
            expected_combo = model_name
        else:
            for compound_parent, sub_models in compound_models_mapping.items():
                if model_name in sub_models:
                    expected_combo = compound_parent
                    break

        if expected_combo is None:
            for ui_combo, canonical in restorer_model_mapping.items():
                if canonical == model_name or ui_combo == model_name:
                    expected_combo = ui_combo
                    break

        if expected_combo is not None:

            def is_restorer_requested(p: Any) -> bool:
                if not hasattr(p, "get"):
                    return False

                if (
                    _is_truthy(p.get("FaceDetailerEnableToggle", False))
                    and p.get("FaceDetailerRestorerTypeSelection", "GPEN-1024")
                    == expected_combo
                ):
                    return True

                # Slot 1 Verification: Toggle enabled AND combo selection matches
                if (
                    _is_truthy(p.get("FaceRestorerEnableToggle", False))
                    and p.get("FaceRestorerTypeSelection") == expected_combo
                ):
                    return True

                # Slot 2 Verification: Toggle enabled AND combo selection matches
                if (
                    _is_truthy(p.get("FaceRestorerEnable2Toggle", False))
                    and p.get("FaceRestorerType2Selection") == expected_combo
                ):
                    return True

                return False

            for mapping_obj in all_mappings:
                if is_restorer_requested(mapping_obj):
                    return True

            return False  # No face requested this restorer, we can safely unload it

        # 1b. SELECTION-SWITCHED MODEL FAMILIES (Smart Unload JIT accuracy)
        enhancer_ui_to_canonical = {
            "RealEsrgan-x2-Plus": "RealEsrganx2Plus",
            "RealEsrgan-x4-Plus": "RealEsrganx4Plus",
            "BSRGan-x2": "BSRGANx2",
            "BSRGan-x4": "BSRGANx4",
            "UltraSharp-x4": "UltraSharpx4",
            "UltraMix-x4": "UltraMixx4",
            "RealEsr-General-x4v3": "RealEsrx4v3",
            "DeOldify-Artistic": "DeoldifyArt",
            "DeOldify-Stable": "DeoldifyStable",
            "DeOldify-Video": "DeoldifyVideo",
            "DDColor-Artistic": "DDColorArt",
            "DDColor": "DDcolor",
        }
        if model_name in enhancer_ui_to_canonical.values():
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                if (
                    _is_truthy(m.get("FrameEnhancerEnableToggle", False))
                    and enhancer_ui_to_canonical.get(
                        m.get("FrameEnhancerTypeSelection")
                    )
                    == model_name
                ):
                    return True
            return False

        recast_models = {
            "PerformRecastAppearanceFeatureExtractor",
            "PerformRecastMotionExtractor",
            "PerformRecastWarpingModule",
            "PerformRecastSpadeGenerator",
        }
        if model_name in recast_models:
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                if (
                    _is_truthy(m.get("FaceExpressionEnableBothToggle", False))
                    and m.get("FaceExpressionModeSelection", "Simple") == "Recast"
                ):
                    return True
            return False

        liveportrait_models = {
            "LivePortraitMotionExtractor",
            "LivePortraitAppearanceFeatureExtractor",
            "LivePortraitStitching",
            "LivePortraitStitchingEye",
            "LivePortraitStitchingLip",
            "LivePortraitWarpingSpade",
        }
        if model_name in liveportrait_models:
            lp_direct_toggles = (
                "AutoMouthExpressionEnableToggle",
                "FaceEditorEnableToggle",
            )
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                if any(_is_truthy(m.get(t, False)) for t in lp_direct_toggles):
                    return True
                if (
                    _is_truthy(m.get("FaceExpressionEnableBothToggle", False))
                    and m.get("FaceExpressionModeSelection", "Simple") != "Recast"
                ):
                    return True
            return False

        swapper_ui_to_canonical = {
            "Inswapper128": "Inswapper128",
            "AlphaFace": "AlphaFace",
            "InStyleSwapper256 Version A": "InStyleSwapper256 Version A",
            "InStyleSwapper256 Version B": "InStyleSwapper256 Version B",
            "InStyleSwapper256 Version C": "InStyleSwapper256 Version C",
            "SimSwap512": "SimSwap512",
            "GhostFace-v1": "GhostFacev1",
            "GhostFace-v2": "GhostFacev2",
            "GhostFace-v3": "GhostFacev3",
            "CSCS": "CSCS",
        }
        if model_name in swapper_ui_to_canonical.values():
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                if (
                    swapper_ui_to_canonical.get(m.get("SwapModelSelection"))
                    == model_name
                ):
                    return True
                if (
                    _is_truthy(m.get("SecondarySwapperEnableToggle", False))
                    and swapper_ui_to_canonical.get(
                        m.get("SecondarySwapModelSelection")
                    )
                    == model_name
                ):
                    return True
            return False

        if model_name in getattr(self, "dfm_models", {}) or model_name.lower().endswith(
            ".dfm"
        ):
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                if (
                    m.get("SwapModelSelection") == "DeepFaceLive (DFM)"
                    and m.get("DFMModelSelection") == model_name
                ):
                    return True
            return False

        arcface_models = {
            "Inswapper128ArcFace",
            "SimSwapArcFace",
            "GhostArcFace",
            "CSCSArcFace",
            "CSCSIDArcFace",
        }
        if model_name in arcface_models:
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                rec_sel = m.get("RecognitionModelSelection")
                if rec_sel == model_name:
                    return True
                if model_name == "CSCSIDArcFace" and rec_sel == "CSCSArcFace":
                    return True
                primary_swap = m.get("SwapModelSelection")
                if arcface_mapping_model_dict.get(primary_swap) == model_name:
                    return True
                if model_name == "CSCSIDArcFace" and primary_swap == "CSCS":
                    return True
                if _is_truthy(m.get("SecondarySwapperEnableToggle", False)):
                    sec_swap = m.get("SecondarySwapModelSelection")
                    if arcface_mapping_model_dict.get(sec_swap) == model_name:
                        return True
                    if model_name == "CSCSIDArcFace" and sec_swap == "CSCS":
                        return True
            return False

        detector_ui_to_canonical = {
            "RetinaFace": "RetinaFace",
            "SCRFD": "SCRFD2.5g",
            "Yolov8": "YoloFace8n",
            "Yunet": "YunetN",
            "Yolov11 VR180": "YoloFace11nVR180",
            "Yolov12 VR180": "YoloFace12nVR180",
        }
        if model_name in detector_ui_to_canonical.values():
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                if (
                    detector_ui_to_canonical.get(m.get("DetectorModelSelection"))
                    == model_name
                ):
                    return True
            return False

        landmark_and_companion_models = set(landmark_model_mapping.values()) | {
            "FaceBlendShapes",
            "DEIMv2Wholebody49Head",
            "YawNet",
        }
        if model_name in landmark_and_companion_models:
            lp_203_toggles = (
                "FaceExpressionEnableBothToggle",
                "AutoMouthExpressionEnableToggle",
                "FaceEditorEnableToggle",
            )
            for m in all_mappings:
                if not hasattr(m, "get"):
                    continue
                lm_enabled = _is_truthy(
                    m.get("LandmarkDetectToggle", False)
                ) or _is_truthy(m.get("VR180ModeEnableToggle", False))
                lm_sel = m.get("LandmarkDetectModelSelection")
                if model_name == "FaceBlendShapes":
                    if lm_enabled and lm_sel == "478":
                        return True
                elif model_name == "DEIMv2Wholebody49Head":
                    if (lm_enabled and lm_sel == "hrffa") or (
                        _is_truthy(m.get("LandmarkDetectToggle", False))
                        and _is_truthy(m.get("YawNetEnableToggle", False))
                    ):
                        return True
                elif model_name == "YawNet":
                    if _is_truthy(m.get("LandmarkDetectToggle", False)) and _is_truthy(
                        m.get("YawNetEnableToggle", False)
                    ):
                        return True
                elif model_name == "FaceLandmark203":
                    if (lm_enabled and lm_sel == "203") or any(
                        _is_truthy(m.get(t, False)) for t in lp_203_toggles
                    ):
                        return True
                else:
                    if lm_enabled and landmark_model_mapping.get(lm_sel) == model_name:
                        return True
            return False

        # 2. GENERAL CASE: MODELS TOGGLE MAP
        toggles = MODELS_TOGGLE_MAP.get(model_name)
        if not toggles:
            return True  # Core models without UI toggles are always assumed needed

        for toggle in toggles:
            target_key = toggle.key
            for mapping_obj in all_mappings:
                if hasattr(mapping_obj, "get") and _is_truthy(
                    mapping_obj.get(target_key, False)
                ):
                    return True

        return False

    def check_deferred_unloads(self, current_displayed_frame: int):
        """
        Checks if any pending model unloads have reached their failsafe trigger.
        Includes a Just-In-Time (JIT) UI state verification.
        """
        if not self.deferred_unloads:
            return

        with self.model_lock:
            to_unload = []
            for model_name, data in list(self.deferred_unloads.items()):
                if current_displayed_frame >= data["target_frame"]:
                    to_unload.append((model_name, data["type"]))
            for model_name, _ in to_unload:
                self.deferred_unloads.pop(model_name, None)

        # Execute JIT verification synchronously on the caller (GUI) thread so Qt
        # widget state is never touched off the GUI thread.
        confirmed_unloads: list[tuple[str, str, int | None]] = []
        for model_name, m_type in to_unload:
            # KVExtractor is a one-shot offline/on-demand extractor and is never
            # needed per-frame during playback even while Denoiser is ON.
            if m_type != "kv":
                # --- JIT LIVE CHECK ---
                if self.is_model_active_in_ui(model_name):
                    print(
                        f"[INFO] Smart Unload JIT: Option re-enabled for '{model_name}'. Cancelling unload."
                    )
                    continue  # Safe! We skip the unload.
            expected_sid: int | None = None
            if m_type == "onnx":
                canonical = restorer_model_mapping.get(model_name, model_name)
                if canonical not in compound_models_mapping:
                    cur_sess = getattr(self, "models", {}).get(canonical)
                    if cur_sess is not None:
                        expected_sid = id(cur_sess)
            confirmed_unloads.append((model_name, m_type, expected_sid))

        if not confirmed_unloads:
            return

        def _execute_confirmed_unloads(
            items: list[tuple[str, str, int | None]],
        ) -> None:
            unload_lock = getattr(self, "_deferred_unload_lock", None)
            with unload_lock if unload_lock is not None else ExitStack():
                for model_name, m_type, expected_sid in items:
                    print(
                        f"[INFO] Smart Unload: Trigger reached. Actually releasing '{model_name}'."
                    )
                    if m_type == "onnx":
                        if expected_sid is not None:
                            self.unload_model(
                                model_name,
                                force_immediate=True,
                                expected_session_id=expected_sid,
                            )
                        else:
                            self.unload_model(model_name, force_immediate=True)
                    elif m_type == "dfm":
                        self.unload_dfm_model(model_name, force_immediate=True)
                    elif m_type == "clip":
                        self.unload_clip_session(force_immediate=True)
                    elif m_type == "kv":
                        face_denoiser = self.face_denoiser or getattr(
                            getattr(self.main_window, "function_worker", None),
                            "face_denoiser",
                            None,
                        )
                        if face_denoiser is not None:
                            face_denoiser.unload_kv_extractor(force_immediate=True)

        vp = getattr(self.main_window, "video_processor", None)
        is_actively_processing = bool(
            vp
            and (
                getattr(vp, "processing", False)
                or getattr(vp, "is_processing_segments", False)
            )
        )
        qapp = QtCore.QCoreApplication.instance()
        on_gui_thread = (
            qapp is not None and QtCore.QThread.currentThread() == qapp.thread()
        )
        use_async_unload = (
            is_actively_processing
            and on_gui_thread
            and getattr(vp, "media_pipeline", None) is not None
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        )
        if use_async_unload:
            threading.Thread(
                target=_execute_confirmed_unloads,
                args=(confirmed_unloads,),
                name="DeferredModelUnloadThread",
                daemon=True,
            ).start()
        else:
            _execute_confirmed_unloads(confirmed_unloads)

    def execute_all_deferred_unloads(self):
        """
        Forces the immediate unload of all deferred models.
        Ideal for the 'Stop' function (Smart Stop).
        Includes JIT verification to keep re-enabled models.
        """
        with self.model_lock:
            if not self.deferred_unloads:
                return
            pending_items = [
                (model_name, data["type"])
                for model_name, data in list(self.deferred_unloads.items())
            ]
            self.deferred_unloads.clear()

        print("[INFO] Smart Stop: Executing pending UI unloads...")
        for model_name, m_type in pending_items:
            # KVExtractor is never needed per-frame; always unload when deferred.
            if m_type != "kv":
                # --- LIVE UI VERIFICATION (JIT) ---
                if self.is_model_active_in_ui(model_name):
                    print(
                        f"[INFO] Smart Stop JIT: Option is active for '{model_name}'. Keeping model in VRAM."
                    )
                    continue  # We skip the unload, leaving the model ready for the next run!

            print(f"[INFO] Smart Stop: Releasing '{model_name}'.")
            if m_type == "onnx":
                self.unload_model(model_name, force_immediate=True)
            elif m_type == "dfm":
                self.unload_dfm_model(model_name, force_immediate=True)
            elif m_type == "clip":
                self.unload_clip_session(force_immediate=True)
            elif m_type == "kv":
                face_denoiser = self.face_denoiser or getattr(
                    getattr(self.main_window, "function_worker", None),
                    "face_denoiser",
                    None,
                )
                if face_denoiser is not None:
                    face_denoiser.unload_kv_extractor(force_immediate=True)

    def showModelLoadingProgressBar(self):
        """Shows the model-loading progress dialog in the UI."""
        self.main_window.model_load_dialog.show()

    def hideModelLoadProgressBar(self):
        """Closes the model-loading progress dialog if it is open."""
        if self.main_window.model_load_dialog:
            self.main_window.model_load_dialog.close()

    def set_number_of_threads(self, value):
        """Sets the ONNX thread count. TRT engine reloading is no longer needed here."""
        self.nThreads = value

    def get_gpu_memory(self):
        """
        Returns system-wide GPU memory usage as ``(used_MB, total_MB)``.

        Query order:
        1. In-process NVML (``nvml.dll`` / ``libnvidia-ml.so.1``) — microsecond
           latency, zero subprocess overhead, and reports true system-wide
           physical VRAM usage across all processes (avoiding Windows WDDM
           per-process virtualization inaccuracies in ``torch.cuda.mem_get_info``).
        2. Bounded ``nvidia-smi`` query (``timeout=2``, ``CREATE_NO_WINDOW``)
           using ``memory.total,memory.used`` if NVML is not directly loadable.
        3. ``torch.cuda.mem_get_info(self.gpu_id)`` when CUDA is already
           initialized (e.g. non-NVIDIA / ROCm PyTorch builds), falling back
           to ``torch.cuda.memory_reserved``.

        Returns ``(0, 0)`` when no GPU is detected.
        """
        pci_bus_id = gpu_memory.get_cuda_pci_bus_id(self.gpu_id)

        # 1. In-process NVML (accurate system-wide VRAM, zero subprocess overhead)
        nvml_result = gpu_memory.query_nvml_gpu_memory(
            self.gpu_id, pci_bus_id=pci_bus_id
        )
        if nvml_result is not None:
            return nvml_result

        # 2. Fallback: bounded nvidia-smi query without flashing a console window on Windows
        if (
            not getattr(self, "_nvidia_smi_missing", False)
            and time.monotonic() >= float(getattr(self, "_nvidia_smi_backoff_until", 0.0) or 0.0)
        ):
            try:
                smi_gpu_id = (
                    pci_bus_id
                    or gpu_memory.resolve_cuda_visible_device_token(self.gpu_id)
                    or str(self.gpu_id)
                )
                command = [
                    "nvidia-smi",
                    f"--id={smi_gpu_id}",
                    "--query-gpu=memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ]
                run_kwargs: Dict[str, Any] = {"timeout": 2}
                if os.name == "nt":
                    run_kwargs["creationflags"] = getattr(sp, "CREATE_NO_WINDOW", 0)
                output = sp.check_output(command, **run_kwargs).decode("ascii").strip()
                first_line = output.split("\n")[0]
                parts = first_line.split(",")
                memory_total_val = int(parts[0].strip())
                memory_used = int(parts[1].strip())
                return memory_used, memory_total_val
            except FileNotFoundError:
                self._nvidia_smi_missing = True
            except Exception:
                self._nvidia_smi_backoff_until = time.monotonic() + 30.0

        # 3. Fallback: torch.cuda.mem_get_info (only if CUDA is already initialized)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(self.gpu_id)
                memory_total_val = int(total_bytes) // (1024 * 1024)
                memory_used = int(total_bytes - free_bytes) // (1024 * 1024)
                return memory_used, memory_total_val
            except Exception:
                pass
            try:
                props = torch.cuda.get_device_properties(self.gpu_id)
                memory_total_val = props.total_memory // (1024 * 1024)
                memory_used = torch.cuda.memory_reserved(self.gpu_id) // (1024 * 1024)
                return memory_used, memory_total_val
            except Exception:
                pass

        return 0, 0

    def _default_providers(self) -> list:
        """ONNX Runtime provider list matching this machine's best provider."""
        match platform_support.default_execution_provider():
            case "TensorRT" | "TensorRT-Engine":
                return [
                    ("TensorrtExecutionProvider", self.trt_ep_options),
                    ("CUDAExecutionProvider", dict(self.cuda_ep_options)),
                    ("CPUExecutionProvider"),
                ]
            case "CUDA":
                return [
                    ("CUDAExecutionProvider", dict(self.cuda_ep_options)),
                    ("CPUExecutionProvider"),
                ]
            case "CoreML":
                return [
                    ("CoreMLExecutionProvider", self.coreml_ep_options),
                    ("CPUExecutionProvider"),
                ]
            case _:
                return ["CPUExecutionProvider"]

    def update_provider_configuration(self, provider_name: str) -> str:
        """
        Updates the internal device and provider lists.
        Called exclusively by the FunctionWorker after it safely unloads active models.
        """
        match provider_name:
            case "TensorRT" | "TensorRT-Engine":
                if not TENSORRT_AVAILABLE or trt is None:
                    raise RuntimeError("TensorRT is not installed.")
                providers = [
                    ("TensorrtExecutionProvider", self.trt_ep_options),
                    ("CUDAExecutionProvider", dict(self.cuda_ep_options)),
                    ("CPUExecutionProvider"),
                ]
                new_device = f"cuda:{self.gpu_id}"
                new_device_type = "cuda"
                if (
                    version.parse(trt.__version__) < version.parse("10.2.0")
                    and provider_name == "TensorRT-Engine"
                ):
                    print(
                        "[WARN] TensorRT-Engine provider cannot be used when TensorRT version is lower than 10.2.0."
                    )
                    provider_name = "TensorRT"

            case "CPU":
                providers = ["CPUExecutionProvider"]
                new_device = "cpu"
                new_device_type = "cpu"

            case "CoreML":
                if not platform_support.has_coreml():
                    raise RuntimeError(
                        "CoreML execution provider is not available in this "
                        "onnxruntime build."
                    )
                providers = [
                    ("CoreMLExecutionProvider", self.coreml_ep_options),
                    ("CPUExecutionProvider"),
                ]
                new_device, new_device_type = (
                    platform_support.torch_device_for_provider("CoreML", self.gpu_id)
                )

            case "CUDA":
                # A workspace saved on an NVIDIA machine can carry "CUDA" here.
                # Without this check the device would be set to cuda:N on a host
                # that has no CUDA, and the failure would surface later as an
                # opaque crash on the first tensor allocation.
                if not platform_support.has_cuda():
                    raise RuntimeError(
                        "CUDA execution provider requested but no CUDA device is "
                        "available on this machine."
                    )
                providers = [
                    ("CUDAExecutionProvider", dict(self.cuda_ep_options)),
                    ("CPUExecutionProvider"),
                ]
                new_device = f"cuda:{self.gpu_id}"
                new_device_type = "cuda"

            case _:
                raise ValueError(f"Unknown provider: {provider_name}")

        with self.model_lock:
            self._model_clear_epoch = getattr(self, "_model_clear_epoch", 0) + 1
            if hasattr(self, "models_pending_build"):
                self.models_pending_build.clear()
            self.device = new_device
            self.device_type = new_device_type
            self.providers = providers
            self.provider_name = provider_name
        return self.provider_name
