"""Mouth action detector: ONNX Runtime-based scene-level detector.

Uses a small object detection model to score frames for mouth action activity.
The model returns confidence scores per detected class; this module surfaces
the highest confidence for the action label of interest (label index 1 in the
bundled labels file).

Designed for real-time use: a single shared ONNX Runtime session is reused
across frames; a threading.Lock serialises inference so the object is safe to
call from multiple FrameWorker threads.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MODEL_DIR = os.path.join(_PROJECT_ROOT, "model_assets", "mouth_action_detector")
_MODEL_PATH = os.path.join(_MODEL_DIR, "model.onnx")

# Label index for the mouth action class of interest ("oral" in the source labels)
_TRIGGER_LABEL_INDEX: int = 1

# Detection input size expected by the model (width, height)
_DETECTION_INPUT_SIZE: tuple[int, int] = (320, 320)


class MouthActionDetector:
    """Singleton wrapper around the ONNX mouth-action detection model.

    Usage::

        detector = MouthActionDetector.get()
        if detector.available:
            confidence = detector.score(frame_chw_uint8_np)

    ``score()`` returns a float in [0.0, 1.0] representing the highest
    detection confidence for the trigger label on the given frame, or 0.0
    when the model is unavailable or no matching detections are found.
    """

    _instance: Optional["MouthActionDetector"] = None
    _class_lock = threading.Lock()
    _unload_epoch: int = 0

    # ------------------------------------------------------------------
    def __init__(self) -> None:
        self._session: Optional[Any] = None
        self._input_name: Optional[str] = None
        self._boxes_name: Optional[str] = None
        self._scores_name: Optional[str] = None
        self._classes_name: Optional[str] = None
        self._infer_lock = threading.Lock()
        self._load_error: Optional[str] = None
        self._shrink_pending: bool = False
        self._shrink_gpu_id: int = 0
        self._models_processor: Optional[Any] = None
        self._managed_by_mp: bool = False

    # ------------------------------------------------------------------
    @classmethod
    def get(cls, models_processor: Any = None) -> "MouthActionDetector":
        """Return the shared singleton, creating and loading it on first call.

        Failed loads are NOT permanently cached so subsequent calls can retry
        after a model download or provider change.
        """
        inst = cls._instance
        if inst is not None and inst.available:
            return inst
        with cls._class_lock:
            inst = cls._instance
            if inst is not None and inst.available:
                return inst
            epoch_snapshot = cls._unload_epoch

        # Never hold _class_lock across _lazy_load() -> models_processor.load_model(),
        # which pumps QCoreApplication.processEvents() on the GUI thread (N-H19).
        new_inst = cls()
        new_inst._lazy_load(models_processor=models_processor)

        stale_managed_unload = False
        with cls._class_lock:
            inst = cls._instance
            if inst is not None and inst.available:
                return inst
            if new_inst.available and cls._unload_epoch == epoch_snapshot:
                cls._instance = new_inst
                return new_inst
            if new_inst.available and cls._unload_epoch != epoch_snapshot:
                # An unload happened concurrently while loading; discard stale wrapper.
                new_inst._session = None
                stale_managed_unload = bool(
                    new_inst._managed_by_mp and models_processor is not None
                )
        if stale_managed_unload and models_processor is not None:
            try:
                models_processor.unload_model(
                    "MouthActionDetector", force_immediate=True
                )
            except Exception:
                pass
        return new_inst

    # ------------------------------------------------------------------
    @staticmethod
    def _providers(gpu_id: int = 0) -> list[Any]:
        """Return the best available ONNX Runtime provider list."""
        try:
            import onnxruntime as ort
        except ImportError:
            return []

        available = set(ort.get_available_providers())
        requested = os.environ.get("VISOMASTER_MOUTH_ACTION_PROVIDER", "").strip()

        cuda_provider: Any = (
            "CUDAExecutionProvider",
            {
                "device_id": int(gpu_id),
                "arena_extend_strategy": "kSameAsRequested",
            },
        )

        def _fallbacks() -> list[Any]:
            providers: list[Any] = []
            if "CUDAExecutionProvider" in available:
                providers.append(cuda_provider)
            providers.append("CPUExecutionProvider")
            return providers

        if requested:
            normalized = requested.lower()
            if (
                normalized in {"tensorrt", "trt"}
                and "TensorrtExecutionProvider" in available
            ):
                return ["TensorrtExecutionProvider", *_fallbacks()]
            if normalized == "cuda" and "CUDAExecutionProvider" in available:
                return [cuda_provider, "CPUExecutionProvider"]
            if normalized == "cpu":
                return ["CPUExecutionProvider"]

        try:
            from app.processors.utils import platform_support

            default_provider = platform_support.default_execution_provider()
        except Exception:  # noqa: BLE001
            default_provider = "CPU"

        if (
            default_provider in {"TensorRT", "TensorRT-Engine"}
            and "TensorrtExecutionProvider" in available
        ):
            return ["TensorrtExecutionProvider", *_fallbacks()]
        if default_provider == "CUDA" and "CUDAExecutionProvider" in available:
            return [cuda_provider, "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    # ------------------------------------------------------------------
    def _lazy_load(self, models_processor: Any = None) -> None:
        """Load the ONNX model and open a persistent inference session."""
        if not os.path.isfile(_MODEL_PATH):
            self._load_error = (
                f"Mouth action model not found at {_MODEL_PATH}. Detection disabled."
            )
            logger.warning(self._load_error)
            return

        requested_override = os.environ.get(
            "VISOMASTER_MOUTH_ACTION_PROVIDER", ""
        ).strip()
        session = None
        managed_by_mp = False

        # Prefer routing through ModelsProcessor so provider choice, GPU ID,
        # TensorRT cache, and VRAM tracking stay unified across the app.
        if (
            models_processor is not None
            and not requested_override
            and hasattr(models_processor, "load_model")
            and "MouthActionDetector" in getattr(models_processor, "models_path", {})
        ):
            try:
                session = models_processor.load_model("MouthActionDetector")
                if session is not None:
                    managed_by_mp = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ModelsProcessor failed to load MouthActionDetector (%s); falling back to direct ORT.",
                    exc,
                )
                session = None

        if session is None:
            try:
                import onnxruntime as ort
            except ImportError:
                self._load_error = (
                    "onnxruntime is not installed; mouth action detection disabled."
                )
                logger.warning(self._load_error)
                return

            try:
                session_options = ort.SessionOptions()
                session_options.log_severity_level = 4
                gpu_id = int(getattr(models_processor, "gpu_id", 0) or 0)
                providers = self._providers(gpu_id=gpu_id)
                if not providers:
                    raise RuntimeError("no ONNX Runtime execution providers available")
                has_cuda = any(
                    (p[0] if isinstance(p, (list, tuple)) else p)
                    == "CUDAExecutionProvider"
                    for p in providers
                )
                if has_cuda:
                    try:
                        session_options.add_session_config_entry(
                            "session.use_device_allocator_for_initializers", "1"
                        )
                    except Exception:
                        pass

                session = ort.InferenceSession(
                    _MODEL_PATH,
                    sess_options=session_options,
                    providers=providers,
                )
            except Exception as exc:  # noqa: BLE001
                self._load_error = f"Failed to load mouth action model: {exc}"
                logger.warning(self._load_error)
                return

        try:
            output_names = {output.name for output in session.get_outputs()}
            required_outputs = {
                "detected_boxes:0",
                "detected_scores:0",
                "detected_classes:0",
            }
            missing_outputs = sorted(required_outputs - output_names)
            if missing_outputs:
                raise RuntimeError(
                    f"mouth action ONNX model missing outputs: {missing_outputs}"
                )

            self._session = session
            self._models_processor = models_processor if managed_by_mp else None
            self._managed_by_mp = managed_by_mp
            self._input_name = session.get_inputs()[0].name
            self._boxes_name = "detected_boxes:0"
            self._scores_name = "detected_scores:0"
            self._classes_name = "detected_classes:0"
            logger.info(
                "Mouth action detector loaded from %s with providers %s",
                _MODEL_PATH,
                session.get_providers(),
            )
        except Exception as exc:  # noqa: BLE001
            self._load_error = f"Failed to load mouth action model: {exc}"
            logger.warning(self._load_error)
            if managed_by_mp and models_processor is not None:
                try:
                    models_processor.unload_model("MouthActionDetector")
                except Exception:
                    pass

    @classmethod
    def request_arena_shrink(cls, gpu_id: int = 0) -> None:
        """Marks the active singleton session (if CUDA-only) to shrink its ORT arena on next score()."""
        with cls._class_lock:
            inst = cls._instance
        if inst is not None:
            inst._shrink_gpu_id = int(gpu_id)
            inst._shrink_pending = True

    # ------------------------------------------------------------------
    @classmethod
    def unload(cls) -> None:
        """Release the loaded model and clear the singleton."""
        with cls._class_lock:
            cls._unload_epoch += 1
            inst = cls._instance
            cls._instance = None

        if inst is None:
            return

        mp_to_unload = None
        with inst._infer_lock:
            if inst._managed_by_mp and inst._models_processor is not None:
                mp_to_unload = inst._models_processor
            inst._session = None
            inst._models_processor = None
            inst._managed_by_mp = False
            inst._input_name = None
            inst._boxes_name = None
            inst._scores_name = None
            inst._classes_name = None

        if mp_to_unload is not None:
            try:
                mp_to_unload.unload_model("MouthActionDetector")
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Error unloading MouthActionDetector via ModelsProcessor: %s", exc
                )

        gc.collect()
        logger.info("Mouth action detector unloaded.")

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        """True when the model loaded and the session is ready."""
        return self._session is not None

    @property
    def load_error(self) -> Optional[str]:
        """Human-readable reason why the model is unavailable, or None."""
        return self._load_error

    # ------------------------------------------------------------------
    def score(self, frame_chw_uint8: np.ndarray) -> float:
        """Return the highest detection confidence for the trigger label.

        Args:
            frame_chw_uint8: Frame as a ``(C, H, W)`` uint8 NumPy array (RGB).

        Returns:
            Float in ``[0.0, 1.0]``. Returns ``0.0`` when the model is
            unavailable, inference fails, or no trigger detections are found.
        """
        if not self.available:
            return 0.0

        try:
            import cv2

            # CHW RGB -> HWC BGR -> resize to model input size
            hwc_rgb = np.transpose(frame_chw_uint8, (1, 2, 0))
            hwc_bgr = hwc_rgb[..., ::-1]
            resized = cv2.resize(hwc_bgr, _DETECTION_INPUT_SIZE).astype(np.float32)
            batch = resized[np.newaxis, ...]  # (1, H, W, 3)

            import contextlib

            run_options = None
            with self._infer_lock:
                session = self._session
                input_name = self._input_name
                scores_name = self._scores_name
                classes_name = self._classes_name
                if (
                    session is None
                    or input_name is None
                    or scores_name is None
                    or classes_name is None
                ):
                    return 0.0
                if self._shrink_pending:
                    self._shrink_pending = False
                    try:
                        get_providers = getattr(session, "get_providers", None)
                        active = (
                            set(get_providers() or ())
                            if callable(get_providers)
                            else set()
                        )
                        if (
                            "CUDAExecutionProvider" in active
                            and "TensorrtExecutionProvider" not in active
                        ):
                            import onnxruntime as ort

                            run_options = ort.RunOptions()
                            run_options.add_run_config_entry(
                                "memory.enable_memory_arena_shrinkage",
                                f"gpu:{self._shrink_gpu_id}",
                            )
                    except Exception:
                        run_options = None

            mp = self._models_processor
            fw = (
                getattr(getattr(mp, "main_window", None), "function_worker", None)
                if mp is not None
                else None
            )
            gate_fn = getattr(fw, "_ort_inference_gate", None)
            trt_lock = getattr(fw, "_trt_shared_context_lock", None)
            uses_shared_trt = bool(
                getattr(session, "_vm_trt_shared_context", False)
                or (
                    mp is not None
                    and id(session) in getattr(mp, "trt_shared_context_sessions", ())
                )
            )
            with contextlib.ExitStack() as stack:
                if callable(gate_fn):
                    stack.enter_context(gate_fn(exclusive=(run_options is not None)))
                if uses_shared_trt and trt_lock is not None:
                    stack.enter_context(trt_lock)
                stack.enter_context(self._infer_lock)
                if self._session is not session:
                    return 0.0
                if run_options is not None:
                    scores, classes = session.run(
                        [scores_name, classes_name],
                        {input_name: batch},
                        run_options=run_options,
                    )
                else:
                    scores, classes = session.run(
                        [scores_name, classes_name],
                        {input_name: batch},
                    )

        except Exception as exc:  # noqa: BLE001
            logger.debug("Mouth action inference error: %s", exc)
            return 0.0

        best: float = 0.0
        for s, c in zip(np.ravel(scores), np.ravel(classes)):
            if int(c) == _TRIGGER_LABEL_INDEX:
                best = max(best, float(s))
        return best
