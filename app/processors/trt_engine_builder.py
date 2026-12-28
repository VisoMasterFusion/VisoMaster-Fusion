"""Headless TensorRT engine builder using a simulated two-face swap pipeline.

Static-shape ONNX models compile their TensorRT engine immediately inside
``ModelsProcessor.load_model()`` via the isolated subprocess probe
(``onnx_probe_runner.py``). Dynamic-shape ("lazy build") models, however, only
compile their TensorRT engine and optimization profile (``.profile``) on their
first actual forward pass at runtime.

``TrtEngineBuilder`` solves both cases cleanly without modifying the user's
live workspace UI:
1. Loads two bundled synthetic portrait images (``source_face.png`` and
   ``target_face.png``) into GPU/device tensors.
2. Iterates through the selected models in pipeline order (Detectors ->
   ArcFace -> Swappers -> Landmarks/Pose -> Restorers -> Masking/Matting ->
   Expressions -> Denoiser -> Upscalers -> Colorizers -> Texture/Re-aging).
3. Loads each model (triggering eager TensorRT builds in the target precision
   folder ``engine-fp16/``, ``engine-bf16/``, or ``engine-fp32/``), then runs one
   real simulated inference pass when a lazy build is pending (or to populate
   real face crops and embeddings for downstream models).
4. Immediately force-unloads each model and empties the CUDA cache before
   starting the next build so VRAM never accumulates across large queues.
"""

from __future__ import annotations

import gc
import os
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

from app.helpers.miscellaneous import resolve_detector_input_size
from app.helpers.trt_precision_preferences import (
    DEFAULT_TRT_OPT_LEVEL,
    PRECISION_FP16,
)
from app.processors.models_data import (
    detection_model_mapping,
    landmark_model_mapping,
    tensorrt_shape_infer_models,
)
from app.processors.trt_model_catalog import (
    get_ordered_build_plan,
    is_model_asset_present,
)
from app.processors.utils import faceutil, grouped_launch

if TYPE_CHECKING:
    from app.processors.models_processor import ModelsProcessor
    from app.processors.workers.function_worker import FunctionWorker

# Default locations for the two bundled synthetic portrait PNGs.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SOURCE_FACE_IMAGE_PATH = str(
    _PROJECT_ROOT / "app" / "assets" / "engine_builder" / "source_face.png"
)
DEFAULT_TARGET_FACE_IMAGE_PATH = str(
    _PROJECT_ROOT / "app" / "assets" / "engine_builder" / "target_face.png"
)

# Reverse lookups from canonical model_name -> UI mode string.
_MODEL_TO_DETECTOR_MODE: dict[str, str] = {
    model_name: ui_mode for ui_mode, model_name in detection_model_mapping.items()
}
_MODEL_TO_LANDMARK_MODE: dict[str, str] = {
    model_name: ui_mode for ui_mode, model_name in landmark_model_mapping.items()
}

# Mapping from FrameEnhancers canonical model_name -> FrameEnhancerTypeSelection value.
_MODEL_TO_ENHANCER_SELECTION: dict[str, str] = {
    "RealEsrganx2Plus": "RealEsrgan-x2-Plus",
    "RealEsrganx4Plus": "RealEsrgan-x4-Plus",
    "RealEsrx4v3": "RealEsr-General-x4v3",
    "BSRGANx2": "BSRGan-x2",
    "BSRGANx4": "BSRGan-x4",
    "UltraSharpx4": "UltraSharp-x4",
    "UltraMixx4": "UltraMix-x4",
    "DeoldifyArt": "DeOldify-Artistic",
    "DeoldifyStable": "DeOldify-Stable",
    "DeoldifyVideo": "DeOldify-Video",
    "DDColorArt": "DDColor-Artistic",
    "DDcolor": "DDColor",
}

# Mapping from Swapper model_name -> its matching ArcFace model_name.
_SWAPPER_TO_ARCFACE: dict[str, str] = {
    "Inswapper128": "Inswapper128ArcFace",
    "AlphaFace": "Inswapper128ArcFace",
    "InStyleSwapper256 Version A": "Inswapper128ArcFace",
    "InStyleSwapper256 Version B": "Inswapper128ArcFace",
    "InStyleSwapper256 Version C": "Inswapper128ArcFace",
    "SimSwap512": "SimSwapArcFace",
    "GhostFacev1": "GhostArcFace",
    "GhostFacev2": "GhostArcFace",
    "GhostFacev3": "GhostArcFace",
    "CSCS": "CSCSArcFace",
}

# Swappers / detectors / ArcFace models that enrich the shared simulated swap
# context so downstream restorers, maskers, and expression models receive real
# aligned faces and embeddings.
_CONTEXT_ENRICHING_MODELS: frozenset[str] = frozenset(
    set(_MODEL_TO_DETECTOR_MODE.keys())
    | set(_SWAPPER_TO_ARCFACE.values())
    | set(_SWAPPER_TO_ARCFACE.keys())
)


@dataclass(frozen=True)
class ModelBuildResult:
    """Outcome summary for a single model in a batch TensorRT engine build."""

    model_name: str
    precision: str
    status: str  # "built" | "skipped" | "failed" | "cancelled" | "missing_onnx"
    elapsed_seconds: float
    used_lazy_warmup: bool
    message: str
    opt_level: int = DEFAULT_TRT_OPT_LEVEL
    failure_diagnosis: str = ""


@dataclass
class SimulatedSwapContext:
    """Shared face tensors and intermediate outputs for one simulated swap run.

    Populated initially from ``source_face.png`` and ``target_face.png`` with
    sensible portrait-centered fallback landmarks/crops, then progressively
    enriched with real detections, ArcFace embeddings, and swapped crops as
    upstream models execute.
    """

    source_img_rgb: torch.Tensor
    target_img_rgb: torch.Tensor
    source_bbox: np.ndarray
    target_bbox: np.ndarray
    source_kps_5: np.ndarray
    target_kps_5: np.ndarray
    source_face_512: torch.Tensor
    target_face_512: torch.Tensor
    swapped_face_512: torch.Tensor
    has_real_source_detection: bool = False
    has_real_target_detection: bool = False
    source_embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    lp_kp_info: Optional[dict[str, torch.Tensor]] = None
    lp_feature_3d: Optional[torch.Tensor] = None
    recast_feature_3d: Optional[torch.Tensor] = None
    recast_kp_source: Optional[torch.Tensor] = None
    recast_kp_driving: Optional[torch.Tensor] = None


def _default_portrait_bbox_and_kps(
    height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return a clean centered fallback bbox and 5-point landmarks for a frontal portrait."""
    bbox = np.array(
        [width * 0.22, height * 0.16, width * 0.78, height * 0.80],
        dtype=np.float32,
    )
    kps_5 = np.array(
        [
            [width * 0.39, height * 0.41],  # left eye
            [width * 0.61, height * 0.41],  # right eye
            [width * 0.50, height * 0.54],  # nose
            [width * 0.41, height * 0.66],  # left mouth corner
            [width * 0.59, height * 0.66],  # right mouth corner
        ],
        dtype=np.float32,
    )
    return bbox, kps_5


def _load_rgb_uint8_tensor(image_path: str, device: str) -> torch.Tensor:
    """Read an image file via OpenCV and return a contiguous CHW uint8 RGB tensor."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Engine builder test portrait not found: {image_path}")
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(
            f"OpenCV failed to decode engine builder portrait: {image_path}"
        )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
    return tensor.to(device=device, dtype=torch.uint8)


def _create_fallback_embedding() -> np.ndarray:
    """Return a deterministic L2-normalized 512-D float32 fallback embedding."""
    rng = np.random.default_rng(42)
    vec = rng.standard_normal(512, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


class TrtEngineBuilder:
    """Builds TensorRT engines for user-selected models via simulated swap inference."""

    def __init__(
        self,
        models_processor: "ModelsProcessor",
        function_worker: "FunctionWorker",
        *,
        source_image_path: str | None = None,
        target_image_path: str | None = None,
    ) -> None:
        self.models_processor = models_processor
        self.function_worker = function_worker
        self.source_image_path = source_image_path or DEFAULT_SOURCE_FACE_IMAGE_PATH
        self.target_image_path = target_image_path or DEFAULT_TARGET_FACE_IMAGE_PATH

    def create_simulated_swap_context(self) -> SimulatedSwapContext:
        """Load source & target portrait PNGs into an initial ``SimulatedSwapContext``."""
        device = self.models_processor.device
        source_img = _load_rgb_uint8_tensor(self.source_image_path, device)
        target_img = _load_rgb_uint8_tensor(self.target_image_path, device)

        src_bbox, src_kps = _default_portrait_bbox_and_kps(
            int(source_img.shape[1]), int(source_img.shape[2])
        )
        tgt_bbox, tgt_kps = _default_portrait_bbox_and_kps(
            int(target_img.shape[1]), int(target_img.shape[2])
        )

        source_face_512 = v2.functional.resize(
            source_img, [512, 512], antialias=True
        ).contiguous()
        target_face_512 = v2.functional.resize(
            target_img, [512, 512], antialias=True
        ).contiguous()

        return SimulatedSwapContext(
            source_img_rgb=source_img,
            target_img_rgb=target_img,
            source_bbox=src_bbox,
            target_bbox=tgt_bbox,
            source_kps_5=src_kps,
            target_kps_5=tgt_kps,
            source_face_512=source_face_512,
            target_face_512=target_face_512,
            swapped_face_512=target_face_512.clone(),
        )

    def _unload_all_resident_models(self) -> None:
        """Force-unload every currently resident model so VRAM starts clean."""
        mp = self.models_processor
        with mp._force_unload_scope():
            mp.delete_models()
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                grouped_launch.wait_for_card(getattr(mp, "gpu_id", 0))
            except Exception:
                pass
            torch.cuda.empty_cache()

    def _unload_single_model_cleanly(self, model_name: str) -> None:
        """Force-unload ``model_name`` (and any helper sessions) to reclaim VRAM."""
        mp = self.models_processor
        with mp._force_unload_scope():
            mp.unload_model(model_name, force_immediate=True)
            if model_name == "MouthActionDetector":
                try:
                    from app.processors.mouth_action_detector import (
                        MouthActionDetector,
                    )

                    MouthActionDetector.unload()
                except Exception:
                    pass
            # Also unload companion models that a sub-processor might have loaded
            # (e.g., Inswapper128ArcFace when running CSCS or FaceBlendShapes for 478).
            if model_name == "FaceLandmark478":
                mp.unload_model("FaceBlendShapes", force_immediate=True)
            elif model_name in ("FaceLandmarkHRFFA", "YawNet"):
                mp.unload_model("DEIMv2Wholebody49Head", force_immediate=True)
            elif model_name == "CSCSArcFace":
                mp.unload_model("CSCSIDArcFace", force_immediate=True)
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                grouped_launch.wait_for_card(getattr(mp, "gpu_id", 0))
            except Exception:
                pass
            torch.cuda.empty_cache()

    def _resolve_onnx_path_for_cache_check(self, model_name: str) -> str | None:
        """Return the effective ONNX path (or ``*.trtshape.onnx`` sidecar if present)."""
        onnx_path = (getattr(self.models_processor, "models_path", None) or {}).get(
            model_name
        )
        if not onnx_path:
            return None
        if model_name in tensorrt_shape_infer_models and onnx_path.lower().endswith(
            ".onnx"
        ):
            sidecar = onnx_path[: -len(".onnx")] + ".trtshape.onnx"
            if os.path.isfile(sidecar):
                return sidecar
        return onnx_path

    def _resolve_cache_state_for_precision(
        self, model_name: str, onnx_path: str | None, target_precision: str
    ) -> str | None:
        """Check whether a valid TensorRT engine cache exists for ``target_precision``.

        Supports both the current ``expected_precision`` keyword (``"fp16"``,
        ``"bf16"``, ``"fp32"``) and legacy ``expected_fp16`` test stubs.
        """
        if not onnx_path:
            return None
        mp = self.models_processor
        try:
            return mp._resolve_valid_tensorrt_cache(
                model_name, onnx_path, expected_precision=target_precision
            )[0]
        except TypeError:
            return mp._resolve_valid_tensorrt_cache(
                model_name,
                onnx_path,
                expected_fp16=(target_precision == PRECISION_FP16),
            )[0]

    def _get_model_opt_level(self, model_name: str) -> int:
        """Return the configured TensorRT builder optimization level (0-5) for ``model_name``."""
        getter = getattr(self.models_processor, "get_model_opt_level", None)
        if callable(getter):
            try:
                return int(getter(model_name))
            except Exception:
                pass
        return DEFAULT_TRT_OPT_LEVEL

    def _get_last_failure_diagnosis(self, model_name: str) -> str:
        """Return the structured probe failure diagnosis recorded by ModelsProcessor, if any."""
        getter = getattr(
            self.models_processor, "get_last_probe_failure_diagnosis", None
        )
        if callable(getter):
            try:
                return str(getter(model_name) or "")
            except Exception:
                pass
        return ""

    def build_models(
        self,
        selected_models: Iterable[str],
        *,
        rebuild_existing: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_model_started: Optional[Callable[[int, int, str, str], None]] = None,
        on_model_stage: Optional[Callable[[str, str], None]] = None,
        on_model_log: Optional[Callable[[str, str], None]] = None,
        on_model_finished: Optional[
            Callable[[int, int, ModelBuildResult], None]
        ] = None,
    ) -> list[ModelBuildResult]:
        """Build TensorRT engines sequentially for ``selected_models``.

        Args:
            selected_models: Canonical model names to build.
            rebuild_existing: When True, deletes existing caches in the target
                precision folder before rebuilding each selected model.
            cancel_event: Optional ``threading.Event`` checked between models and
                forwarded into ``ModelsProcessor`` probe waits.
            on_model_started: Callback ``(index_1based, total, model_name, precision)``.
            on_model_stage: Callback ``(model_name, stage_text)``.
            on_model_log: Callback ``(model_name, log_line)``.
            on_model_finished: Callback ``(index_1based, total, ModelBuildResult)``.

        Returns:
            List of ``ModelBuildResult`` objects in execution order.
        """
        build_queue = get_ordered_build_plan(selected_models)
        total = len(build_queue)
        if total == 0:
            return []

        cancel = cancel_event or threading.Event()
        mp = self.models_processor
        results: list[ModelBuildResult] = []

        # Free currently loaded sessions so TRT tactic autotuning has maximum VRAM.
        self._unload_all_resident_models()

        # Prepare the two-face simulated swap context once for the whole batch.
        swap_context = self.create_simulated_swap_context()

        # Track whether any downstream model still needs to be built so we know
        # whether an already-cached detector/ArcFace/swapper should run briefly
        # to enrich swap_context.
        for idx, model_name in enumerate(build_queue, start=1):
            target_precision = mp.get_model_precision(model_name)
            target_opt_level = self._get_model_opt_level(model_name)

            if cancel.is_set():
                result = ModelBuildResult(
                    model_name=model_name,
                    precision=target_precision,
                    status="cancelled",
                    elapsed_seconds=0.0,
                    used_lazy_warmup=False,
                    message="Build cancelled by user.",
                    opt_level=target_opt_level,
                )
                results.append(result)
                if callable(on_model_finished):
                    on_model_finished(idx, total, result)
                continue

            if callable(on_model_started):
                on_model_started(idx, total, model_name, target_precision)

            started_at = time.monotonic()

            # 1. Verify ONNX asset (+ companion files) exist on disk.
            if not is_model_asset_present(model_name):
                result = ModelBuildResult(
                    model_name=model_name,
                    precision=target_precision,
                    status="missing_onnx",
                    elapsed_seconds=0.0,
                    used_lazy_warmup=False,
                    message="Model ONNX file (or companion data) is not downloaded.",
                    opt_level=target_opt_level,
                )
                results.append(result)
                if callable(on_model_finished):
                    on_model_finished(idx, total, result)
                continue

            # 2. Check existing cache in the target precision folder (or legacy fallback).
            check_path = self._resolve_onnx_path_for_cache_check(model_name)
            existing_state = self._resolve_cache_state_for_precision(
                model_name, check_path, target_precision
            )

            if existing_state is not None and not rebuild_existing:
                result = ModelBuildResult(
                    model_name=model_name,
                    precision=target_precision,
                    status="skipped",
                    elapsed_seconds=time.monotonic() - started_at,
                    used_lazy_warmup=False,
                    message=f"Already cached for {target_precision.upper()}.",
                    opt_level=target_opt_level,
                )
                results.append(result)
                if callable(on_model_finished):
                    on_model_finished(idx, total, result)
                continue

            if rebuild_existing and existing_state is not None:
                if callable(on_model_stage):
                    on_model_stage(
                        model_name,
                        f"Clearing existing {target_precision.upper()} cache for rebuild...",
                    )
                mp.delete_model_engine_cache(model_name, precision=target_precision)

            # 3. Load the model inside a batch_build_session so probe logs & stages
            #    stream straight into the Engine Manager UI without popping up TrtBuildDialog.
            used_lazy_warmup = False
            try:

                def _stage_cb(stage_text: str, _name: str = model_name) -> None:
                    if callable(on_model_stage):
                        on_model_stage(_name, stage_text)

                def _log_cb(log_line: str, _name: str = model_name) -> None:
                    if callable(on_model_log):
                        on_model_log(_name, log_line)

                with mp.batch_build_session(
                    on_log=_log_cb,
                    on_stage=_stage_cb,
                    cancel_event=cancel,
                ):
                    session = mp.load_model(model_name)

                    if cancel.is_set():
                        raise RuntimeError("TensorRT engine build cancelled by user.")

                    if session is None:
                        diagnosis = self._get_last_failure_diagnosis(model_name)
                        if diagnosis:
                            raise RuntimeError(diagnosis)
                        raise RuntimeError(
                            f"ModelsProcessor.load_model('{model_name}') returned None."
                        )

                    # Re-check whether the engine cache exists after the probe.
                    # Dynamic-shape models only compile on their first forward pass!
                    post_check_path = self._resolve_onnx_path_for_cache_check(
                        model_name
                    )
                    post_state = self._resolve_cache_state_for_precision(
                        model_name, post_check_path, target_precision
                    )
                    needs_lazy_warmup = (
                        model_name in getattr(mp, "models_pending_build", set())
                        or post_state is None
                    )
                    should_run_inference = (
                        needs_lazy_warmup or model_name in _CONTEXT_ENRICHING_MODELS
                    )

                    if should_run_inference:
                        used_lazy_warmup = needs_lazy_warmup
                        if needs_lazy_warmup:
                            _stage_cb(
                                f"Finalizing lazy TensorRT engine via simulated inference ({target_precision.upper()})..."
                            )
                        else:
                            _stage_cb(
                                "Running quick simulated swap pass to prepare downstream inputs..."
                            )
                        self._run_simulated_inference_for_model(
                            model_name, swap_context
                        )
                        if torch.cuda.is_available() and torch.cuda.is_initialized():
                            grouped_launch.wait_for_card(getattr(mp, "gpu_id", 0))

                # 4. Verify cache creation & build result.
                final_check_path = self._resolve_onnx_path_for_cache_check(model_name)
                final_state = self._resolve_cache_state_for_precision(
                    model_name, final_check_path, target_precision
                )
                elapsed = time.monotonic() - started_at

                if final_state is not None:
                    detail = (
                        f"Built {target_precision.upper()} engine (opt_level={target_opt_level})"
                        + (
                            " (including lazy first-run warmup)."
                            if used_lazy_warmup
                            else "."
                        )
                    )
                    result = ModelBuildResult(
                        model_name=model_name,
                        precision=target_precision,
                        status="built",
                        elapsed_seconds=elapsed,
                        used_lazy_warmup=used_lazy_warmup,
                        message=detail,
                        opt_level=target_opt_level,
                    )
                else:
                    no_cache_msg = (
                        "Model loaded and ran, but no cached TensorRT engine "
                        "was written (it may have fallen back to CUDA EP)."
                    )
                    result = ModelBuildResult(
                        model_name=model_name,
                        precision=target_precision,
                        status="failed",
                        elapsed_seconds=elapsed,
                        used_lazy_warmup=used_lazy_warmup,
                        message=no_cache_msg,
                        opt_level=target_opt_level,
                        failure_diagnosis=no_cache_msg,
                    )
            except Exception as exc:
                elapsed = time.monotonic() - started_at
                is_cancel = cancel.is_set() or "cancelled" in str(exc).lower()
                if not is_cancel:
                    traceback.print_exc()
                stored_diagnosis = (
                    "" if is_cancel else self._get_last_failure_diagnosis(model_name)
                )
                failure_diagnosis = "" if is_cancel else (stored_diagnosis or str(exc))
                result = ModelBuildResult(
                    model_name=model_name,
                    precision=target_precision,
                    status="cancelled" if is_cancel else "failed",
                    elapsed_seconds=elapsed,
                    used_lazy_warmup=used_lazy_warmup,
                    message=str(exc) if is_cancel else failure_diagnosis,
                    opt_level=target_opt_level,
                    failure_diagnosis=failure_diagnosis,
                )
            finally:
                # Always reclaim VRAM before moving to the next model.
                self._unload_single_model_cleanly(model_name)

            results.append(result)
            if callable(on_model_finished):
                on_model_finished(idx, total, result)

        return results

    # ------------------------------------------------------------------
    # Per-category simulated inference dispatch (exact runtime shapes)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _run_simulated_inference_for_model(
        self, model_name: str, context: SimulatedSwapContext
    ) -> None:
        """Execute one real forward pass for ``model_name`` using ``context``."""
        if model_name in _MODEL_TO_DETECTOR_MODE:
            self._warmup_detector(model_name, context)
        elif model_name in (
            "Inswapper128ArcFace",
            "SimSwapArcFace",
            "GhostArcFace",
            "CSCSArcFace",
            "CSCSIDArcFace",
        ):
            self._warmup_arcface(model_name, context)
        elif model_name in _SWAPPER_TO_ARCFACE:
            self._warmup_swapper(model_name, context)
        elif model_name in _MODEL_TO_LANDMARK_MODE:
            self._warmup_landmark(model_name, context)
        elif model_name == "DEIMv2Wholebody49Head":
            self.function_worker.face_landmark_detectors.detect_head_bboxes_wholebody49(
                context.target_img_rgb
            )
        elif model_name == "YawNet":
            self.function_worker.face_landmark_detectors.estimate_head_yaw_yawnet(
                context.target_img_rgb, context.target_bbox
            )
        elif model_name == "FaceBlendShapes":
            self._warmup_face_blendshapes()
        elif model_name in (
            "GFPGANv1.4",
            "GFPGAN1024",
            "GPENBFR256",
            "GPENBFR512",
            "GPENBFR1024",
            "GPENBFR2048",
            "CodeFormer",
            "VQFRv2",
            "RestoreFormerPlusPlus",
        ):
            self._warmup_standard_restorer(model_name, context)
        elif model_name in (
            "OSDFacePromptEncoder",
            "OSDFaceVAEEncoder",
            "OSDFaceUNet",
            "OSDFaceVAEDecoder",
        ):
            self._warmup_osdface_stage(model_name, context)
        elif model_name in ("Occluder", "XSeg", "FaceParser", "MODNet"):
            self._warmup_mask_or_matting(model_name, context)
        elif model_name.startswith("LivePortrait"):
            self._warmup_liveportrait(model_name, context)
        elif model_name.startswith("PerformRecast"):
            self._warmup_performrecast(model_name, context)
        elif model_name in (
            "RefLDMVAEEncoder",
            "RefLDMVAEDecoder",
            "RefLDM_UNET_EXTERNAL_KV",
        ):
            self._warmup_refldm(model_name, context)
        elif model_name in _MODEL_TO_ENHANCER_SELECTION:
            enhancer_selection = _MODEL_TO_ENHANCER_SELECTION[model_name]
            self.function_worker.frame_enhancers.enhance_core(
                context.target_face_512,
                {
                    "FrameEnhancerTypeSelection": enhancer_selection,
                    "FrameEnhancerBlendSlider": 100,
                },
            )
        elif model_name == "combo_relu3_3_relu3_1":
            mask_128 = torch.ones(
                (1, 128, 128),
                dtype=torch.float32,
                device=self.models_processor.device,
            )
            self.function_worker.face_masks.apply_vgg_mask_simple(
                context.swapped_face_512,
                context.target_face_512,
                mask_128,
                50.0,
                50.0,
            )
        elif model_name == "FaceReaging":
            self.function_worker.face_reaging.apply_reaging(
                context.swapped_face_512, source_age=30, target_age=50
            )
        elif model_name == "MouthActionDetector":
            from app.processors.mouth_action_detector import MouthActionDetector

            MouthActionDetector.get(self.models_processor).score(context.target_img_rgb)
        else:
            raise ValueError(
                f"No simulated warmup handler registered for model '{model_name}'."
            )

    def _warmup_detector(self, model_name: str, context: SimulatedSwapContext) -> None:
        """Run face detector at the configured input size and update swap context."""
        detect_mode = _MODEL_TO_DETECTOR_MODE[model_name]
        control = getattr(
            getattr(self.models_processor, "main_window", None), "control", None
        )
        input_size = resolve_detector_input_size(control, detect_mode)
        bboxes, kpss_5, _ = self.function_worker.face_detectors.run_detect(
            context.target_img_rgb,
            detect_mode=detect_mode,
            max_num=5,
            score=0.4,
            input_size=input_size,
            use_landmark_detection=False,
            bypass_bytetrack=True,
        )
        if (
            not context.has_real_target_detection
            and len(bboxes) > 0
            and len(kpss_5) > 0
        ):
            context.target_bbox = np.asarray(bboxes[0][:4], dtype=np.float32)
            context.target_kps_5 = np.asarray(kpss_5[0], dtype=np.float32)
            context.has_real_target_detection = True
            warped_tgt, _ = faceutil.warp_face_by_face_landmark_5(
                context.target_img_rgb,
                context.target_kps_5,
                image_size=512,
                mode="arcface128",
            )
            context.target_face_512 = warped_tgt.to(
                device=self.models_processor.device, dtype=torch.uint8
            ).contiguous()
            context.swapped_face_512 = context.target_face_512.clone()

        if not context.has_real_source_detection:
            src_bboxes, src_kpss_5, _ = self.function_worker.face_detectors.run_detect(
                context.source_img_rgb,
                detect_mode=detect_mode,
                max_num=5,
                score=0.4,
                input_size=input_size,
                use_landmark_detection=False,
                bypass_bytetrack=True,
            )
            if len(src_bboxes) > 0 and len(src_kpss_5) > 0:
                context.source_bbox = np.asarray(src_bboxes[0][:4], dtype=np.float32)
                context.source_kps_5 = np.asarray(src_kpss_5[0], dtype=np.float32)
                context.has_real_source_detection = True
                warped_src, _ = faceutil.warp_face_by_face_landmark_5(
                    context.source_img_rgb,
                    context.source_kps_5,
                    image_size=512,
                    mode="arcface128",
                )
                context.source_face_512 = warped_src.to(
                    device=self.models_processor.device, dtype=torch.uint8
                ).contiguous()

    def _warmup_arcface(self, model_name: str, context: SimulatedSwapContext) -> None:
        """Run an ArcFace recognition model and cache the source face embedding."""
        mp = self.models_processor
        if model_name == "CSCSIDArcFace":
            session = mp.models.get("CSCSIDArcFace") or mp.load_model("CSCSIDArcFace")
            if session is None:
                return
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            emb_in = (
                torch.from_numpy(_create_fallback_embedding())
                .unsqueeze(0)
                .to(device=mp.device, dtype=torch.float32)
                .contiguous()
            )
            emb_out = torch.empty(
                (1, 512), dtype=torch.float32, device=mp.device
            ).contiguous()
            io_binding = session.io_binding()
            io_binding.bind_input(
                name=input_name,
                device_type=mp.device_type,
                device_id=mp.binding_device_id,
                element_type=np.float32,
                shape=tuple(emb_in.shape),
                buffer_ptr=emb_in.data_ptr(),
            )
            io_binding.bind_output(
                name=output_name,
                device_type=mp.device_type,
                device_id=mp.binding_device_id,
                element_type=np.float32,
                shape=tuple(emb_out.shape),
                buffer_ptr=emb_out.data_ptr(),
            )
            mp.check_and_clear_pending_build("CSCSIDArcFace")
            self.function_worker.run_ort_with_iobinding(session, io_binding)
            return

        embedding, _ = self.function_worker.face_swappers.run_recognize_direct(
            context.source_img_rgb,
            context.source_kps_5,
            similarity_type="Opal",
            arcface_model=model_name,
        )
        if embedding is not None:
            context.source_embeddings[model_name] = np.asarray(
                embedding, dtype=np.float32
            )

    def _warmup_swapper(self, model_name: str, context: SimulatedSwapContext) -> None:
        """Run a face swapper model at its native resolution and update swapped_face_512."""
        mp = self.models_processor
        swappers = self.function_worker.face_swappers
        device = mp.device
        arcface_key = _SWAPPER_TO_ARCFACE[model_name]
        source_embedding = context.source_embeddings.get(arcface_key)
        if source_embedding is None:
            source_embedding = _create_fallback_embedding()

        def _prep_crop(size: int, norm_minus1_1: bool = False) -> torch.Tensor:
            crop = v2.functional.resize(
                context.target_face_512, [size, size], antialias=True
            ).to(dtype=torch.float32)
            if norm_minus1_1:
                crop = (crop / 127.5) - 1.0
            else:
                crop = crop / 255.0
            return crop.unsqueeze(0).contiguous()

        if model_name == "Inswapper128":
            latent_np = swappers.calc_inswapper_latent(source_embedding)
            if latent_np is None or latent_np.size != 512:
                latent_np = source_embedding.reshape(1, -1)
            latent_t = (
                torch.from_numpy(latent_np)
                .to(device=device, dtype=torch.float32)
                .contiguous()
            )
            inp = _prep_crop(128, norm_minus1_1=False)
            out = torch.empty(
                (1, 3, 128, 128), dtype=torch.float32, device=device
            ).contiguous()
            swappers.run_inswapper(inp, latent_t, out)
            swapped_uint8 = (out.squeeze(0).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        elif model_name == "AlphaFace":
            latent_np = swappers.calc_swapper_latent_alphaface(source_embedding)
            if latent_np is None or latent_np.size != 512:
                latent_np = source_embedding.reshape(1, -1)
            latent_t = (
                torch.from_numpy(latent_np)
                .to(device=device, dtype=torch.float32)
                .contiguous()
            )
            inp = _prep_crop(256, norm_minus1_1=True)
            out = torch.empty(
                (1, 3, 256, 256), dtype=torch.float32, device=device
            ).contiguous()
            swappers.run_swapper_alphaface(inp, latent_t, out)
            swapped_uint8 = ((out.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5).to(
                torch.uint8
            )
        elif model_name.startswith("InStyleSwapper256 Version "):
            version_letter = model_name.rsplit(" ", 1)[-1]
            latent_np = swappers.calc_swapper_latent_iss(
                source_embedding, version=version_letter
            )
            if latent_np is None or latent_np.size != 512:
                latent_np = source_embedding.reshape(1, -1)
            latent_t = (
                torch.from_numpy(latent_np)
                .to(device=device, dtype=torch.float32)
                .contiguous()
            )
            inp = _prep_crop(256, norm_minus1_1=False)
            out = torch.empty(
                (1, 3, 256, 256), dtype=torch.float32, device=device
            ).contiguous()
            swappers.run_iss_swapper(inp, latent_t, out, version=version_letter)
            swapped_uint8 = (out.squeeze(0).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        elif model_name == "SimSwap512":
            latent_np = swappers.calc_swapper_latent_simswap512(source_embedding)
            latent_t = (
                torch.from_numpy(latent_np)
                .to(device=device, dtype=torch.float32)
                .contiguous()
            )
            inp = _prep_crop(512, norm_minus1_1=False)
            out = torch.empty(
                (1, 3, 512, 512), dtype=torch.float32, device=device
            ).contiguous()
            swappers.run_swapper_simswap512(inp, latent_t, out)
            swapped_uint8 = (out.squeeze(0).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        elif model_name in ("GhostFacev1", "GhostFacev2", "GhostFacev3"):
            # FaceSwappers.run_swapper_ghostface expects hyphenated UI names ("GhostFace-v1/v2/v3").
            ghost_ui_name = {
                "GhostFacev1": "GhostFace-v1",
                "GhostFacev2": "GhostFace-v2",
                "GhostFacev3": "GhostFace-v3",
            }[model_name]
            latent_np = swappers.calc_swapper_latent_ghost(source_embedding)
            latent_t = (
                torch.from_numpy(latent_np)
                .to(device=device, dtype=torch.float32)
                .contiguous()
            )
            inp = _prep_crop(256, norm_minus1_1=True)
            out = torch.empty(
                (1, 3, 256, 256), dtype=torch.float32, device=device
            ).contiguous()
            swappers.run_swapper_ghostface(
                inp, latent_t, out, swapper_model=ghost_ui_name
            )
            swapped_uint8 = ((out.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5).to(
                torch.uint8
            )
        elif model_name == "CSCS":
            latent_np = swappers.calc_swapper_latent_cscs(source_embedding)
            latent_t = (
                torch.from_numpy(latent_np)
                .to(device=device, dtype=torch.float32)
                .contiguous()
            )
            inp = _prep_crop(256, norm_minus1_1=True)
            out = torch.empty(
                (1, 3, 256, 256), dtype=torch.float32, device=device
            ).contiguous()
            swappers.run_swapper_cscs(inp, latent_t, out)
            swapped_uint8 = ((out.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5).to(
                torch.uint8
            )
        else:
            return

        context.swapped_face_512 = v2.functional.resize(
            swapped_uint8, [512, 512], antialias=True
        ).contiguous()

    def _warmup_landmark(self, model_name: str, context: SimulatedSwapContext) -> None:
        """Run a facial landmark detector on the target portrait."""
        landmark_mode = _MODEL_TO_LANDMARK_MODE[model_name]
        self.function_worker.face_landmark_detectors.run_detect_landmark(
            context.target_img_rgb,
            context.target_bbox,
            context.target_kps_5,
            detect_mode=landmark_mode,
            score=0.5,
            from_points=False,
        )

    def _warmup_face_blendshapes(self) -> None:
        """Run FaceBlendShapes directly with its runtime (1, 146, 2) float32 shape."""
        mp = self.models_processor
        session = mp.models.get("FaceBlendShapes") or mp.load_model("FaceBlendShapes")
        if session is None:
            return
        inp = torch.zeros(
            (1, 146, 2), dtype=torch.float32, device=mp.device
        ).contiguous()
        out = torch.empty((1, 52), dtype=torch.float32, device=mp.device).contiguous()
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        io_binding = session.io_binding()
        io_binding.bind_input(
            name=input_name,
            device_type=mp.device_type,
            device_id=mp.binding_device_id,
            element_type=np.float32,
            shape=tuple(inp.shape),
            buffer_ptr=inp.data_ptr(),
        )
        io_binding.bind_output(
            name=output_name,
            device_type=mp.device_type,
            device_id=mp.binding_device_id,
            element_type=np.float32,
            shape=tuple(out.shape),
            buffer_ptr=out.data_ptr(),
        )
        mp.check_and_clear_pending_build("FaceBlendShapes")
        self.function_worker.run_ort_with_iobinding(session, io_binding)

    def _warmup_standard_restorer(
        self, model_name: str, context: SimulatedSwapContext
    ) -> None:
        """Run a single-network face restorer at its native square resolution."""
        device = self.models_processor.device
        restorers = self.function_worker.face_restorers

        # Map each restorer to (input_resolution, output_resolution).
        # GFPGAN1024 takes a 512x512 face crop and outputs a 1024x1024 restored face.
        resolution_map: dict[str, tuple[int, int]] = {
            "GFPGANv1.4": (512, 512),
            "GFPGAN1024": (512, 1024),
            "GPENBFR256": (256, 256),
            "GPENBFR512": (512, 512),
            "GPENBFR1024": (1024, 1024),
            "GPENBFR2048": (2048, 2048),
            "CodeFormer": (512, 512),
            "VQFRv2": (512, 512),
            "RestoreFormerPlusPlus": (512, 512),
        }
        input_res, output_res = resolution_map[model_name]
        crop = (
            v2.functional.resize(
                context.swapped_face_512, [input_res, input_res], antialias=True
            )
            .to(dtype=torch.float32)
            .div(127.5)
            .sub(1.0)
            .unsqueeze(0)
            .contiguous()
        )
        out = torch.empty(
            (1, 3, output_res, output_res), dtype=torch.float32, device=device
        ).contiguous()

        if model_name == "GFPGANv1.4":
            restorers.run_GFPGAN(crop, out)
        elif model_name == "GFPGAN1024":
            restorers.run_GFPGAN1024(crop, out)
        elif model_name == "GPENBFR256":
            restorers.run_GPEN_256(crop, out)
        elif model_name == "GPENBFR512":
            restorers.run_GPEN_512(crop, out)
        elif model_name == "GPENBFR1024":
            restorers.run_GPEN_1024(crop, out)
        elif model_name == "GPENBFR2048":
            restorers.run_GPEN_2048(crop, out)
        elif model_name == "CodeFormer":
            restorers.run_codeformer(crop, out, fidelity_weight_value=0.5)
        elif model_name == "VQFRv2":
            restorers.run_VQFR_v2(crop, out, fidelity_ratio_value=0.5)
        elif model_name == "RestoreFormerPlusPlus":
            restorers.run_RestoreFormerPlusPlus(crop, out)

    def _warmup_osdface_stage(
        self, model_name: str, context: SimulatedSwapContext
    ) -> None:
        """Run one OSDFace stage independently so all 4 stages need not coexist in VRAM."""
        mp = self.models_processor
        session = mp.models.get(model_name) or mp.load_model(model_name)
        if session is None:
            return
        device = mp.device
        io_binding = session.io_binding()
        keep_alive: list[torch.Tensor] = []

        if model_name == "OSDFacePromptEncoder":
            inp = (
                context.swapped_face_512.to(dtype=torch.float32)
                .div(255.0)
                .unsqueeze(0)
                .contiguous()
            )
            out = torch.empty(
                (1, 77, 1024), dtype=torch.float32, device=device
            ).contiguous()
            keep_alive.extend([inp, out])
            io_binding.bind_input(
                "lq_0_1",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(inp.shape),
                inp.data_ptr(),
            )
            io_binding.bind_output(
                "prompt_embeds",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(out.shape),
                out.data_ptr(),
            )
        elif model_name == "OSDFaceVAEEncoder":
            inp = (
                context.swapped_face_512.to(dtype=torch.float32)
                .div(127.5)
                .sub(1.0)
                .unsqueeze(0)
                .contiguous()
            )
            out = torch.empty(
                (1, 4, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            keep_alive.extend([inp, out])
            io_binding.bind_input(
                "lq_neg1_1",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(inp.shape),
                inp.data_ptr(),
            )
            io_binding.bind_output(
                "latent",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(out.shape),
                out.data_ptr(),
            )
        elif model_name == "OSDFaceUNet":
            latent = torch.zeros(
                (1, 4, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            timestep = torch.tensor(
                [399], dtype=torch.int64, device=device
            ).contiguous()
            prompt = torch.zeros(
                (1, 77, 1024), dtype=torch.float32, device=device
            ).contiguous()
            out = torch.empty(
                (1, 4, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            keep_alive.extend([latent, timestep, prompt, out])
            io_binding.bind_input(
                "latent",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(latent.shape),
                latent.data_ptr(),
            )
            io_binding.bind_input(
                "timestep",
                mp.device_type,
                mp.binding_device_id,
                np.int64,
                tuple(timestep.shape),
                timestep.data_ptr(),
            )
            io_binding.bind_input(
                "prompt_embeds",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(prompt.shape),
                prompt.data_ptr(),
            )
            io_binding.bind_output(
                "noise_pred",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(out.shape),
                out.data_ptr(),
            )
        elif model_name == "OSDFaceVAEDecoder":
            x0_latent = torch.zeros(
                (1, 4, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            out = torch.empty(
                (1, 3, 512, 512), dtype=torch.float32, device=device
            ).contiguous()
            keep_alive.extend([x0_latent, out])
            io_binding.bind_input(
                "x0_latent",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(x0_latent.shape),
                x0_latent.data_ptr(),
            )
            io_binding.bind_output(
                "image_0_1",
                mp.device_type,
                mp.binding_device_id,
                np.float32,
                tuple(out.shape),
                out.data_ptr(),
            )

        mp.check_and_clear_pending_build(model_name)
        self.function_worker.run_ort_with_iobinding(session, io_binding)
        del keep_alive

    def _warmup_mask_or_matting(
        self, model_name: str, context: SimulatedSwapContext
    ) -> None:
        """Run Occluder, XSeg, FaceParser, or MODNet at exact runtime shapes."""
        device = self.models_processor.device
        masks = self.function_worker.face_masks

        if model_name == "Occluder":
            img_256 = v2.functional.resize(
                context.swapped_face_512, [256, 256], antialias=True
            ).contiguous()
            masks.apply_occlusion(img_256, 0)
        elif model_name == "XSeg":
            # XSeg expects (1, 3, 256, 256) CHW float32 normalized to [0, 1].
            img_256 = (
                v2.functional.resize(
                    context.swapped_face_512, [256, 256], antialias=True
                )
                .to(dtype=torch.float32, device=device)
                .div(255.0)
                .unsqueeze(0)
                .contiguous()
            )
            out_256 = torch.empty(
                (256, 256), dtype=torch.float32, device=device
            ).contiguous()
            masks.run_dfl_xseg(img_256, out_256)
        elif model_name == "FaceParser":
            masks._faceparser_labels(context.swapped_face_512)
        elif model_name == "MODNet":
            self.function_worker.face_mattings.run_modnet(context.swapped_face_512)

    def _warmup_liveportrait(
        self, model_name: str, context: SimulatedSwapContext
    ) -> None:
        """Run one LivePortrait sub-model using real or fallback expression tensors."""
        device = self.models_processor.device
        editors = self.function_worker.face_editors
        crop_256 = v2.functional.resize(
            context.swapped_face_512, [256, 256], antialias=True
        ).contiguous()
        kp_fallback = torch.zeros(
            (1, 21, 3), dtype=torch.float32, device=device
        ).contiguous()
        kp_source = (
            context.lp_kp_info["kp"]
            if context.lp_kp_info and "kp" in context.lp_kp_info
            else kp_fallback
        )

        if model_name == "LivePortraitMotionExtractor":
            context.lp_kp_info = editors.lp_motion_extractor(crop_256)
        elif model_name == "LivePortraitAppearanceFeatureExtractor":
            context.lp_feature_3d = editors.lp_appearance_feature_extractor(crop_256)
        elif model_name == "LivePortraitStitching":
            editors.lp_stitch(kp_source, kp_source)
        elif model_name == "LivePortraitStitchingEye":
            eye_ratio = torch.zeros(
                (1, 3), dtype=torch.float32, device=device
            ).contiguous()
            editors.lp_retarget_eye(kp_source, eye_ratio)
        elif model_name == "LivePortraitStitchingLip":
            lip_ratio = torch.zeros(
                (1, 2), dtype=torch.float32, device=device
            ).contiguous()
            editors.lp_retarget_lip(kp_source, lip_ratio)
        elif model_name == "LivePortraitWarpingSpade":
            feat_3d = (
                context.lp_feature_3d
                if context.lp_feature_3d is not None
                else torch.zeros(
                    (1, 32, 16, 64, 64), dtype=torch.float32, device=device
                ).contiguous()
            )
            editors.lp_warp_decode(feat_3d, kp_source, kp_source)

    def _warmup_performrecast(
        self, model_name: str, context: SimulatedSwapContext
    ) -> None:
        """Run one PerformRecast sub-model at its exact runtime tensor shape."""
        device = self.models_processor.device
        recast = self.function_worker.perform_recast

        if model_name == "PerformRecastAppearanceFeatureExtractor":
            context.recast_feature_3d = recast.extract_appearance(
                context.swapped_face_512
            )
        elif model_name == "PerformRecastMotionExtractor":
            crop_256 = v2.functional.resize(
                context.swapped_face_512, [256, 256], antialias=True
            ).contiguous()
            kp_info = recast.motion(crop_256)
            context.recast_kp_source = kp_info["kp"]
            context.recast_kp_driving = kp_info["kp"]
        elif model_name == "PerformRecastWarpingModule":
            feat_3d = (
                context.recast_feature_3d
                if context.recast_feature_3d is not None
                else torch.zeros(
                    (1, 32, 16, 64, 64), dtype=torch.float32, device=device
                ).contiguous()
            )
            kp_src = (
                context.recast_kp_source
                if context.recast_kp_source is not None
                else torch.zeros(
                    (1, 49, 3), dtype=torch.float32, device=device
                ).contiguous()
            )
            kp_drv = (
                context.recast_kp_driving
                if context.recast_kp_driving is not None
                else kp_src
            )
            recast._infer(
                "PerformRecastWarpingModule",
                {
                    "feature_3d": feat_3d,
                    "kp_driving": kp_drv,
                    "kp_source": kp_src,
                },
                {"out": (1, 256, 64, 64)},
            )
        elif model_name == "PerformRecastSpadeGenerator":
            warped = torch.zeros(
                (1, 256, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            recast._infer(
                "PerformRecastSpadeGenerator",
                {"feature": warped},
                {"out": (1, 3, 512, 512)},
            )

    def _warmup_refldm(self, model_name: str, context: SimulatedSwapContext) -> None:
        """Run one ReF-LDM denoiser ONNX model at its exact 512px / 64x64 latent shape."""
        device = self.models_processor.device
        restorers = self.function_worker.face_restorers

        if model_name == "RefLDMVAEEncoder":
            inp = (
                context.swapped_face_512.to(dtype=torch.float32)
                .div(127.5)
                .sub(1.0)
                .unsqueeze(0)
                .contiguous()
            )
            out = torch.empty(
                (1, 8, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            restorers.run_vae_encoder(inp, out)
        elif model_name == "RefLDMVAEDecoder":
            latent = torch.zeros(
                (1, 8, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            out = torch.empty(
                (1, 3, 512, 512), dtype=torch.float32, device=device
            ).contiguous()
            restorers.run_vae_decoder(latent, out)
        elif model_name == "RefLDM_UNET_EXTERNAL_KV":
            unet_input = torch.zeros(
                (1, 16, 64, 64), dtype=torch.float32, device=device
            ).contiguous()
            timesteps = torch.full(
                (1,), 1, dtype=torch.int64, device=device
            ).contiguous()
            flag_true = torch.ones((1,), dtype=torch.bool, device=device).contiguous()
            flag_false = torch.zeros((1,), dtype=torch.bool, device=device).contiguous()
            out = torch.empty(
                (1, 8, 64, 64), dtype=torch.float32, device=device
            ).contiguous()

            # Build a realistic 1-source K/V map (3D tensors: prepare_ref_ldm_kv_tensors
            # adds the leading batch dimension) so any fallback lazy warmup exercises
            # both reference-conditioned (1x tokens) and unconditional (seq_len=1) paths.
            synthetic_kv_map = self._build_synthetic_refldm_kv_map(device)
            restorers.run_ref_ldm_unet(
                x_noisy_plus_lq_latent=unet_input,
                timesteps_tensor=timesteps,
                is_ref_flag_tensor=flag_true,
                use_reference_exclusive_path_globally_tensor=flag_true,
                kv_tensor_map=synthetic_kv_map,
                output_unet_tensor=out,
            )
            restorers.run_ref_ldm_unet(
                x_noisy_plus_lq_latent=unet_input,
                timesteps_tensor=timesteps,
                is_ref_flag_tensor=flag_false,
                use_reference_exclusive_path_globally_tensor=flag_false,
                kv_tensor_map=None,
                output_unet_tensor=out,
            )

    @staticmethod
    def _build_synthetic_refldm_kv_map(
        device: str,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Build a 1-source synthetic K/V map covering all 16 ReF-LDM attention layers.

        Keys use PyTorch dotted module paths (e.g. ``'input_blocks.10.1.attention'``)
        and 3D tensors shaped ``(num_heads, 32, tokens_per_source)``, matching what
        ``FaceRestorers.prepare_ref_ldm_kv_tensors`` expects before unsqueezing batch=1.
        """
        layer_groups: tuple[tuple[tuple[str, ...], int, int], ...] = (
            (
                (
                    "input_blocks.4.1.attention",
                    "input_blocks.5.1.attention",
                    "output_blocks.6.1.attention",
                    "output_blocks.7.1.attention",
                    "output_blocks.8.1.attention",
                ),
                10,
                1024,
            ),
            (
                (
                    "input_blocks.7.1.attention",
                    "input_blocks.8.1.attention",
                    "output_blocks.3.1.attention",
                    "output_blocks.4.1.attention",
                    "output_blocks.5.1.attention",
                ),
                10,
                256,
            ),
            (
                (
                    "input_blocks.10.1.attention",
                    "input_blocks.11.1.attention",
                    "middle_block.1.attention",
                    "output_blocks.0.1.attention",
                    "output_blocks.1.1.attention",
                    "output_blocks.2.1.attention",
                ),
                20,
                64,
            ),
        )
        kv_map: dict[str, dict[str, torch.Tensor]] = {}
        for layer_names, num_heads, tokens in layer_groups:
            for layer_name in layer_names:
                kv_map[layer_name] = {
                    "k": torch.zeros(
                        (num_heads, 32, tokens), dtype=torch.float32, device=device
                    ).contiguous(),
                    "v": torch.zeros(
                        (num_heads, 32, tokens), dtype=torch.float32, device=device
                    ).contiguous(),
                }
        return kv_map
