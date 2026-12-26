"""Single-frame Face Similarity / Likeness evaluator.

Compares each swapped target face against its assigned source face photos (or
merged embedding) and against the original unswapped target face using:

- **AdaFace ViT-Base (WebFace12M)** (default) — Fizgig-style independent evaluator
  (CVLface KP-RPE ViT-Base, 2-input image + normalized 5-pt landmarks).
- **AdaFace ViT-Base (WebFace4M)** — Fizgig-style independent evaluator
  (CVLface ViT-Base, single-input RGB 112x112).
- **Fast (Inswapper ArcFace)** — reuses ``Inswapper128ArcFace`` (``w600k_r50.onnx``).

VRAM policy:
    Evaluator models are strictly unloaded in a ``finally:`` block immediately
    after each single-frame evaluation so they never linger in VRAM (even when
    ``KeepModelsAliveToggle`` is enabled).  ``Inswapper128ArcFace`` is kept only
    if it was already loaded prior to the likeness check.
"""

from __future__ import annotations

import contextlib
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import cv2
import numpy as np
import torch

from app.helpers import miscellaneous as misc_helpers
from app.processors.models_data import FFHQ_KPS, models_list
from app.processors.utils import faceutil, platform_support

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


# ---------------------------------------------------------------------------
# Public option constants & model lookup
# ---------------------------------------------------------------------------

LIKENESS_OPTION_ADAFACE_WF12M = "AdaFace ViT-Base (WebFace12M)"
LIKENESS_OPTION_ADAFACE_WF4M = "AdaFace ViT-Base (WebFace4M)"
LIKENESS_OPTION_FAST_ARCFACE = "Fast (Inswapper ArcFace)"

DEFAULT_LIKENESS_OPTION = LIKENESS_OPTION_ADAFACE_WF12M

LIKENESS_MODEL_OPTIONS: tuple[str, ...] = (
    LIKENESS_OPTION_ADAFACE_WF12M,
    LIKENESS_OPTION_ADAFACE_WF4M,
    LIKENESS_OPTION_FAST_ARCFACE,
)

LIKENESS_OPTION_TO_MODEL_NAME: dict[str, str] = {
    LIKENESS_OPTION_ADAFACE_WF12M: "AdaFaceViTBaseWebFace12M",
    LIKENESS_OPTION_ADAFACE_WF4M: "AdaFaceViTBaseWebFace4M",
    LIKENESS_OPTION_FAST_ARCFACE: "Inswapper128ArcFace",
}

MODEL_NAME_TO_LIKENESS_OPTION: dict[str, str] = {
    v: k for k, v in LIKENESS_OPTION_TO_MODEL_NAME.items()
}

ADAFACE_MODEL_NAMES: frozenset[str] = frozenset(
    {"AdaFaceViTBaseWebFace12M", "AdaFaceViTBaseWebFace4M"}
)
ADAFACE_KPRPE_MODEL_NAMES: frozenset[str] = frozenset({"AdaFaceViTBaseWebFace12M"})

# Standard ArcFace 112x112 5-point reference landmarks (LE, RE, Nose, LM, RM).
ARCFACE_REF_KPS_112: np.ndarray = np.asarray(
    faceutil.arcface_src[0], dtype=np.float32
).copy()
CANONICAL_KPS_NORM_112: np.ndarray = np.clip(
    ARCFACE_REF_KPS_112 / 112.0, 0.0, 1.0
).astype(np.float32)


def resolve_likeness_model(selection: str | None) -> tuple[str, str]:
    """Resolve UI dropdown value or canonical model name -> ``(label, model_name)``."""
    if selection in LIKENESS_OPTION_TO_MODEL_NAME:
        assert selection is not None
        return selection, LIKENESS_OPTION_TO_MODEL_NAME[selection]
    if selection in MODEL_NAME_TO_LIKENESS_OPTION:
        assert selection is not None
        return MODEL_NAME_TO_LIKENESS_OPTION[selection], selection
    return (
        DEFAULT_LIKENESS_OPTION,
        LIKENESS_OPTION_TO_MODEL_NAME[DEFAULT_LIKENESS_OPTION],
    )


def get_model_descriptor(model_name: str) -> dict[str, Any] | None:
    """Return the ``models_list`` metadata dict for ``model_name``, if registered."""
    for entry in models_list:
        if entry.get("model_name") == model_name:
            return entry
    return None


def cosine_to_percent(cosine_sim: float) -> float:
    """Convert raw cosine similarity ``[-1, 1]`` into clamped likeness percentage ``[0, 100]``."""
    if not np.isfinite(cosine_sim):
        return 0.0
    return float(np.clip(max(0.0, float(cosine_sim)) * 100.0, 0.0, 100.0))


def classify_likeness_tier(percent: float | None) -> str:
    """Map a likeness percentage to a color tier calibrated to real-photo AdaFace ranges."""
    if percent is None or not np.isfinite(percent):
        return "neutral"
    if percent < 35.0:
        return "low"
    if percent < 46.0:
        return "medium"
    if percent < 60.0:
        return "good"
    return "high"


def describe_likeness_band(percent: float | None) -> str:
    """Human-readable band cue calibrated to real same-person AdaFace distribution (p10 ~46%, median ~63%)."""
    if percent is None or not np.isfinite(percent):
        return ""
    if percent < 35.0:
        return "Low (weak match)"
    if percent < 46.0:
        return "Fair (below typical real-photo range)"
    if percent < 56.0:
        return "Moderate (lower real-photo band)"
    if percent < 65.0:
        return "Good (within real-photo band)"
    return "Strong (above real-photo median)"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class FaceLikenessSample:
    """Tiny CPU payload captured per swapped face during single-frame preview."""

    target_face_id: str
    swapped_crop_rgb_112: np.ndarray  # (112, 112, 3) uint8 RGB
    swapped_kps_norm: np.ndarray  # (5, 2) float32 in [0, 1]
    orig_crop_rgb_112: np.ndarray | None = None  # (112, 112, 3) uint8 RGB
    orig_kps_norm: np.ndarray | None = None  # (5, 2) float32 in [0, 1]
    swap_model_name: str = ""


@dataclass
class FaceLikenessFaceResult:
    """Likeness evaluation result for one swapped target face in the preview frame."""

    target_face_id: str
    evaluator_label: str
    evaluator_model_name: str
    source_likeness_pct: float | None
    source_count: int = 0
    source_mean_pct: float | None = None
    best_source_pct: float | None = None
    best_source_label: str = ""
    worst_source_pct: float | None = None
    worst_source_label: str = ""
    original_retention_pct: float | None = None
    swap_model_name: str = ""
    fallback_note: str = ""
    error_message: str = ""


@dataclass
class FaceLikenessFrameResult:
    """Aggregated likeness scores for a single preview frame."""

    frame_number: int
    requested_evaluator_label: str
    requested_evaluator_model_name: str
    faces: list[FaceLikenessFaceResult] = field(default_factory=list)
    status_message: str = ""

    def select_primary_face(
        self, selected_target_face_id: str | None = None
    ) -> FaceLikenessFaceResult | None:
        """Pick the face to highlight on the badge (selected target face, else first scored)."""
        if not self.faces:
            return None
        if selected_target_face_id is not None:
            for face in self.faces:
                if face.target_face_id == selected_target_face_id:
                    return face
        for face in self.faces:
            if face.source_likeness_pct is not None:
                return face
        return self.faces[0]

    def format_badge_text(self, selected_target_face_id: str | None = None) -> str:
        """Compact label for the preview toolbar pill."""
        primary = self.select_primary_face(selected_target_face_id)
        if primary is None or primary.source_likeness_pct is None:
            return "Likeness: —"
        pct_int = int(round(primary.source_likeness_pct))
        return f"Likeness: {pct_int}%"

    def format_badge_tier(self, selected_target_face_id: str | None = None) -> str:
        """Color tier for the toolbar pill."""
        primary = self.select_primary_face(selected_target_face_id)
        if primary is None:
            return "neutral"
        return classify_likeness_tier(primary.source_likeness_pct)

    def format_tooltip_text(self, selected_target_face_id: str | None = None) -> str:
        """Detailed multi-line hover breakdown for the toolbar pill."""
        lines: list[str] = ["Face Likeness Meter (single-frame preview)"]
        if not self.faces:
            if self.status_message:
                lines.append(self.status_message)
            else:
                lines.append("No swapped faces on the current frame.")
            lines.append(f"Evaluator: {self.requested_evaluator_label}")
            return "\n".join(lines)

        primary = self.select_primary_face(selected_target_face_id)
        if primary is not None:
            lines.append(f"Evaluator: {primary.evaluator_label}")
            if primary.swap_model_name:
                lines.append(f"Swapper: {primary.swap_model_name}")
            if primary.source_likeness_pct is not None:
                band = describe_likeness_band(primary.source_likeness_pct)
                band_suffix = f" · {band}" if band else ""
                if primary.source_count > 1:
                    lines.append(
                        f"Source Likeness: {primary.source_likeness_pct:.1f}%{band_suffix} "
                        f"(centroid of {primary.source_count} source photos)"
                    )
                    if primary.source_mean_pct is not None:
                        lines.append(f"  Photo avg:   {primary.source_mean_pct:.1f}%")
                    if primary.best_source_pct is not None:
                        best_name = (
                            f" ({primary.best_source_label})"
                            if primary.best_source_label
                            else ""
                        )
                        lines.append(
                            f"  Best match:  {primary.best_source_pct:.1f}%{best_name}"
                        )
                    if primary.worst_source_pct is not None:
                        worst_name = (
                            f" ({primary.worst_source_label})"
                            if primary.worst_source_label
                            else ""
                        )
                        lines.append(
                            f"  Worst match: {primary.worst_source_pct:.1f}%{worst_name}"
                        )
                else:
                    src_label = (
                        f" ({primary.best_source_label})"
                        if primary.best_source_label
                        else ""
                    )
                    lines.append(
                        f"Source Likeness: {primary.source_likeness_pct:.1f}%{band_suffix}{src_label}"
                    )
            elif primary.error_message:
                lines.append(f"Status: {primary.error_message}")
            else:
                lines.append(
                    "Source Likeness: N/A (assign an Input Face or Embedding to score)"
                )

            if primary.original_retention_pct is not None:
                lines.append(
                    f"Original Target Retention: {primary.original_retention_pct:.1f}%"
                )
            if primary.fallback_note:
                lines.append(f"Note: {primary.fallback_note}")

        if len(self.faces) > 1:
            lines.append("")
            lines.append(f"All swapped faces ({len(self.faces)}):")
            for idx, face in enumerate(self.faces, start=1):
                marker = (
                    " *"
                    if primary is not None
                    and face.target_face_id == primary.target_face_id
                    else ""
                )
                src_str = (
                    f"{face.source_likeness_pct:.1f}%"
                    if face.source_likeness_pct is not None
                    else "—"
                )
                orig_str = (
                    f" | Orig {face.original_retention_pct:.1f}%"
                    if face.original_retention_pct is not None
                    else ""
                )
                lines.append(f"  Face {idx}{marker}: Source {src_str}{orig_str}")

        lines.append("")
        lines.append(
            "Scale: raw cosine × 100 (real same-person photos typically 46–70%, median ~63%; flip-TTA enabled)."
        )
        lines.append("Paused during playback & recording. Click to toggle off.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Alignment & preprocessing helpers
# ---------------------------------------------------------------------------


def _compute_aligned_kps_norm(
    kps_5: np.ndarray | None, affine_matrix: np.ndarray | None
) -> np.ndarray:
    """Transform 5-pt landmarks through ``M (2x3)`` into normalized ``[0, 1]`` 112x112 coords."""
    if kps_5 is None or affine_matrix is None:
        return CANONICAL_KPS_NORM_112.copy()
    pts = np.asarray(kps_5, dtype=np.float32)
    mat = np.asarray(affine_matrix, dtype=np.float32)
    if pts.shape != (5, 2) or mat.shape != (2, 3):
        return CANONICAL_KPS_NORM_112.copy()
    if not (np.isfinite(pts).all() and np.isfinite(mat).all()):
        return CANONICAL_KPS_NORM_112.copy()
    ones = np.ones((5, 1), dtype=np.float32)
    pts_h = np.concatenate([pts, ones], axis=1)  # (5, 3)
    aligned = pts_h @ mat.T  # (5, 2)
    if not np.isfinite(aligned).all():
        return CANONICAL_KPS_NORM_112.copy()
    return np.clip(aligned / 112.0, 0.0, 1.0).astype(np.float32)


def align_tensor_to_112_rgb(
    img_chw: torch.Tensor, kps_5: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align a ``[3, H, W]`` RGB tensor to a ``(112, 112, 3)`` uint8 RGB CPU crop + norm kps."""
    if img_chw is None or kps_5 is None:
        return None
    pts = np.asarray(kps_5, dtype=np.float32)
    if pts.shape != (5, 2) or not np.isfinite(pts).all() or np.all(pts == 0):
        return None
    try:
        cropped_chw, affine_m = faceutil.warp_face_by_face_landmark_5(
            img_chw,
            pts,
            image_size=112,
            mode="arcface112",
            interpolation=faceutil.v2.InterpolationMode.BILINEAR,
        )
    except Exception:
        return None

    if cropped_chw.dtype != torch.uint8:
        cropped_chw = cropped_chw.clamp(0.0, 255.0).round().to(torch.uint8)
    crop_hwc_cpu = platform_support.copy_to_cpu(
        cropped_chw.permute(1, 2, 0).contiguous()
    )
    crop_np = np.ascontiguousarray(crop_hwc_cpu.numpy(), dtype=np.uint8)
    kps_norm = _compute_aligned_kps_norm(pts, affine_m)
    return crop_np, kps_norm


def align_numpy_rgb_to_112(
    img_rgb_hwc: np.ndarray, kps_5: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align a CPU ``(H, W, 3)`` uint8 RGB array to a ``(112, 112, 3)`` uint8 RGB crop + norm kps."""
    if img_rgb_hwc is None or getattr(img_rgb_hwc, "size", 0) == 0 or kps_5 is None:
        return None
    pts = np.asarray(kps_5, dtype=np.float32)
    if pts.shape != (5, 2) or not np.isfinite(pts).all() or np.all(pts == 0):
        return None
    try:
        est = faceutil.estimate_norm(pts, image_size=112, mode="arcface112")
    except Exception:
        return None
    affine_m = est[0] if isinstance(est, tuple) else est
    if affine_m is None:
        return None
    mat = np.asarray(affine_m, dtype=np.float32)
    if mat.shape != (2, 3) or not np.isfinite(mat).all():
        return None
    crop_rgb = cv2.warpAffine(
        np.ascontiguousarray(img_rgb_hwc, dtype=np.uint8),
        mat,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    kps_norm = _compute_aligned_kps_norm(pts, mat)
    return np.ascontiguousarray(crop_rgb, dtype=np.uint8), kps_norm


def preprocess_112_rgb_to_nchw_float(crop_rgb_112: np.ndarray) -> np.ndarray:
    """Normalize ``(112, 112, 3)`` uint8 RGB -> ``(1, 3, 112, 112)`` float32 in ``[-1, 1]``."""
    arr = np.asarray(crop_rgb_112, dtype=np.float32)
    if arr.shape[:2] != (112, 112):
        arr = cv2.resize(arr, (112, 112), interpolation=cv2.INTER_LINEAR)
    arr = ((arr / 255.0) - 0.5) / 0.5
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[np.newaxis, ...])


def _l2_normalize(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not np.isfinite(norm):
        return None
    return arr / norm


def _kps5_within_frame(kps: Any, width: int, height: int) -> np.ndarray | None:
    if kps is None or width <= 0 or height <= 0:
        return None
    arr = np.asarray(kps, dtype=np.float32)
    if arr.shape != (5, 2) or not np.isfinite(arr).all() or np.all(arr == 0):
        return None
    if (
        float(arr[:, 0].min()) < -0.5 * width
        or float(arr[:, 0].max()) > 1.5 * width
        or float(arr[:, 1].min()) < -0.5 * height
        or float(arr[:, 1].max()) > 1.5 * height
    ):
        return None
    return arr


def _file_cache_signature(card: Any) -> tuple[Any, ...]:
    """Stable cache key that auto-invalidates if a source photo changes on disk."""
    media_path = getattr(card, "media_path", None)
    if media_path and os.path.isfile(media_path):
        try:
            st = os.stat(media_path)
            return (
                "file",
                os.path.normcase(os.path.abspath(media_path)),
                st.st_mtime_ns,
                st.st_size,
            )
        except OSError:
            pass
    cropped = getattr(card, "cropped_face", None)
    if cropped is not None and getattr(cropped, "size", 0) > 0:
        return ("crop", id(cropped), tuple(cropped.shape))
    return ("none",)


def _extract_source_card_112_crop(
    card: Any, main_window: "MainWindow | None" = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Produce a ``(112, 112, 3)`` uint8 RGB aligned crop + norm kps for an InputFaceCardButton."""
    media_path = getattr(card, "media_path", None)
    emb_store = getattr(card, "embedding_store", None) or {}

    # Path 1: Full-resolution source photo on disk with stored kps_5
    if media_path and os.path.isfile(media_path):
        frame_bgr = misc_helpers.read_image_file(media_path)
        if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
            h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            kps_5 = _kps5_within_frame(emb_store.get("kps_5"), w, h)
            if kps_5 is not None:
                frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
                aligned = align_numpy_rgb_to_112(frame_rgb, kps_5)
                if aligned is not None:
                    return aligned

    # Path 2: Fallback to the in-memory cropped_face (BGR uint8) on the card
    cropped_bgr = getattr(card, "cropped_face", None)
    if cropped_bgr is not None and getattr(cropped_bgr, "size", 0) > 0:
        crop_rgb = np.ascontiguousarray(cropped_bgr[..., ::-1], dtype=np.uint8)
        h, w = int(crop_rgb.shape[0]), int(crop_rgb.shape[1])
        is_ffhq = bool(getattr(card, "_crop_is_ffhq_aligned", False))
        if not is_ffhq and (h, w) == (112, 112):
            return crop_rgb, CANONICAL_KPS_NORM_112.copy()
        if is_ffhq:
            src_kps = FFHQ_KPS.copy() * np.array(
                [w / 512.0, h / 512.0], dtype=np.float32
            )
        else:
            src_kps = ARCFACE_REF_KPS_112.copy() * np.array(
                [w / 112.0, h / 112.0], dtype=np.float32
            )
        aligned = align_numpy_rgb_to_112(crop_rgb, src_kps)
        if aligned is not None:
            return aligned
        resized = cv2.resize(crop_rgb, (112, 112), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(
            resized, dtype=np.uint8
        ), CANONICAL_KPS_NORM_112.copy()

    # Path 3: Last resort — disk photo exists but had no kps_5 and no cropped_face
    if media_path and os.path.isfile(media_path) and main_window is not None:
        fw = getattr(main_window, "function_worker", None)
        mp = getattr(main_window, "models_processor", None)
        if fw is not None and mp is not None:
            frame_bgr = misc_helpers.read_image_file(media_path)
            if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
                h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
                img_chw = torch.from_numpy(frame_rgb).to(mp.device).permute(2, 0, 1)
                try:
                    control = getattr(main_window, "control", {}) or {}
                    detect_mode = (
                        misc_helpers.resolve_kps5_detector_mode(control) or "RetinaFace"
                    )
                    det_size = misc_helpers.resolve_detector_input_size(
                        control, detect_mode
                    )
                    det_score = float(control.get("DetectorScoreSlider", 50)) / 100.0
                    _, det_kpss_5, _ = fw.run_detect(
                        img_chw,
                        detect_mode,
                        max_num=1,
                        score=det_score,
                        input_size=det_size,
                        use_landmark_detection=False,
                        rotation_angles=[0],
                        bypass_bytetrack=True,
                    )
                    if det_kpss_5 is not None and len(det_kpss_5) > 0:
                        kps_5 = _kps5_within_frame(det_kpss_5[0], w, h)
                        if kps_5 is not None:
                            return align_numpy_rgb_to_112(frame_rgb, kps_5)
                except Exception:
                    pass
                finally:
                    del img_chw

    return None


# ---------------------------------------------------------------------------
# Session inference & strict VRAM unloading
# ---------------------------------------------------------------------------


def force_unload_likeness_model(models_processor: Any, model_name: str) -> None:
    """Strictly unload ``model_name`` immediately, bypassing ``KeepModelsAliveToggle``."""
    if models_processor is None:
        return
    try:
        force_scope = getattr(models_processor, "_force_unload_scope", None)
        scope_ctx = force_scope() if callable(force_scope) else contextlib.nullcontext()
        with scope_ctx:
            try:
                models_processor.unload_model(model_name, force_immediate=True)
            except TypeError:
                models_processor.unload_model(model_name)
    except Exception as exc:
        print(f"[WARN] Face Likeness unload failed for '{model_name}': {exc}")

    # Release cached PyTorch/CUDA allocator blocks so VRAM drops back promptly.
    try:
        mw = getattr(models_processor, "main_window", None)
        fw = getattr(mw, "function_worker", None) if mw is not None else None
        safe_empty = (
            getattr(fw, "safe_empty_cuda_cache", None) if fw is not None else None
        )
        if callable(safe_empty):
            safe_empty(run_gc=False)
        elif torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_all_adaface_models(models_processor: Any) -> None:
    """Force-unload any loaded optional AdaFace evaluator models."""
    if models_processor is None:
        return
    loaded_models = getattr(models_processor, "models", None)
    if not isinstance(loaded_models, dict):
        return
    for name in ADAFACE_MODEL_NAMES:
        if loaded_models.get(name) is not None:
            force_unload_likeness_model(models_processor, name)


@torch.no_grad()
def run_likeness_embedding(
    model_name: str,
    ort_session: Any,
    crop_rgb_112: np.ndarray,
    kps_norm: np.ndarray | None,
    models_processor: Any,
    function_worker: Any | None = None,
) -> np.ndarray | None:
    """Run one 112x112 RGB crop through an evaluator ONNX session and return L2-normalized embedding."""
    img_np = preprocess_112_rgb_to_nchw_float(crop_rgb_112)
    kps_arr = (
        CANONICAL_KPS_NORM_112
        if kps_norm is None
        else np.clip(np.asarray(kps_norm, dtype=np.float32), 0.0, 1.0)
    )
    if kps_arr.shape != (5, 2) or not np.isfinite(kps_arr).all():
        kps_arr = CANONICAL_KPS_NORM_112
    kps_np = np.ascontiguousarray(kps_arr[np.newaxis, ...], dtype=np.float32)

    inputs = ort_session.get_inputs()
    output_names = [o.name for o in ort_session.get_outputs()]

    # Identify image input and optional keypoints input cleanly.
    image_input_name = inputs[0].name
    keypoints_input_name: str | None = None
    if len(inputs) >= 2:
        for inp in inputs:
            lname = inp.name.lower()
            shape = getattr(inp, "shape", ()) or ()
            if "keypoint" in lname or "kps" in lname or len(shape) == 3:
                keypoints_input_name = inp.name
            elif "image" in lname or "input" in lname or len(shape) == 4:
                image_input_name = inp.name
        if keypoints_input_name is None:
            keypoints_input_name = inputs[1].name

    device_type = getattr(models_processor, "device_type", "cpu")
    use_iobinding = (
        device_type != "cpu"
        and hasattr(ort_session, "io_binding")
        and function_worker is not None
        and hasattr(function_worker, "run_ort_with_iobinding")
    )

    is_lazy_build = False
    check_build = getattr(models_processor, "check_and_clear_pending_build", None)
    if callable(check_build):
        is_lazy_build = bool(check_build(model_name))
    show_sig = getattr(models_processor, "show_build_dialog", None)
    hide_sig = getattr(models_processor, "hide_build_dialog", None)
    if is_lazy_build and show_sig is not None and hasattr(show_sig, "emit"):
        try:
            show_sig.emit(
                "Finalizing TensorRT Build",
                f"Performing first-run inference for:\n{model_name}\n\n"
                "This may take several minutes.",
            )
        except Exception:
            is_lazy_build = False

    try:
        if use_iobinding:
            device = getattr(models_processor, "device", "cuda")
            binding_device_id = int(getattr(models_processor, "binding_device_id", 0))
            img_t = torch.from_numpy(img_np).to(device).contiguous()
            kps_t = (
                torch.from_numpy(kps_np).to(device).contiguous()
                if keypoints_input_name is not None
                else None
            )

            io_binding = ort_session.io_binding()
            io_binding.bind_input(
                name=image_input_name,
                device_type=device_type,
                device_id=binding_device_id,
                element_type=np.float32,
                shape=tuple(img_t.shape),
                buffer_ptr=img_t.data_ptr(),
            )
            if keypoints_input_name is not None and kps_t is not None:
                io_binding.bind_input(
                    name=keypoints_input_name,
                    device_type=device_type,
                    device_id=binding_device_id,
                    element_type=np.float32,
                    shape=tuple(kps_t.shape),
                    buffer_ptr=kps_t.data_ptr(),
                )
            for out_name in output_names:
                io_binding.bind_output(out_name, device_type, binding_device_id)

            try:
                function_worker.run_ort_with_iobinding(
                    ort_session, io_binding, sync_outputs=True
                )
            except TypeError:
                function_worker.run_ort_with_iobinding(ort_session, io_binding)

            outputs = io_binding.copy_outputs_to_cpu()
            raw_emb = np.asarray(outputs[0], dtype=np.float32)
        else:
            feed: dict[str, np.ndarray] = {image_input_name: img_np}
            if keypoints_input_name is not None:
                feed[keypoints_input_name] = kps_np
            outputs = ort_session.run(output_names, feed)
            raw_emb = np.asarray(outputs[0], dtype=np.float32)
    finally:
        if is_lazy_build and hide_sig is not None and hasattr(hide_sig, "emit"):
            try:
                hide_sig.emit()
            except Exception:
                pass

    return _l2_normalize(raw_emb)


def flip_112_crop_and_kps(
    crop_rgb_112: np.ndarray, kps_norm: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally mirror a 112x112 RGB crop and mirror + L/R-swap its normalized 5-pt landmarks."""
    flipped_crop = np.ascontiguousarray(crop_rgb_112[:, ::-1, :])
    base = (
        CANONICAL_KPS_NORM_112
        if kps_norm is None
        else np.clip(np.asarray(kps_norm, dtype=np.float32), 0.0, 1.0)
    )
    if base.shape != (5, 2) or not np.isfinite(base).all():
        base = CANONICAL_KPS_NORM_112
    flipped_kps = base.copy()
    flipped_kps[:, 0] = 1.0 - flipped_kps[:, 0]
    # Swap left/right landmark pairs: LE(0)<->RE(1), Nose(2), LM(3)<->RM(4)
    flipped_kps = np.ascontiguousarray(
        flipped_kps[[1, 0, 2, 4, 3], :], dtype=np.float32
    )
    return flipped_crop, flipped_kps


@torch.no_grad()
def run_likeness_embedding_tta(
    model_name: str,
    ort_session: Any,
    crop_rgb_112: np.ndarray,
    kps_norm: np.ndarray | None,
    models_processor: Any,
    function_worker: Any | None = None,
) -> np.ndarray | None:
    """Compute horizontal flip-TTA (mirror-averaged) L2-normalized face embedding."""
    emb_orig = run_likeness_embedding(
        model_name,
        ort_session,
        crop_rgb_112,
        kps_norm,
        models_processor,
        function_worker=function_worker,
    )
    if emb_orig is None:
        return None
    flipped_crop, flipped_kps = flip_112_crop_and_kps(crop_rgb_112, kps_norm)
    emb_flip = run_likeness_embedding(
        model_name,
        ort_session,
        flipped_crop,
        flipped_kps,
        models_processor,
        function_worker=function_worker,
    )
    if emb_flip is None:
        return emb_orig
    merged = _l2_normalize(emb_orig + emb_flip)
    return merged if merged is not None else emb_orig


# ---------------------------------------------------------------------------
# Main frame evaluation entry point
# ---------------------------------------------------------------------------


def _source_photo_display_label(card: Any, fallback_id: str) -> str:
    media_path = getattr(card, "media_path", None)
    if media_path:
        return Path(str(media_path)).name
    name = getattr(card, "embedding_name", None)
    if name:
        return str(name)
    return str(fallback_id)


def _is_model_loaded(models_processor: Any, model_name: str) -> bool:
    lock = getattr(models_processor, "model_lock", None)
    models = getattr(models_processor, "models", None)
    if not isinstance(models, dict):
        return False
    if lock is not None:
        with lock:
            return models.get(model_name) is not None
    return models.get(model_name) is not None


def _get_or_load_session(
    model_name: str,
    models_processor: Any,
    session_cache: dict[str, Any],
    unload_after: dict[str, bool],
) -> tuple[Any | None, str]:
    """Load ``model_name`` via ``models_processor`` and track strict VRAM unload policy."""
    if model_name in session_cache:
        return session_cache[model_name], ""

    was_loaded = _is_model_loaded(models_processor, model_name)
    # AdaFace models are ALWAYS unloaded after every check to never waste VRAM.
    # Inswapper128ArcFace is unloaded if it wasn't already loaded prior to this check.
    unload_after[model_name] = (model_name in ADAFACE_MODEL_NAMES) or (not was_loaded)

    session = None
    if was_loaded:
        models_dict = getattr(models_processor, "models", {})
        session = models_dict.get(model_name)
    if session is None:
        session = models_processor.load_model(model_name)
    if session is None:
        descriptor = get_model_descriptor(model_name)
        if descriptor is not None and not os.path.isfile(str(descriptor["local_path"])):
            return (
                None,
                f"Model file missing for '{model_name}'. Run download_models.py "
                "(or Launcher -> Update Models) to download it.",
            )
        return None, f"Failed to load model '{model_name}'"

    session_cache[model_name] = session
    return session, ""


def _resolve_card_likeness_embedding(
    card: Any,
    model_name: str,
    ort_session: Any,
    models_processor: Any,
    function_worker: Any | None,
    main_window: "MainWindow | None",
) -> np.ndarray | None:
    """Return L2-normalized source embedding for an ``InputFaceCardButton``, with per-card caching."""
    # Fast path for Option A: reuse existing Inswapper128ArcFace embedding if present.
    if model_name == "Inswapper128ArcFace":
        emb_store = getattr(card, "embedding_store", None) or {}
        existing = _l2_normalize(emb_store.get("Inswapper128ArcFace"))
        if existing is not None:
            return existing

    sig = ("tta_v1", _file_cache_signature(card))
    cache = getattr(card, "_likeness_emb_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            card._likeness_emb_cache = cache
        except Exception:
            pass
    cached = cache.get(model_name)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == sig:
        return cached[1]

    aligned = _extract_source_card_112_crop(card, main_window=main_window)
    if aligned is None:
        return None
    crop_rgb, kps_norm = aligned
    emb = run_likeness_embedding_tta(
        model_name,
        ort_session,
        crop_rgb,
        kps_norm,
        models_processor,
        function_worker=function_worker,
    )
    if emb is not None:
        cache[model_name] = (sig, emb)
    return emb


def _lookup_target_face(target_faces_map: dict[Any, Any], target_face_id: Any) -> Any:
    if target_face_id in target_faces_map:
        return target_faces_map[target_face_id]
    target_str = str(target_face_id)
    for k, v in target_faces_map.items():
        if str(k) == target_str:
            return v
    return None


def _gather_target_face_sources(
    target_face: Any,
    main_window: "MainWindow",
) -> tuple[list[tuple[str, Any]], list[tuple[str, np.ndarray]]]:
    """Collect assigned ``InputFaceCardButton``s and photo-less merged ``Inswapper128ArcFace`` embeddings."""
    input_cards: list[tuple[str, Any]] = []
    merged_arcface_embs: list[tuple[str, np.ndarray]] = []

    if target_face is None:
        return input_cards, merged_arcface_embs

    input_faces_map = getattr(main_window, "input_faces", {}) or {}
    assigned_input_ids = list(
        (getattr(target_face, "assigned_input_faces", None) or {}).keys()
    )
    for fid in assigned_input_ids:
        card = input_faces_map.get(fid)
        if card is not None:
            input_cards.append((_source_photo_display_label(card, str(fid)), card))

    assigned_merged = getattr(target_face, "assigned_merged_embeddings", None) or {}
    merged_cards_map = getattr(main_window, "merged_embeddings", {}) or {}
    for eid, store in assigned_merged.items():
        if not isinstance(store, dict):
            continue
        vec = _l2_normalize(store.get("Inswapper128ArcFace"))
        if vec is not None:
            card = merged_cards_map.get(eid)
            label = (
                str(getattr(card, "embedding_name", "")) or f"Embedding {eid}"
                if card is not None
                else f"Embedding {eid}"
            )
            merged_arcface_embs.append((label, vec))

    return input_cards, merged_arcface_embs


def evaluate_frame_likeness(
    samples: Sequence[FaceLikenessSample],
    *,
    frame_number: int,
    main_window: "MainWindow",
    control: dict[str, Any],
    stop_event: threading.Event | None = None,
) -> FaceLikenessFrameResult:
    """Evaluate likeness for all captured single-frame samples and strictly unload evaluator VRAM."""
    requested_label, requested_model = resolve_likeness_model(
        control.get("FaceLikenessModelSelection")
    )
    result = FaceLikenessFrameResult(
        frame_number=int(frame_number),
        requested_evaluator_label=requested_label,
        requested_evaluator_model_name=requested_model,
    )
    if not samples:
        result.status_message = "No swapped faces on the current frame."
        return result

    models_processor = getattr(main_window, "models_processor", None)
    function_worker = getattr(main_window, "function_worker", None)
    if models_processor is None:
        result.status_message = "Models processor unavailable."
        return result

    target_faces_map = getattr(main_window, "target_faces", {}) or {}
    session_cache: dict[str, Any] = {}
    unload_after: dict[str, bool] = {}

    try:
        for sample in samples:
            if stop_event is not None and stop_event.is_set():
                break

            target_face = _lookup_target_face(target_faces_map, sample.target_face_id)
            input_cards, merged_arcface_embs = _gather_target_face_sources(
                target_face, main_window
            )

            # Decide effective evaluator model for this face.
            active_label = requested_label
            active_model = requested_model
            fallback_note = ""

            if active_model in ADAFACE_MODEL_NAMES and not input_cards:
                if merged_arcface_embs:
                    active_label = LIKENESS_OPTION_FAST_ARCFACE
                    active_model = "Inswapper128ArcFace"
                    fallback_note = (
                        "Fell back to Inswapper ArcFace (saved embedding has no "
                        "source photo for AdaFace)."
                    )
            elif (
                active_model in ADAFACE_MODEL_NAMES
                and input_cards
                and merged_arcface_embs
            ):
                fallback_note = (
                    "Scored against source photos only (saved embeddings without "
                    "photos are not compatible with AdaFace)."
                )

            session, load_err = _get_or_load_session(
                active_model, models_processor, session_cache, unload_after
            )
            if session is None:
                result.faces.append(
                    FaceLikenessFaceResult(
                        target_face_id=sample.target_face_id,
                        evaluator_label=active_label,
                        evaluator_model_name=active_model,
                        source_likeness_pct=None,
                        swap_model_name=sample.swap_model_name,
                        fallback_note=fallback_note,
                        error_message=load_err or f"Unable to load {active_model}",
                    )
                )
                continue

            if stop_event is not None and stop_event.is_set():
                break

            swapped_emb = run_likeness_embedding_tta(
                active_model,
                session,
                sample.swapped_crop_rgb_112,
                sample.swapped_kps_norm,
                models_processor,
                function_worker=function_worker,
            )

            orig_retention_pct: float | None = None
            if swapped_emb is not None and sample.orig_crop_rgb_112 is not None:
                orig_emb = run_likeness_embedding_tta(
                    active_model,
                    session,
                    sample.orig_crop_rgb_112,
                    sample.orig_kps_norm,
                    models_processor,
                    function_worker=function_worker,
                )
                if orig_emb is not None:
                    orig_retention_pct = cosine_to_percent(
                        float(np.dot(swapped_emb, orig_emb))
                    )

            source_scores: list[tuple[str, float]] = []
            source_embs: list[np.ndarray] = []
            if swapped_emb is not None:
                for label, card in input_cards:
                    if stop_event is not None and stop_event.is_set():
                        break
                    src_emb = _resolve_card_likeness_embedding(
                        card,
                        active_model,
                        session,
                        models_processor,
                        function_worker,
                        main_window,
                    )
                    if src_emb is not None:
                        pct = cosine_to_percent(float(np.dot(swapped_emb, src_emb)))
                        source_scores.append((label, pct))
                        source_embs.append(src_emb)

                if active_model == "Inswapper128ArcFace":
                    for label, emb_vec in merged_arcface_embs:
                        pct = cosine_to_percent(float(np.dot(swapped_emb, emb_vec)))
                        source_scores.append((label, pct))
                        source_embs.append(emb_vec)

            if source_scores and swapped_emb is not None:
                mean_pct = float(np.mean([p for _, p in source_scores]))
                if len(source_embs) > 1:
                    centroid = _l2_normalize(np.sum(source_embs, axis=0))
                    primary_pct = (
                        cosine_to_percent(float(np.dot(swapped_emb, centroid)))
                        if centroid is not None
                        else mean_pct
                    )
                else:
                    primary_pct = source_scores[0][1]
                best_label, best_pct = max(source_scores, key=lambda x: x[1])
                worst_label, worst_pct = min(source_scores, key=lambda x: x[1])
                result.faces.append(
                    FaceLikenessFaceResult(
                        target_face_id=sample.target_face_id,
                        evaluator_label=active_label,
                        evaluator_model_name=active_model,
                        source_likeness_pct=primary_pct,
                        source_count=len(source_scores),
                        source_mean_pct=mean_pct,
                        best_source_pct=best_pct,
                        best_source_label=best_label,
                        worst_source_pct=worst_pct,
                        worst_source_label=worst_label,
                        original_retention_pct=orig_retention_pct,
                        swap_model_name=sample.swap_model_name,
                        fallback_note=fallback_note,
                    )
                )
            else:
                result.faces.append(
                    FaceLikenessFaceResult(
                        target_face_id=sample.target_face_id,
                        evaluator_label=active_label,
                        evaluator_model_name=active_model,
                        source_likeness_pct=None,
                        source_count=0,
                        original_retention_pct=orig_retention_pct,
                        swap_model_name=sample.swap_model_name,
                        fallback_note=fallback_note,
                    )
                )
    finally:
        # Strict VRAM guarantee: unload every evaluator model marked for cleanup
        # even if an exception occurred or KeepModelsAliveToggle is enabled.
        for model_name, should_unload in unload_after.items():
            if should_unload:
                force_unload_likeness_model(models_processor, model_name)

    return result
