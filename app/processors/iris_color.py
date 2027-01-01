"""Per-face iris color correction for VisoMaster Fusion.

Uses VisoMaster's GPU-accelerated ``FaceLandmark478`` model via ``ModelsProcessor``
and ``FaceLandmarkDetectors`` (or reuses already-computed 478-point crop landmarks
with zero extra inference when ``LandmarkDetectModelSelection == "478"``) as an
accurate neural iris prior on the aligned 512x512 swap crop, refines iris center,
diameter, pupil core, eyelid skin, and sclera boundaries directly on the 512x512
eye pixels, and applies a Linear RGB + Oklab scene-illumination-aware color
corrector on the swap's device while preserving pupil darkness, sclera whites,
corneal catchlights, and natural iris texture.
"""

from __future__ import annotations

import base64
import binascii
import colorsys
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from typing import Any

import cv2
import numpy as np
import torch

from app.processors.utils.platform_support import copy_to_cpu

# MediaPipe face mesh indices, ordered around the visible opening of each eye.
# https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/python/solutions/face_mesh_connections.py
EYES = (
    (
        468,
        (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    ),
    (
        473,
        (
            362,
            398,
            384,
            385,
            386,
            387,
            388,
            466,
            263,
            249,
            390,
            373,
            374,
            380,
            381,
            382,
        ),
    ),
)

# Google GNM landmarks (729 points) of the same two eyes: iris outline, eyelid opening.
GLR_EYES = (
    (tuple(range(647, 655)), tuple(range(541, 559))),
    (tuple(range(291, 299)), tuple(range(170, 188))),
)
# The GNM iris outline sits slightly inside the visible iris edge.
GLR_IRIS_SCALE = 1.11
# GNM's own doubt on the iris, relative to the eye width: the color fades out between
# these two values. It rises when the eye closes or is hidden.
GLR_DOUBT_FADE = (0.035, 0.05)


@dataclass(frozen=True, slots=True)
class _OpeningLimits:
    """How far an eye must be open to be colored (all ratios of the eyelid opening)."""

    min_px: float
    min_width: float
    min_iris: float
    iris_fade: tuple[float, float]
    width_fade: tuple[float, float]


_OPENING_478 = _OpeningLimits(2.7, 0.105, 0.48, (0.48, 0.95), (0.105, 0.20))
# GNM follows the eyelids and tells when an eye closes: narrow eyes stay colored.
_OPENING_GLR = _OpeningLimits(2.0, 0.06, 0.28, (0.28, 0.62), (0.06, 0.14))

LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

PALETTE: dict[str, tuple[int, int, int]] = {
    "Blue": (67, 126, 184),
    "Ice blue": (90, 168, 220),
    "Blue grey": (94, 123, 151),
    "Deep blue": (53, 96, 168),
    "Green": (100, 146, 105),
    "Hazel": (144, 131, 76),
    "Brown": (137, 92, 61),
    "Grey": (117, 125, 132),
}

SOURCE = "Sample input face"
HUE = "Custom hue"
RGB = "Custom RGB"
CHANNELS = ("IrisColorRedSlider", "IrisColorGreenSlider", "IrisColorBlueSlider")

DEFAULTS: dict[str, Any] = {
    "IrisColorEnableToggle": False,
    "IrisColorSelection": "Blue",
    "IrisColorHueSlider": 210,
    "IrisColorSaturationSlider": 64,
    "IrisColorRedSlider": 67,
    "IrisColorGreenSlider": 126,
    "IrisColorBlueSlider": 184,
    "IrisColorDetailSlider": 0,
    "IrisColorStrengthSlider": 85,
    "IrisColorLiftSlider": 6,
    "IrisColorSizeSlider": 98,
    "IrisColorPreviewToggle": False,
    "IrisColorAutoFitToggle": True,
    "IrisColorGNMToggle": False,
    "IrisColorAutoToneToggle": True,
    "IrisColorLightingMatchSlider": 80,
}

# Precomputed lateral arc angles (left and right sclera borders, avoiding top/bottom lids).
_COARSE_LATERAL_ARC_ANGLES = np.concatenate(
    (
        np.deg2rad(np.linspace(-35.0, 35.0, 8, dtype=np.float32)),
        np.deg2rad(np.linspace(145.0, 215.0, 8, dtype=np.float32)),
    )
)
_COARSE_LATERAL_COS = np.cos(_COARSE_LATERAL_ARC_ANGLES).astype(np.float32)
_COARSE_LATERAL_SIN = np.sin(_COARSE_LATERAL_ARC_ANGLES).astype(np.float32)

_LATERAL_ARC_ANGLES = np.concatenate(
    (
        np.deg2rad(np.linspace(-35.0, 35.0, 14, dtype=np.float32)),
        np.deg2rad(np.linspace(145.0, 215.0, 14, dtype=np.float32)),
    )
)
_LATERAL_COS = np.cos(_LATERAL_ARC_ANGLES).astype(np.float32)
_LATERAL_SIN = np.sin(_LATERAL_ARC_ANGLES).astype(np.float32)

# Compact 478-anchored coarse->fine limbus search (63 coarse + 75 fine = 138 candidates),
# covering +-4.5px at 0.75px precision and [0.72..1.28] radius scale without drifting to lashes.
_COARSE_OFFSETS = np.array([-3.0, 0.0, 3.0], dtype=np.float32)
_COARSE_R_SCALES = np.linspace(0.76, 1.24, 7, dtype=np.float32)
_FINE_OFFSETS = np.array([-1.5, -0.75, 0.0, 0.75, 1.5], dtype=np.float32)
_FINE_R_DELTAS = np.array([-0.04, 0.0, 0.04], dtype=np.float32)

_SKIN_RING_K_INNER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_SKIN_RING_K_OUTER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

_MAX_THUMBNAIL_B64_LEN = 65536
_IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg", ".tiff", ".tif", ".webp"}
_STAT_TTL_SEC = 5.0
_NEGATIVE_CACHE_TTL_SEC = 30.0


@dataclass(slots=True)
class _SampleCacheEntry:
    profile: dict[str, Any] | None
    has_thumbnail: bool
    cached_at: float


@dataclass(frozen=True, slots=True)
class _CardSnapshot:
    card_id: Any
    card_obj_id: int
    cropped_face_id: int
    cropped_face: np.ndarray | None
    media_path: str
    kps_5: np.ndarray | None
    kps5_token: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class _TargetSourcesSnapshot:
    cards: list[_CardSnapshot]
    embed_profiles: list[tuple[str, dict[str, Any]]]
    embed_tokens: tuple[tuple[Any, ...], ...] = ()


class _RuntimeIrisProfile(dict):
    """Immutable runtime-only iris profile without thumbnail payload; O(1) copy/deepcopy."""

    linear_rgb_np: np.ndarray
    inner_lin_np: np.ndarray
    outer_lin_np: np.ndarray
    has_two_zone: bool

    def __init__(self, sanitized: dict[str, Any]):
        runtime_data = {
            "version": 1,
            "rgb": list(sanitized["rgb"]),
            "linear_rgb": list(sanitized["linear_rgb"]),
            "inner_rgb": list(sanitized["inner_rgb"]),
            "outer_rgb": list(sanitized["outer_rgb"]),
            "lightness_ratio": float(sanitized["lightness_ratio"]),
            "sclera_wb_applied": bool(sanitized.get("sclera_wb_applied", False)),
            "quality": float(sanitized.get("quality", 0.5)),
            "sample_count": int(sanitized.get("sample_count", 1)),
            "source_label": str(sanitized.get("source_label", "") or ""),
            "thumbnail_png_b64": "",
        }
        super().__init__(runtime_data)
        self.linear_rgb_np = np.asarray(runtime_data["linear_rgb"], dtype=np.float32)
        self.inner_lin_np = _srgb_to_linear_np(
            np.asarray(runtime_data["inner_rgb"], dtype=np.float32) / 255.0
        )
        self.outer_lin_np = _srgb_to_linear_np(
            np.asarray(runtime_data["outer_rgb"], dtype=np.float32) / 255.0
        )
        self.has_two_zone = (
            float(np.linalg.norm(self.inner_lin_np - self.outer_lin_np)) > 0.015
        )

    def __copy__(self) -> _RuntimeIrisProfile:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _RuntimeIrisProfile:
        return self


_SOURCE_LOCK = Lock()
_LOG_LOCK = Lock()
_samples: OrderedDict[tuple[Any, ...], _SampleCacheEntry] = OrderedDict()
_samples_gen: int = 0
_inflight: dict[tuple[Any, ...], Event] = {}
_stat_cache: dict[str, tuple[int, int, float]] = {}
_logged_messages: set[str] = set()


@dataclass
class IrisTemporalState:
    """Per-target-face EMA state for stable video iris radius, pupil ratio, and sclera WB."""

    radius_ratio: dict[int, float] = field(default_factory=dict)
    pupil_ratio: dict[int, float] = field(default_factory=dict)
    sclera_wb: dict[int, np.ndarray] = field(default_factory=dict)
    last_frame_number: int | None = None
    lock: Lock = field(default_factory=Lock, repr=False)

    def __copy__(self) -> IrisTemporalState:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> IrisTemporalState:
        return self

    def reset(self) -> None:
        with self.lock:
            self.radius_ratio.clear()
            self.pupil_ratio.clear()
            self.sclera_wb.clear()
            self.last_frame_number = None


def reset_temporal_states(main_window: Any) -> None:
    """Reset ``IrisTemporalState`` on every target face attached to ``main_window``."""
    target_faces = getattr(main_window, "target_faces", None)
    if not isinstance(target_faces, dict):
        return
    values: list[Any] = []
    for _ in range(2):
        try:
            values = list(target_faces.values())
            break
        except RuntimeError:
            continue
    for target in values:
        state = getattr(target, "iris_color_state", None)
        if isinstance(state, IrisTemporalState):
            state.reset()


@dataclass
class EyeRegion:
    """Analyzed 512x512 eye region carrying refined iris mask and local photometric cues."""

    eye_index: int
    x0: int
    y0: int
    alpha: np.ndarray
    r_norm: np.ndarray
    cx: float
    cy: float
    rx: float
    ry: float
    pupil_r_ratio: float
    sclera_lin_rgb: np.ndarray
    sclera_luma: float
    sclera_confidence: float
    iris_oklab_median: np.ndarray
    quality: float
    visible: float


def _log_once(key: str, text: str) -> None:
    with _LOG_LOCK:
        if key not in _logged_messages:
            _logged_messages.add(key)
            print(f"[INFO] Iris Color: {text}", flush=True)


def clear_sample_cache() -> None:
    """Clear cached input-face iris profile samples."""
    global _samples_gen
    with _SOURCE_LOCK:
        _samples.clear()
        _stat_cache.clear()
        _samples_gen += 1


def build_layout_section() -> dict[str, dict[str, Any]]:
    """Build the ``Iris Color`` parameter section for ``SWAPPER_LAYOUT_DATA``."""
    root = "IrisColorEnableToggle"

    def child(key: str, label: str, help_text: str, **extra: Any) -> dict[str, Any]:
        return {
            "level": 2,
            "label": label,
            "default": DEFAULTS[key],
            "parentToggle": root,
            "requiredToggleValue": True,
            "help": help_text,
            **extra,
        }

    def slider(key: str, label: str, low: int, high: int, tip: str) -> dict[str, Any]:
        return child(
            key,
            label,
            tip,
            min_value=str(low),
            max_value=str(high),
            default=str(DEFAULTS[key]),
            step=1,
        )

    def custom(key: str, label: str, limit: int, mode: str, tip: str) -> dict[str, Any]:
        option = slider(key, label, 0, limit, tip)
        option.pop("parentToggle")
        option.pop("requiredToggleValue")
        option.update(
            level=3,
            parentSelection="IrisColorSelection",
            requiredSelectionValue=mode,
        )
        return option

    return {
        root: {
            "level": 1,
            "label": "Enable Iris Color",
            "default": False,
            "help": (
                "Tint visible irises after face restoration and color matching. "
                "Preserves existing iris texture, pupil darkness, and specular catchlights. "
                "Applies per target face on both standard and VR180 crops."
            ),
        },
        "IrisColorSelection": child(
            "IrisColorSelection",
            "Iris Color",
            "Use a natural preset, dial in a custom hue or RGB color, or sample assigned input faces / embeddings.",
            options=[*PALETTE, SOURCE, HUE, RGB],
        ),
        "IrisColorHueSlider": custom(
            "IrisColorHueSlider",
            "Hue (degrees)",
            359,
            HUE,
            "Red 0, amber 35, green 120, cyan 180, blue 215, violet 270. Hue wraps back to red.",
        ),
        "IrisColorSaturationSlider": custom(
            "IrisColorSaturationSlider",
            "Saturation (%)",
            100,
            HUE,
            "Sets the intensity of the chosen color. Zero gives neutral grey at full strength.",
        ),
        **{
            key: custom(
                key,
                channel,
                255,
                RGB,
                "Set the RGB mix. Local iris lighting is retained. Use Iris Brightness Lift to lighten or darken.",
            )
            for key, channel in zip(CHANNELS, ("Red", "Green", "Blue"), strict=True)
        },
        "IrisColorStrengthSlider": slider(
            "IrisColorStrengthSlider",
            "Color Strength (%)",
            0,
            100,
            "Opacity of the correction. At 0 the swap is unchanged. At 100 the iris keeps its light and dark detail.",
        ),
        "IrisColorLiftSlider": slider(
            "IrisColorLiftSlider",
            "Iris Brightness Lift",
            -40,
            40,
            "Negative values darken light eyes. Positive values brighten dark eyes. Zero preserves luminance.",
        ),
        "IrisColorDetailSlider": slider(
            "IrisColorDetailSlider",
            "Iris Detail (%)",
            0,
            100,
            "Optional local contrast boost for iris texture. Try 15–25 on close-ups; leave at 0 for noisy or small eyes.",
        ),
        "IrisColorSizeSlider": slider(
            "IrisColorSizeSlider",
            "Iris Diameter (%)",
            70,
            115,
            "Fine-tune iris diameter scale. When Auto Fit Iris & Pupil is enabled, 100% matches the auto-detected iris.",
        ),
        "IrisColorPreviewToggle": child(
            "IrisColorPreviewToggle",
            "Show Mask on Pause",
            "Show the affected iris region in cyan during single-frame preview only. Playback and recording use the actual color.",
        ),
        "IrisColorAutoFitToggle": child(
            "IrisColorAutoFitToggle",
            "Auto Fit Iris & Pupil",
            (
                "Automatically refines iris position, diameter, pupil size, and eyelid/sclera boundaries "
                "directly on the 512x512 eye pixels anchored to 478 neural iris landmarks. "
                "Turn off to use raw 478-landmark geometry."
            ),
        ),
        "IrisColorGNMToggle": child(
            "IrisColorGNMToggle",
            "GNM Eye Tracking",
            (
                "Finds the eyes with Google's GNM landmarks instead of the 478 landmarks. "
                "The color stays on the iris better when the head or the eyes are turned, "
                "and fades out by itself when the eye closes or is hidden."
            ),
        ),
        "IrisColorAutoToneToggle": child(
            "IrisColorAutoToneToggle",
            "Auto Tone & Color Match",
            (
                "Uses perceptual Oklab color-corrector grading, sclera-anchored midtone gamma, "
                "limbal/collarette radial preservation, and automatic brightness matching from input faces/embeddings."
            ),
        ),
        "IrisColorLightingMatchSlider": slider(
            "IrisColorLightingMatchSlider",
            "Scene Lighting Match (%)",
            0,
            100,
            (
                "Adapts the target iris color to the swapped face's local eye illumination measured from the sclera. "
                "0 keeps unadapted color; 80 blends naturally into warm/cool scene lighting."
            ),
        ),
    }


# ---------------------------------------------------------------------------
# Color-space math (exact Björn Ottosson sRGB <-> Linear RGB <-> Oklab)
# ---------------------------------------------------------------------------


def _ramp(
    a: np.ndarray | float, b: np.ndarray | float, x: np.ndarray | float
) -> np.ndarray | float:
    denom = b - a
    if isinstance(denom, np.ndarray):
        safe_denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        t = np.clip((x - a) / safe_denom, 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    if abs(denom) < 1e-8:
        if isinstance(x, np.ndarray):
            return (x >= b).astype(np.float32)
        return 1.0 if x >= b else 0.0
    t = np.clip((x - a) / denom, 0.0, 1.0)
    if isinstance(t, np.ndarray):
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return float(t * t * (3.0 - 2.0 * t))


def _srgb_to_linear_np(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(
        np.float32
    )


_SRGB_U8_TO_LINEAR_LUT: np.ndarray = _srgb_to_linear_np(
    np.arange(256, dtype=np.float32) / 255.0
)


def _linear_to_srgb_np(lin: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(lin, dtype=np.float32), 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _linear_rgb_to_oklab_np(lin: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` linear RGB in ``[0, 1]`` to Oklab ``(..., 3)``."""
    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bv = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack((L, a, bv), axis=-1).astype(np.float32)


def _oklab_to_linear_rgb_np(lab: np.ndarray) -> np.ndarray:
    L = lab[..., 0]
    a = lab[..., 1]
    bv = lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * bv
    m_ = L - 0.1055613458 * a - 0.0638541728 * bv
    s_ = L - 0.0894841775 * a - 1.2914855480 * bv
    lv = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * lv - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * lv + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * lv - 0.7034186147 * m + 1.7076147010 * s
    return np.stack((r, g, b), axis=-1).astype(np.float32)


def _adapt_linear_color_np(lin_rgb: np.ndarray, illuminant: np.ndarray) -> np.ndarray:
    """Multiply linear RGB by scene illuminant without clipping channels independently."""
    adapted = np.maximum(lin_rgb * illuminant, 0.0).astype(np.float32)
    peak = float(adapted.max())
    if peak > 1.0:
        adapted = (adapted / peak).astype(np.float32)
    return adapted


def _compress_oklab_to_srgb_gamut_np(
    L: np.ndarray, a: np.ndarray, bv: np.ndarray
) -> np.ndarray:
    """Convert 1D Oklab arrays ``(N,)`` to linear RGB ``(N, 3)``, scaling chroma into gamut."""
    Lc = np.clip(L, 0.0, 1.0).astype(np.float32)
    a_f = np.asarray(a, dtype=np.float32)
    b_f = np.asarray(bv, dtype=np.float32)
    lin = _oklab_to_linear_rgb_np(np.stack((Lc, a_f, b_f), axis=-1))
    bad = np.flatnonzero((lin.min(axis=1) < 0.0) | (lin.max(axis=1) > 1.0))
    if bad.size > 0:
        L_b = Lc[bad]
        a_b = a_f[bad]
        b_b = b_f[bad]
        lo = np.zeros_like(L_b)
        hi = np.ones_like(L_b)
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            test = _oklab_to_linear_rgb_np(
                np.stack((L_b, a_b * mid, b_b * mid), axis=-1)
            )
            inside = (test.min(axis=1) >= 0.0) & (test.max(axis=1) <= 1.0)
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)
        lin[bad] = _oklab_to_linear_rgb_np(np.stack((L_b, a_b * lo, b_b * lo), axis=-1))
    return np.clip(lin, 0.0, 1.0).astype(np.float32)


def _color_tuple_to_linear_np(color: tuple[float, float, float]) -> np.ndarray:
    """Convert a preset/custom ``[0..255]`` sRGB tuple to linear RGB."""
    arr = np.asarray(color, dtype=np.float32).reshape(3)
    if not np.isfinite(arr).all():
        return np.array([0.25, 0.25, 0.25], dtype=np.float32)
    return _srgb_to_linear_np(np.clip(arr / 255.0, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Phase 1: Coarse geometric eye mask & 512x512 pixel-refined EyeRegion analysis
# ---------------------------------------------------------------------------


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear sampling of a 2D float32 array at ``(xs, ys)``."""
    h, w = img.shape
    img_flat = np.ascontiguousarray(img, dtype=np.float32).ravel()
    x = np.clip(xs, 0.0, float(w - 1) - 1e-4)
    y = np.clip(ys, 0.0, float(h - 1) - 1e-4)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0
    wy = y - y0
    row0 = y0 * w
    row1 = y1 * w
    top = img_flat[row0 + x0] * (1.0 - wx) + img_flat[row0 + x1] * wx
    bot = img_flat[row1 + x0] * (1.0 - wx) + img_flat[row1 + x1] * wx
    return top * (1.0 - wy) + bot * wy


def _validate_eye_geometry(
    points: np.ndarray,
    index: int,
    ids: tuple[int, ...],
    opening: _OpeningLimits = _OPENING_478,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float] | None
):
    """Validate 478-landmark eye openness and neural iris geometry, returning key geometric primitives."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 478 or pts.shape[1] < 2:
        return None
    lid = pts[list(ids), :2]
    center = pts[index, :2]
    edge = pts[index + 1 : index + 5, :2]
    if not (
        np.isfinite(lid).all() and np.isfinite(center).all() and np.isfinite(edge).all()
    ):
        return None
    axis = (edge[0] - edge[2]) * 0.5
    rx = float(np.linalg.norm(axis))
    ry = float(np.linalg.norm(edge[1] - edge[3])) * 0.5
    width = float(np.linalg.norm(lid[0] - lid[8]))
    if (
        width < 12.0
        or min(rx, ry) < 3.0
        or max(rx, ry) > 40.0
        or not 0.40 < rx / ry < 1.65
    ):
        return None
    if (
        not 0.095 < rx / width < 0.38
        or float(np.linalg.norm(center - edge.mean(0))) > rx * 0.4
    ):
        return None

    normal = (lid[8] - lid[0]) / width
    normal = np.array([-normal[1], normal[0]], dtype=np.float32)
    aperture = abs(float((lid[[13, 12, 11]] - lid[[3, 4, 5]]).mean(0) @ normal))
    if aperture < max(
        opening.min_px, width * opening.min_width, ry * opening.min_iris
    ):
        return None
    if (
        cv2.pointPolygonTest(lid.astype(np.float32), tuple(map(float, center)), True)
        < -ry * 0.09
    ):
        return None

    visible = float(_ramp(*opening.iris_fade, aperture / ry))
    visible *= float(_ramp(*opening.width_fade, aperture / width))
    if visible < 0.025:
        return None

    return lid, center, axis, rx, ry, width, aperture, visible


def _eye_roi_bounds(
    lid: np.ndarray, center: np.ndarray, rx_0: float, ry_0: float
) -> tuple[int, int, int, int]:
    """Compute padded 512x512 ROI bounds covering the eyelid opening and outer skin ring."""
    pad = max(10, math.ceil(max(rx_0, ry_0) * 0.25 + 8))
    x0 = max(
        0,
        math.floor(min(float(lid[:, 0].min()), float(center[0]) - rx_0 * 1.3)) - pad,
    )
    y0 = max(
        0,
        math.floor(min(float(lid[:, 1].min()), float(center[1]) - ry_0 * 1.3)) - pad,
    )
    x1 = min(
        512,
        math.ceil(max(float(lid[:, 0].max()), float(center[0]) + rx_0 * 1.3)) + pad + 1,
    )
    y1 = min(
        512,
        math.ceil(max(float(lid[:, 1].max()), float(center[1]) + ry_0 * 1.3)) + pad + 1,
    )
    return x0, y0, x1, y1


def eye_mask(
    points: np.ndarray,
    index: int,
    ids: tuple[int, ...],
    scale: float = 1.0,
) -> tuple[int, int, np.ndarray] | None:
    """Return a local feathered iris annulus ``(x0, y0, alpha)`` clipped to the eyelid polygon."""
    geom = _validate_eye_geometry(points, index, ids)
    if geom is None:
        return None
    lid, center, axis, rx, ry, _width, _aperture, visible = geom

    size = math.ceil(max(rx, ry) * 1.22 + 3)
    x, y = np.rint(center).astype(int)
    x0, x1 = max(0, int(x) - size), min(512, int(x) + size + 1)
    y0, y1 = max(0, int(y) - size), min(512, int(y) + size + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None

    # Pixel coverage at 2x antialiased supersampling, feathered only towards the inside of the eyelid.
    mask = np.zeros(((y1 - y0) * 2, (x1 - x0) * 2), dtype=np.uint8)
    poly = np.rint((lid - [x0, y0]) * 2.0 + 0.5).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255, lineType=cv2.LINE_AA)
    mask = (
        cv2.resize(mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        / 255.0
    )
    mask *= cv2.GaussianBlur(mask, (5, 5), 0.9)

    u, v = axis / rx
    dx = np.arange(x0, x1, dtype=np.float32)[None, :] - center[0]
    dy = np.arange(y0, y1, dtype=np.float32)[:, None] - center[1]
    r = np.sqrt(((dx * u + dy * v) / rx) ** 2 + ((dy * u - dx * v) / ry) ** 2)
    # Pupil protection is independent of the outer iris diameter control.
    mask *= _ramp(0.29, 0.46, r) * (1.0 - _ramp(0.77, 1.01, r / scale)) * visible
    if float(mask.max()) < 0.02:
        return None
    return x0, y0, mask


def regions(
    points: np.ndarray | None, scale: float = 1.0
) -> list[tuple[int, int, np.ndarray]]:
    if points is None:
        return []
    return [
        result
        for ix, ids in EYES
        if (result := eye_mask(points, ix, ids, scale)) is not None
    ]


def _search_lateral_limbus(
    contrast_field: np.ndarray,
    lid_valid_flat: np.ndarray,
    cx_local: float,
    cy_local: float,
    rx_0: float,
    ry_0: float,
    hx: float,
    hy: float,
    dx_vals: np.ndarray,
    dy_vals: np.ndarray,
    r_scales: np.ndarray,
    cx_prior: float,
    cy_prior: float,
    cos_vals: np.ndarray,
    sin_vals: np.ndarray,
) -> tuple[float, float, float, float]:
    """Vectorized lateral-arc Daugman limbus search over ``(dx, dy, r_scale)``."""
    h, w = contrast_field.shape
    nx, ny = -hy, hx  # perpendicular to horizontal eye axis
    aspect = ry_0 / max(rx_0, 1e-4)

    # Candidate grid: shape (C, 1) where C = len(dx) * len(dy) * len(r_scales)
    g_dx, g_dy, g_rs = np.meshgrid(dx_vals, dy_vals, r_scales, indexing="ij")
    cand_cx = (cx_local + g_dx.ravel())[:, None]
    cand_cy = (cy_local + g_dy.ravel())[:, None]
    cand_rx = (rx_0 * g_rs.ravel())[:, None]
    cand_ry = cand_rx * aspect
    cand_rs = g_rs.ravel()

    # Arc offsets along eye-aligned horizontal/vertical directions: shape (1, A)
    cos_a = cos_vals[None, :]
    sin_a = sin_vals[None, :]

    # Sample at r - 1.5 (inner iris), r (border), and r + 1.5 (outer sclera)
    r_in_x = np.maximum(cand_rx - 1.5, 2.0)
    r_in_y = np.maximum(cand_ry - 1.5, 2.0)
    r_out_x = cand_rx + 1.5
    r_out_y = cand_ry + 1.5

    def _pts(rad_x: np.ndarray, rad_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lx = rad_x * cos_a
        ly = rad_y * sin_a
        return cand_cx + lx * hx + ly * nx, cand_cy + lx * hy + ly * ny

    mx, my = _pts(cand_rx, cand_ry)
    ix, iy = _pts(r_in_x, r_in_y)
    ox, oy = _pts(r_out_x, r_out_y)

    in_bounds = (
        (ix >= 1.0)
        & (ix <= w - 2.0)
        & (iy >= 1.0)
        & (iy <= h - 2.0)
        & (ox >= 1.0)
        & (ox <= w - 2.0)
        & (oy >= 1.0)
        & (oy <= h - 2.0)
    )
    mx_i = np.clip(np.rint(mx).astype(np.int32), 0, w - 1)
    my_i = np.clip(np.rint(my).astype(np.int32), 0, h - 1)
    valid = in_bounds & lid_valid_flat[my_i * w + mx_i]
    vis_count = valid.sum(axis=1)

    b_in = _bilinear_sample(contrast_field, ix, iy)
    b_out = _bilinear_sample(contrast_field, ox, oy)
    diff = np.where(valid, b_out - b_in, 0.0)
    mean_step = diff.sum(axis=1) / np.maximum(vis_count, 1)

    # Require enough visible lateral arc samples and a positive outward step.
    min_vis = max(4, int(len(cos_vals) * 0.22))
    prior_dx = cand_cx[:, 0] - cx_prior
    prior_dy = cand_cy[:, 0] - cy_prior
    prior_pen = 0.025 * (
        (prior_dx * prior_dx + prior_dy * prior_dy) / max(rx_0 * rx_0, 1.0)
        + 1.4 * (cand_rs - 1.0) ** 2
    )
    scores = np.where(vis_count >= min_vis, mean_step - prior_pen, -1e9)
    best_idx = int(np.argmax(scores))
    if scores[best_idx] <= -1e8:
        return cx_local, cy_local, 1.0, 0.0
    return (
        float(cand_cx[best_idx, 0]),
        float(cand_cy[best_idx, 0]),
        float(cand_rs[best_idx]),
        float(max(0.0, mean_step[best_idx])),
    )


def _oklab_dist(patch_oklab: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Fast Euclidean distance in Oklab space for small eye ROI patches."""
    diff = patch_oklab - ref[None, None, :]
    return np.sqrt(np.sum(diff * diff, axis=2)).astype(np.float32)


def _analyze_single_eye(
    rgb_512_np: np.ndarray | None,
    points: np.ndarray,
    eye_slot: int,
    index: int,
    ids: tuple[int, ...],
    scale: float = 1.0,
    auto_fit: bool = True,
    temporal_state: IrisTemporalState | None = None,
    update_temporal: bool = True,
    *,
    reuse_temporal: bool = False,
    frame_number: int | None = None,
    roi_offset: tuple[int, int] = (0, 0),
    compute_quality: bool = True,
    opening: _OpeningLimits = _OPENING_478,
) -> EyeRegion | None:
    """Build a refined 512x512 ``EyeRegion`` using 478 neural iris landmarks plus pixel refinement."""
    geom = _validate_eye_geometry(points, index, ids, opening)
    if geom is None:
        return None
    lid, center, axis, rx_0, ry_0, width, _aperture, visible = geom

    x0, y0, x1, y1 = _eye_roi_bounds(lid, center, rx_0, ry_0)
    roi_w = x1 - x0
    roi_h = y1 - y0
    if roi_w < 8 or roi_h < 8:
        return None

    # 2x antialiased eyelid polygon coverage + inward feathering (4x fewer pixels than 4x).
    lid_hi = np.zeros((roi_h * 2, roi_w * 2), dtype=np.uint8)
    poly = np.rint((lid - [x0, y0]) * 2.0 + 0.5).astype(np.int32)
    cv2.fillPoly(lid_hi, [poly], 255, lineType=cv2.LINE_AA)
    lid_cov = (
        cv2.resize(lid_hi, (roi_w, roi_h), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        / 255.0
    )
    lid_mask = lid_cov * cv2.GaussianBlur(lid_cov, (5, 5), 0.9)

    u, v = axis / rx_0
    eye_h = (lid[8] - lid[0]) / width
    hx, hy = float(eye_h[0]), float(eye_h[1])

    xs_grid = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys_grid = np.arange(y0, y1, dtype=np.float32)[:, None]

    def _compute_r_norm(c_x: float, c_y: float, r_x: float, r_y: float) -> np.ndarray:
        ddx = xs_grid - c_x
        ddy = ys_grid - c_y
        return np.sqrt(
            ((ddx * u + ddy * v) / max(r_x, 1e-4)) ** 2
            + ((ddy * u - ddx * v) / max(r_y, 1e-4)) ** 2
        ).astype(np.float32)

    cx = float(center[0])
    cy = float(center[1])
    rx = rx_0
    ry = ry_0
    pupil_r_ratio = 0.36
    sclera_lin_rgb = np.array([0.72, 0.72, 0.72], dtype=np.float32)
    sclera_luma = 0.85
    sclera_confidence = 0.0
    iris_oklab_median = np.array([0.50, 0.0, 0.0], dtype=np.float32)
    quality = float(np.clip(visible, 0.0, 1.0))

    if rgb_512_np is None or not auto_fit:
        r_norm = _compute_r_norm(cx, cy, rx, ry)
        alpha = (
            lid_mask
            * _ramp(0.29, 0.46, r_norm)
            * (1.0 - _ramp(0.77, 1.01, r_norm / scale))
            * visible
        ).astype(np.float32)
        if float(alpha.max()) < 0.02:
            return None
        return EyeRegion(
            eye_index=eye_slot,
            x0=x0,
            y0=y0,
            alpha=alpha,
            r_norm=r_norm,
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            pupil_r_ratio=pupil_r_ratio,
            sclera_lin_rgb=sclera_lin_rgb,
            sclera_luma=sclera_luma,
            sclera_confidence=sclera_confidence,
            iris_oklab_median=iris_oklab_median,
            quality=quality,
            visible=visible,
        )

    # --- Pixel-level refinement on the 512x512 eye patch ---
    ox, oy = roi_offset
    sy0, sy1 = y0 - oy, y1 - oy
    sx0, sx1 = x0 - ox, x1 - ox
    if sy0 < 0 or sx0 < 0 or sy1 > rgb_512_np.shape[0] or sx1 > rgb_512_np.shape[1]:
        return None
    patch_u8 = rgb_512_np[sy0:sy1, sx0:sx1]
    if patch_u8.dtype == np.uint8:
        patch_lin = _SRGB_U8_TO_LINEAR_LUT[patch_u8]
    else:
        patch_lin = _srgb_to_linear_np(patch_u8.astype(np.float32) / 255.0)
    patch_oklab = _linear_rgb_to_oklab_np(patch_lin)
    L_map = patch_oklab[..., 0]
    a_map = patch_oklab[..., 1]
    b_map = patch_oklab[..., 2]
    C_map = np.hypot(a_map, b_map).astype(np.float32)

    r_init = _compute_r_norm(cx, cy, rx_0, ry_0)

    # 1. Sample eyelid skin reference from ring just outside eyelid polygon.
    lid_bin = (lid_cov > 0.35).astype(np.uint8)
    skin_ring = (
        (cv2.dilate(lid_bin, _SKIN_RING_K_OUTER) > 0)
        & ~(cv2.dilate(lid_bin, _SKIN_RING_K_INNER) > 0)
        & (L_map > 0.18)
        & (L_map < 0.94)
    )
    skin_oklab: np.ndarray | None = None
    if int(np.count_nonzero(skin_ring)) >= 18:
        skin_oklab = np.median(patch_oklab[skin_ring], axis=0).astype(np.float32)

    # 2. Initial iris core estimate (used as fallback if refined stroma is empty).
    init_iris_mask = (
        (r_init < 0.78) & (lid_cov > 0.65) & (L_map > 0.09) & (L_map < 0.88)
    )

    # 3. White-sclera vs. colored/dark-iris lateral-arc circle search (coarse -> fine)
    # anchored tightly to FaceLandmark478's neural iris prior. Clamp sclera chroma
    # overflow so pale/gray irises against warm/bloodshot sclera keep full L step.
    c_iris_init = (
        float(np.median(C_map[init_iris_mask]))
        if int(np.count_nonzero(init_iris_mask)) >= 8
        else 0.0
    )
    contrast_raw = (L_map + 0.95 * np.maximum(0.0, c_iris_init - C_map)).astype(
        np.float32
    )
    contrast_field = cv2.GaussianBlur(contrast_raw, (3, 3), 0.7)
    lid_valid_flat = np.ascontiguousarray(lid_cov > 0.52).ravel()

    cx_loc_0 = cx - x0
    cy_loc_0 = cy - y0
    best_cx, best_cy, best_rs, raw_step = _search_lateral_limbus(
        contrast_field,
        lid_valid_flat,
        cx_loc_0,
        cy_loc_0,
        rx_0,
        ry_0,
        hx,
        hy,
        _COARSE_OFFSETS,
        _COARSE_OFFSETS,
        _COARSE_R_SCALES,
        cx_loc_0,
        cy_loc_0,
        _COARSE_LATERAL_COS,
        _COARSE_LATERAL_SIN,
    )
    if raw_step > 0.03:
        fine_rs = np.clip(best_rs + _FINE_R_DELTAS, 0.70, 1.28).astype(np.float32)
        best_cx, best_cy, best_rs, raw_step = _search_lateral_limbus(
            contrast_field,
            lid_valid_flat,
            best_cx,
            best_cy,
            rx_0,
            ry_0,
            hx,
            hy,
            _FINE_OFFSETS,
            _FINE_OFFSETS,
            fine_rs,
            cx_loc_0,
            cy_loc_0,
            _LATERAL_COS,
            _LATERAL_SIN,
        )

    fit_conf = float(_ramp(0.035, 0.14, raw_step))
    cx = cx + fit_conf * (best_cx - cx_loc_0)
    cy = cy + fit_conf * (best_cy - cy_loc_0)
    rx_fitted = rx_0 * (1.0 + fit_conf * (best_rs - 1.0))
    ry_fitted = ry_0 * (1.0 + fit_conf * (best_rs - 1.0))

    # Clamp fitted radii safely around 478's neural iris estimate.
    rx = float(np.clip(rx_fitted, max(3.0, rx_0 * 0.70), min(40.0, rx_0 * 1.28)))
    ry = float(np.clip(ry_fitted, max(3.0, ry_0 * 0.70), min(40.0, ry_0 * 1.28)))

    use_ema = temporal_state is not None and (update_temporal or reuse_temporal)
    can_mutate_temporal = bool(update_temporal)

    # Smooth relative iris radius ratio over time in video playback to avoid breathing.
    if use_ema and temporal_state is not None and width >= 12.0:
        cur_ratio = rx / width
        smooth_ratio: float | None = None
        with temporal_state.lock:
            if update_temporal:
                if frame_number is not None and frame_number >= 0:
                    last_fn = temporal_state.last_frame_number
                    if last_fn is not None:
                        if frame_number > last_fn + 12 or frame_number < last_fn - 32:
                            # Genuine forward discontinuity or large backward seek -> reset EMA
                            temporal_state.radius_ratio.clear()
                            temporal_state.pupil_ratio.clear()
                            temporal_state.sclera_wb.clear()
                            temporal_state.last_frame_number = frame_number
                            can_mutate_temporal = True
                        elif frame_number < last_fn:
                            # Out-of-order lagging worker frame:
                            # do not regress last_frame_number or wipe/corrupt newer EMA state.
                            can_mutate_temporal = False
                        else:
                            temporal_state.last_frame_number = frame_number
                            can_mutate_temporal = True
                    else:
                        temporal_state.last_frame_number = frame_number
                        can_mutate_temporal = True
                if can_mutate_temporal:
                    prev_ratio = temporal_state.radius_ratio.get(eye_slot)
                    if (
                        prev_ratio is not None
                        and 0.09 < prev_ratio < 0.39
                        and abs(cur_ratio - prev_ratio) <= 0.08
                    ):
                        smooth_ratio = 0.65 * prev_ratio + 0.35 * cur_ratio
                    else:
                        smooth_ratio = cur_ratio
                    temporal_state.radius_ratio[eye_slot] = smooth_ratio
                else:
                    prev_ratio = temporal_state.radius_ratio.get(eye_slot)
                    if (
                        prev_ratio is not None
                        and 0.09 < prev_ratio < 0.39
                        and abs(cur_ratio - prev_ratio) <= 0.12
                    ):
                        smooth_ratio = prev_ratio
            elif reuse_temporal:
                prev_ratio = temporal_state.radius_ratio.get(eye_slot)
                if (
                    prev_ratio is not None
                    and 0.09 < prev_ratio < 0.39
                    and abs(cur_ratio - prev_ratio) <= 0.12
                ):
                    smooth_ratio = prev_ratio
        if smooth_ratio is not None:
            aspect = ry / max(rx, 1e-4)
            rx = float(np.clip(smooth_ratio * width, 3.0, 40.0))
            ry = float(np.clip(rx * aspect, 3.0, 40.0))

    r_norm = _compute_r_norm(cx, cy, rx, ry)

    # 4. Stroma reference (prefer unshadowed lower/mid stroma) & adaptive pupil detection.
    patch_max = patch_u8.max(axis=2)
    stroma_sel = (
        (r_norm >= 0.48)
        & (r_norm <= 0.82)
        & (lid_cov > 0.60)
        & (L_map > 0.06)
        & (L_map < 0.88)
        & (patch_max < 238)
    )
    lit_stroma_sel = stroma_sel & (ys_grid >= cy - 0.15 * ry)
    if int(np.count_nonzero(lit_stroma_sel)) >= 8:
        iris_oklab_median = np.median(patch_oklab[lit_stroma_sel], axis=0).astype(
            np.float32
        )
    elif int(np.count_nonzero(stroma_sel)) >= 8:
        iris_oklab_median = np.median(patch_oklab[stroma_sel], axis=0).astype(
            np.float32
        )
    elif int(np.count_nonzero(init_iris_mask)) >= 8:
        iris_oklab_median = np.median(patch_oklab[init_iris_mask], axis=0).astype(
            np.float32
        )
    L_stroma = float(iris_oklab_median[0])

    adaptive_pupil = False
    pupil_cx = cx
    pupil_cy = cy
    if L_stroma > 0.16:
        dark_thresh = min(L_stroma * 0.62, L_stroma - 0.07)
        pupil_cand = (
            (r_norm <= 0.60) & (lid_cov > 0.45) & (L_map < dark_thresh)
        ).astype(np.uint8)
        if int(np.count_nonzero(pupil_cand)) >= 6:
            _num_lbl, lbl_img, stats, centroids = cv2.connectedComponentsWithStats(
                pupil_cand, connectivity=8
            )
            core_lbls = np.unique(lbl_img[(r_norm <= 0.25) & (lbl_img > 0)])
            if core_lbls.size > 0:
                areas = stats[core_lbls, cv2.CC_STAT_AREA].astype(np.float32)
                pupil_area = float(areas.sum())
                if pupil_area >= 6.0:
                    equiv_r = math.sqrt(pupil_area / math.pi)
                    denom_r = math.sqrt(max(rx * ry, 1.0))
                    pupil_r_ratio = float(np.clip(equiv_r / denom_r, 0.22, 0.54))
                    adaptive_pupil = True
                    # Refine pupil center gently (clamped within 0.18 * r) for off-axis gaze
                    c_xy = centroids[core_lbls]
                    p_x_abs = float((c_xy[:, 0] * areas).sum() / pupil_area) + float(x0)
                    p_y_abs = float((c_xy[:, 1] * areas).sum() / pupil_area) + float(y0)
                    max_p_shift = 0.18 * max(rx, ry)
                    pdx = p_x_abs - cx
                    pdy = p_y_abs - cy
                    p_dist = math.hypot(pdx, pdy)
                    if p_dist > max_p_shift and p_dist > 1e-6:
                        scale_p = max_p_shift / p_dist
                        pdx *= scale_p
                        pdy *= scale_p
                    pupil_cx = cx + pdx
                    pupil_cy = cy + pdy

    if adaptive_pupil and use_ema and temporal_state is not None:
        smooth_pupil: float | None = None
        with temporal_state.lock:
            if update_temporal and can_mutate_temporal:
                prev_p = temporal_state.pupil_ratio.get(eye_slot)
                if prev_p is not None and abs(pupil_r_ratio - prev_p) <= 0.12:
                    smooth_pupil = 0.70 * prev_p + 0.30 * pupil_r_ratio
                else:
                    smooth_pupil = pupil_r_ratio
                temporal_state.pupil_ratio[eye_slot] = smooth_pupil
            elif reuse_temporal or (update_temporal and not can_mutate_temporal):
                prev_p = temporal_state.pupil_ratio.get(eye_slot)
                if prev_p is not None and abs(pupil_r_ratio - prev_p) <= 0.12:
                    smooth_pupil = prev_p
        if smooth_pupil is not None:
            pupil_r_ratio = float(np.clip(smooth_pupil, 0.22, 0.54))

    if adaptive_pupil:
        r_pupil = (
            _compute_r_norm(pupil_cx, pupil_cy, rx, ry)
            if (pupil_cx != cx or pupil_cy != cy)
            else r_norm
        )
        pupil_cutout = _ramp(pupil_r_ratio * 0.88, pupil_r_ratio * 1.28, r_pupil)
    else:
        pupil_cutout = _ramp(0.29, 0.46, r_norm)

    # 5. Clean sclera sampling outside snapped iris circle inside eyelid opening.
    sclera_cand = (
        (lid_cov > 0.65)
        & (r_norm > 1.15)
        & (L_map > max(0.22, L_stroma + 0.04))
        & (patch_max < 252)
    )
    n_sclera_cand = int(np.count_nonzero(sclera_cand))
    sclera_oklab: np.ndarray | None = None
    if n_sclera_cand >= 10:
        cand_L = L_map[sclera_cand]
        cand_C = C_map[sclera_cand]
        sclera_score = cand_L - 1.4 * cand_C
        cutoff = float(np.percentile(sclera_score, 65.0))
        top_mask = sclera_score >= cutoff
        if int(np.count_nonzero(top_mask)) >= 6:
            cand_lin = patch_lin[sclera_cand][top_mask]
            cand_lab = patch_oklab[sclera_cand][top_mask]
            sclera_lin_rgb = np.median(cand_lin, axis=0).astype(np.float32)
            sclera_oklab = np.median(cand_lab, axis=0).astype(np.float32)
            sclera_luma = float(np.clip(sclera_oklab[0], 0.35, 0.99))
            n_top = int(np.count_nonzero(top_mask))
            sclera_confidence = float(
                _ramp(6.0, 28.0, float(n_top))
                * _ramp(0.04, 0.16, sclera_luma - L_stroma)
            )

    # Temporal smoothing for normalized sclera white balance in video playback.
    if use_ema and temporal_state is not None and sclera_confidence > 0.20:
        s_luma_lin = max(1e-5, float(sclera_lin_rgb @ LUMA_WEIGHTS))
        cur_wb = np.clip(sclera_lin_rgb / s_luma_lin, 0.65, 1.45).astype(np.float32)
        smooth_wb: np.ndarray | None = None
        with temporal_state.lock:
            if update_temporal and can_mutate_temporal:
                prev_wb = temporal_state.sclera_wb.get(eye_slot)
                if (
                    prev_wb is not None
                    and float(np.linalg.norm(cur_wb - prev_wb)) <= 0.28
                ):
                    smooth_wb = (0.75 * prev_wb + 0.25 * cur_wb).astype(np.float32)
                else:
                    smooth_wb = cur_wb
                temporal_state.sclera_wb[eye_slot] = smooth_wb
            elif reuse_temporal or (update_temporal and not can_mutate_temporal):
                prev_wb = temporal_state.sclera_wb.get(eye_slot)
                if prev_wb is not None:
                    smooth_wb = prev_wb.copy()
        if smooth_wb is not None:
            sclera_lin_rgb = (smooth_wb * s_luma_lin).astype(np.float32)

    # 6. Soft tissue gating (sclera & eyelid-skin bleed suppression).
    outer_falloff = 1.0 - _ramp(0.79, 1.02, r_norm / scale)
    alpha = (lid_mask * pupil_cutout * outer_falloff * visible).astype(np.float32)

    tissue_keep = np.ones((roi_h, roi_w), dtype=np.float32)
    diff_iris = _oklab_dist(patch_oklab, iris_oklab_median)

    if (
        sclera_oklab is not None
        and sclera_confidence > 0.15
        and (sclera_luma - L_stroma) > 0.06
    ):
        diff_sclera = _oklab_dist(patch_oklab, sclera_oklab)
        outer_zone = _ramp(0.72, 0.90, r_norm)
        bright_enough = _ramp(
            0.45 * (L_stroma + sclera_luma),
            0.70 * sclera_luma + 0.30 * L_stroma,
            L_map,
        )
        sclera_closer = _ramp(0.90, 0.45, diff_sclera / (diff_iris + 1e-4))
        sclera_reject = sclera_confidence * outer_zone * bright_enough * sclera_closer
        tissue_keep *= np.clip(1.0 - sclera_reject, 0.0, 1.0)

    if skin_oklab is not None:
        skin_iris_sep = float(np.linalg.norm(skin_oklab - iris_oklab_median))
        if skin_iris_sep > 0.10:
            diff_skin = _oklab_dist(patch_oklab, skin_oklab)
            sep_conf = float(_ramp(0.10, 0.22, skin_iris_sep))
            lid_border = np.maximum(
                1.0 - _ramp(0.55, 0.96, lid_mask), _ramp(0.76, 0.95, r_norm)
            )
            skin_closer = _ramp(0.78, 0.35, diff_skin / (diff_iris + 1e-4))
            skin_reject = sep_conf * lid_border * skin_closer
            tissue_keep *= np.clip(1.0 - skin_reject, 0.0, 1.0)

    tissue_keep = cv2.GaussianBlur(tissue_keep, (3, 3), 0.6)
    alpha = (alpha * tissue_keep).astype(np.float32)

    if float(alpha.max()) < 0.02:
        return None

    # 7. Eye quality metric (for multi-face weighting & picking sharpest thumbnail).
    if compute_quality:
        gray_u8 = cv2.cvtColor(patch_u8, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray_u8, cv2.CV_32F)
        iris_px_mask = alpha > 0.35
        iris_px_count = int(np.count_nonzero(iris_px_mask))
        if iris_px_count >= 12:
            sharpness = float(np.var(lap[iris_px_mask]))
        else:
            sharpness = float(np.var(lap))
        sharp_score = float(_ramp(15.0, 600.0, sharpness))
        size_score = float(_ramp(40.0, 480.0, float(iris_px_count)))
        quality = float(
            np.clip(
                0.35 * visible
                + 0.25 * size_score
                + 0.25 * sharp_score
                + 0.15 * sclera_confidence,
                0.05,
                1.0,
            )
        )

    return EyeRegion(
        eye_index=eye_slot,
        x0=x0,
        y0=y0,
        alpha=alpha,
        r_norm=r_norm,
        cx=cx,
        cy=cy,
        rx=rx,
        ry=ry,
        pupil_r_ratio=pupil_r_ratio,
        sclera_lin_rgb=sclera_lin_rgb,
        sclera_luma=sclera_luma,
        sclera_confidence=sclera_confidence,
        iris_oklab_median=iris_oklab_median,
        quality=quality,
        visible=visible,
    )


def analyze_eyes(
    rgb_512_np: np.ndarray | None,
    points: np.ndarray | None,
    scale: float = 1.0,
    auto_fit: bool = True,
    temporal_state: IrisTemporalState | None = None,
    update_temporal: bool = True,
    *,
    reuse_temporal: bool = False,
    frame_number: int | None = None,
    roi_offset: tuple[int, int] = (0, 0),
    compute_quality: bool = True,
    opening: _OpeningLimits = _OPENING_478,
) -> list[EyeRegion]:
    """Analyze visible eyes on a 512x512 RGB image using 478 neural landmarks and optional pixel refinement."""
    if points is None:
        return []
    results: list[EyeRegion] = []
    for eye_slot, (ix, ids) in enumerate(EYES):
        region = _analyze_single_eye(
            rgb_512_np,
            points,
            eye_slot,
            ix,
            ids,
            scale=scale,
            auto_fit=auto_fit,
            temporal_state=temporal_state,
            update_temporal=update_temporal,
            reuse_temporal=reuse_temporal,
            frame_number=frame_number,
            roi_offset=roi_offset,
            compute_quality=compute_quality,
            opening=opening,
        )
        if region is not None:
            results.append(region)
    return results


# ---------------------------------------------------------------------------
# Phase 2: Input-face / embedding iris profile extraction, aggregation & cache
# ---------------------------------------------------------------------------


def _get_function_worker(worker_or_mw: Any) -> Any:
    if hasattr(worker_or_mw, "face_landmark_detectors"):
        return worker_or_mw
    fw = getattr(worker_or_mw, "function_worker", None)
    if fw is not None:
        return fw
    mw = getattr(worker_or_mw, "main_window", None)
    if mw is not None:
        return getattr(mw, "function_worker", None)
    return None


def _get_main_window(worker_or_mw: Any) -> Any:
    mw = getattr(worker_or_mw, "main_window", None)
    if mw is not None:
        return mw
    if hasattr(worker_or_mw, "input_faces") or hasattr(
        worker_or_mw, "merged_embeddings"
    ):
        return worker_or_mw
    return None


def _is_valid_478_points(points: Any) -> np.ndarray | None:
    """Validate a (478, 2) 512x512 landmark array with plausible bounds and inter-ocular span."""
    if points is None:
        return None
    try:
        arr = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < 478 or arr.shape[1] < 2:
        return None
    pts = arr[:478, :2]
    if not np.isfinite(pts).all() or np.all(pts == 0):
        return None
    # Both iris centers and eye contours must lie within the 512x512 crop bounds.
    for ix, ids in EYES:
        iris_pts = pts[ix : ix + 5]
        lid_pts = pts[list(ids)]
        if (
            float(iris_pts.min()) < 0.0
            or float(iris_pts.max()) > 512.0
            or float(lid_pts.min()) < 0.0
            or float(lid_pts.max()) > 512.0
        ):
            return None
    span = float(np.linalg.norm(pts[468] - pts[473]))
    if not 50.0 <= span <= 300.0:
        return None
    return pts


def _detect_from_worker(
    worker_or_mw: Any, rgb_256_nchw: torch.Tensor
) -> np.ndarray | None:
    """Run ``FaceLandmark478`` through VisoMaster's GPU-accelerated ``FaceLandmarkDetectors``."""
    fw = _get_function_worker(worker_or_mw)
    fld = getattr(fw, "face_landmark_detectors", None)
    if fld is None:
        return None
    return fld.detect_face_landmark_478_aligned(rgb_256_nchw)


def _encode_eye_thumbnail_b64(rgb512: np.ndarray, eye: EyeRegion) -> str:
    """Crop a centered 64x48 RGB close-up of ``eye`` and encode it as base64 PNG."""
    half_w = max(18.0, eye.rx * 1.9)
    half_h = half_w * 0.75
    x0 = max(0, round(eye.cx - half_w))
    x1 = min(rgb512.shape[1], round(eye.cx + half_w))
    y0 = max(0, round(eye.cy - half_h))
    y1 = min(rgb512.shape[0], round(eye.cy + half_h))
    if x1 - x0 < 8 or y1 - y0 < 6:
        return ""
    crop_rgb = rgb512[y0:y1, x0:x1]
    interp = cv2.INTER_AREA if crop_rgb.shape[1] > 64 else cv2.INTER_CUBIC
    thumb_rgb = cv2.resize(crop_rgb, (64, 48), interpolation=interp)
    thumb_bgr = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", thumb_bgr)
    if not ok:
        return ""
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return encoded if len(encoded) <= _MAX_THUMBNAIL_B64_LEN else ""


def sanitize_profile(
    data: Any, *, validate_thumbnail: bool = True
) -> dict[str, Any] | None:
    """Validate and sanitize a serialized ``iris_profile`` dictionary."""
    if isinstance(data, _RuntimeIrisProfile):
        return dict(data)
    if not isinstance(data, dict):
        return None

    def _clean_rgb(val: Any) -> list[float] | None:
        if not isinstance(val, (list, tuple)) or len(val) != 3:
            return None
        try:
            nums = [float(v) for v in val]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in nums):
            return None
        return [float(np.clip(v, 0.0, 255.0)) for v in nums]

    def _clean_lin(val: Any, fallback_rgb: list[float]) -> list[float]:
        if isinstance(val, (list, tuple)) and len(val) == 3:
            try:
                nums = [float(v) for v in val]
                if all(math.isfinite(v) for v in nums):
                    return [float(np.clip(v, 0.0, 1.0)) for v in nums]
            except (TypeError, ValueError):
                pass
        lin = _srgb_to_linear_np(np.asarray(fallback_rgb, dtype=np.float32) / 255.0)
        return [float(lin[0]), float(lin[1]), float(lin[2])]

    rgb = _clean_rgb(data.get("rgb"))
    if rgb is None:
        return None
    lin_rgb = _clean_lin(data.get("linear_rgb"), rgb)
    inner_rgb = _clean_rgb(data.get("inner_rgb")) or list(rgb)
    outer_rgb = _clean_rgb(data.get("outer_rgb")) or list(rgb)

    try:
        lightness_ratio = float(data.get("lightness_ratio", 0.45))
        if not math.isfinite(lightness_ratio):
            lightness_ratio = 0.45
    except (TypeError, ValueError):
        lightness_ratio = 0.45
    lightness_ratio = float(np.clip(lightness_ratio, 0.12, 0.90))

    try:
        quality = float(data.get("quality", 0.5))
        if not math.isfinite(quality):
            quality = 0.5
    except (TypeError, ValueError):
        quality = 0.5
    quality = float(np.clip(quality, 0.0, 1.0))

    try:
        sample_count = max(1, int(data.get("sample_count", 1)))
    except (TypeError, ValueError):
        sample_count = 1

    thumb = data.get("thumbnail_png_b64", "")
    if not isinstance(thumb, str) or len(thumb) > _MAX_THUMBNAIL_B64_LEN:
        thumb = ""
    elif thumb and validate_thumbnail:
        try:
            raw = base64.b64decode(thumb, validate=True)
            if not raw.startswith(b"\x89PNG"):
                thumb = ""
        except (ValueError, binascii.Error):
            thumb = ""

    source_label = str(data.get("source_label", "") or "")[:120]
    return {
        "version": 1,
        "rgb": rgb,
        "linear_rgb": lin_rgb,
        "inner_rgb": inner_rgb,
        "outer_rgb": outer_rgb,
        "lightness_ratio": lightness_ratio,
        "sclera_wb_applied": bool(data.get("sclera_wb_applied", False)),
        "quality": quality,
        "sample_count": sample_count,
        "source_label": source_label,
        "thumbnail_png_b64": thumb,
    }


def sample_photo_profile(
    rgb512: np.ndarray,
    detect_fn: Callable[[torch.Tensor], np.ndarray | None],
    *,
    include_thumbnail: bool = True,
    source_label: str = "",
) -> dict[str, Any] | None:
    """Extract a sclera-white-balanced 2-zone iris profile from a 512x512 RGB aligned face."""
    rgb256 = cv2.resize(rgb512, (256, 256), interpolation=cv2.INTER_AREA)
    tensor_256 = (
        torch.from_numpy(np.ascontiguousarray(rgb256.transpose(2, 0, 1)))
        .float()
        .div_(255.0)
        .unsqueeze(0)
    )
    points = detect_fn(tensor_256)
    eyes = analyze_eyes(
        rgb512, points, scale=0.96, auto_fit=True, update_temporal=False
    )
    if not eyes:
        return None

    eye_lin_samples: list[np.ndarray] = []
    inner_lin_samples: list[np.ndarray] = []
    outer_lin_samples: list[np.ndarray] = []
    l_ratios: list[float] = []
    weights: list[float] = []
    wb_any = False
    best_eye: EyeRegion | None = None
    best_quality = -1.0

    for eye in eyes:
        patch_u8 = rgb512[
            eye.y0 : eye.y0 + eye.alpha.shape[0],
            eye.x0 : eye.x0 + eye.alpha.shape[1],
        ]
        patch_lin = _srgb_to_linear_np(patch_u8.astype(np.float32) / 255.0)
        patch_oklab = _linear_rgb_to_oklab_np(patch_lin)
        L_map = patch_oklab[..., 0]
        C_map = np.hypot(patch_oklab[..., 1], patch_oklab[..., 2])

        # Exclude dark pupil core and bright specular glints.
        l_spec_cut = min(
            0.88,
            max(float(eye.iris_oklab_median[0]) + 0.24, 0.72),
        )
        is_glint = ((L_map > l_spec_cut) & (C_map < 0.08)) | (
            patch_u8.max(axis=2) >= 232
        )
        ok = (eye.alpha > 0.45) & (L_map > 0.08) & (L_map < 0.90) & (~is_glint)
        if int(np.count_nonzero(ok)) < 12:
            continue

        # Trim extreme dark/bright tails inside the iris annulus.
        lo_l, hi_l = np.percentile(L_map[ok], [12, 82])
        ok_trim = ok & (L_map >= lo_l) & (L_map <= hi_l)
        if int(np.count_nonzero(ok_trim)) < 8:
            ok_trim = ok

        med_lin = np.median(patch_lin[ok_trim], axis=0).astype(np.float32)

        inner_mask = ok_trim & (eye.r_norm < 0.56)
        outer_mask = ok_trim & (eye.r_norm >= 0.56) & (eye.r_norm <= 0.86)
        inner_lin = (
            np.median(patch_lin[inner_mask], axis=0).astype(np.float32)
            if int(np.count_nonzero(inner_mask)) >= 6
            else med_lin.copy()
        )
        outer_lin = (
            np.median(patch_lin[outer_mask], axis=0).astype(np.float32)
            if int(np.count_nonzero(outer_mask)) >= 6
            else med_lin.copy()
        )

        # Sclera white balance (chromatic adaptation back to neutral D65 reflectance).
        if eye.sclera_confidence > 0.18:
            s_luma_lin = max(1e-5, float(eye.sclera_lin_rgb @ LUMA_WEIGHTS))
            wb_norm = np.clip(eye.sclera_lin_rgb / s_luma_lin, 0.65, 1.45)
            wb_gain = 1.0 + (0.85 * eye.sclera_confidence) * (wb_norm - 1.0)
            med_lin = np.clip(med_lin / wb_gain, 0.0, 1.0)
            inner_lin = np.clip(inner_lin / wb_gain, 0.0, 1.0)
            outer_lin = np.clip(outer_lin / wb_gain, 0.0, 1.0)
            wb_any = True

        med_oklab = _linear_rgb_to_oklab_np(med_lin)
        denom_l = max(0.58, eye.sclera_luma) if eye.sclera_confidence > 0.18 else 0.82
        l_ratio = float(np.clip(med_oklab[0] / denom_l, 0.14, 0.86))

        eye_lin_samples.append(med_lin)
        inner_lin_samples.append(inner_lin)
        outer_lin_samples.append(outer_lin)
        l_ratios.append(l_ratio)
        weights.append(max(0.05, eye.quality))
        if eye.quality > best_quality:
            best_quality = eye.quality
            best_eye = eye

    if not eye_lin_samples:
        return None

    w_arr = np.asarray(weights, dtype=np.float32)
    w_arr /= float(w_arr.sum())
    agg_lin = np.sum(np.stack(eye_lin_samples, axis=0) * w_arr[:, None], axis=0)
    agg_inner_lin = np.sum(np.stack(inner_lin_samples, axis=0) * w_arr[:, None], axis=0)
    agg_outer_lin = np.sum(np.stack(outer_lin_samples, axis=0) * w_arr[:, None], axis=0)
    agg_l_ratio = float(np.sum(np.asarray(l_ratios, dtype=np.float32) * w_arr))

    agg_rgb = (_linear_to_srgb_np(agg_lin) * 255.0).tolist()
    agg_inner_rgb = (_linear_to_srgb_np(agg_inner_lin) * 255.0).tolist()
    agg_outer_rgb = (_linear_to_srgb_np(agg_outer_lin) * 255.0).tolist()

    thumb_b64 = (
        _encode_eye_thumbnail_b64(rgb512, best_eye)
        if include_thumbnail and best_eye is not None
        else ""
    )

    return sanitize_profile(
        {
            "version": 1,
            "rgb": agg_rgb,
            "linear_rgb": [float(agg_lin[0]), float(agg_lin[1]), float(agg_lin[2])],
            "inner_rgb": agg_inner_rgb,
            "outer_rgb": agg_outer_rgb,
            "lightness_ratio": agg_l_ratio,
            "sclera_wb_applied": wb_any,
            "quality": float(max(weights)),
            "sample_count": len(eye_lin_samples),
            "source_label": source_label,
            "thumbnail_png_b64": thumb_b64,
        }
    )


def sample_photo(
    rgb512: np.ndarray,
    detect_fn: Callable[[torch.Tensor], np.ndarray | None],
) -> tuple[float, float, float] | None:
    """Extract robust iris chromaticity from a 512x512 RGB aligned face image."""
    profile = sample_photo_profile(rgb512, detect_fn, include_thumbnail=False)
    if profile is None:
        return None
    rgb = np.asarray(profile["rgb"], dtype=np.float32)
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def _aggregate_profiles(
    profiles: list[dict[str, Any]], source_label: str = ""
) -> dict[str, Any] | None:
    """Aggregate multiple ``iris_profile`` dicts using quality-weighted robust averaging."""
    valid = [
        p
        for p in (sanitize_profile(x, validate_thumbnail=False) for x in profiles)
        if p is not None
    ]
    if not valid:
        return None
    if len(valid) == 1:
        out = dict(valid[0])
        if source_label:
            out["source_label"] = source_label
        return out

    lin_arr = np.asarray([p["linear_rgb"] for p in valid], dtype=np.float32)
    inner_arr = _srgb_to_linear_np(
        np.asarray([p["inner_rgb"] for p in valid], dtype=np.float32) / 255.0
    )
    outer_arr = _srgb_to_linear_np(
        np.asarray([p["outer_rgb"] for p in valid], dtype=np.float32) / 255.0
    )
    lr_arr = np.asarray([p["lightness_ratio"] for p in valid], dtype=np.float32)
    q_arr = np.asarray(
        [max(0.05, float(p["quality"])) for p in valid], dtype=np.float32
    )

    if len(valid) >= 3:
        # Robustly downweight outliers far from the median linear RGB (e.g., sunglasses/shadow).
        med = np.median(lin_arr, axis=0)
        dists = np.linalg.norm(lin_arr - med[None, :], axis=1)
        mad = float(np.median(dists)) + 0.05
        inlier_w = np.exp(-0.5 * (dists / (1.8 * mad)) ** 2).astype(np.float32)
        w = q_arr * inlier_w
    else:
        w = q_arr

    w_sum = float(w.sum())
    w = (
        (w / w_sum)
        if w_sum > 1e-6
        else np.full(len(valid), 1.0 / len(valid), dtype=np.float32)
    )

    agg_lin = np.sum(lin_arr * w[:, None], axis=0)
    agg_inner = np.sum(inner_arr * w[:, None], axis=0)
    agg_outer = np.sum(outer_arr * w[:, None], axis=0)
    agg_lr = float(np.sum(lr_arr * w))

    # Pick thumbnail from highest-quality profile that actually has one.
    best_thumb = ""
    best_q = -1.0
    for p in valid:
        t = p.get("thumbnail_png_b64") or ""
        if t and float(p.get("quality", 0.0)) > best_q:
            best_q = float(p.get("quality", 0.0))
            best_thumb = t

    return sanitize_profile(
        {
            "version": 1,
            "rgb": (_linear_to_srgb_np(agg_lin) * 255.0).tolist(),
            "linear_rgb": [float(agg_lin[0]), float(agg_lin[1]), float(agg_lin[2])],
            "inner_rgb": (_linear_to_srgb_np(agg_inner) * 255.0).tolist(),
            "outer_rgb": (_linear_to_srgb_np(agg_outer) * 255.0).tolist(),
            "lightness_ratio": agg_lr,
            "sclera_wb_applied": any(bool(p.get("sclera_wb_applied")) for p in valid),
            "quality": float(q_arr.max()),
            "sample_count": sum(int(p.get("sample_count", 1)) for p in valid),
            "source_label": source_label or valid[0].get("source_label", ""),
            "thumbnail_png_b64": best_thumb,
        },
        validate_thumbnail=False,
    )


def _safe_dict_keys(mapping: Any) -> list[Any]:
    if not isinstance(mapping, dict):
        return []
    for _ in range(2):
        try:
            return list(mapping.keys())
        except RuntimeError:
            continue
    return []


def _safe_dict_items(mapping: Any) -> list[tuple[Any, Any]]:
    if not isinstance(mapping, dict):
        return []
    for _ in range(2):
        try:
            return list(mapping.items())
        except RuntimeError:
            continue
    return []


def _kps5_token(embedding_store: Any) -> tuple[float, ...] | None:
    if not isinstance(embedding_store, dict):
        return None
    kps_5 = embedding_store.get("kps_5")
    if kps_5 is None:
        return None
    try:
        p = np.asarray(kps_5, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if len(p) < 2 or not np.isfinite(p[:2]).all():
        return None
    return tuple(round(float(v), 1) for v in p[:2].ravel())


def snapshot_card(card_id: Any, card: Any) -> _CardSnapshot:
    """Capture a pure-Python snapshot of an ``InputFaceCardButton`` for thread-safe analysis."""
    emb_store = getattr(card, "embedding_store", None)
    kps_raw = emb_store.get("kps_5") if isinstance(emb_store, dict) else None
    kps_copy: np.ndarray | None = None
    if kps_raw is not None:
        try:
            kps_copy = np.asarray(kps_raw, dtype=np.float32).copy()
        except (TypeError, ValueError):
            kps_copy = None
    crop = getattr(card, "cropped_face", None)
    crop_arr = crop if isinstance(crop, np.ndarray) else None
    media_path = str(getattr(card, "media_path", "") or "")
    return _CardSnapshot(
        card_id=card_id,
        card_obj_id=id(card),
        cropped_face_id=id(crop),
        cropped_face=crop_arr,
        media_path=media_path,
        kps_5=kps_copy,
        kps5_token=_kps5_token(emb_store),
    )


def snapshot_input_face_cards(
    cards: list[Any], *, max_faces: int | None = None
) -> list[_CardSnapshot]:
    """Snapshot up to ``max_faces`` input face cards on the caller's thread."""
    snaps: list[_CardSnapshot] = []
    for idx, card in enumerate(cards):
        if card is None:
            continue
        cid = getattr(card, "face_id", idx)
        snaps.append(snapshot_card(cid, card))
        if max_faces is not None and len(snaps) >= max_faces:
            break
    return snaps


def _aligned_input_snapshot(snap: _CardSnapshot):
    """Yield 512x512 RGB aligned views from a ``_CardSnapshot``."""
    points = snap.kps_5
    photo = snap.media_path
    path = Path(photo)
    if (
        points is not None
        and photo
        and not photo.startswith(("\\\\", "//"))
        and path.suffix.lower() in _IMAGE_SUFFIXES
        and path.is_file()
    ):
        p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if len(p) >= 2 and np.isfinite(p[:2]).all():
            from app.helpers.miscellaneous import read_image_file

            image = read_image_file(photo)
            if image is not None and image.ndim == 3:
                delta = p[1] - p[0]
                span = float(np.linalg.norm(delta))
                h, w = image.shape[:2]
                if span > 25.0 and (p[:2] >= 0).all() and (p[:2] < [w, h]).all():
                    a, b = delta * (144.0 / (span * span))
                    rot = np.array([[a, b], [-b, a]], dtype=np.float32)
                    shift = np.array([256.0, 207.0], dtype=np.float32) - rot @ p[
                        :2
                    ].mean(0)
                    aligned = cv2.warpAffine(
                        image,
                        np.column_stack((rot, shift)),
                        (512, 512),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    yield cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
    crop = snap.cropped_face
    if isinstance(crop, np.ndarray) and crop.ndim == 3 and min(crop.shape[:2]) >= 72:
        yield cv2.cvtColor(
            cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )


def _aligned_input(card: Any):
    """Yield 512x512 RGB aligned views of an assigned input face card."""
    yield from _aligned_input_snapshot(snapshot_card(getattr(card, "face_id", 0), card))


def _file_stat_token(path_str: str, *, force_stat: bool = False) -> tuple[int, int]:
    if not path_str or path_str.startswith(("\\\\", "//")):
        return (0, 0)
    now = time.monotonic()
    if not force_stat:
        with _SOURCE_LOCK:
            cached = _stat_cache.get(path_str)
            if cached is not None and (now - cached[2]) < _STAT_TTL_SEC:
                return (cached[0], cached[1])
    try:
        st = Path(path_str).stat()
        tok = (st.st_mtime_ns, st.st_size)
    except OSError:
        tok = (0, 0)
    with _SOURCE_LOCK:
        if len(_stat_cache) > 512:
            _stat_cache.clear()
        _stat_cache[path_str] = (tok[0], tok[1], now)
    return tok


def _card_snapshot_cache_key(
    snap: _CardSnapshot, *, force_stat: bool = False
) -> tuple[Any, ...]:
    return (
        snap.card_id,
        snap.card_obj_id,
        snap.cropped_face_id,
        snap.media_path,
        _file_stat_token(snap.media_path, force_stat=force_stat),
        snap.kps5_token,
    )


def _card_cache_key(
    card_id: Any, card: Any, *, force_stat: bool = False
) -> tuple[Any, ...]:
    return _card_snapshot_cache_key(snapshot_card(card_id, card), force_stat=force_stat)


def _lookup_sample_cache_unlocked(
    key: tuple[Any, ...], *, include_thumbnail: bool, now: float
) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(hit, profile)`` while caller holds ``_SOURCE_LOCK``."""
    entry = _samples.get(key)
    if entry is None:
        return False, None
    if entry.profile is not None:
        if include_thumbnail and not entry.has_thumbnail:
            return False, None
        _samples.move_to_end(key)
        return True, entry.profile
    if (now - entry.cached_at) < _NEGATIVE_CACHE_TTL_SEC:
        _samples.move_to_end(key)
        return True, None
    return False, None


def _analyze_card_snapshot(
    snap: _CardSnapshot,
    worker_or_mw: Any,
    *,
    force: bool = False,
    include_thumbnail: bool = True,
) -> dict[str, Any] | None:
    global _samples_gen
    key = _card_snapshot_cache_key(snap, force_stat=force)

    while True:
        wait_event: Event | None = None
        own_event: Event | None = None
        now = time.monotonic()
        with _SOURCE_LOCK:
            if not force:
                hit, cached_prof = _lookup_sample_cache_unlocked(
                    key, include_thumbnail=include_thumbnail, now=now
                )
                if hit:
                    return cached_prof
            existing_ev = _inflight.get(key)
            if existing_ev is not None:
                wait_event = existing_ev
            else:
                own_event = Event()
                _inflight[key] = own_event
        if wait_event is not None:
            wait_event.wait(timeout=15.0)
            if force:
                # Re-attempt forced recomputation once previous flight ends.
                continue
            with _SOURCE_LOCK:
                hit, cached_prof = _lookup_sample_cache_unlocked(
                    key, include_thumbnail=include_thumbnail, now=time.monotonic()
                )
                if hit:
                    return cached_prof
            # Previous flight did not produce a reusable entry; retry/acquire once.
            force = False
            continue
        assert own_event is not None
        break

    profile: dict[str, Any] | None = None
    detector_ran = False
    cacheable = True
    try:
        fw = _get_function_worker(worker_or_mw)
        fld = getattr(fw, "face_landmark_detectors", None)
        if fld is None:
            cacheable = False
            return None

        def detect_fn(t: torch.Tensor) -> np.ndarray | None:
            nonlocal detector_ran, cacheable
            try:
                res = fld.detect_face_landmark_478_aligned(t)
                detector_ran = True
                return res
            except Exception:  # noqa: BLE001
                cacheable = False
                return None

        label = Path(snap.media_path).stem if snap.media_path else str(snap.card_id)
        for aligned in _aligned_input_snapshot(snap):
            profile = sample_photo_profile(
                aligned,
                detect_fn,
                include_thumbnail=include_thumbnail,
                source_label=label,
            )
            if profile is not None:
                break

        if profile is not None:
            with _SOURCE_LOCK:
                _samples[key] = _SampleCacheEntry(
                    profile=profile,
                    has_thumbnail=bool(include_thumbnail),
                    cached_at=time.monotonic(),
                )
                _samples.move_to_end(key)
                while len(_samples) > 128:
                    _samples.popitem(last=False)
                _samples_gen += 1
        elif cacheable and detector_ran:
            with _SOURCE_LOCK:
                _samples[key] = _SampleCacheEntry(
                    profile=None,
                    has_thumbnail=False,
                    cached_at=time.monotonic(),
                )
                _samples.move_to_end(key)
                while len(_samples) > 128:
                    _samples.popitem(last=False)
                _samples_gen += 1
        return profile
    finally:
        with _SOURCE_LOCK:
            if _inflight.get(key) is own_event:
                _inflight.pop(key, None)
            own_event.set()


def _analyze_single_card(
    card_id: Any,
    card: Any,
    worker_or_mw: Any,
    *,
    force: bool = False,
    include_thumbnail: bool = True,
) -> dict[str, Any] | None:
    snap = snapshot_card(card_id, card)
    return _analyze_card_snapshot(
        snap,
        worker_or_mw,
        force=force,
        include_thumbnail=include_thumbnail,
    )


def analyze_card_snapshots(
    snapshots: list[_CardSnapshot],
    worker_or_mw: Any,
    *,
    include_thumbnail: bool = True,
    source_label: str = "",
) -> dict[str, Any] | None:
    """Analyze pure-data ``_CardSnapshot`` objects off the GUI thread and aggregate profiles."""
    profiles: list[dict[str, Any]] = []
    for snap in snapshots:
        prof = _analyze_card_snapshot(
            snap, worker_or_mw, include_thumbnail=include_thumbnail
        )
        if prof is not None:
            profiles.append(prof)
    if not profiles:
        return None
    label = source_label or (
        "1 input face" if len(profiles) == 1 else f"{len(profiles)} input faces"
    )
    return _aggregate_profiles(profiles, source_label=label)


def peek_cached_cards_iris_profile(
    cards: list[Any],
    *,
    include_thumbnail: bool = True,
    source_label: str = "",
) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(cached_profile, needs_inference)`` for input face cards without running inference."""
    snaps = snapshot_input_face_cards(cards)
    if not snaps:
        return None, False
    profiles: list[dict[str, Any]] = []
    needs_infer = False
    now = time.monotonic()
    keys = [_card_snapshot_cache_key(snap, force_stat=False) for snap in snaps]
    with _SOURCE_LOCK:
        for key in keys:
            hit, prof = _lookup_sample_cache_unlocked(
                key, include_thumbnail=include_thumbnail, now=now
            )
            if hit:
                if prof is not None:
                    profiles.append(prof)
            else:
                needs_infer = True
    if not profiles:
        return None, needs_infer
    label = source_label or (
        "1 input face" if len(profiles) == 1 else f"{len(profiles)} input faces"
    )
    return _aggregate_profiles(profiles, source_label=label), needs_infer


def analyze_input_face_cards(
    cards: list[Any],
    worker_or_mw: Any,
    *,
    include_thumbnail: bool = True,
    source_label: str = "",
    max_faces: int | None = None,
) -> dict[str, Any] | None:
    """Analyze a list of ``InputFaceCardButton`` instances and aggregate their iris profiles."""
    snaps = snapshot_input_face_cards(cards, max_faces=max_faces)
    return analyze_card_snapshots(
        snaps,
        worker_or_mw,
        include_thumbnail=include_thumbnail,
        source_label=source_label,
    )


def analyze_image_file_profile(
    image_path: str,
    worker_or_mw: Any,
    *,
    models_processor: Any = None,
    control: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Analyze an arbitrary image file on disk to extract an ``iris_profile``."""
    path = Path(str(image_path or ""))
    if not path.is_file() or path.suffix.lower() not in _IMAGE_SUFFIXES:
        return None

    from app.helpers.miscellaneous import read_image_file

    image_bgr = read_image_file(str(path))
    if image_bgr is None or image_bgr.ndim != 3:
        return None

    def detect_fn(t):
        return _detect_from_worker(worker_or_mw, t)

    views: list[np.ndarray] = []

    # Try face detection alignment first so full-body / wide portrait photos align cleanly.
    try:
        fw = (
            worker_or_mw
            if hasattr(worker_or_mw, "face_landmark_detectors")
            else _get_function_worker(worker_or_mw)
        )
        mw = _get_main_window(worker_or_mw)
        mp = (
            models_processor
            or getattr(mw, "models_processor", None)
            or getattr(fw, "models_processor", None)
        )
        if fw is not None and mp is not None and hasattr(fw, "run_detect"):
            from app.helpers import miscellaneous as misc_helpers

            frame_rgb = np.ascontiguousarray(image_bgr[..., ::-1])
            img_chw = torch.from_numpy(frame_rgb).to(mp.device).permute(2, 0, 1)
            ctrl = (
                control
                if isinstance(control, dict)
                else dict(getattr(mw, "control", None) or {})
            )
            detect_mode = misc_helpers.INPUT_FACE_DETECTOR_MODE
            det_size = misc_helpers.resolve_detector_input_size(ctrl, detect_mode)
            detect_rot_angles = (
                [0, 90, 180, 270]
                if bool(ctrl.get("AutoRotationToggle", False))
                else [0]
            )
            _, det_kpss_5, _ = fw.run_detect(
                img_chw,
                detect_mode,
                max_num=1,
                score=0.35,
                input_size=det_size,
                use_landmark_detection=False,
                rotation_angles=detect_rot_angles,
                bypass_bytetrack=True,
            )
            if det_kpss_5 is not None and len(det_kpss_5) > 0:
                p = np.asarray(det_kpss_5[0], dtype=np.float32).reshape(-1, 2)
                if len(p) >= 2 and np.isfinite(p[:2]).all():
                    delta = p[1] - p[0]
                    span = float(np.linalg.norm(delta))
                    if span > 20.0:
                        a, b = delta * (144.0 / (span * span))
                        rot = np.array([[a, b], [-b, a]], dtype=np.float32)
                        shift = np.array([256.0, 207.0], dtype=np.float32) - rot @ p[
                            :2
                        ].mean(0)
                        aligned = cv2.warpAffine(
                            image_bgr,
                            np.column_stack((rot, shift)),
                            (512, 512),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        views.append(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
    except Exception as exc:  # noqa: BLE001
        _log_once(
            "align-fallback",
            f"Face-detector alignment skipped ({type(exc).__name__}); using square crop.",
        )

    # Fallback: center-square resize of the image itself (handles already-cropped faces).
    h, w = image_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = image_bgr[y0 : y0 + side, x0 : x0 + side]
    views.append(
        cv2.cvtColor(
            cv2.resize(square, (512, 512), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
    )

    for view in views:
        prof = sample_photo_profile(
            view, detect_fn, include_thumbnail=True, source_label=path.name
        )
        if prof is not None:
            return prof
    return None


def _collect_all_merged_embeddings(mw: Any) -> dict[Any, Any]:
    all_embeds: dict[Any, Any] = {}
    merged_map = getattr(mw, "merged_embeddings", None)
    for k, v in _safe_dict_items(merged_map):
        all_embeds[k] = v
    tab_states = getattr(mw, "embedding_tab_states", None)
    if isinstance(tab_states, list):
        try:
            states_copy = list(tab_states)
        except RuntimeError:
            states_copy = []
        for state in states_copy:
            if isinstance(state, dict):
                for k, v in _safe_dict_items(state.get("embeddings")):
                    all_embeds[k] = v
    return all_embeds


def snapshot_target_sources(
    worker_or_mw: Any, target: Any
) -> _TargetSourcesSnapshot | None:
    """Safely snapshot a target's assigned input faces and merged embedding profiles."""
    if target is None:
        return None
    mw = _get_main_window(worker_or_mw)
    if mw is None:
        return None

    assigned_inputs = _safe_dict_keys(getattr(target, "assigned_input_faces", None))
    assigned_embeds = _safe_dict_keys(
        getattr(target, "assigned_merged_embeddings", None)
    )

    cards_map = getattr(mw, "input_faces", None)
    all_embeds = _collect_all_merged_embeddings(mw) if assigned_embeds else {}

    embed_profiles: list[tuple[str, dict[str, Any]]] = []
    embed_tokens: list[tuple[Any, ...]] = []
    for eid in assigned_embeds:
        ebtn = all_embeds.get(eid)
        if ebtn is None:
            continue
        raw_prof = getattr(ebtn, "iris_profile", None)
        embed_tokens.append((eid, id(ebtn), id(raw_prof)))
        prof = sanitize_profile(raw_prof, validate_thumbnail=False)
        if prof is not None:
            embed_profiles.append(
                (str(getattr(ebtn, "embedding_name", "") or eid), prof)
            )

    card_snaps: list[_CardSnapshot] = []
    if isinstance(cards_map, dict):
        for fid in assigned_inputs:
            card = cards_map.get(fid)
            if card is not None:
                card_snaps.append(snapshot_card(fid, card))

    return _TargetSourcesSnapshot(
        cards=card_snaps,
        embed_profiles=embed_profiles,
        embed_tokens=tuple(embed_tokens),
    )


def _format_source_label(embed_names: list[str], face_count: int) -> str:
    parts: list[str] = []
    if embed_names:
        if len(embed_names) == 1:
            parts.append(f"Embedding: {embed_names[0]}")
        else:
            parts.append(f"{len(embed_names)} embeddings")
    if face_count > 0:
        parts.append("1 input face" if face_count == 1 else f"{face_count} input faces")
    return " + ".join(parts)


def peek_cached_target_iris_profile(
    worker_or_mw: Any, target: Any
) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(cached_profile, needs_async_compute)`` without running any neural inference."""
    snapshot = snapshot_target_sources(worker_or_mw, target)
    if snapshot is None:
        return None, False

    profiles: list[dict[str, Any]] = [p for _name, p in snapshot.embed_profiles]
    embed_names: list[str] = [name for name, _p in snapshot.embed_profiles]
    cached_face_count = 0
    needs_async = False

    keys = [_card_snapshot_cache_key(snap, force_stat=False) for snap in snapshot.cards]
    now = time.monotonic()
    with _SOURCE_LOCK:
        for key in keys:
            hit, prof = _lookup_sample_cache_unlocked(
                key, include_thumbnail=True, now=now
            )
            if hit:
                if prof is not None:
                    profiles.append(prof)
                    cached_face_count += 1
            else:
                needs_async = True

    if not profiles:
        return None, needs_async
    label = _format_source_label(embed_names, cached_face_count)
    return _aggregate_profiles(profiles, source_label=label), needs_async


def resolve_snapshot_iris_profile(
    worker_or_mw: Any,
    snapshot: _TargetSourcesSnapshot | None,
    *,
    force: bool = False,
    include_thumbnail: bool = True,
) -> dict[str, Any] | None:
    """Resolve and aggregate iris profiles from a pre-captured ``_TargetSourcesSnapshot``."""
    if snapshot is None or (not snapshot.cards and not snapshot.embed_profiles):
        return None

    profiles: list[dict[str, Any]] = [p for _name, p in snapshot.embed_profiles]
    embed_names: list[str] = [name for name, _p in snapshot.embed_profiles]
    face_count = 0

    for snap in snapshot.cards:
        prof = _analyze_card_snapshot(
            snap,
            worker_or_mw,
            force=force,
            include_thumbnail=include_thumbnail,
        )
        if prof is not None:
            profiles.append(prof)
            face_count += 1

    if not profiles:
        return None
    label = _format_source_label(embed_names, face_count)
    return _aggregate_profiles(profiles, source_label=label)


def resolve_target_iris_profile(
    worker_or_mw: Any,
    target: Any,
    *,
    force: bool = False,
    include_thumbnail: bool = True,
) -> dict[str, Any] | None:
    """Aggregate iris profiles across ALL assigned input faces and merged embeddings."""
    snapshot = snapshot_target_sources(worker_or_mw, target)
    return resolve_snapshot_iris_profile(
        worker_or_mw,
        snapshot,
        force=force,
        include_thumbnail=include_thumbnail,
    )


def source_color(worker: Any, target: Any) -> tuple[float, float, float] | None:
    """Sample and cache iris RGB from the target's assigned input faces / embeddings."""
    profile = resolve_target_iris_profile(worker, target, include_thumbnail=True)
    if profile is None:
        return None
    rgb = profile["rgb"]
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def _bounded(params: dict[str, Any], key: str, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(params.get(key, DEFAULTS[key]))))


def selected_color(
    params: dict[str, Any],
) -> tuple[float, float, float] | None:
    """Return the RGB reference for the currently selected iris color mode."""
    mode = params.get("IrisColorSelection", "Blue")
    if mode == SOURCE:
        sample = params.get("_iris_sample_rgb")
        if sample is not None:
            return sample
        profile = params.get("_iris_profile")
        if isinstance(profile, dict) and "rgb" in profile:
            rgb = profile["rgb"]
            return (float(rgb[0]), float(rgb[1]), float(rgb[2]))
        return None
    if mode == HUE:
        h = _bounded(params, "IrisColorHueSlider", 0, 359)
        s = _bounded(params, "IrisColorSaturationSlider", 0, 100)
        r, g, b = colorsys.hsv_to_rgb(h / 360.0, s / 100.0, 1.0)
        return (r * 255.0, g * 255.0, b * 255.0)
    if mode == RGB:
        r = float(_bounded(params, CHANNELS[0], 0, 255))
        g = float(_bounded(params, CHANNELS[1], 0, 255))
        b = float(_bounded(params, CHANNELS[2], 0, 255))
        return (r, g, b)
    preset = PALETTE.get(mode)
    if preset is None:
        return None
    return (float(preset[0]), float(preset[1]), float(preset[2]))


# ---------------------------------------------------------------------------
# Phase 1C: GPU-vectorized Linear RGB + Oklab illumination-aware color corrector
# ---------------------------------------------------------------------------


def _coerce_eye_regions(local_regions: list[Any]) -> list[EyeRegion]:
    """Accept both legacy ``(x0, y0, alpha)`` tuples and ``EyeRegion`` objects."""
    out: list[EyeRegion] = []
    for idx, item in enumerate(local_regions):
        if isinstance(item, EyeRegion):
            out.append(item)
        elif isinstance(item, tuple) and len(item) == 3:
            x0, y0, alpha = item
            a = np.asarray(alpha, dtype=np.float32)
            h, w = a.shape
            out.append(
                EyeRegion(
                    eye_index=idx,
                    x0=int(x0),
                    y0=int(y0),
                    alpha=a,
                    r_norm=np.full((h, w), 0.65, dtype=np.float32),
                    cx=float(x0) + w * 0.5,
                    cy=float(y0) + h * 0.5,
                    rx=max(4.0, w * 0.25),
                    ry=max(4.0, h * 0.25),
                    pupil_r_ratio=0.36,
                    sclera_lin_rgb=np.array([0.72, 0.72, 0.72], dtype=np.float32),
                    sclera_luma=0.85,
                    sclera_confidence=0.0,
                    iris_oklab_median=np.array([0.50, 0.0, 0.0], dtype=np.float32),
                    quality=0.5,
                    visible=1.0,
                )
            )
    return out


def tint(
    rgb: torch.Tensor,
    local_regions: list[Any],
    color: tuple[float, float, float],
    strength: int,
    lift: int,
    preview: bool = False,
    detail: int = 0,
    *,
    auto_tone: bool = True,
    lighting_match: int = 80,
    iris_profile: dict[str, Any] | None = None,
    pre_fetched_roi: tuple[int, int, np.ndarray] | None = None,
) -> torch.Tensor:
    """Apply scene-illumination-aware Oklab/linear iris color correction preserving ``rgb.device``."""
    if not local_regions or not strength:
        return rgb
    if rgb.ndim != 3:
        return rgb
    img_h, img_w = int(rgb.shape[1]), int(rgb.shape[2])
    if img_h <= 0 or img_w <= 0:
        return rgb

    eye_regions = _coerce_eye_regions(local_regions)
    if not eye_regions:
        return rgb

    clipped_bounds: list[tuple[int, int, int, int]] = []
    for r in eye_regions:
        rh, rw = r.alpha.shape
        cx0 = max(0, r.x0)
        cy0 = max(0, r.y0)
        cx1 = min(img_w, r.x0 + rw)
        cy1 = min(img_h, r.y0 + rh)
        if cx1 > cx0 and cy1 > cy0:
            clipped_bounds.append((cx0, cy0, cx1, cy1))
    if not clipped_bounds:
        return rgb

    x0 = min(b[0] for b in clipped_bounds)
    y0 = min(b[1] for b in clipped_bounds)
    x1 = max(b[2] for b in clipped_bounds)
    y1 = max(b[3] for b in clipped_bounds)
    H = y1 - y0
    W = x1 - x0
    if H <= 0 or W <= 0:
        return rgb

    num_eyes = len(eye_regions)
    alpha_np = np.zeros((H, W), dtype=np.float32)
    r_norm_np = np.full((H, W), 0.65, dtype=np.float32)
    eye_idx_np = np.full((H, W), -1, dtype=np.int16)

    eye_i_scene = np.ones((num_eyes, 3), dtype=np.float32)
    eye_l_white = np.full(num_eyes, 0.85, dtype=np.float32)
    eye_l_iris_cur = np.full(num_eyes, 0.50, dtype=np.float32)
    eye_sclera_conf = np.zeros(num_eyes, dtype=np.float32)

    light_w = float(np.clip(lighting_match, 0, 100)) / 100.0

    for k, reg in enumerate(eye_regions):
        rh, rw = reg.alpha.shape
        ix0 = max(x0, reg.x0)
        iy0 = max(y0, reg.y0)
        ix1 = min(x1, reg.x0 + rw)
        iy1 = min(y1, reg.y0 + rh)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        sx0 = ix0 - reg.x0
        sy0 = iy0 - reg.y0
        sx1 = ix1 - reg.x0
        sy1 = iy1 - reg.y0
        dx0 = ix0 - x0
        dy0 = iy0 - y0
        dx1 = ix1 - x0
        dy1 = iy1 - y0

        reg_alpha = reg.alpha[sy0:sy1, sx0:sx1]
        reg_r_norm = reg.r_norm[sy0:sy1, sx0:sx1]

        roi_alpha = alpha_np[dy0:dy1, dx0:dx1]
        take = reg_alpha > roi_alpha
        np.maximum(roi_alpha, reg_alpha, out=roi_alpha)

        r_slice = r_norm_np[dy0:dy1, dx0:dx1]
        r_slice[take] = reg_r_norm[take]

        idx_slice = eye_idx_np[dy0:dy1, dx0:dx1]
        idx_slice[take] = k

        # Local scene illuminant gain derived from each eye's sclera (constant per eye).
        s_luma_lin = max(1e-5, float(reg.sclera_lin_rgb @ LUMA_WEIGHTS))
        w_norm = np.clip(reg.sclera_lin_rgb / s_luma_lin, 0.65, 1.45)
        s_conf = float(np.clip(reg.sclera_confidence, 0.0, 1.0))
        w_adapt = light_w * s_conf
        eye_i_scene[k] = (1.0 + w_adapt * (w_norm - 1.0)).astype(np.float32)
        eye_l_white[k] = 0.85 + s_conf * (max(0.58, float(reg.sclera_luma)) - 0.85)
        eye_l_iris_cur[k] = float(np.clip(reg.iris_oklab_median[0], 0.12, 0.86))
        eye_sclera_conf[k] = s_conf

    active_mask = (alpha_np > 0.0) & (eye_idx_np >= 0)
    if not bool(active_mask.any()):
        return rgb

    src_hwc: np.ndarray | None = None
    if pre_fetched_roi is not None:
        rx_off, ry_off, roi_arr = pre_fetched_roi
        if (
            rx_off <= x0
            and ry_off <= y0
            and rx_off + roi_arr.shape[1] >= x1
            and ry_off + roi_arr.shape[0] >= y1
        ):
            src_hwc = roi_arr[y0 - ry_off : y1 - ry_off, x0 - rx_off : x1 - rx_off]
    if src_hwc is None:
        roi_t = rgb[:, y0:y1, x0:x1].detach()
        if roi_t.dtype != torch.uint8:
            roi_t = roi_t.float()
        src_hwc = copy_to_cpu(roi_t.permute(1, 2, 0).contiguous()).numpy()

    src_act = src_hwc[active_mask]
    pixel_f = src_act.astype(np.float32)
    pixel_01 = np.clip(pixel_f / 255.0, 0.0, 1.0)
    luma_srgb = (
        pixel_01[:, 0] * 0.2126 + pixel_01[:, 1] * 0.7152 + pixel_01[:, 2] * 0.0722
    ).astype(np.float32)

    if src_act.dtype == np.uint8:
        pixel_lin = _SRGB_U8_TO_LINEAR_LUT[src_act]
    else:
        pixel_lin = _srgb_to_linear_np(pixel_01)
    lab_orig = _linear_rgb_to_oklab_np(pixel_lin)
    L = lab_orig[:, 0]
    a_orig = lab_orig[:, 1]
    b_orig = lab_orig[:, 2]
    C_orig = np.hypot(a_orig, b_orig).astype(np.float32)

    eidx = eye_idx_np[active_mask]
    l_white = eye_l_white[eidx]
    l_iris_cur = eye_l_iris_cur[eidx]
    sclera_conf = eye_sclera_conf[eidx]
    r_norm_act = r_norm_np[active_mask]
    alpha_act = alpha_np[active_mask]

    # Pupil darkness guard + relative & absolute corneal catchlight preservation.
    dark_gate = np.clip((luma_srgb * 255.0 - 10.0) / 18.0, 0.0, 1.0).astype(np.float32)
    l_spec_lo = np.minimum(
        l_white * 0.90,
        np.maximum(l_iris_cur + 0.22, 0.72),
    ).astype(np.float32)
    l_spec_hi = np.minimum(l_spec_lo + 0.14, 0.97).astype(np.float32)
    rel_spec = np.asarray(_ramp(l_spec_lo, l_spec_hi, L), dtype=np.float32) * (
        1.0 - np.asarray(_ramp(0.045, 0.13, C_orig), dtype=np.float32)
    )
    abs_glint = np.asarray(
        _ramp(224.0 / 255.0, 244.0 / 255.0, pixel_01.max(axis=1)), dtype=np.float32
    )
    spec_protect = 1.0 - np.maximum(rel_spec, abs_glint)
    gate = (dark_gate * spec_protect).astype(np.float32)
    amount_act = (alpha_act * gate).astype(np.float32)

    if not bool((amount_act > 0.0).any()):
        return rgb

    if preview:
        adjusted = np.broadcast_to(
            np.array([0.0, 255.0, 232.0], dtype=np.float32), pixel_f.shape
        )
    else:
        runtime_prof: _RuntimeIrisProfile | None = None
        if isinstance(iris_profile, _RuntimeIrisProfile):
            runtime_prof = iris_profile
        elif iris_profile is not None:
            sanitized = sanitize_profile(iris_profile, validate_thumbnail=False)
            if sanitized is not None:
                runtime_prof = _RuntimeIrisProfile(sanitized)

        if runtime_prof is not None:
            tgt_lin_np = runtime_prof.linear_rgb_np
        else:
            tgt_lin_np = _color_tuple_to_linear_np(color)

        # Per-eye scalar Oklab target (chromaticity-preserving illuminant adaptation).
        eye_tgt_lab = np.empty((num_eyes, 3), dtype=np.float32)
        for k in range(num_eyes):
            adapted_lin = _adapt_linear_color_np(tgt_lin_np, eye_i_scene[k])
            eye_tgt_lab[k] = _linear_rgb_to_oklab_np(adapted_lin)

        L_tgt = eye_tgt_lab[eidx, 0]
        a_tgt = eye_tgt_lab[eidx, 1]
        b_tgt = eye_tgt_lab[eidx, 2]

        # Optional 2-zone radial color (inner collarette vs. outer stroma) from sampled profile.
        if auto_tone and runtime_prof is not None and runtime_prof.has_two_zone:
            eye_in_lab = np.empty((num_eyes, 3), dtype=np.float32)
            eye_out_lab = np.empty((num_eyes, 3), dtype=np.float32)
            for k in range(num_eyes):
                eye_in_lab[k] = _linear_rgb_to_oklab_np(
                    _adapt_linear_color_np(runtime_prof.inner_lin_np, eye_i_scene[k])
                )
                eye_out_lab[k] = _linear_rgb_to_oklab_np(
                    _adapt_linear_color_np(runtime_prof.outer_lin_np, eye_i_scene[k])
                )
            w_outer = np.asarray(_ramp(0.45, 0.72, r_norm_act), dtype=np.float32)
            L_tgt = (
                eye_in_lab[eidx, 0]
                + (eye_out_lab[eidx, 0] - eye_in_lab[eidx, 0]) * w_outer
            )
            a_tgt = (
                eye_in_lab[eidx, 1]
                + (eye_out_lab[eidx, 1] - eye_in_lab[eidx, 1]) * w_outer
            )
            b_tgt = (
                eye_in_lab[eidx, 2]
                + (eye_out_lab[eidx, 2] - eye_in_lab[eidx, 2]) * w_outer
            )

        # Tone / brightness grading.
        if auto_tone:
            l_anchor = np.maximum(l_white, 0.58)
            if runtime_prof is not None:
                cur_r = np.clip(l_iris_cur / np.maximum(l_white, 0.50), 0.18, 0.85)
                tgt_r = float(np.clip(runtime_prof["lightness_ratio"], 0.18, 0.78))
                raw_gamma = math.log(tgt_r) / np.log(cur_r)
                # Asymmetric damping: keep brightening subtle so eyes stay grounded in
                # scene shadows, while allowing firmer darkening toward dark brown eyes.
                bright_gamma = np.clip(
                    1.0 + 0.35 * (np.clip(raw_gamma, 0.55, 1.0) - 1.0), 0.84, 1.0
                )
                dark_gamma = np.clip(
                    1.0 + 0.55 * (np.clip(raw_gamma, 1.0, 1.85) - 1.0), 1.0, 1.45
                )
                damped_gamma = np.where(raw_gamma < 1.0, bright_gamma, dark_gamma)
                wb_weight = 1.0 if runtime_prof.get("sclera_wb_applied") else 0.5
                tone_conf = np.clip(sclera_conf * wb_weight, 0.0, 1.0)
                gamma_auto: np.ndarray | float = 1.0 + tone_conf * (damped_gamma - 1.0)
            else:
                gamma_auto = 1.0
            gamma_user = 2.0 ** (-float(lift) / 85.0)
            gamma_total = np.clip(gamma_auto * gamma_user, 0.60, 2.10).astype(
                np.float32
            )
            u = np.clip(L / l_anchor, 1e-5, 1.0)
            L_curved = np.clip(l_anchor * np.power(u, gamma_total), 0.0, 1.0)
            L_new = np.where(L <= l_anchor, L_curved, L).astype(np.float32)
        else:
            L_new = np.clip(L + (float(lift) / 255.0) * 0.65, 0.0, 1.0).astype(
                np.float32
            )

        if detail:
            # Masked high-pass detail enhancement inside the iris stroma (no sclera/glint halos).
            weight = np.clip(amount_act, 0.0, 1.0)
            num_2d = np.zeros((H, W), dtype=np.float32)
            den_2d = np.zeros((H, W), dtype=np.float32)
            num_2d[active_mask] = L_new * weight
            den_2d[active_mask] = weight
            m_num = cv2.boxFilter(
                num_2d, -1, (5, 5), normalize=True, borderType=cv2.BORDER_CONSTANT
            )
            m_den = cv2.boxFilter(
                den_2d, -1, (5, 5), normalize=True, borderType=cv2.BORDER_CONSTANT
            )
            num_act = m_num[active_mask]
            den_act = m_den[active_mask]
            base = num_act / np.maximum(den_act, 1e-5)
            high = np.clip(L_new - base, -0.075, 0.075)
            L_new = np.clip(
                L_new + high * (float(detail) / 100.0) * np.minimum(den_act * 2.0, 1.0),
                0.0,
                1.0,
            ).astype(np.float32)

        # Illumination-scaled chromaticity grading with dark & highlight tapers.
        chroma_gain = np.clip(L_new / np.maximum(L_tgt, 0.32), 0.35, 1.05).astype(
            np.float32
        )
        dark_desat = np.asarray(_ramp(0.08, 0.22, L_new), dtype=np.float32)
        hi_desat = 1.0 - 0.5 * np.asarray(_ramp(0.84, 0.98, L_new), dtype=np.float32)
        chroma_gain = (chroma_gain * dark_desat * hi_desat).astype(np.float32)

        if auto_tone:
            limbal_taper = 1.0 - 0.35 * np.asarray(
                _ramp(0.80, 0.98, r_norm_act), dtype=np.float32
            )
            w_m = np.clip(amount_act, 0.0, 1.0)
            w_sum = max(1e-5, float(w_m.sum()))
            a_med = float((a_orig * w_m).sum()) / w_sum
            b_med = float((b_orig * w_m).sum()) / w_sum
            a_micro = np.clip(a_orig - a_med, -0.04, 0.04) * 0.15
            b_micro = np.clip(b_orig - b_med, -0.04, 0.04) * 0.15
            a_new = a_tgt * chroma_gain * limbal_taper + a_micro
            b_new = b_tgt * chroma_gain * limbal_taper + b_micro
        else:
            a_new = a_tgt * chroma_gain
            b_new = b_tgt * chroma_gain

        graded_lin = _compress_oklab_to_srgb_gamut_np(L_new, a_new, b_new)
        adjusted = _linear_to_srgb_np(graded_lin) * 255.0
        amount_act = (amount_act * (float(strength) / 100.0)).astype(np.float32)

    mixed = np.clip(
        pixel_f + (adjusted - pixel_f) * amount_act[:, None], 0.0, 255.0
    ).astype(np.float32)
    if not rgb.is_floating_point():
        mixed = np.rint(mixed)

    out_hwc = src_hwc.copy()
    write_idx = amount_act > 0.0
    out_act = src_act.copy()
    out_act[write_idx] = mixed[write_idx].astype(out_hwc.dtype)
    out_hwc[active_mask] = out_act

    out_chw = torch.from_numpy(np.ascontiguousarray(out_hwc.transpose(2, 0, 1))).to(
        device=rgb.device, dtype=rgb.dtype
    )
    result = rgb.clone()
    result[:, y0:y1, x0:x1] = out_chw
    return result


def _build_runtime_source_signature(worker: Any, target: Any) -> tuple[Any, ...] | None:
    """Build a lightweight assignment signature (no stat/base64) for O(1) per-frame memoization."""
    mw = _get_main_window(worker)
    if mw is None or target is None:
        return None
    in_ids = tuple(_safe_dict_keys(getattr(target, "assigned_input_faces", None)))
    emb_ids = tuple(
        _safe_dict_keys(getattr(target, "assigned_merged_embeddings", None))
    )
    if not in_ids and not emb_ids:
        return None

    cards_map = getattr(mw, "input_faces", None)
    card_tokens: list[tuple[Any, ...]] = []
    if isinstance(cards_map, dict):
        for fid in in_ids:
            card = cards_map.get(fid)
            if card is None:
                continue
            card_tokens.append(
                (
                    fid,
                    id(card),
                    id(getattr(card, "cropped_face", None)),
                    str(getattr(card, "media_path", "") or ""),
                    _kps5_token(getattr(card, "embedding_store", None)),
                )
            )

    all_embeds = _collect_all_merged_embeddings(mw) if emb_ids else {}
    embed_tokens: list[tuple[Any, ...]] = []
    for eid in emb_ids:
        ebtn = all_embeds.get(eid)
        if ebtn is None:
            continue
        prof = getattr(ebtn, "iris_profile", None)
        embed_tokens.append((eid, id(ebtn), id(prof)))

    return (tuple(card_tokens), tuple(embed_tokens), _samples_gen)


def prepare_parameters(
    params: dict[str, Any], target: Any, worker: Any
) -> dict[str, Any]:
    """Attach sampled input iris profile and temporal state to a shallow copy of ``params``."""
    if not params.get("IrisColorEnableToggle", False):
        return params

    prepared: dict[str, Any] | None = None

    temporal_state = getattr(target, "iris_color_state", None)
    if isinstance(temporal_state, IrisTemporalState):
        prepared = params.copy()
        prepared["_iris_temporal_state"] = temporal_state

    if params.get("IrisColorSelection") != SOURCE:
        return prepared if prepared is not None else params

    try:
        sig = _build_runtime_source_signature(worker, target)
        if sig is None:
            _log_once(
                "missing",
                "Input iris sample unavailable. Choose a preset or custom color for this face.",
            )
            return prepared if prepared is not None else params

        runtime_prof: _RuntimeIrisProfile | None = None
        cached = getattr(target, "_iris_runtime_cache", None)
        if (
            isinstance(cached, tuple)
            and len(cached) == 2
            and cached[0] == sig
            and isinstance(cached[1], _RuntimeIrisProfile)
        ):
            runtime_prof = cached[1]
        else:
            snap = snapshot_target_sources(worker, target)
            profile = resolve_snapshot_iris_profile(
                worker, snap, include_thumbnail=False
            )
            if profile is not None:
                runtime_prof = _RuntimeIrisProfile(profile)
                # Re-read signature with updated _samples_gen after cold-cache fill,
                # and only cache if assignments did not change before/during inference.
                new_sig = _build_runtime_source_signature(worker, target)
                if new_sig is not None and snap is not None:
                    snap_cards = tuple(
                        (
                            c.card_id,
                            c.card_obj_id,
                            c.cropped_face_id,
                            c.media_path,
                            c.kps5_token,
                        )
                        for c in snap.cards
                    )
                    if new_sig[:2] == sig[:2] and new_sig[:2] == (
                        snap_cards,
                        snap.embed_tokens,
                    ):
                        try:
                            target._iris_runtime_cache = (new_sig, runtime_prof)
                        except (AttributeError, TypeError):
                            pass

        if runtime_prof is None:
            _log_once(
                "missing",
                "Input iris sample unavailable. Choose a preset or custom color for this face.",
            )
            return prepared if prepared is not None else params
        if prepared is None:
            prepared = params.copy()
        prepared["_iris_profile"] = runtime_prof
        rgb = runtime_prof["rgb"]
        prepared["_iris_sample_rgb"] = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
        return prepared
    except Exception as exc:  # noqa: BLE001
        _log_once(
            "source-error",
            f"Input eye sample skipped ({type(exc).__name__}). Select a fixed color.",
        )
        return prepared if prepared is not None else params


@torch.no_grad()
def glr_to_478(points: np.ndarray) -> np.ndarray:
    """Write the eyes of the 729 GNM points in the 478-point layout used by this module.

    Only the eyelid openings and the irises are filled; every other point stays at zero.
    """
    src = np.asarray(points, dtype=np.float32)
    out = np.zeros((478, 2), dtype=np.float32)
    steps = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    for (index, ids), (iris_ids, lid_ids) in zip(EYES, GLR_EYES, strict=True):
        lid = src[list(lid_ids)]
        # The two corners are the points the furthest apart, however tilted the eye is.
        gaps = np.linalg.norm(lid[:, None] - lid[None], axis=2)
        ends = divmod(int(gaps.argmax()), len(lid))
        left, right = sorted(ends, key=lambda i: float(lid[i, 0]))
        corner = lid[left]
        width = float(np.linalg.norm(lid[right] - corner))
        if width < 1.0:
            out[[index, *ids]] = np.nan
            continue
        along = (lid[right] - corner) / width
        down = np.array([-along[1], along[0]], dtype=np.float32)
        x, y = (lid - corner) @ along, (lid - corner) @ down
        order = np.argsort(x)
        corners = (order == left) | (order == right)
        edges = []
        for side in (y[order] <= 0.0, y[order] >= 0.0):
            keep = order[side | corners]
            edges.append(
                corner
                + np.outer(steps * width, along)
                + np.outer(np.interp(steps * width, x[keep], y[keep]), down)
            )
        # Upper lid from corner to corner, then the lower lid back to the start.
        out[list(ids)] = np.concatenate((edges[0], edges[1][7:0:-1]))

        iris = src[list(iris_ids)]
        center = iris.mean(0)
        spread = iris - center
        rx = math.sqrt(2.0 * float(((spread @ along) ** 2).mean())) * GLR_IRIS_SCALE
        ry = math.sqrt(2.0 * float(((spread @ down) ** 2).mean())) * GLR_IRIS_SCALE
        out[index] = center
        out[index + 1 : index + 5] = (
            center + rx * along,
            center - ry * down,
            center - rx * along,
            center + ry * down,
        )
    return out


def _glr_eye_weights(points_478: np.ndarray, sigmas: np.ndarray) -> list[float]:
    """Return how far each eye can be trusted (1 = color it, 0 = closed or hidden)."""
    weights = []
    for (_index, ids), (iris_ids, _lid_ids) in zip(EYES, GLR_EYES, strict=True):
        width = float(np.linalg.norm(points_478[ids[0]] - points_478[ids[8]]))
        doubt = float(np.mean(sigmas[list(iris_ids)])) / max(width, 1e-3)
        trusted = math.isfinite(doubt)
        weights.append(1.0 - float(_ramp(*GLR_DOUBT_FADE, doubt)) if trusted else 0.0)
    return weights


def _detect_glr_eyes(
    worker: Any, rgb: torch.Tensor
) -> tuple[np.ndarray, list[float]] | None:
    """Find the eyes of the swap crop with GNM: 478-layout points and trust per eye."""
    fw = _get_function_worker(worker)
    fld = getattr(fw, "face_landmark_detectors", None)
    if fld is None:
        return None
    result = fld.detect_face_landmark_glr729_aligned(rgb)
    if result is None:
        return None
    points = glr_to_478(result[0])
    weights = _glr_eye_weights(points, result[1])
    for (index, ids), weight in zip(EYES, weights, strict=True):
        if weight <= 0.0:
            # Not a number = this eye is skipped before any pixel work.
            points[list(ids)] = np.nan
            points[index : index + 5] = np.nan
    return points, weights


def apply(
    rgb: torch.Tensor,
    params: dict[str, Any],
    worker: Any,
    *,
    kps_478_crop: np.ndarray | None = None,
) -> torch.Tensor:
    """Apply per-face iris color correction to a ``[3, 512, 512]`` RGB swap tensor."""
    if not params.get("IrisColorEnableToggle", False) or tuple(rgb.shape) != (
        3,
        512,
        512,
    ):
        return rgb
    try:
        strength = _bounded(params, "IrisColorStrengthSlider", 0, 100)
        color = selected_color(params)
        if not strength or color is None:
            return rgb

        def _detect_crop_points() -> np.ndarray | None:
            small_256 = (
                torch.nn.functional.avg_pool2d(rgb.float(), 2, 2)
                .clamp_(0.0, 255.0)
                .div_(255.0)
                .unsqueeze(0)
                .contiguous()
            )
            return _detect_from_worker(worker, small_256)

        # Reuse validated 478-pt crop landmarks when explicitly provided by a caller;
        # otherwise downsample 512x512 -> 256x256 on the swap's device for GPU
        # FaceLandmark478 aligned inference.
        opening = _OPENING_478
        eye_weights: list[float] | None = None
        points = None
        if params.get("IrisColorGNMToggle", DEFAULTS["IrisColorGNMToggle"]):
            found = _detect_glr_eyes(worker, rgb)
            if found is not None:
                points, eye_weights = found
                opening = _OPENING_GLR
        if points is None:
            points = _is_valid_478_points(kps_478_crop)
        used_precomputed_478 = points is not None and eye_weights is None
        if points is None:
            points = _detect_crop_points()
        if points is None:
            return rgb

        scale = _bounded(params, "IrisColorSizeSlider", 70, 115) / 100.0
        auto_fit = bool(
            params.get("IrisColorAutoFitToggle", DEFAULTS["IrisColorAutoFitToggle"])
        )
        auto_tone = bool(
            params.get("IrisColorAutoToneToggle", DEFAULTS["IrisColorAutoToneToggle"])
        )
        lighting_match = _bounded(params, "IrisColorLightingMatchSlider", 0, 100)
        is_single_frame = bool(getattr(worker, "is_single_frame", False))
        is_recording = bool(
            getattr(getattr(worker, "video_processor", None), "recording", False)
        )
        preview = bool(
            params.get("IrisColorPreviewToggle", False)
            and is_single_frame
            and not is_recording
        )
        temporal_state = params.get("_iris_temporal_state")
        if not isinstance(temporal_state, IrisTemporalState):
            temporal_state = None
        reuse_vr_ema = bool(params.get("_vr_reuse_color_stats_ema", False))
        raw_frame_num = getattr(worker, "frame_number", None)
        frame_num = (
            raw_frame_num
            if isinstance(raw_frame_num, int) and raw_frame_num >= 0
            else None
        )

        pre_fetched_roi: tuple[int, int, np.ndarray] | None = None
        eye_regions: list[EyeRegion] = []
        if auto_fit:
            bounds: list[tuple[int, int, int, int]] = []
            for ix, ids in EYES:
                geom = _validate_eye_geometry(points, ix, ids, opening)
                if geom is not None:
                    lid, center, _axis, rx_0, ry_0, _w, _ap, _vis = geom
                    bx0, by0, bx1, by1 = _eye_roi_bounds(lid, center, rx_0, ry_0)
                    if bx1 - bx0 >= 8 and by1 - by0 >= 8:
                        bounds.append((bx0, by0, bx1, by1))
            if not bounds and used_precomputed_478:
                points = _detect_crop_points()
                used_precomputed_478 = False
                if points is None:
                    return rgb
                for ix, ids in EYES:
                    geom = _validate_eye_geometry(points, ix, ids)
                    if geom is not None:
                        lid, center, _axis, rx_0, ry_0, _w, _ap, _vis = geom
                        bx0, by0, bx1, by1 = _eye_roi_bounds(lid, center, rx_0, ry_0)
                        if bx1 - bx0 >= 8 and by1 - by0 >= 8:
                            bounds.append((bx0, by0, bx1, by1))
            if not bounds:
                return rgb

            ux0 = min(b[0] for b in bounds)
            uy0 = min(b[1] for b in bounds)
            ux1 = max(b[2] for b in bounds)
            uy1 = max(b[3] for b in bounds)
            roi_t = rgb[:, uy0:uy1, ux0:ux1]
            if rgb.dtype == torch.uint8:
                roi_hwc = copy_to_cpu(roi_t.permute(1, 2, 0).contiguous()).numpy()
                roi_u8 = roi_hwc
            else:
                roi_hwc = copy_to_cpu(
                    roi_t.float().permute(1, 2, 0).contiguous()
                ).numpy()
                roi_u8 = np.clip(roi_hwc, 0.0, 255.0).astype(np.uint8)
            pre_fetched_roi = (ux0, uy0, roi_hwc)

            eye_regions = analyze_eyes(
                roi_u8,
                points,
                scale=scale,
                auto_fit=True,
                temporal_state=None if is_single_frame else temporal_state,
                update_temporal=not is_single_frame and not reuse_vr_ema,
                reuse_temporal=not is_single_frame and reuse_vr_ema,
                frame_number=frame_num,
                roi_offset=(ux0, uy0),
                compute_quality=False,
                opening=opening,
            )
            if not eye_regions and used_precomputed_478:
                points = _detect_crop_points()
                used_precomputed_478 = False
                if points is not None:
                    fb_bounds: list[tuple[int, int, int, int]] = []
                    for ix, ids in EYES:
                        geom = _validate_eye_geometry(points, ix, ids)
                        if geom is not None:
                            lid, center, _axis, rx_0, ry_0, _w, _ap, _vis = geom
                            bx0, by0, bx1, by1 = _eye_roi_bounds(
                                lid, center, rx_0, ry_0
                            )
                            if bx1 - bx0 >= 8 and by1 - by0 >= 8:
                                fb_bounds.append((bx0, by0, bx1, by1))
                    if fb_bounds:
                        ux0 = min(b[0] for b in fb_bounds)
                        uy0 = min(b[1] for b in fb_bounds)
                        ux1 = max(b[2] for b in fb_bounds)
                        uy1 = max(b[3] for b in fb_bounds)
                        fb_roi_t = rgb[:, uy0:uy1, ux0:ux1]
                        if rgb.dtype == torch.uint8:
                            fb_roi_hwc = copy_to_cpu(
                                fb_roi_t.permute(1, 2, 0).contiguous()
                            ).numpy()
                            fb_roi_u8 = fb_roi_hwc
                        else:
                            fb_roi_hwc = copy_to_cpu(
                                fb_roi_t.float().permute(1, 2, 0).contiguous()
                            ).numpy()
                            fb_roi_u8 = np.clip(fb_roi_hwc, 0.0, 255.0).astype(np.uint8)
                        pre_fetched_roi = (ux0, uy0, fb_roi_hwc)
                        eye_regions = analyze_eyes(
                            fb_roi_u8,
                            points,
                            scale=scale,
                            auto_fit=True,
                            temporal_state=None if is_single_frame else temporal_state,
                            update_temporal=not is_single_frame and not reuse_vr_ema,
                            reuse_temporal=not is_single_frame and reuse_vr_ema,
                            frame_number=frame_num,
                            roi_offset=(ux0, uy0),
                            compute_quality=False,
                        )
        else:
            eye_regions = analyze_eyes(
                None,
                points,
                scale=scale,
                auto_fit=False,
                compute_quality=False,
                opening=opening,
            )
            if not eye_regions and used_precomputed_478:
                points = _detect_crop_points()
                used_precomputed_478 = False
                if points is not None:
                    eye_regions = analyze_eyes(
                        None,
                        points,
                        scale=scale,
                        auto_fit=False,
                        compute_quality=False,
                    )

        if not eye_regions:
            return rgb
        if eye_weights is not None:
            for region in eye_regions:
                region.alpha = region.alpha * eye_weights[region.eye_index]

        iris_profile = (
            params.get("_iris_profile")
            if params.get("IrisColorSelection") == SOURCE
            else None
        )

        return tint(
            rgb,
            eye_regions,
            color,
            strength,
            _bounded(params, "IrisColorLiftSlider", -40, 40),
            preview=preview,
            detail=_bounded(params, "IrisColorDetailSlider", 0, 100),
            auto_tone=auto_tone,
            lighting_match=lighting_match,
            iris_profile=iris_profile,
            pre_fetched_roi=pre_fetched_roi,
        )
    except Exception as exc:  # noqa: BLE001
        _log_once(
            "model-error",
            f"Correction skipped ({type(exc).__name__}: {str(exc)[:150]}). Check FaceLandmark478.",
        )
        return rgb
