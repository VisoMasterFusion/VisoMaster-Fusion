"""Per-face iris color correction for VisoMaster Fusion.

Uses VisoMaster's GPU-accelerated ``FaceLandmark478`` model via ``ModelsProcessor``
and ``FaceLandmarkDetectors`` to locate each eye and iris on the aligned 512x512
swap crop, then blends the target iris chromaticity directly on the swap's device
while preserving pupil darkness, sclera whites, specular catchlights, and natural
iris texture.
"""

from __future__ import annotations

import colorsys
import math
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch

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
}

_SOURCE_LOCK = Lock()
_LOG_LOCK = Lock()
_samples: OrderedDict[tuple[Any, ...], Optional[tuple[float, float, float]]] = (
    OrderedDict()
)
_logged_messages: set[str] = set()


def _log_once(key: str, text: str) -> None:
    with _LOG_LOCK:
        if key not in _logged_messages:
            _logged_messages.add(key)
            print(f"[INFO] Iris Color: {text}", flush=True)


def clear_sample_cache() -> None:
    """Clear cached input-face iris chromaticity samples."""
    with _SOURCE_LOCK:
        _samples.clear()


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

    def custom(
        key: str, label: str, limit: int, mode: str, tip: str
    ) -> dict[str, Any]:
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
            "Use a natural preset, dial in a custom hue or RGB color, or sample the first assigned input photo.",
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
            "Reduce if the tint reaches the whites. The visible area is also clipped to the eyelids.",
        ),
        "IrisColorPreviewToggle": child(
            "IrisColorPreviewToggle",
            "Show Mask on Pause",
            "Show the affected iris region in cyan during single-frame preview only. Playback and recording use the actual color.",
        ),
    }


def _ramp(a: float, b: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def eye_mask(
    points: np.ndarray,
    index: int,
    ids: tuple[int, ...],
    scale: float = 1.0,
) -> Optional[tuple[int, int, np.ndarray]]:
    """Return a local feathered iris annulus ``(x0, y0, alpha)`` clipped to the eyelid polygon."""
    lid = points[list(ids)]
    center = points[index]
    edge = points[index + 1 : index + 5]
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
    if aperture < max(2.7, width * 0.105, ry * 0.48):
        return None
    if (
        cv2.pointPolygonTest(lid.astype(np.float32), tuple(map(float, center)), True)
        < -ry * 0.09
    ):
        return None

    visible = float(_ramp(0.48, 0.95, aperture / ry))
    visible *= float(_ramp(0.105, 0.20, aperture / width))
    if visible < 0.025:
        return None

    size = int(math.ceil(max(rx, ry) * 1.22 + 3))
    x, y = np.rint(center).astype(int)
    x0, x1 = max(0, int(x) - size), min(512, int(x) + size + 1)
    y0, y1 = max(0, int(y) - size), min(512, int(y) + size + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None

    # Pixel coverage at 4x supersampling, feathered only towards the inside of the eyelid.
    mask = np.zeros(((y1 - y0) * 4, (x1 - x0) * 4), dtype=np.uint8)
    poly = np.rint((lid - [x0, y0]) * 4 + 1.5).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)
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
    points: Optional[np.ndarray], scale: float = 1.0
) -> list[tuple[int, int, np.ndarray]]:
    if points is None:
        return []
    return [
        result
        for ix, ids in EYES
        if (result := eye_mask(points, ix, ids, scale)) is not None
    ]


def _detect_from_worker(
    worker: Any, rgb_256_nchw: torch.Tensor
) -> Optional[np.ndarray]:
    """Run ``FaceLandmark478`` through VisoMaster's GPU-accelerated ``FaceLandmarkDetectors``."""
    fw = getattr(worker, "function_worker", None)
    fld = getattr(fw, "face_landmark_detectors", None)
    if fld is None:
        return None
    return fld.detect_face_landmark_478_aligned(rgb_256_nchw)


def sample_photo(
    rgb512: np.ndarray,
    detect_fn: Callable[[torch.Tensor], Optional[np.ndarray]],
) -> Optional[tuple[float, float, float]]:
    """Extract robust iris chromaticity from a 512x512 RGB aligned face image."""
    rgb256 = cv2.resize(rgb512, (256, 256), interpolation=cv2.INTER_AREA)
    tensor_256 = (
        torch.from_numpy(np.ascontiguousarray(rgb256.transpose(2, 0, 1)))
        .float()
        .div_(255.0)
        .unsqueeze(0)
    )
    points = detect_fn(tensor_256)
    samples = []
    for x, y, a in regions(points, 0.96):
        patch = rgb512[y : y + a.shape[0], x : x + a.shape[1]].astype(np.float32)
        luma = patch @ LUMA_WEIGHTS
        ok = (a > 0.54) & (luma > 22.0) & (luma < 192.0) & (patch.max(2) < 222.0)
        if int(np.count_nonzero(ok)) < 14:
            continue
        lo, hi = np.percentile(luma[ok], [12, 80])
        ok &= (luma >= lo) & (luma <= hi)
        if int(ok.sum()) >= 8:
            samples.append(patch[ok] / luma[ok][:, None])
    if not samples:
        return None
    chroma = np.median(np.concatenate(samples, axis=0), axis=0)
    chroma = chroma / max(1e-6, float(chroma @ LUMA_WEIGHTS))
    clipped = np.clip(chroma, 0.22, 1.9)
    return (float(clipped[0]), float(clipped[1]), float(clipped[2]))


def _aligned_input(card: Any):
    """Yield 512x512 RGB aligned views of an assigned input face card."""
    points = (getattr(card, "embedding_store", None) or {}).get("kps_5")
    photo = str(getattr(card, "media_path", "") or "")
    path = Path(photo)
    if (
        points is not None
        and not photo.startswith(("\\\\", "//"))
        and path.suffix.lower()
        in {".png", ".bmp", ".jpg", ".jpeg", ".tiff", ".tif", ".webp"}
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
    crop = getattr(card, "cropped_face", None)
    if isinstance(crop, np.ndarray) and crop.ndim == 3 and min(crop.shape[:2]) >= 72:
        yield cv2.cvtColor(
            cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )


def _file_stat_token(path_str: str) -> tuple[int, int]:
    if not path_str or path_str.startswith(("\\\\", "//")):
        return (0, 0)
    try:
        st = Path(path_str).stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def source_color(worker: Any, target: Any) -> Optional[tuple[float, float, float]]:
    """Sample and cache iris chromaticity from the target's first assigned input photo."""
    mw = getattr(worker, "main_window", None)
    cards = getattr(mw, "input_faces", None) or {}
    assigned = getattr(target, "assigned_input_faces", None) or {}
    ids = tuple(assigned)
    if not ids:
        return None
    card = cards.get(ids[0])
    if card is None:
        return None

    media_path = str(getattr(card, "media_path", "") or "")
    key = (
        ids[0],
        id(card),
        id(getattr(card, "cropped_face", None)),
        media_path,
        _file_stat_token(media_path),
    )
    with _SOURCE_LOCK:
        if key in _samples:
            _samples.move_to_end(key)
            return _samples[key]

    detect_fn = lambda t: _detect_from_worker(worker, t)
    value: Optional[tuple[float, float, float]] = None
    for aligned in _aligned_input(card):
        value = sample_photo(aligned, detect_fn)
        if value is not None:
            break

    with _SOURCE_LOCK:
        _samples[key] = value
        _samples.move_to_end(key)
        while len(_samples) > 32:
            _samples.popitem(last=False)
    return value


def _bounded(params: dict[str, Any], key: str, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(params.get(key, DEFAULTS[key]))))


def selected_color(
    params: dict[str, Any],
) -> Optional[tuple[float, float, float]]:
    """Return the RGB chromaticity reference for the currently selected iris color mode."""
    mode = params.get("IrisColorSelection", "Blue")
    if mode == SOURCE:
        return params.get("_iris_sample_rgb")
    if mode == HUE:
        h = _bounded(params, "IrisColorHueSlider", 0, 359)
        s = _bounded(params, "IrisColorSaturationSlider", 0, 100)
        r, g, b = colorsys.hsv_to_rgb(h / 360.0, s / 100.0, 1.0)
        return (r * 255.0, g * 255.0, b * 255.0)
    if mode == RGB:
        values = tuple(float(_bounded(params, k, 0, 255)) for k in CHANNELS)
        return values if any(values) else (1.0, 1.0, 1.0)
    preset = PALETTE.get(mode)
    if preset is None:
        return None
    return (float(preset[0]), float(preset[1]), float(preset[2]))


def tint(
    rgb: torch.Tensor,
    local_regions: list[tuple[int, int, np.ndarray]],
    color: tuple[float, float, float],
    strength: int,
    lift: int,
    preview: bool = False,
    detail: int = 0,
) -> torch.Tensor:
    """Blend compact iris regions on ``rgb.device``, retaining original luma and texture."""
    if not local_regions or not strength:
        return rgb

    x0 = min(x for x, _y, _a in local_regions)
    y0 = min(y for _x, y, _a in local_regions)
    x1 = max(x + a.shape[1] for x, _y, a in local_regions)
    y1 = max(y + a.shape[0] for _x, y, a in local_regions)

    alpha = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for x, y, a in local_regions:
        roi = alpha[y - y0 : y - y0 + a.shape[0], x - x0 : x - x0 + a.shape[1]]
        np.maximum(roi, a, out=roi)

    src = rgb[:, y0:y1, x0:x1]
    pixel = src.float()
    luma = (pixel[0] * 0.2126 + pixel[1] * 0.7152 + pixel[2] * 0.0722).unsqueeze(0)

    # Preserve dark pupil, white sclera, specular highlights, and catchlights.
    gate = ((luma - 11.0) / 21.0).clamp_(0.0, 1.0) * (
        (192.0 - luma) / 58.0
    ).clamp_(0.0, 1.0)
    gate *= ((239.0 - pixel.amax(0, keepdim=True)) / 38.0).clamp_(0.0, 1.0)

    color_arr = np.array(color, dtype=np.float32)
    chroma = color_arr / max(1e-6, float(color_arr @ LUMA_WEIGHTS)) - 1.0

    # Pack the tiny color delta and opacity mask into a single host->device transfer.
    packed = torch.from_numpy(np.concatenate((chroma, alpha.ravel()))).to(
        rgb.device, non_blocking=True
    )
    amount = gate * packed[3:].view(1, *alpha.shape)

    if preview:
        adjusted = torch.cat(
            (
                torch.zeros_like(luma),
                torch.full_like(luma, 255.0),
                torch.full_like(luma, 232.0),
            )
        )
    else:
        delta = packed[:3].view(3, 1, 1)
        light = luma + float(lift)
        if detail:
            # Boost high frequencies already inside the iris annulus using a masked
            # average so sclera, glints, and the pupil cannot create dark halos.
            weight = amount.clamp(0.0, 1.0)
            pair = torch.cat((luma * weight, weight), 0)
            means = torch.nn.functional.avg_pool2d(pair, 5, stride=1, padding=2)
            base = means[0:1] / means[1:2].clamp_min(1e-5)
            high = (luma - base).clamp(-14.0, 14.0)
            light = (
                light
                + high * (float(detail) / 100.0) * means[1:2].mul(2.0).clamp_max(1.0)
            )
        if lift < 0 or detail:
            light = light.clamp(0.0, 255.0)
        # Compress chromaticity uniformly at the gamut boundary instead of hard-clipping.
        amplitude = torch.minimum(
            light,
            (255.0 - light).clamp_min(0.0) / delta.amax().clamp_min(0.001),
        )
        adjusted = light + amplitude * delta
        amount = amount * (float(strength) / 100.0)

    mixed = torch.lerp(pixel, adjusted, amount).clamp_(0.0, 255.0)
    if not rgb.is_floating_point():
        mixed = mixed.round()

    result = rgb.clone()
    result[:, y0:y1, x0:x1] = torch.where(amount > 0.0, mixed.to(rgb.dtype), src)
    return result


def prepare_parameters(
    params: dict[str, Any], target: Any, worker: Any
) -> dict[str, Any]:
    """Attach sampled input iris chromaticity to a shallow copy of ``params`` for this swap."""
    if (
        not params.get("IrisColorEnableToggle", False)
        or params.get("IrisColorSelection") != SOURCE
    ):
        return params
    try:
        color = source_color(worker, target)
        if color is None:
            _log_once(
                "missing",
                "Input iris sample unavailable. Choose a preset or custom color for this face.",
            )
            return params
        prepared = params.copy()
        prepared["_iris_sample_rgb"] = color
        return prepared
    except Exception as exc:
        _log_once(
            "source-error",
            f"Input eye sample skipped ({type(exc).__name__}). Select a fixed color.",
        )
        return params


@torch.no_grad()
def apply(rgb: torch.Tensor, params: dict[str, Any], worker: Any) -> torch.Tensor:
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

        # Downsample 512x512 -> 256x256 directly on the swap's device for GPU FaceLandmark478.
        small_256 = (
            torch.nn.functional.avg_pool2d(rgb.float(), 2, 2)
            .clamp_(0.0, 255.0)
            .div_(255.0)
            .unsqueeze(0)
            .contiguous()
        )
        points = _detect_from_worker(worker, small_256)
        masks = regions(
            points, _bounded(params, "IrisColorSizeSlider", 70, 115) / 100.0
        )
        preview = bool(
            params.get("IrisColorPreviewToggle", False)
            and getattr(worker, "is_single_frame", False)
            and not getattr(
                getattr(worker, "video_processor", None), "recording", False
            )
        )
        return tint(
            rgb,
            masks,
            color,
            strength,
            _bounded(params, "IrisColorLiftSlider", -40, 40),
            preview=preview,
            detail=_bounded(params, "IrisColorDetailSlider", 0, 100),
        )
    except Exception as exc:
        _log_once(
            "model-error",
            f"Correction skipped ({type(exc).__name__}: {str(exc)[:150]}). Check FaceLandmark478.",
        )
        return rgb
