"""Hardware-accelerated VRAM video decoding and encoding via NVIDIA PyNvVideoCodec.

PyNvVideoCodec is strictly optional: if it is not installed in the user's Python
environment (or on non-NVIDIA / macOS / CPU systems), all functions and classes
in this module degrade cleanly without raising import errors and transparently
fall back to OpenCV (``cv2.VideoCapture``) and FFmpeg.

Provides:
- ``NvVideoCapture``: A thread-safe, ``cv2.VideoCapture``-compatible GPU decoder
  backed by ``PyNvVideoCodec.SimpleDecoder`` (NVDEC). Supports both zero-copy
  VRAM reads (``read_gpu`` returning ``[3, H, W]`` RGB ``uint8`` CUDA tensors)
  and standard CPU BGR ``read()`` compatibility for UI/legacy callers.
- ``open_video_capture``: Opens ``NvVideoCapture`` when supported on the current
  system/GPU/codec and transparently falls back to ``cv2.VideoCapture``.
- ``NvVideoEncoder``: Hardware NVENC encoder backed by
  ``PyNvVideoCodec.CreateEncoder`` + ``PyNvVideoCodec.FFmpegMuxer`` that encodes
  directly from CUDA ``[3, H, W]`` RGB ``uint8`` tensors without copying raw
  pixels back across PCIe.
"""

from __future__ import annotations

from dataclasses import dataclass
import fractions
import json
import os
import shutil
import subprocess
import threading
from time import perf_counter
from typing import Any, Callable, Mapping, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.processors.utils import platform_support

_PYNV_CHECK_LOCK = threading.Lock()
_PYNV_AVAILABLE: Optional[bool] = None
_PYNV_MODULE: Any = None
_PYNV_MISSING_LOGGED: bool = False


@dataclass(frozen=True)
class VideoProbeInfo:
    """Cached container, stream, and rotation metadata from a single ``ffprobe`` call."""

    format_name: str = ""
    codec_name: str = ""
    pix_fmt: str = ""
    width: int = 0
    height: int = 0
    rotation: int = 0
    has_video: bool = False
    probed: bool = False
    color_space: str = ""
    color_transfer: str = ""


# Cache ffprobe container/stream/rotation metadata per (path, mtime_ns, size)
# to avoid repeated subprocesses across pre-checks and capture initialization.
_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE: dict[Tuple[str, int, int], VideoProbeInfo] = {}
_PROBE_CACHE_MAX = 256


def reset_pynv_availability_cache() -> None:
    """Clears cached PyNvVideoCodec probe state (primarily for unit tests)."""
    global _PYNV_AVAILABLE, _PYNV_MODULE, _PYNV_MISSING_LOGGED
    with _PYNV_CHECK_LOCK:
        _PYNV_AVAILABLE = None
        _PYNV_MODULE = None
        _PYNV_MISSING_LOGGED = False


def is_pynv_available() -> bool:
    """Returns True when CUDA + optional PyNvVideoCodec are available and enabled."""
    global _PYNV_AVAILABLE, _PYNV_MODULE, _PYNV_MISSING_LOGGED

    if os.environ.get("VISOMASTER_DISABLE_PYNV", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False

    with _PYNV_CHECK_LOCK:
        if _PYNV_AVAILABLE is not None:
            return _PYNV_AVAILABLE

        if (
            not torch.cuda.is_available()
            or getattr(torch.version, "hip", None) is not None
        ):
            _PYNV_AVAILABLE = False
            return False

        try:
            import PyNvVideoCodec as nvc  # type: ignore[import-not-found]

            has_api = (
                hasattr(nvc, "SimpleDecoder")
                and hasattr(nvc, "CreateEncoder")
                and hasattr(nvc, "FFmpegMuxer")
                and hasattr(nvc, "OutputColorType")
            )
            _PYNV_MODULE = nvc if has_api else None
            _PYNV_AVAILABLE = bool(has_api)
        except Exception:
            _PYNV_MODULE = None
            _PYNV_AVAILABLE = False
            if not _PYNV_MISSING_LOGGED:
                _PYNV_MISSING_LOGGED = True
                print(
                    "[INFO] Optional package 'PyNvVideoCodec' is not installed; "
                    "using OpenCV/FFmpeg video decode and encode fallback."
                )

        return _PYNV_AVAILABLE


def _get_nvc() -> Any:
    if not is_pynv_available():
        raise RuntimeError("PyNvVideoCodec is not available in this environment.")
    return _PYNV_MODULE


def get_default_cuda_gpu_id(device: Any = None) -> int:
    """Resolves a CUDA GPU ordinal from a torch device/string or current CUDA device."""
    if device is not None:
        try:
            dev = torch.device(device)
            if dev.type == "cuda" and dev.index is not None:
                return int(dev.index)
        except Exception:
            pass
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return int(torch.cuda.current_device())
    except Exception:
        pass
    return 0


def bt709_vui_bsf_for_codec(codec: str) -> Optional[str]:
    """Returns the FFmpeg bitstream filter string that tags BT.709 limited-range VUI."""
    c = str(codec or "").strip().lower()
    if c == "hevc":
        return (
            "hevc_metadata=colour_primaries=1:transfer_characteristics=1:"
            "matrix_coefficients=1:video_full_range_flag=0"
        )
    if c == "h264":
        return (
            "h264_metadata=colour_primaries=1:transfer_characteristics=1:"
            "matrix_coefficients=1:video_full_range_flag=0"
        )
    if c == "av1":
        return (
            "av1_metadata=color_primaries=1:transfer_characteristics=1:"
            "matrix_coefficients=1:color_range=tv"
        )
    return None


def _downsample_rgb_chroma_left_cosited(strip_f: torch.Tensor) -> torch.Tensor:
    """Downsamples ``[3, H_even, W_even]`` float32 RGB 2x2 with BT.709/HEVC left-cosited chroma.

    Vertical 2:1 averaging pairs ``(2y, 2y+1)``; horizontal ``[0.25, 0.5, 0.25]``
    is centered on even columns ``2x`` (with edge replication at ``x = 0``),
    eliminating the 0.5px horizontal phase shift of a 2x2 box filter.
    """
    w = int(strip_f.shape[2])
    v = 0.5 * (strip_f[:, 0::2, :] + strip_f[:, 1::2, :])
    vp = F.pad(v, (1, 1, 0, 0), mode="replicate")
    return (
        0.25 * vp[:, :, 0:w:2]
        + 0.5 * vp[:, :, 1 : w + 1 : 2]
        + 0.25 * vp[:, :, 2 : w + 2 : 2]
    )


@torch.no_grad()
def _rgb_chw_to_nv12_bt709(src_rgb_chw: torch.Tensor, nv12_buf: torch.Tensor) -> None:
    """Converts ``[3, H, W]`` uint8 RGB to BT.709 limited-range NV12 directly in VRAM.

    Processes even-height horizontal strips with in-place arithmetic so peak temporary
    VRAM stays bounded (~40-80 MB even for 8K frames) rather than allocating ~1.2 GB+
    of full-frame FP32 intermediates inside the encoder stream pool.
    """
    height = int(src_rgb_chw.shape[1])
    y_scale = 219.0 / 255.0
    c_scale = 224.0 / 255.0
    y_plane = nv12_buf[:height, :]
    uv_plane = nv12_buf[height:, :]

    # Even strip height guarantees exact 2x2 chroma alignment across strip boundaries.
    strip_h = 512
    for y0 in range(0, height, strip_h):
        y1 = min(y0 + strip_h, height)
        # Ensure strip height is even unless height itself is odd (NV12 requires even height).
        if (y1 - y0) % 2 != 0 and y1 < height:
            y1 -= 1

        strip_f = src_rgb_chw[:, y0:y1, :].float()
        r, g, b = strip_f[0], strip_f[1], strip_f[2]

        # BT.709 limited range (TV): Y in [16, 235]
        y = r.mul(0.2126 * y_scale)
        y.add_(g, alpha=0.7152 * y_scale)
        y.add_(b, alpha=0.0722 * y_scale)
        y.add_(16.0).round_().clamp_(16.0, 235.0)
        y_plane[y0:y1, :].copy_(y.to(torch.uint8))
        del y

        # BT.709 limited range (TV): Cb/Cr in [16, 240] (left-cosited 4:2:0)
        chroma_rgb = _downsample_rgb_chroma_left_cosited(strip_f)
        del strip_f
        rc, gc, bc = chroma_rgb[0], chroma_rgb[1], chroma_rgb[2]

        cb = rc.mul(-0.114572 * c_scale)
        cb.add_(gc, alpha=-0.385428 * c_scale)
        cb.add_(bc, alpha=0.5 * c_scale)
        cb.add_(128.0).round_().clamp_(16.0, 240.0)

        cr = rc.mul(0.5 * c_scale)
        cr.add_(gc, alpha=-0.454153 * c_scale)
        cr.add_(bc, alpha=-0.045847 * c_scale)
        cr.add_(128.0).round_().clamp_(16.0, 240.0)
        del chroma_rgb

        uv_strip = uv_plane[y0 // 2 : y1 // 2, :]
        uv_strip[:, 0::2].copy_(cb.to(torch.uint8))
        uv_strip[:, 1::2].copy_(cr.to(torch.uint8))
        del cb, cr


@torch.no_grad()
def _rgb_chw_to_p010_bt709(src_rgb_chw: torch.Tensor, p010_buf: torch.Tensor) -> None:
    """Converts ``[3, H, W]`` uint8 RGB to 10-bit BT.709 limited-range P010 directly in VRAM.

    P010 stores 10-bit samples in the upper 10 bits of 16-bit unsigned words
    (left-shifted by 6): Y in [64, 940] << 6, Cb/Cr in [64, 960] << 6.
    """
    height = int(src_rgb_chw.shape[1])
    y_scale = 876.0 / 255.0
    c_scale = 896.0 / 255.0
    y_plane = p010_buf[:height, :]
    uv_plane = p010_buf[height:, :]
    out_dtype = p010_buf.dtype

    strip_h = 512
    for y0 in range(0, height, strip_h):
        y1 = min(y0 + strip_h, height)
        if (y1 - y0) % 2 != 0 and y1 < height:
            y1 -= 1

        strip_f = src_rgb_chw[:, y0:y1, :].float()
        r, g, b = strip_f[0], strip_f[1], strip_f[2]

        # BT.709 10-bit limited range (TV): Y in [64, 940], MSB-aligned (<< 6)
        y = r.mul(0.2126 * y_scale)
        y.add_(g, alpha=0.7152 * y_scale)
        y.add_(b, alpha=0.0722 * y_scale)
        y.add_(64.0).round_().clamp_(64.0, 940.0)
        y_u16 = y.to(torch.int32).bitwise_left_shift_(6).to(out_dtype)
        y_plane[y0:y1, :].copy_(y_u16)
        del y, y_u16

        # BT.709 10-bit limited range (TV): Cb/Cr in [64, 960], MSB-aligned (<< 6)
        chroma_rgb = _downsample_rgb_chroma_left_cosited(strip_f)
        del strip_f
        rc, gc, bc = chroma_rgb[0], chroma_rgb[1], chroma_rgb[2]

        cb = rc.mul(-0.114572 * c_scale)
        cb.add_(gc, alpha=-0.385428 * c_scale)
        cb.add_(bc, alpha=0.5 * c_scale)
        cb.add_(512.0).round_().clamp_(64.0, 960.0)
        cb_u16 = cb.to(torch.int32).bitwise_left_shift_(6).to(out_dtype)

        cr = rc.mul(0.5 * c_scale)
        cr.add_(gc, alpha=-0.454153 * c_scale)
        cr.add_(bc, alpha=-0.045847 * c_scale)
        cr.add_(512.0).round_().clamp_(64.0, 960.0)
        cr_u16 = cr.to(torch.int32).bitwise_left_shift_(6).to(out_dtype)
        del chroma_rgb, cb, cr

        uv_strip = uv_plane[y0 // 2 : y1 // 2, :]
        uv_strip[:, 0::2].copy_(cb_u16)
        uv_strip[:, 1::2].copy_(cr_u16)
        del cb_u16, cr_u16


class _Nv12CudaFrame:
    """Two-plane CUDA array interface wrapper for PyNvVideoCodec NV12 encoding."""

    def __init__(self, nvc_mod: Any, nv12_buf: torch.Tensor, width: int, height: int):
        self._nv12_buf = nv12_buf
        y_ptr = nv12_buf.data_ptr()
        uv_ptr = nv12_buf[height:, :].data_ptr()
        self._views = [
            nvc_mod.CAIMemoryView(
                (height, width, 1), (width, 1, 1), "|u1", 0, y_ptr, False
            ),
            nvc_mod.CAIMemoryView(
                (height // 2, width // 2, 2), (width, 2, 1), "|u1", 0, uv_ptr, False
            ),
        ]

    def cuda(self) -> list[Any]:
        return self._views


class _P010CudaFrame:
    """Two-plane CUDA array interface wrapper for PyNvVideoCodec 10-bit P010 encoding."""

    def __init__(self, nvc_mod: Any, p010_buf: torch.Tensor, width: int, height: int):
        self._p010_buf = p010_buf
        y_ptr = p010_buf.data_ptr()
        uv_ptr = p010_buf[height:, :].data_ptr()
        row_bytes = width * 2
        self._views = [
            nvc_mod.CAIMemoryView(
                (height, width, 1), (row_bytes, 2, 1), "|u2", 0, y_ptr, False
            ),
            nvc_mod.CAIMemoryView(
                (height // 2, width // 2, 2), (row_bytes, 2, 1), "|u2", 0, uv_ptr, False
            ),
        ]

    def cuda(self) -> list[Any]:
        return self._views


def reset_video_probe_cache() -> None:
    """Clears cached ``ffprobe`` metadata (primarily for unit tests)."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def probe_video_info_ffprobe(media_path: str) -> VideoProbeInfo:
    """Probes container format, primary video stream info, and display rotation once per file.

    Results are cached per ``(abspath, mtime_ns, size)`` so ``open_video_capture``
    can pre-filter incompatible containers/codecs and pass the exact same metadata
    into ``NvVideoCapture`` without spawning a second ``ffprobe`` subprocess.
    """
    if not media_path or not os.path.isfile(media_path):
        return VideoProbeInfo()

    try:
        st = os.stat(media_path)
        cache_key: Optional[Tuple[str, int, int]] = (
            os.path.abspath(media_path),
            st.st_mtime_ns,
            st.st_size,
        )
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _PROBE_CACHE_LOCK:
            cached = _PROBE_CACHE.get(cache_key)
            if cached is not None:
                return cached

    if shutil.which("ffprobe") is None:
        return VideoProbeInfo()

    info = VideoProbeInfo()
    try:
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-select_streams",
            "v:0",
            str(media_path),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            data = json.loads(res.stdout)
            fmt_dict = data.get("format") or {}
            format_name = (
                str(fmt_dict.get("format_name") or "").strip().lower()
                if isinstance(fmt_dict, dict)
                else ""
            )

            streams = data.get("streams") or []
            video_stream: Optional[dict[str, Any]] = None
            if isinstance(streams, list):
                for s in streams:
                    if isinstance(s, dict) and s.get("codec_type", "video") == "video":
                        video_stream = s
                        break

            rotation = 0
            if video_stream is not None:

                def _find_rot(obj: Any) -> Any:
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            if k.lower() == "rotation":
                                return v
                            found = _find_rot(v)
                            if found is not None:
                                return found
                    elif isinstance(obj, list):
                        for item in obj:
                            found = _find_rot(item)
                            if found is not None:
                                return found
                    return None

                raw_rot = _find_rot(video_stream)
                if raw_rot is not None:
                    # FFprobe displaymatrix.rotation is counter-clockwise (e.g. -90
                    # means rotate 90° clockwise to display upright). Negate to
                    # clockwise degrees so apply_gpu_rotation matches OpenCV's
                    # CAP_PROP_ORIENTATION_AUTO=1 and _apply_frame_rotation().
                    angle = (-int(round(float(raw_rot)))) % 360
                    if angle in (90, 180, 270):
                        rotation = angle

                info = VideoProbeInfo(
                    format_name=format_name,
                    codec_name=str(video_stream.get("codec_name") or "")
                    .strip()
                    .lower(),
                    pix_fmt=str(video_stream.get("pix_fmt") or "").strip().lower(),
                    width=int(video_stream.get("width") or 0),
                    height=int(video_stream.get("height") or 0),
                    rotation=rotation,
                    has_video=True,
                    probed=True,
                    color_space=str(video_stream.get("color_space") or "")
                    .strip()
                    .lower(),
                    color_transfer=str(video_stream.get("color_transfer") or "")
                    .strip()
                    .lower(),
                )
            else:
                info = VideoProbeInfo(
                    format_name=format_name,
                    has_video=False,
                    probed=True,
                )
    except Exception:
        return VideoProbeInfo()

    if cache_key is not None and info.probed:
        with _PROBE_CACHE_LOCK:
            if len(_PROBE_CACHE) >= _PROBE_CACHE_MAX:
                _PROBE_CACHE.clear()
            _PROBE_CACHE[cache_key] = info

    return info


# OpenCV reads every video with the BT.601 colors of SD video. This matrix undoes that
# and applies the BT.709 colors of HD video, on ``B, G, R`` pixels.
_BT601_TO_BT709_BGR = np.array(
    [
        [1.04180, -0.02769, -0.01411],
        [0.05840, 0.84505, 0.09655],
        [-0.01405, -0.07235, 1.08640],
    ],
    dtype=np.float32,
)


# Asked at every frame, so the option also acts while a video plays.
_correct_colors: Callable[[], bool] = lambda: True


def set_correct_colors_source(wanted: Callable[[], bool]) -> None:
    """Gives the function that tells if Correct SDR Video Colors is on."""
    global _correct_colors
    _correct_colors = wanted


class HdVideoCapture:
    """OpenCV video reader that returns the right colors for BT.709 videos.

    It holds the reader: a Python subclass of ``cv2.VideoCapture`` crashes when freed.
    """

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture

    def __getattr__(self, name: str) -> Any:
        return getattr(self._capture, name)

    def read(self, *args: Any) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self._capture.read(*args)
        if not ok or frame is None or not _correct_colors():
            return ok, frame
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.transform(frame, _BT601_TO_BT709_BGR)
        return ok, frame


def has_bt709_colors(info: VideoProbeInfo) -> bool:
    """Tells if a video has HD colors; without a tag, its size decides, as in players."""
    if not info.has_video or not info.pix_fmt.startswith(("yuv", "nv", "p0")):
        return False
    if info.color_space and info.color_space != "unknown":
        return info.color_space == "bt709"
    if info.pix_fmt.startswith("yuvj"):
        return False
    if info.color_transfer in ("smpte2084", "arib-std-b67"):  # HDR: BT.2020 colors
        return False
    return info.width >= 1280 or info.height > 576


def opencv_capture(
    media_path: str, *args: Any
) -> Union[cv2.VideoCapture, HdVideoCapture]:
    """Opens a video file with OpenCV, with the right colors when it is an HD one."""
    capture = cv2.VideoCapture(media_path, *args)
    if has_bt709_colors(probe_video_info_ffprobe(media_path)):
        return HdVideoCapture(capture)
    return capture


def probe_video_rotation_ffprobe(media_path: str) -> int:
    """Probes video display rotation metadata (0, 90, 180, or 270 degrees).

    Unlike ``misc_helpers.get_video_rotation`` (which short-circuits to 0 when
    OpenCV supports ``CAP_PROP_ORIENTATION_AUTO``), NVDEC always decodes stored
    pixel orientation, so we query the container rotation tag once per file.
    """
    return probe_video_info_ffprobe(media_path).rotation


@torch.no_grad()
def apply_gpu_rotation(tensor_chw: torch.Tensor, rotation: int) -> torch.Tensor:
    """Applies clockwise video rotation (90, 180, 270) to a ``[C, H, W]`` tensor."""
    angle = int(rotation) % 360
    if angle == 0:
        return tensor_chw
    # torch.rot90 rotates counter-clockwise for positive k; clockwise 90 deg = k=-1 (or 3).
    if angle == 90:
        return torch.rot90(tensor_chw, k=3, dims=(1, 2)).contiguous()
    if angle == 180:
        return torch.rot90(tensor_chw, k=2, dims=(1, 2)).contiguous()
    if angle == 270:
        return torch.rot90(tensor_chw, k=1, dims=(1, 2)).contiguous()
    return tensor_chw


@torch.no_grad()
def resize_gpu_chw(
    tensor_chw: torch.Tensor,
    target_height: int,
    target_width: Optional[int] = None,
) -> torch.Tensor:
    """Resizes a ``[C, H, W]`` uint8 CUDA tensor directly in VRAM.

    Matches ``misc_helpers.read_frame`` sizing rules (even-aligned width when
    computing from ``target_height``).
    """
    orig_h, orig_w = int(tensor_chw.shape[1]), int(tensor_chw.shape[2])
    if orig_h <= 0 or orig_w <= 0 or target_height <= 0:
        return tensor_chw

    if target_width is None:
        if target_height == orig_h:
            return tensor_chw
        aspect_ratio = orig_w / float(orig_h)
        out_w = int(target_height * aspect_ratio)
        if out_w % 2 != 0:
            out_w += 1
        out_w = max(2, out_w)
        out_h = int(target_height)
    else:
        out_h = int(target_height)
        out_w = int(target_width)
        if out_h == orig_h and out_w == orig_w:
            return tensor_chw

    is_downscale = out_h < orig_h or out_w < orig_w
    t_float = tensor_chw.unsqueeze(0).float()
    if is_downscale:
        resized = F.interpolate(
            t_float,
            size=(out_h, out_w),
            mode="area",
        )
    else:
        resized = F.interpolate(
            t_float,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    return resized.squeeze(0).clamp_(0, 255).to(torch.uint8).contiguous()


@torch.no_grad()
def _decoded_rgbp_to_uint8_chw(raw_tensor: torch.Tensor) -> torch.Tensor:
    """Converts a decoded ``[3, H, W]`` RGBP tensor (uint8 or 10/12-bit uint16) to uint8.

    Always returns a newly allocated tensor detached from NVDEC's internal surface
    pool. For 10/12-bit sources decoded by PyNvVideoCodec 3.0 as 16-bit full-range
    ``uint16`` RGBP (where 8-bit ``v`` maps to ``v << 8``), converts in 512-row
    horizontal strips via ``clamp((u16 + 128) >> 8, 0, 255)`` so peak temporary
    VRAM stays bounded even on 4K/8K frames with zero rounding bias.
    """
    if (
        raw_tensor.ndim != 3
        or int(raw_tensor.shape[0]) != 3
        or int(raw_tensor.shape[1]) <= 0
        or int(raw_tensor.shape[2]) <= 0
    ):
        raise RuntimeError(
            f"Unexpected decoded tensor shape: {tuple(raw_tensor.shape)}"
        )

    if raw_tensor.dtype == torch.uint8:
        return raw_tensor.clone()

    if raw_tensor.dtype == torch.uint16:
        height = int(raw_tensor.shape[1])
        out = torch.empty(raw_tensor.shape, dtype=torch.uint8, device=raw_tensor.device)
        strip_h = 512
        for y0 in range(0, height, strip_h):
            y1 = min(y0 + strip_h, height)
            s = raw_tensor[:, y0:y1, :].to(torch.int32)
            s.add_(128).bitwise_right_shift_(8).clamp_(0, 255)
            out[:, y0:y1, :].copy_(s.to(torch.uint8))
            del s
        return out

    raise RuntimeError(
        f"Unsupported decoded tensor dtype: {raw_tensor.dtype} "
        "(expected uint8 or uint16)"
    )


# Containers where PyNvVideoCodec 3.0 SimpleDecoder lacks reliable random-access
# indexing (re-scans whole file on backward seeks, miscounts frames, seek drift)
# or is never hardware-decoded.
_NVDEC_UNSUPPORTED_EXTENSIONS = frozenset({".gif", ".mkv", ".webm", ".flv"})
_NVDEC_UNSUPPORTED_CONTAINERS = frozenset(
    {"matroska", "webm", "flv", "gif", "image2", "image2pipe"}
)
# Universal NVIDIA NVDEC codec family allowlist (GPU-specific profiles such as
# AV1, 4:2:2, 4:4:4, or resolution limits are still validated on the active GPU
# during NvVideoCapture.__init__ so Blackwell/newer GPUs keep full acceleration).
_NVDEC_SUPPORTED_CODECS = frozenset(
    {
        "h264",
        "hevc",
        "av1",
        "vp8",
        "vp9",
        "vc1",
        "wmv3",
        "mpeg4",
        "mpeg2video",
        "mpeg1video",
        "mjpeg",
    }
)


def _nvdec_skip_reason_from_probe(info: VideoProbeInfo) -> Optional[str]:
    """Returns a human-readable skip reason when ``ffprobe`` shows OpenCV should be used."""
    if not info.probed:
        return None
    if not info.has_video:
        return "no video stream found"
    fmt_tokens = {
        tok.strip().lower() for tok in info.format_name.split(",") if tok.strip()
    }
    if fmt_tokens & _NVDEC_UNSUPPORTED_CONTAINERS:
        return (
            f"container '{info.format_name}' lacks reliable random-access seeking "
            "in PyNvVideoCodec"
        )
    codec = info.codec_name.strip().lower()
    if codec and codec not in _NVDEC_SUPPORTED_CODECS:
        return f"codec '{codec}' is not supported by NVDEC"
    return None


def key_frame_seconds(control: Mapping[str, Any]) -> int:
    """Time between two key frames of a recording, from the settings.

    A player can only jump to a key frame, or must decode every frame since the last one.
    """
    try:
        seconds = int(control.get("KeyFrameIntervalSlider", 10))
    except (TypeError, ValueError):
        seconds = 10
    return max(1, min(10, seconds))


def key_frame_gop(control: Mapping[str, Any], fps: float) -> int:
    """Frames between two key frames, for the same time at any frame rate."""
    return max(1, round(float(fps) * key_frame_seconds(control)))


class NvVideoCapture:
    """``cv2.VideoCapture``-compatible GPU video decoder backed by PyNvVideoCodec.

    Decodes directly into GPU VRAM in planar RGB (``[3, H, W]`` ``uint8``) via
    ``PyNvVideoCodec.SimpleDecoder``. Automatically falls back in-place to
    ``cv2.VideoCapture`` if NVDEC fails mid-stream or on a seek error.
    """

    def __init__(
        self,
        media_path: str,
        gpu_id: Optional[int] = None,
        _probe_info: Optional[VideoProbeInfo] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._decoder: Any = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._prefetched_frame0_gpu: Optional[torch.Tensor] = None
        self._fallback_cv: Optional[cv2.VideoCapture] = None
        self._fallback_prefetched_bgr: Optional[np.ndarray] = None
        self._orientation_auto = hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")
        # Time in the video of the last frame read, for CAP_PROP_POS_MSEC
        self._tick_ms = 0.0
        self._first_timestamp = 0
        self._timestamp = 0

        if not media_path or not os.path.isfile(media_path):
            self._closed = True
            raise FileNotFoundError(f"Video file not found: {media_path}")

        nvc = _get_nvc()
        torch.cuda.init()

        self.media_path = str(media_path)
        self.gpu_id = get_default_cuda_gpu_id() if gpu_id is None else int(gpu_id)

        try:
            # Dedicated CUDA stream for decode + dlpack clone + optional GPU rotate/resize
            self._stream = torch.cuda.Stream(device=self.gpu_id)

            # Open NVDEC SimpleDecoder directly into VRAM as planar RGB (CHW uint8/uint16)
            self._decoder = nvc.SimpleDecoder(
                self.media_path,
                gpu_id=self.gpu_id,
                cuda_stream=self._stream.cuda_stream,
                use_device_memory=True,
                output_color_type=nvc.OutputColorType.RGBP,
            )

            meta = self._decoder.get_stream_metadata()
            self._stored_width = int(getattr(meta, "width", 0) or 0)
            self._stored_height = int(getattr(meta, "height", 0) or 0)
            self._num_frames = int(getattr(meta, "num_frames", 0) or 0)
            self._fps = float(getattr(meta, "average_fps", 0.0) or 0.0)
            self._bitrate_bps = float(getattr(meta, "bitrate", 0.0) or 0.0)
            self._codec_name = str(getattr(meta, "codec_name", "") or "")

            if (
                self._stored_width <= 0
                or self._stored_height <= 0
                or self._num_frames <= 0
                or self._fps <= 0.0
            ):
                raise RuntimeError(
                    f"Invalid stream metadata from PyNvVideoCodec "
                    f"({self._stored_width}x{self._stored_height}, "
                    f"frames={self._num_frames}, fps={self._fps})"
                )

            # Reuse pre-probed container rotation (zero extra ffprobe subprocesses)
            # so CAP_PROP_ORIENTATION_AUTO matches OpenCV behavior.
            if _probe_info is not None and _probe_info.probed:
                self._container_rotation = int(_probe_info.rotation)
            else:
                self._container_rotation = probe_video_rotation_ffprobe(self.media_path)

            self._pos: int = 0
            self._needs_seek: bool = False
            self._seek_past_eof: bool = False

            # Sanity-verify that NVDEC actually decodes frame 0 cleanly (catches unsupported
            # pixel formats/profiles such as 4:4:4/min-size immediately on open) AND retain
            # the detached unrotated/unresized uint8 tensor so the first read at frame 0
            # avoids a redundant backward seek_to_index(0) + re-decode.
            test_batch: Any = None
            test_tensor: Any = None
            prefetched_frame0: Optional[torch.Tensor] = None
            try:
                with torch.cuda.stream(self._stream):
                    test_batch = self._decoder.get_batch_frames(1)
                    if not test_batch:
                        raise RuntimeError(
                            "PyNvVideoCodec returned empty batch on frame 0"
                        )
                    self._read_time_unit(nvc, test_batch[0])
                    test_tensor = torch.from_dlpack(test_batch[0])
                    prefetched_frame0 = _decoded_rgbp_to_uint8_chw(test_tensor)
            finally:
                test_tensor = None
                test_batch = None
            self._stream.synchronize()
            self._prefetched_frame0_gpu = prefetched_frame0
            self._pos = 0
            self._needs_seek = False
        except Exception:
            self.release()
            raise

    def _read_time_unit(self, nvc: Any, first_frame: Any) -> None:
        """The decoder gives the time of a frame in the unit of the file only."""
        try:
            demuxer = nvc.CreateDemuxer(filename=self.media_path)
            numerator = float(demuxer.GetTimebaseNum())
            self._tick_ms = 1000.0 * numerator / float(demuxer.GetTimebaseDen())
            self._first_timestamp = self._timestamp = int(first_frame.timestamp)
        except Exception:
            self._tick_ms = 0.0  # unknown: callers then count the frames

    @property
    def is_gpu_backed(self) -> bool:
        return (
            not self._closed and self._fallback_cv is None and self._decoder is not None
        )

    @property
    def codec_name(self) -> str:
        return self._codec_name

    def _release_decoder_only(self) -> None:
        """Releases the NVDEC SimpleDecoder and CUDA stream (caller must hold self._lock)."""
        self._prefetched_frame0_gpu = None
        stream = getattr(self, "_stream", None)
        dec = getattr(self, "_decoder", None)
        self._decoder = None
        if stream is not None and hasattr(stream, "synchronize"):
            try:
                platform_support.blocking_stream_sync(stream=stream)
            except Exception:
                pass
        if dec is not None:
            del dec
        self._stream = None

    def _activate_opencv_fallback(
        self,
        seek_to: int,
        reason: str,
        *,
        prefetched_cv: Optional[cv2.VideoCapture] = None,
        prefetched_bgr: Optional[np.ndarray] = None,
    ) -> bool:
        """Switches this capture in-place from NVDEC to OpenCV VideoCapture (caller holds self._lock)."""
        if self._closed:
            if prefetched_cv is not None:
                try:
                    prefetched_cv.release()
                except Exception:
                    pass
            return False
        if self._fallback_cv is not None:
            if prefetched_cv is not None and prefetched_cv is not self._fallback_cv:
                try:
                    prefetched_cv.release()
                except Exception:
                    pass
            return bool(self._fallback_cv.isOpened())

        target = max(0, int(seek_to))
        cap_cv: Optional[cv2.VideoCapture] = prefetched_cv
        try:
            if cap_cv is None:
                cap_cv = opencv_capture(self.media_path)
                if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                    cap_cv.set(
                        cv2.CAP_PROP_ORIENTATION_AUTO,
                        1 if self._orientation_auto else 0,
                    )
                if not cap_cv.isOpened():
                    cap_cv.release()
                    return False
                if target > 0:
                    cap_cv.set(cv2.CAP_PROP_POS_FRAMES, target)
            elif not cap_cv.isOpened():
                cap_cv.release()
                return False
        except Exception:
            if cap_cv is not None:
                try:
                    cap_cv.release()
                except Exception:
                    pass
            return False

        self._release_decoder_only()
        self._fallback_cv = cap_cv
        self._fallback_prefetched_bgr = prefetched_bgr
        self._pos = target
        self._needs_seek = False
        self._seek_past_eof = False
        print(
            f"[WARN] PyNvVideoCodec failed at frame {self._pos} for "
            f"'{os.path.basename(self.media_path)}' ({reason}); "
            "switched to OpenCV VideoCapture fallback."
        )
        return True

    def _read_from_fallback_cv(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads the next CPU BGR frame from the active OpenCV fallback (caller holds self._lock)."""
        if self._fallback_prefetched_bgr is not None:
            frame = self._fallback_prefetched_bgr
            self._fallback_prefetched_bgr = None
            self._pos += 1
            return True, frame
        if self._fallback_cv is None or not self._fallback_cv.isOpened():
            return False, None
        ok, frame = self._fallback_cv.read()
        if ok and frame is not None:
            self._pos += 1
            return True, frame
        return False, None

    def isOpened(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            if self._fallback_cv is not None:
                return bool(self._fallback_cv.isOpened())
            return self._decoder is not None

    def get(self, prop_id: int) -> float:
        with self._lock:
            if self._closed:
                return 0.0
            if self._fallback_cv is not None:
                if (
                    prop_id == cv2.CAP_PROP_POS_FRAMES
                    and self._fallback_prefetched_bgr is not None
                ):
                    return float(self._pos)
                return float(self._fallback_cv.get(prop_id))
            rot_swaps = self._orientation_auto and self._container_rotation in (90, 270)
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self._stored_height if rot_swaps else self._stored_width)
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self._stored_width if rot_swaps else self._stored_height)
            if prop_id == cv2.CAP_PROP_FPS:
                return float(self._fps)
            if prop_id == cv2.CAP_PROP_FRAME_COUNT:
                return float(self._num_frames)
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                return float(self._pos)
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                return (self._timestamp - self._first_timestamp) * self._tick_ms
            if prop_id == cv2.CAP_PROP_BITRATE:
                return (
                    float(self._bitrate_bps / 1000.0) if self._bitrate_bps > 0 else 0.0
                )
            if (
                hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")
                and prop_id == cv2.CAP_PROP_ORIENTATION_AUTO
            ):
                return 1.0 if self._orientation_auto else 0.0
            return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        with self._lock:
            if self._closed:
                return False
            if self._fallback_cv is not None:
                self._fallback_prefetched_bgr = None
                if (
                    hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")
                    and prop_id == cv2.CAP_PROP_ORIENTATION_AUTO
                ):
                    self._orientation_auto = bool(int(value))
                    return bool(
                        self._fallback_cv.set(
                            prop_id, 1 if self._orientation_auto else 0
                        )
                    )
                if prop_id == cv2.CAP_PROP_POS_FRAMES:
                    target = max(0, int(round(value)))
                    ok = bool(self._fallback_cv.set(prop_id, target))
                    self._pos = target
                    return ok
                return bool(self._fallback_cv.set(prop_id, value))

            if self._decoder is None:
                return False
            if (
                hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")
                and prop_id == cv2.CAP_PROP_ORIENTATION_AUTO
            ):
                self._orientation_auto = bool(int(value))
                return True
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                target = int(round(value))
                if target < 0:
                    target = 0
                # Skip redundant seek when already positioned at target (also preserves
                # cached frame 0 when callers issue set(CAP_PROP_POS_FRAMES, 0) on load).
                if (
                    target == self._pos
                    and not self._needs_seek
                    and not self._seek_past_eof
                ):
                    return True
                # If frame 0 is cached, the underlying SimpleDecoder already sits at frame 1.
                if self._prefetched_frame0_gpu is not None and target == 1:
                    self._prefetched_frame0_gpu = None
                    self._pos = 1
                    self._needs_seek = False
                    self._seek_past_eof = False
                    return True
                self._prefetched_frame0_gpu = None
                try:
                    self._decoder.seek_to_index(target)
                    self._pos = target
                    self._needs_seek = False
                    self._seek_past_eof = False
                    return True
                except Exception as e:
                    self._pos = target
                    if target >= self._num_frames:
                        self._needs_seek = False
                        self._seek_past_eof = True
                        return True
                    if self._activate_opencv_fallback(target, f"seek failed: {e}"):
                        return True
                    self._needs_seek = True
                    self._seek_past_eof = False
                    return False
            return False

    @torch.no_grad()
    def read_gpu(
        self,
        rotation: int = 0,
        target_height: Optional[int] = None,
    ) -> Tuple[bool, Optional[torch.Tensor]]:
        """Decodes the next frame directly into VRAM as ``[3, H, W]`` RGB ``uint8``.

        Applies container auto-rotation (when enabled), optional explicit
        ``rotation`` (CCW metadata convention matching ``misc_helpers._apply_frame_rotation``
        when auto-orientation is off), and optional GPU resize to ``target_height``
        completely in VRAM, then synchronizes the decoder stream so the returned tensor
        is safe to consume on any downstream CUDA stream or worker thread.

        If NVDEC fails mid-stream, activates the in-place OpenCV fallback (flipping
        ``is_gpu_backed`` to ``False``) and returns ``(False, None)`` so callers can
        immediately complete the read on CPU via ``read()``.
        """
        with self._lock:
            if self._closed or self._fallback_cv is not None or self._decoder is None:
                return False, None
            if self._pos < 0 or self._seek_past_eof:
                return False, None

            try:
                if (
                    torch.cuda.is_available()
                    and torch.cuda.current_device() != self.gpu_id
                ):
                    torch.cuda.set_device(self.gpu_id)

                if (
                    self._prefetched_frame0_gpu is not None
                    and self._pos == 0
                    and not self._needs_seek
                ):
                    tensor_chw = self._prefetched_frame0_gpu
                    self._prefetched_frame0_gpu = None
                    self._timestamp = self._first_timestamp
                    with torch.cuda.stream(self._stream):
                        if self._orientation_auto:
                            total_rot = self._container_rotation % 360
                        elif rotation:
                            total_rot = (-int(rotation)) % 360
                        else:
                            total_rot = 0
                        if total_rot != 0:
                            tensor_chw = apply_gpu_rotation(tensor_chw, total_rot)

                        if target_height is not None and target_height > 0:
                            tensor_chw = resize_gpu_chw(tensor_chw, int(target_height))

                    if self._stream is not None:
                        platform_support.blocking_stream_sync(stream=self._stream)
                    self._pos = 1
                    if self._pos > self._num_frames:
                        self._num_frames = self._pos
                    return True, tensor_chw

                self._prefetched_frame0_gpu = None

                if self._needs_seek:
                    self._decoder.seek_to_index(self._pos)
                    self._needs_seek = False

                with torch.cuda.stream(self._stream):
                    batch = self._decoder.get_batch_frames(1)
                    if not batch:
                        # At normal EOF (or near tail), do not spuriously leave GPU mode.
                        # Only probe OpenCV when NVDEC terminates prematurely well before EOF.
                        if self._num_frames > 0 and self._pos < max(
                            0, self._num_frames - 5
                        ):
                            probe_cv = opencv_capture(self.media_path)
                            try:
                                if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                                    probe_cv.set(
                                        cv2.CAP_PROP_ORIENTATION_AUTO,
                                        1 if self._orientation_auto else 0,
                                    )
                                if probe_cv.isOpened():
                                    if self._pos > 0:
                                        probe_cv.set(cv2.CAP_PROP_POS_FRAMES, self._pos)
                                    probe_ok, probe_bgr = probe_cv.read()
                                    if probe_ok and probe_bgr is not None:
                                        self._activate_opencv_fallback(
                                            self._pos,
                                            "premature empty decode batch",
                                            prefetched_cv=probe_cv,
                                            prefetched_bgr=probe_bgr,
                                        )
                                        probe_cv = None
                            finally:
                                if probe_cv is not None:
                                    try:
                                        probe_cv.release()
                                    except Exception:
                                        pass
                        return False, None

                    decoded_frame = batch[0]
                    self._timestamp = int(
                        getattr(decoded_frame, "timestamp", self._first_timestamp)
                    )
                    # Detach out of NVDEC's internal surface pool (and convert 10/12-bit
                    # uint16 RGBP to uint8 in VRAM) so downstream queues never alias surfaces.
                    raw_tensor = torch.from_dlpack(decoded_frame)
                    tensor_chw = _decoded_rgbp_to_uint8_chw(raw_tensor)
                    del raw_tensor, decoded_frame, batch

                    # Apply container display rotation when auto-orientation is enabled,
                    # avoiding double-rotation if caller also passed media_rotation.
                    if self._orientation_auto:
                        total_rot = self._container_rotation % 360
                    elif rotation:
                        # Caller rotation uses CCW metadata convention (same as
                        # misc_helpers._apply_frame_rotation); convert to CW.
                        total_rot = (-int(rotation)) % 360
                    else:
                        total_rot = 0
                    if total_rot != 0:
                        tensor_chw = apply_gpu_rotation(tensor_chw, total_rot)

                    if target_height is not None and target_height > 0:
                        tensor_chw = resize_gpu_chw(tensor_chw, int(target_height))

                # Ensure all decode/clone/rotate/resize ops finish before handing
                # the tensor across threads/CUDA streams without CPU spin-wait.
                if self._stream is not None:
                    platform_support.blocking_stream_sync(stream=self._stream)
                self._pos += 1
                if self._pos > self._num_frames:
                    self._num_frames = self._pos
                return True, tensor_chw
            except Exception as e:
                if not self._activate_opencv_fallback(self._pos, str(e)):
                    print(
                        f"[WARN] NvVideoCapture.read_gpu failed at frame {self._pos}: {e}"
                    )
                return False, None

    @torch.no_grad()
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """``cv2.VideoCapture.read()`` compatibility returning CPU BGR uint8."""
        with self._lock:
            if self._fallback_cv is not None:
                return self._read_from_fallback_cv()
            ok, tensor_chw = self.read_gpu(rotation=0, target_height=None)
            if not ok or tensor_chw is None:
                if self._fallback_cv is not None:
                    return self._read_from_fallback_cv()
                return False, None
            # Convert RGB [C, H, W] -> BGR [H, W, C] on GPU before downloading once
            with torch.cuda.stream(self._stream):
                bgr_hwc = tensor_chw[[2, 1, 0]].permute(1, 2, 0).contiguous()
                frame_bgr = bgr_hwc.cpu().numpy()
            if self._stream is not None:
                platform_support.blocking_stream_sync(stream=self._stream)
            del tensor_chw, bgr_hwc
            return True, frame_bgr

    def release(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if getattr(self, "_closed", True):
                return
            self._closed = True
            self._release_decoder_only()
            self._fallback_prefetched_bgr = None
            fb = getattr(self, "_fallback_cv", None)
            self._fallback_cv = None
            if fb is not None:
                try:
                    fb.release()
                except Exception:
                    pass

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def open_opencv_video_capture(
    media_path: str,
    *,
    open_timeout_ms: int | None = None,
    thumbnail: bool = False,
) -> Union[cv2.VideoCapture, HdVideoCapture]:
    """``thumbnail``: the colors are not corrected, as this runs ffprobe on each file."""
    open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
    registry = getattr(cv2, "videoio_registry", None)
    if (
        open_timeout_ms is None
        or open_timeout is None
        or not (registry and registry.hasBackend(cv2.CAP_FFMPEG))
    ):
        return cv2.VideoCapture(media_path) if thumbnail else opencv_capture(media_path)

    params = [open_timeout, open_timeout_ms]
    if thumbnail:
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, open_timeout_ms])
        if hasattr(cv2, "CAP_PROP_N_THREADS"):
            params.extend([cv2.CAP_PROP_N_THREADS, 1])
        return cv2.VideoCapture(media_path, cv2.CAP_FFMPEG, params)
    return opencv_capture(media_path, cv2.CAP_FFMPEG, params)


def open_video_capture(
    media_path: str,
    prefer_gpu: bool = True,
    gpu_id: Optional[int] = None,
    *,
    opencv_open_timeout_ms: int | None = None,
) -> Union[NvVideoCapture, cv2.VideoCapture, HdVideoCapture]:
    """Opens a video file using NVDEC (``NvVideoCapture``) with OpenCV fallback.

    Falls back automatically to ``cv2.VideoCapture`` when:
    - ``prefer_gpu`` is False
    - CUDA or optional ``PyNvVideoCodec`` is unavailable (macOS, CPU, AMD/Intel GPUs, un-updated venv)
    - The file uses a container where ``SimpleDecoder`` lacks reliable random-access
      indexing (``.mkv``, ``.webm``, ``.flv``, ``.gif`` — detected by extension or ``ffprobe``)
    - The file has no video stream or uses an unsupported codec/pixel format (e.g., ProRes, FFV1, 4:4:4)
    """
    ext = os.path.splitext(str(media_path or ""))[1].lower()
    if prefer_gpu and media_path and is_pynv_available():
        if ext in _NVDEC_UNSUPPORTED_EXTENSIONS:
            if ext != ".gif":
                print(
                    f"[INFO] PyNvVideoCodec skipped for '{os.path.basename(str(media_path))}' "
                    f"(container '{ext}' lacks reliable random-access seeking in PyNvVideoCodec); "
                    "using OpenCV VideoCapture."
                )
        else:
            probe_info = probe_video_info_ffprobe(media_path)
            skip_reason = _nvdec_skip_reason_from_probe(probe_info)
            if skip_reason is not None:
                print(
                    f"[INFO] PyNvVideoCodec skipped for '{os.path.basename(str(media_path))}' "
                    f"({skip_reason}); using OpenCV VideoCapture."
                )
            else:
                start = perf_counter()
                try:
                    return NvVideoCapture(
                        media_path, gpu_id=gpu_id, _probe_info=probe_info
                    )
                except Exception as e:
                    print(
                        f"[INFO] PyNvVideoCodec unavailable for '{os.path.basename(str(media_path))}' "
                        f"after {perf_counter() - start:.3f}s ({e}); falling back to OpenCV VideoCapture."
                    )

    cap_cv = open_opencv_video_capture(
        media_path, open_timeout_ms=opencv_open_timeout_ms
    )
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap_cv.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap_cv


def _fps_to_rational_and_timebase(fps: float) -> Tuple[int, int, int, int]:
    """Converts float FPS to ``(fps_num, fps_den, timebase_den, pts_inc)``.

    Ensures ``pts_inc`` is an exact integer tick count per frame with a high
    timebase (>= 90 kHz) so fractional frame rates (23.976, 29.97, 59.94) have
    zero drift.
    """
    safe_fps = float(fps) if fps and fps > 0 else 30.0
    # Recognize standard NTSC rates cleanly
    for standard_num, standard_den in (
        (24000, 1001),
        (30000, 1001),
        (60000, 1001),
        (120000, 1001),
    ):
        if abs(safe_fps - (standard_num / standard_den)) < 0.005:
            fps_num, fps_den = standard_num, standard_den
            break
    else:
        frac = fractions.Fraction(safe_fps).limit_denominator(100000)
        fps_num, fps_den = frac.numerator, frac.denominator

    tb_den = fps_num
    pts_inc = fps_den
    if tb_den < 90000:
        scale = (90000 + tb_den - 1) // tb_den
        tb_den *= scale
        pts_inc *= scale

    return int(fps_num), int(fps_den), int(tb_den), int(pts_inc)


class NvVideoEncoder:
    """Hardware NVENC video encoder consuming CUDA tensors directly from VRAM.

    Converts ``[3, H, W]`` RGB ``uint8`` CUDA tensors directly to BT.709
    limited-range ``NV12`` in VRAM, encodes via ``PyNvVideoCodec.CreateEncoder``
    (HEVC/H.264/AV1), and streams packets directly to disk via
    ``PyNvVideoCodec.FFmpegMuxer``.

    For segment mode (``is_segment=True``), writes a temporary video-only MP4
    and runs a fast stream-copy (``-c:v copy``) FFmpeg audio mux with BT.709
    VUI metadata and ``hvc1`` tagging on close.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._encoder: Any = None
        self._muxer: Any = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._nv12_buf: Optional[torch.Tensor] = None
        self._nv12_frame: Optional[Union[_Nv12CudaFrame, _P010CudaFrame]] = None
        self._pixel_format: str = "NV12"
        self._active: bool = False

        self._output_filename: str = ""
        self._mux_target_path: str = ""
        self._is_segment: bool = False
        self._media_path: Optional[str] = None
        self._start_time_sec: float = 0.0
        self._end_time_sec: float = 0.0

        self._out_width: int = 0
        self._out_height: int = 0
        self._codec: str = "hevc"
        self._pts_inc: int = 3000
        self._num_b_frames: int = 0
        self._out_packet_idx: int = 0
        self.frames_written: int = 0
        self.last_audio_mux_warning: Optional[str] = None

    @property
    def codec(self) -> str:
        return self._codec

    def is_running(self) -> bool:
        with self._lock:
            return (
                self._active and self._encoder is not None and self._muxer is not None
            )

    def start(
        self,
        output_filename: str,
        out_width: int,
        out_height: int,
        fps: float,
        control: Mapping[str, Any],
        ffquality: int,
        is_segment: bool = False,
        media_path: Optional[str] = None,
        start_time_sec: float = 0.0,
        end_time_sec: float = 0.0,
        gpu_id: Optional[int] = None,
    ) -> bool:
        """Initializes NVENC + FFmpegMuxer. Returns False to trigger FFmpeg fallback."""
        if not bool(control.get("PyNvVideoCodecEncodeToggle", True)):
            return False

        if not is_pynv_available():
            return False

        # HDR encoding relies on CPU libx265 with BT.2020 / SMPTE2084 mastering metadata.
        if control.get("HDREncodeToggle"):
            return False

        if (
            out_width <= 0
            or out_height <= 0
            or (out_width % 2 != 0)
            or (out_height % 2 != 0)
        ):
            return False

        with self._lock:
            self.close(abort=True)
            self._mux_target_path = ""
            self.last_audio_mux_warning = None
            encoder = None
            muxer = None

            try:
                nvc = _get_nvc()
                torch.cuda.init()
                resolved_gpu_id = (
                    get_default_cuda_gpu_id() if gpu_id is None else int(gpu_id)
                )

                codec = (
                    str(control.get("NvEncCodecSelection", "hevc") or "hevc")
                    .strip()
                    .lower()
                )
                if codec not in {"hevc", "h264", "av1"}:
                    codec = "hevc"

                tuning = (
                    str(
                        control.get("NvEncTuningSelection", "high_quality")
                        or "high_quality"
                    )
                    .strip()
                    .lower()
                )
                if tuning not in {
                    "high_quality",
                    "low_latency",
                    "ultra_low_latency",
                    "lossless",
                }:
                    tuning = "high_quality"

                preset_raw = str(
                    control.get("FFPresetsSDRSelection", "p5") or "p5"
                ).upper()
                if preset_raw not in {"P1", "P2", "P3", "P4", "P5", "P6", "P7"}:
                    preset_raw = "P5"

                spatial_aq = "1" if int(control.get("FFSpatialAQToggle", 0)) else "0"
                temporal_aq = "1" if int(control.get("FFTemporalAQToggle", 0)) else "0"
                cq_clamped = max(0, min(51, int(ffquality)))

                if codec == "av1" and (tuning == "lossless" or cq_clamped == 0):
                    print(
                        "[INFO] NVENC AV1 does not support lossless/QP 0; "
                        "using high_quality with constqp=1."
                    )
                    tuning = "high_quality"
                    cq_clamped = 1
                    av1_near_lossless = True
                else:
                    av1_near_lossless = False

                self._stream = torch.cuda.Stream(device=resolved_gpu_id)

                enc_kwargs: dict[str, Any] = {
                    "gpu_id": int(resolved_gpu_id),
                    "cudastream": self._stream.cuda_stream,
                    "codec": codec,
                    "preset": preset_raw,
                    "tuning_info": tuning,
                    "fps": f"{float(fps):.6f}",
                    "gop": str(key_frame_gop(control, fps)),
                    "idrperiod": str(key_frame_gop(control, fps)),
                }
                if av1_near_lossless:
                    enc_kwargs["rc"] = "constqp"
                    enc_kwargs["constqp"] = "1"
                elif tuning == "lossless" or cq_clamped == 0:
                    enc_kwargs["rc"] = "constqp"
                    enc_kwargs["constqp"] = "0"
                else:
                    enc_kwargs["rc"] = "vbr"
                    enc_kwargs["cq"] = str(cq_clamped)
                    enc_kwargs["spatialaq"] = spatial_aq
                    enc_kwargs["temporalaq"] = temporal_aq

                pixel_format = "NV12"
                if codec in ("hevc", "av1"):
                    try:
                        encoder = nvc.CreateEncoder(
                            int(out_width),
                            int(out_height),
                            "P010",
                            False,
                            **enc_kwargs,
                        )
                        pixel_format = "P010"
                    except Exception as p010_exc:
                        print(
                            f"[INFO] NVENC 10-bit P010 unavailable for {codec.upper()} "
                            f"({p010_exc}); falling back to 8-bit NV12."
                        )
                        encoder = nvc.CreateEncoder(
                            int(out_width),
                            int(out_height),
                            "NV12",
                            False,
                            **enc_kwargs,
                        )
                else:
                    encoder = nvc.CreateEncoder(
                        int(out_width),
                        int(out_height),
                        "NV12",
                        False,
                        **enc_kwargs,
                    )
                self._encoder = encoder
                self._pixel_format = pixel_format

                num_b_frames = (
                    int(encoder.GetNumBFrames())
                    if hasattr(encoder, "GetNumBFrames")
                    else 0
                )
                seq_params = (
                    encoder.GetSequenceParams()
                    if hasattr(encoder, "GetSequenceParams")
                    else b""
                )
                seq_bytes = bytes(seq_params) if seq_params else b""

                fps_num, fps_den, tb_den, pts_inc = _fps_to_rational_and_timebase(fps)

                if is_segment and media_path:
                    mux_target = f"{output_filename}.nvenc_video_only.mp4"
                else:
                    mux_target = output_filename
                self._mux_target_path = mux_target

                if os.path.exists(mux_target):
                    try:
                        os.remove(mux_target)
                    except OSError:
                        pass

                muxer = nvc.FFmpegMuxer(
                    mux_target,
                    nvc.MEDIA_FORMAT.MP4,
                    codec,
                    int(out_width),
                    int(out_height),
                    fps_num,
                    fps_den,
                    1,
                    tb_den,
                    seq_bytes,
                )
                self._muxer = muxer

                # Preallocate reusable contiguous VRAM staging buffer (P010 10-bit or NV12 8-bit).
                with torch.cuda.stream(self._stream):
                    if pixel_format == "P010":
                        p010_dtype = getattr(torch, "uint16", torch.int16)
                        staging_buf = torch.empty(
                            (int(out_height) * 3 // 2, int(out_width)),
                            dtype=p010_dtype,
                            device=f"cuda:{resolved_gpu_id}",
                        )
                    else:
                        staging_buf = torch.empty(
                            (int(out_height) * 3 // 2, int(out_width)),
                            dtype=torch.uint8,
                            device=f"cuda:{resolved_gpu_id}",
                        )
                self._stream.synchronize()
                self._nv12_buf = staging_buf
                if pixel_format == "P010":
                    staging_frame: Union[_Nv12CudaFrame, _P010CudaFrame] = (
                        _P010CudaFrame(
                            nvc, staging_buf, int(out_width), int(out_height)
                        )
                    )
                else:
                    staging_frame = _Nv12CudaFrame(
                        nvc, staging_buf, int(out_width), int(out_height)
                    )
                self._nv12_frame = staging_frame
                self._output_filename = output_filename
                self._is_segment = bool(is_segment)
                self._media_path = media_path
                self._start_time_sec = float(start_time_sec)
                self._end_time_sec = float(end_time_sec)
                self._out_width = int(out_width)
                self._out_height = int(out_height)
                self._codec = codec
                self._pts_inc = pts_inc
                self._num_b_frames = num_b_frames
                self._out_packet_idx = 0
                self.frames_written = 0
                self._active = True

                print(
                    f"[INFO] Started PyNvVideoCodec NVENC VRAM encoder: "
                    f"{out_width}x{out_height} @ {fps:.3f}fps "
                    f"({codec.upper()} {pixel_format} BT.709 {preset_raw}, tuning={tuning}, "
                    f"cq={cq_clamped}, spatial_aq={spatial_aq}, temporal_aq={temporal_aq})"
                )
                return True
            except Exception as e:
                print(
                    f"[INFO] PyNvVideoCodec NVENC initialization failed ({e}); "
                    "falling back to FFmpeg subprocess encoder."
                )
                if self._encoder is not None and hasattr(self._encoder, "EndEncode"):
                    try:
                        self._encoder.EndEncode()
                    except Exception:
                        pass
                if self._muxer is not None and hasattr(self._muxer, "Finalize"):
                    try:
                        self._muxer.Finalize()
                    except Exception:
                        pass
                partial_target = self._mux_target_path
                encoder = None
                muxer = None
                self._cleanup_handles()
                if partial_target and os.path.exists(partial_target):
                    try:
                        os.remove(partial_target)
                    except OSError:
                        pass
                return False

    def _mux_packets(self, packets: Any) -> None:
        if not packets or self._muxer is None:
            return
        # Defensive guard for legacy PyNvVideoCodec 2.x bytes returns or mocks;
        # PyNvVideoCodec 3.0+ Encode()/EndEncode() return List[dict] with packet["data"].
        if isinstance(packets, (bytes, bytearray, memoryview)):
            raw = bytes(packets)
            if not raw:
                return
            packets = [
                {
                    "data": raw,
                    "timestamp": self._out_packet_idx,
                    "picture_type": 3 if self._out_packet_idx == 0 else 0,
                }
            ]
        for pkt in packets:
            if not isinstance(pkt, Mapping):
                continue
            data = pkt.get("data")
            if not data:
                continue
            ts = int(pkt.get("timestamp", self._out_packet_idx))
            pic_type = int(pkt.get("picture_type", 0))
            # NV_ENC_PIC_TYPE_I = 2, NV_ENC_PIC_TYPE_IDR = 3
            is_key = 1 if pic_type in (2, 3) else 0
            pts = ts * self._pts_inc
            dts = (self._out_packet_idx - self._num_b_frames) * self._pts_inc
            mux_ok = self._muxer.Mux(
                data,
                pts,
                dts,
                self._pts_inc,
                0,
                is_key,
                self._out_packet_idx,
            )
            if mux_ok is False:
                raise RuntimeError(
                    f"FFmpegMuxer.Mux returned False at packet {self._out_packet_idx}"
                )
            self._out_packet_idx += 1

    @torch.no_grad()
    def write_frame_gpu(self, frame_chw_rgb: torch.Tensor) -> bool:
        """Encodes a ``[3, H, W]`` RGB ``uint8`` CUDA tensor directly from VRAM."""
        with self._lock:
            if (
                not self.is_running()
                or self._nv12_buf is None
                or self._nv12_frame is None
                or self._stream is None
            ):
                return False
            try:
                src = frame_chw_rgb
                if src.device != self._nv12_buf.device:
                    src = src.to(self._nv12_buf.device, non_blocking=True)
                if src.dtype != torch.uint8:
                    src = src.clamp(0, 255).to(torch.uint8)

                # Ensure our encoder stream waits for whichever CUDA stream produced `src`
                # so we never read stale/uninitialized VRAM across streams.
                caller_stream = torch.cuda.current_stream(self._nv12_buf.device)
                if caller_stream != self._stream:
                    self._stream.wait_stream(caller_stream)

                with torch.cuda.stream(self._stream):
                    if src.is_cuda:
                        src.record_stream(self._stream)
                    if (
                        int(src.shape[1]) != self._out_height
                        or int(src.shape[2]) != self._out_width
                    ):
                        src = resize_gpu_chw(
                            src,
                            target_height=self._out_height,
                            target_width=self._out_width,
                        )
                    # Convert planar RGB [3, H, W] -> BT.709 limited-range P010 or NV12 in VRAM.
                    if self._pixel_format == "P010":
                        _rgb_chw_to_p010_bt709(src, self._nv12_buf)
                    else:
                        _rgb_chw_to_nv12_bt709(src, self._nv12_buf)
                    # Ensure NV12 conversion completes before NVENC consumes _nv12_buf
                    # (PyNvEncoder may dispatch on its internal CUDA stream).
                    self._stream.synchronize()
                    packets = self._encoder.Encode(self._nv12_frame)

                self._mux_packets(packets)
                self.frames_written += 1
                return True
            except Exception as e:
                print(f"[WARN] NvVideoEncoder.write_frame_gpu failed: {e}")
                return False

    @torch.no_grad()
    def write_frame_cpu_bgr(self, frame_bgr: np.ndarray) -> bool:
        """Uploads a CPU BGR ``[H, W, 3]`` uint8 array to VRAM and encodes via NVENC."""
        with self._lock:
            if not self.is_running() or self._nv12_buf is None or self._stream is None:
                return False
            try:
                bgr_contig = np.ascontiguousarray(frame_bgr)
                with torch.cuda.stream(self._stream):
                    gpu_bgr = torch.from_numpy(bgr_contig).to(
                        self._nv12_buf.device, non_blocking=True
                    )
                    gpu_rgb_chw = gpu_bgr[..., [2, 1, 0]].permute(2, 0, 1).contiguous()
                return self.write_frame_gpu(gpu_rgb_chw)
            except Exception as e:
                print(f"[WARN] NvVideoEncoder.write_frame_cpu_bgr failed: {e}")
                return False

    @staticmethod
    def _remux_timeout_for_file(file_path: str) -> int:
        """Scale FFmpeg stream-copy remux timeout by file size for large 4K/8K exports (N-H36)."""
        try:
            size_bytes = os.path.getsize(file_path)
            size_gb = size_bytes / float(1024**3)
            return max(300, int(size_gb * 120.0) + 180)
        except OSError:
            return 300

    def _tag_standalone_output(self) -> None:
        """Applies fast stream-copy BT.709 VUI + hvc1 metadata to standalone MP4 outputs."""
        if not self._output_filename or not os.path.exists(self._output_filename):
            return
        if shutil.which("ffmpeg") is None:
            return
        bsf = bt709_vui_bsf_for_codec(self._codec)
        if not bsf and self._codec != "hevc":
            return
        tmp_tagged = f"{self._output_filename}.nvenc_tagged.mp4"
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            self._output_filename,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
        ]
        if bsf:
            args.extend(["-bsf:v", bsf])
        if self._codec == "hevc":
            args.extend(["-tag:v", "hvc1"])
        args.append(tmp_tagged)
        remux_timeout = self._remux_timeout_for_file(self._output_filename)
        try:
            subprocess.run(
                args, check=True, capture_output=True, text=True, timeout=remux_timeout
            )
            os.replace(tmp_tagged, self._output_filename)
        except Exception as e:
            print(
                f"[WARN] NVENC BT.709/hvc1 metadata tag remux failed ({e}); keeping untagged output."
            )
            try:
                if os.path.exists(tmp_tagged):
                    os.remove(tmp_tagged)
            except OSError:
                pass

    def _mux_segment_audio(self, mux_target_path: str | None = None) -> None:
        """Stream-copies NVENC video + original segment audio into final segment MP4."""
        mux_path = (
            mux_target_path if mux_target_path is not None else self._mux_target_path
        )
        if not mux_path or not os.path.exists(mux_path):
            return

        if not self._media_path or not os.path.exists(self._media_path):
            os.replace(mux_path, self._output_filename)
            self._tag_standalone_output()
            return

        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            mux_path,
            "-ss",
            str(self._start_time_sec),
            "-to",
            str(self._end_time_sec),
            "-i",
            self._media_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
        ]
        bsf = bt709_vui_bsf_for_codec(self._codec)
        if bsf:
            args.extend(["-bsf:v", bsf])
        if self._codec == "hevc":
            args.extend(["-tag:v", "hvc1"])
        args.extend(
            [
                "-c:a",
                "aac",
                "-shortest",
                self._output_filename,
            ]
        )
        remux_timeout = self._remux_timeout_for_file(mux_path)
        try:
            subprocess.run(
                args, check=True, capture_output=True, text=True, timeout=remux_timeout
            )
            try:
                os.remove(mux_path)
            except OSError:
                pass
        except Exception as e:
            self.last_audio_mux_warning = (
                f"Audio muxing failed ({e}); manual audio remux may be required."
            )
            print(
                f"[WARN] NVENC segment audio mux failed ({e}); keeping video-only segment."
            )
            try:
                os.replace(mux_path, self._output_filename)
                self._tag_standalone_output()
            except OSError:
                pass

    def _cleanup_handles(self) -> None:
        self._active = False
        stream = getattr(self, "_stream", None)
        if stream is not None and hasattr(stream, "synchronize"):
            try:
                stream.synchronize()
            except Exception:
                pass
        # Release views before encoder/muxer, and encoder before backing VRAM buffer/stream.
        self._nv12_frame = None
        self._encoder = None
        self._muxer = None
        self._nv12_buf = None
        self._stream = None
        self._mux_target_path = ""

    def __del__(self) -> None:
        try:
            self.close(abort=True)
        except Exception:
            pass

    def close(self, *, abort: bool = False, skip_vui_remux: bool = False) -> None:
        """Flushes NVENC B-frames, finalizes MP4 container, and releases GPU handles."""
        with self._lock:
            if not self._active and self._encoder is None and self._muxer is None:
                return

            frames_written = self.frames_written
            try:
                if self._encoder is not None:
                    if self._stream is not None:
                        with torch.cuda.stream(self._stream):
                            end_packets = self._encoder.EndEncode()
                        self._stream.synchronize()
                    else:
                        end_packets = self._encoder.EndEncode()
                    if not abort:
                        self._mux_packets(end_packets)
            except Exception as e:
                print(f"[WARN] Error flushing NvVideoEncoder: {e}")

            try:
                if self._muxer is not None:
                    self._muxer.Finalize()
            except Exception as e:
                print(f"[WARN] Error finalizing NvVideoEncoder muxer: {e}")

            is_segment = self._is_segment
            mux_target = self._mux_target_path
            out_file = self._output_filename
            self._cleanup_handles()

            if abort or frames_written <= 0:
                if is_segment and mux_target and mux_target != out_file:
                    try:
                        if os.path.exists(mux_target):
                            os.remove(mux_target)
                    except OSError:
                        pass
                return

            # Segment mode: mux audio + BT.709 VUI/hvc1 tags after muxer file handle is closed.
            if is_segment and mux_target != out_file:
                self._mux_segment_audio(mux_target)
            elif not skip_vui_remux:
                # Standalone / non-remuxed MP4: tag BT.709 VUI + hvc1 in-place.
                self._tag_standalone_output()
