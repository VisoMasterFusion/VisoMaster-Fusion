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

import fractions
import json
import os
import shutil
import subprocess
import threading
from time import perf_counter
from typing import Any, Mapping, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.processors.utils import platform_support

_PYNV_CHECK_LOCK = threading.Lock()
_PYNV_AVAILABLE: Optional[bool] = None
_PYNV_MODULE: Any = None
_PYNV_MISSING_LOGGED: bool = False

# Cache ffprobe rotation metadata per (path, mtime_ns, size) to avoid repeated subprocesses.
_ROTATION_CACHE_LOCK = threading.Lock()
_ROTATION_CACHE: dict[Tuple[str, int, int], int] = {}
_ROTATION_CACHE_MAX = 256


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

        # BT.709 limited range (TV): Cb/Cr in [16, 240]
        chroma_rgb = F.avg_pool2d(
            strip_f.unsqueeze(0), kernel_size=2, stride=2
        ).squeeze(0)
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


def probe_video_rotation_ffprobe(media_path: str) -> int:
    """Probes video display rotation metadata (0, 90, 180, or 270 degrees).

    Unlike ``misc_helpers.get_video_rotation`` (which short-circuits to 0 when
    OpenCV supports ``CAP_PROP_ORIENTATION_AUTO``), NVDEC always decodes stored
    pixel orientation, so we query the container rotation tag once per file.
    """
    if not media_path or not os.path.isfile(media_path):
        return 0

    try:
        st = os.stat(media_path)
        cache_key = (os.path.abspath(media_path), st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _ROTATION_CACHE_LOCK:
            cached = _ROTATION_CACHE.get(cache_key)
            if cached is not None:
                return cached

    rotation = 0
    if shutil.which("ffprobe") is not None:
        try:
            cmd = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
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

                raw_rot = _find_rot(data)
                if raw_rot is not None:
                    # FFprobe displaymatrix.rotation is counter-clockwise (e.g. -90
                    # means rotate 90° clockwise to display upright). Negate to
                    # clockwise degrees so apply_gpu_rotation matches OpenCV's
                    # CAP_PROP_ORIENTATION_AUTO=1 and _apply_frame_rotation().
                    angle = (-int(round(float(raw_rot)))) % 360
                    if angle in (90, 180, 270):
                        rotation = angle
        except Exception:
            rotation = 0

    if cache_key is not None:
        with _ROTATION_CACHE_LOCK:
            if len(_ROTATION_CACHE) >= _ROTATION_CACHE_MAX:
                _ROTATION_CACHE.clear()
            _ROTATION_CACHE[cache_key] = rotation

    return rotation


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


class NvVideoCapture:
    """``cv2.VideoCapture``-compatible GPU video decoder backed by PyNvVideoCodec.

    Decodes directly into GPU VRAM in planar RGB (``[3, H, W]`` ``uint8``) via
    ``PyNvVideoCodec.SimpleDecoder``.
    """

    is_gpu_backed: bool = True

    def __init__(self, media_path: str, gpu_id: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._decoder: Any = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._initial_frame: Optional[torch.Tensor] = None
        self._orientation_auto = hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO")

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

            # Open NVDEC SimpleDecoder directly into VRAM as planar RGB (CHW uint8)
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

            # Probe container rotation so CAP_PROP_ORIENTATION_AUTO matches OpenCV behavior.
            self._container_rotation = probe_video_rotation_ffprobe(self.media_path)

            self._pos: int = 0
            self._needs_seek: bool = False
            self._seek_past_eof: bool = False

            # Sanity-verify that NVDEC actually decodes frame 0 cleanly (catches unsupported
            # pixel formats/profiles such as 4:2:2/10-bit/12-bit/ProRes immediately on open).
            with torch.cuda.stream(self._stream):
                test_batch = self._decoder.get_batch_frames(1)
                if not test_batch:
                    raise RuntimeError("PyNvVideoCodec returned empty batch on frame 0")
                test_tensor = torch.from_dlpack(test_batch[0])
                if test_tensor.ndim != 3 or int(test_tensor.shape[0]) != 3:
                    raise RuntimeError(
                        f"Unexpected decoded tensor shape: {tuple(test_tensor.shape)}"
                    )
                if test_tensor.dtype != torch.uint8:
                    raise RuntimeError(
                        f"Unsupported decoded tensor dtype: {test_tensor.dtype} (expected uint8)"
                    )
                # Keep a copy of the verified frame. The decoder is already at frame 1.
                self._initial_frame = test_tensor.clone()
                del test_tensor, test_batch
            self._stream.synchronize()
        except Exception:
            self.release()
            raise

    @property
    def codec_name(self) -> str:
        return self._codec_name

    def isOpened(self) -> bool:
        with self._lock:
            return not self._closed and self._decoder is not None

    def get(self, prop_id: int) -> float:
        with self._lock:
            if self._closed:
                return 0.0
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
            if self._closed or self._decoder is None:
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
                if target == 0 and self._initial_frame is not None:
                    return True
                self._initial_frame = None
                try:
                    self._decoder.seek_to_index(target)
                    self._pos = target
                    self._needs_seek = False
                    self._seek_past_eof = False
                    return True
                except Exception:
                    self._pos = target
                    if target >= self._num_frames:
                        self._needs_seek = False
                        self._seek_past_eof = True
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
        """
        with self._lock:
            if self._closed or self._decoder is None:
                return False, None
            if self._pos < 0 or self._seek_past_eof:
                return False, None

            try:
                if (
                    torch.cuda.is_available()
                    and torch.cuda.current_device() != self.gpu_id
                ):
                    torch.cuda.set_device(self.gpu_id)

                if self._needs_seek:
                    self._decoder.seek_to_index(self._pos)
                    self._needs_seek = False

                with torch.cuda.stream(self._stream):
                    tensor_chw = self._initial_frame
                    self._initial_frame = None
                    if tensor_chw is None:
                        batch = self._decoder.get_batch_frames(1)
                        if not batch:
                            return False, None
                        # Clone out of NVDEC's internal surface pool for downstream queues.
                        tensor_chw = torch.from_dlpack(batch[0]).clone()
                        del batch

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
                print(
                    f"[WARN] NvVideoCapture.read_gpu failed at frame {self._pos}: {e}"
                )
                return False, None

    @torch.no_grad()
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """``cv2.VideoCapture.read()`` compatibility returning CPU BGR uint8."""
        with self._lock:
            ok, tensor_chw = self.read_gpu(rotation=0, target_height=None)
            if not ok or tensor_chw is None:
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
            stream = getattr(self, "_stream", None)
            dec = getattr(self, "_decoder", None)
            self._decoder = None
            if stream is not None and hasattr(stream, "synchronize"):
                try:
                    platform_support.blocking_stream_sync(stream=stream)
                except Exception:
                    pass
            self._initial_frame = None
            if dec is not None:
                del dec
            self._stream = None

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def open_opencv_video_capture(
    media_path: str, *, open_timeout_ms: int | None = None, thumbnail: bool = False,
) -> cv2.VideoCapture:
    open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
    registry = getattr(cv2, "videoio_registry", None)
    if open_timeout_ms is None or open_timeout is None or not (
        registry and registry.hasBackend(cv2.CAP_FFMPEG)
    ):
        return cv2.VideoCapture(media_path)

    params = [open_timeout, open_timeout_ms]
    if thumbnail:
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, open_timeout_ms])
        if hasattr(cv2, "CAP_PROP_N_THREADS"):
            params.extend([cv2.CAP_PROP_N_THREADS, 1])
    return cv2.VideoCapture(media_path, cv2.CAP_FFMPEG, params)


def open_video_capture(
    media_path: str,
    prefer_gpu: bool = True,
    gpu_id: Optional[int] = None,
    *,
    opencv_open_timeout_ms: int | None = None,
) -> Union[NvVideoCapture, cv2.VideoCapture]:
    """Opens a video file using NVDEC (``NvVideoCapture``) with OpenCV fallback.

    Falls back automatically to ``cv2.VideoCapture`` when:
    - ``prefer_gpu`` is False
    - CUDA or optional ``PyNvVideoCodec`` is unavailable (macOS, CPU, AMD/Intel GPUs, un-updated venv)
    - The file uses an unsupported codec/pixel format/container (e.g., ProRes, FFV1)
    """
    if prefer_gpu and media_path and is_pynv_available():
        start = perf_counter()
        try:
            return NvVideoCapture(media_path, gpu_id=gpu_id)
        except Exception as e:
            print(
                f"[INFO] PyNvVideoCodec unavailable for '{os.path.basename(str(media_path))}' "
                f"after {perf_counter() - start:.3f}s ({e}); falling back to OpenCV VideoCapture."
            )

    cap_cv = open_opencv_video_capture(media_path, open_timeout_ms=opencv_open_timeout_ms)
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
        self._nv12_frame: Optional[_Nv12CudaFrame] = None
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

                encoder = nvc.CreateEncoder(
                    int(out_width),
                    int(out_height),
                    "NV12",
                    False,
                    **enc_kwargs,
                )
                self._encoder = encoder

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

                # Preallocate reusable contiguous VRAM NV12 staging buffer (Y + interleaved UV).
                with torch.cuda.stream(self._stream):
                    nv12_buf = torch.empty(
                        (int(out_height) * 3 // 2, int(out_width)),
                        dtype=torch.uint8,
                        device=f"cuda:{resolved_gpu_id}",
                    )
                self._stream.synchronize()
                self._nv12_buf = nv12_buf
                nv12_frame = _Nv12CudaFrame(
                    nvc, nv12_buf, int(out_width), int(out_height)
                )
                self._nv12_frame = nv12_frame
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
                    f"({codec.upper()} NV12 BT.709 {preset_raw}, tuning={tuning}, "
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

    def _mux_packets(self, packets: list[dict[str, Any]]) -> None:
        if not packets or self._muxer is None:
            return
        for pkt in packets:
            data = pkt.get("data")
            if not data:
                continue
            ts = int(pkt.get("timestamp", self._out_packet_idx))
            pic_type = int(pkt.get("picture_type", 0))
            # NV_ENC_PIC_TYPE_I = 2, NV_ENC_PIC_TYPE_IDR = 3
            is_key = 1 if pic_type in (2, 3) else 0
            pts = ts * self._pts_inc
            dts = (self._out_packet_idx - self._num_b_frames) * self._pts_inc
            self._muxer.Mux(
                data,
                pts,
                dts,
                self._pts_inc,
                0,
                is_key,
                self._out_packet_idx,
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
                    # Convert planar RGB [3, H, W] -> BT.709 limited-range NV12 in VRAM.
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
