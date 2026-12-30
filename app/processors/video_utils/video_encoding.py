import os
import re
import sys
import math
import json
import subprocess
import threading
from collections import OrderedDict
from typing import Dict, Any, Optional, Mapping, Tuple, List, Union
import numpy
import torch

from app.processors.utils import platform_support
from app.processors.video_utils.nv_video_codec import (
    NvVideoEncoder,
    bt709_vui_bsf_for_codec,
    is_pynv_available,
    key_frame_gop,
    key_frame_seconds,
)

# libx264 / libx265 presets of roughly the same speed rank as NVENC's p1 (fastest) .. p7.
NVENC_TO_X265_PRESET: Dict[str, str] = {
    "p1": "ultrafast",
    "p2": "superfast",
    "p3": "veryfast",
    "p4": "faster",
    "p5": "fast",
    "p6": "medium",
    "p7": "slow",
}


def videotoolbox_quality(ffquality: int) -> int:
    """Map the 0-51 CQ/CRF slider (lower=better) to VideoToolbox's 1-100 ``-q:v`` (higher=better)."""
    return max(1, min(100, round(100 - 1.8 * ffquality)))


_FFMPEG_FILTER_CACHE: Dict[str, bool] = {}
_FFMPEG_FILTER_CACHE_LOCK = threading.Lock()


def _ffmpeg_has_filter(filter_name: str) -> bool:
    """Probes ``ffmpeg -hide_banner -filters`` once and caches whether a filter exists."""
    key = str(filter_name).strip().lower()
    with _FFMPEG_FILTER_CACHE_LOCK:
        cached = _FFMPEG_FILTER_CACHE.get(key)
        if cached is not None:
            return cached
    available = False
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            available = bool(
                re.search(rf"\b{re.escape(key)}\b", proc.stdout, flags=re.IGNORECASE)
            )
    except Exception:
        available = False
    with _FFMPEG_FILTER_CACHE_LOCK:
        _FFMPEG_FILTER_CACHE[key] = available
    return available


class FFmpegEncoder:
    """
    Handles video recording encoding via optional PyNvVideoCodec NVENC (direct from VRAM)
    with automatic fallback to an FFmpeg subprocess (for HDR/CPU/non-NVIDIA/unsupported formats).
    """

    def __init__(self) -> None:
        self.recording_sp: Optional[subprocess.Popen] = None
        self._fragmented_output = False
        self._nv_encoder: Optional[NvVideoEncoder] = None
        self._last_nv_codec: Optional[str] = None
        self.frames_written: int = 0
        self._source_metrics_cache: "OrderedDict[Tuple[str, int, int], Dict[str, Any]]" = OrderedDict()
        self._source_metrics_cache_max: int = 64
        self._io_lock = threading.RLock()

    @property
    def is_gpu_encoder(self) -> bool:
        """True when active encoding consumes CUDA tensors directly from VRAM."""
        return self._nv_encoder is not None and self._nv_encoder.is_running()

    @property
    def last_nv_codec(self) -> Optional[str]:
        """Codec name used by the most recent NVENC session, or None if FFmpeg was used."""
        return self._last_nv_codec

    @staticmethod
    def _parse_ffprobe_fps(rate_text: Any) -> Optional[float]:
        """Parse ffprobe frame-rate strings such as '30000/1001' safely."""
        if rate_text is None:
            return None
        try:
            text = str(rate_text).strip()
            if not text:
                return None
            if "/" in text:
                num_s, den_s = text.split("/", 1)
                num = float(num_s)
                den = float(den_s)
                if den == 0:
                    return None
                value = num / den
            else:
                value = float(text)
            return value if value > 0 else None
        except Exception:
            return None

    def probe_source_video_metrics(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Probe source video metrics needed for quality matching.
        Returns a dictionary with keys: bit_rate, width, height, fps, codec_name.
        """
        if not file_path or not os.path.isfile(file_path):
            return None

        try:
            st = os.stat(file_path)
            cache_key = (file_path, st.st_mtime_ns, st.st_size)
        except OSError:
            return None

        # Return from LRU cache if available to prevent redundant blocking I/O calls
        if cache_key in self._source_metrics_cache:
            self._source_metrics_cache.move_to_end(cache_key)
            return self._source_metrics_cache[cache_key]

        try:
            args = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,bit_rate,avg_frame_rate,r_frame_rate:format=bit_rate",
                file_path,
            ]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                return None

            probe_data = json.loads(result.stdout)
            video_stream = next(
                (
                    s
                    for s in probe_data.get("streams", [])
                    if s.get("codec_type") == "video"
                ),
                None,
            )
            if not isinstance(video_stream, dict):
                return None

            width = int(video_stream.get("width") or 0)
            height = int(video_stream.get("height") or 0)

            bit_rate_raw = video_stream.get("bit_rate") or probe_data.get(
                "format", {}
            ).get("bit_rate")
            bit_rate = float(bit_rate_raw) if bit_rate_raw else 0.0

            fps = self._parse_ffprobe_fps(video_stream.get("avg_frame_rate"))
            if not fps:
                fps = self._parse_ffprobe_fps(video_stream.get("r_frame_rate"))

            if width <= 0 or height <= 0 or not fps or bit_rate <= 0:
                return None

            metrics = {
                "bit_rate": bit_rate,
                "width": float(width),
                "height": float(height),
                "fps": float(fps),
                "codec_name": str(video_stream.get("codec_name") or "").lower(),
            }
            self._source_metrics_cache[cache_key] = metrics
            self._source_metrics_cache.move_to_end(cache_key)
            while len(self._source_metrics_cache) > self._source_metrics_cache_max:
                self._source_metrics_cache.popitem(last=False)
            return metrics
        except Exception as e:
            print(f"[WARN] Failed to probe source metrics for {file_path}: {e}")
            return None

    @staticmethod
    def _source_codec_to_hevc_factor(codec_name: str) -> float:
        """Map source codec efficiency relative to HEVC for quality matching."""
        codec = (codec_name or "").lower()
        if codec in {"hevc", "h265"}:
            return 1.00
        if codec in {"h264", "avc"}:
            return 0.78
        if codec == "av1":
            return 1.28
        if codec == "vp9":
            return 1.18
        if codec in {"mpeg2video", "mpeg4", "msmpeg4v3"}:
            return 0.68
        return 0.90

    def get_adaptive_recording_quality(
        self,
        control: Mapping[str, Any],
        quality_value: int,
        output_width: int,
        output_height: int,
        source_metrics: Optional[Dict[str, Any]] = None,
        output_fps: Optional[float] = None,
    ) -> int:
        """Auto-compute CQ/CRF from source metrics to keep perceived quality close."""
        if not (
            control.get("FFMpegOptionsToggle", False)
            and control.get("FFAutoMatchSourceQualityToggle", False)
        ):
            return quality_value

        if not source_metrics:
            print(
                "[INFO] Source-quality auto match enabled, but probe failed. Using manual Quality unchanged."
            )
            return quality_value

        src_w = max(1.0, source_metrics["width"])
        src_h = max(1.0, source_metrics["height"])
        src_fps = max(0.001, source_metrics["fps"])
        src_bitrate = max(1.0, source_metrics["bit_rate"])
        src_codec = str(source_metrics.get("codec_name", "") or "").lower()
        out_fps = float(output_fps) if output_fps and output_fps > 0 else src_fps

        src_bpppf = src_bitrate / (src_w * src_h * src_fps)
        src_pixels = src_w * src_h
        out_pixels = float(max(1, output_width) * max(1, output_height))
        scale_ratio = out_pixels / src_pixels

        codec_factor = self._source_codec_to_hevc_factor(src_codec)
        target_bpppf = src_bpppf * codec_factor
        temporal_ratio = max(0.5, min(2.0, out_fps / src_fps))
        target_bpppf *= temporal_ratio**0.35

        if scale_ratio > 1.0:
            up_steps = math.log2(scale_ratio)
            target_bpppf *= min(1.35, 1.0 + 0.15 * up_steps)
        elif scale_ratio < 1.0:
            down_steps = math.log2(1.0 / max(scale_ratio, 1e-6))
            target_bpppf *= max(0.70, 1.0 - 0.20 * down_steps)

        if target_bpppf >= 0.25:
            auto_quality = 14
        elif target_bpppf >= 0.16:
            auto_quality = 16
        elif target_bpppf >= 0.11:
            auto_quality = 18
        elif target_bpppf >= 0.08:
            auto_quality = 20
        elif target_bpppf >= 0.055:
            auto_quality = 22
        elif target_bpppf >= 0.038:
            auto_quality = 24
        elif target_bpppf >= 0.028:
            auto_quality = 26
        elif target_bpppf >= 0.020:
            auto_quality = 28
        elif target_bpppf >= 0.014:
            auto_quality = 30
        else:
            auto_quality = 33

        adapted_quality = max(12, min(36, int(auto_quality)))

        print(
            "[INFO] Source-quality auto match: "
            f"source={src_w:.0f}x{src_h:.0f}@{src_fps:.3f} "
            f"codec={src_codec} bitrate={src_bitrate / 1_000_000:.3f}Mbps "
            f"src_bpppf={src_bpppf:.5f} target_bpppf={target_bpppf:.5f} "
            f"out_fps={out_fps:.3f} temporal_ratio={temporal_ratio:.3f}, "
            f"manual_quality={quality_value} auto_quality={adapted_quality}"
        )
        return adapted_quality

    def start_process(
        self,
        output_filename: str,
        frame_width: int,
        frame_height: int,
        fps: float,
        control: Mapping[str, Any],
        is_segment: bool = False,
        media_path: Optional[str] = None,
        start_time_sec: float = 0.0,
        end_time_sec: float = 0.0,
        gpu_id: Optional[int] = None,
        fragmented: bool = False,
    ) -> bool:
        """
        Builds the FFmpeg command and opens the subprocess.
        """
        if fps <= 0:
            print("[ERROR] Invalid FPS provided to encoder.")
            return False

        # Apply enhancer dimension scaling
        if control.get("FrameEnhancerEnableToggle"):
            enhancer_type = control.get("FrameEnhancerTypeSelection", "")
            if enhancer_type in ("RealEsrgan-x2-Plus", "BSRGan-x2"):
                frame_height *= 2
                frame_width *= 2
            elif enhancer_type in (
                "RealEsrgan-x4-Plus",
                "BSRGan-x4",
                "UltraSharp-x4",
                "UltraMix-x4",
                "RealEsr-General-x4v3",
            ):
                frame_height *= 4
                frame_width *= 4

        frame_height_down = frame_height
        frame_width_down = frame_width
        if control.get("FrameEnhancerDownToggle"):
            if frame_width != 1920 or frame_height != 1080:
                frame_width_down_mult = frame_width / 1920
                frame_height_down = math.ceil(frame_height / frame_width_down_mult) & ~1
                frame_width_down = 1920

        # Quality Adaptation
        source_metrics = (
            self.probe_source_video_metrics(media_path) if media_path else None
        )
        out_width = (
            frame_width_down if control.get("FrameEnhancerDownToggle") else frame_width
        )
        out_height = (
            frame_height_down
            if control.get("FrameEnhancerDownToggle")
            else frame_height
        )
        ffquality = self.get_adaptive_recording_quality(
            control=control,
            quality_value=int(control.get("FFQualitySlider", 20)),
            output_width=out_width,
            output_height=out_height,
            source_metrics=source_metrics,
            output_fps=fps,
        )

        # Ensure any previous encoder session is cleanly closed
        self.close_process(abort=True)
        self._last_nv_codec = None
        native_sdr_settings = (
            fragmented
            and not control.get("HDREncodeToggle")
            and bool(control.get("PyNvVideoCodecEncodeToggle", True))
            and out_width % 2 == 0
            and out_height % 2 == 0
            and is_pynv_available()
        )

        # Primary path: encode directly from GPU VRAM using optional PyNvVideoCodec NVENC.
        # Automatically declines when disabled in Settings, for HDR (CPU libx265),
        # non-NVIDIA GPUs, macOS, odd dimensions, or missing PyNvVideoCodec,
        # falling back to FFmpeg below.
        if not fragmented and bool(control.get("PyNvVideoCodecEncodeToggle", True)):
            nv_enc = NvVideoEncoder()
            if nv_enc.start(
                output_filename=output_filename,
                out_width=out_width,
                out_height=out_height,
                fps=fps,
                control=control,
                ffquality=ffquality,
                is_segment=is_segment,
                media_path=media_path,
                start_time_sec=start_time_sec,
                end_time_sec=end_time_sec,
                gpu_id=gpu_id,
            ):
                self._nv_encoder = nv_enc
                self._last_nv_codec = nv_enc.codec
                self.recording_sp = None
                self.frames_written = 0
                return True

        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{frame_width}x{frame_height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]

        if is_segment and media_path:
            args.extend(
                [
                    "-ss",
                    str(start_time_sec),
                    "-to",
                    str(end_time_sec),
                    "-i",
                    media_path,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "aac",
                    "-shortest",
                ]
            )

        # Video codec args
        if control.get("HDREncodeToggle"):
            args.extend(
                [
                    "-c:v",
                    "libx265",
                    "-profile:v",
                    "main10",
                    "-preset",
                    str(control.get("FFPresetsHDRSelection", "medium")),
                    "-pix_fmt",
                    "yuv420p10le",
                    "-x265-params",
                    f"crf={ffquality}:vbv-bufsize=10000:vbv-maxrate=10000:selective-sao=0:no-sao=1:strong-intra-smoothing=0:rect=0:aq-mode={int(control.get('FFSpatialAQToggle', 0))}:hdr-opt=1:repeat-headers=1:colorprim=bt2020:range=limited:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
                ]
            )
        else:
            sdr_codec = (
                str(control.get("NvEncCodecSelection", "hevc") or "hevc")
                .strip()
                .lower()
            )
            sdr_preset = str(
                control.get(
                    "FFPresetsSDRSelection", "p5" if native_sdr_settings else "p4"
                )
            )
            sdr_pixel_format = "yuv420p" if native_sdr_settings else "yuv420p10le"
            use_nvenc = (
                torch.cuda.is_available()
                and getattr(torch.version, "hip", None) is None
            )
            resolved_gpu_id = int(gpu_id) if gpu_id is not None else 0
            is_macos = sys.platform == "darwin"
            if use_nvenc:
                if sdr_codec == "av1":
                    try:
                        cap = torch.cuda.get_device_capability(resolved_gpu_id)
                    except Exception:
                        cap = (0, 0)
                    if cap < (8, 9):
                        print(
                            f"[WARN] GPU {resolved_gpu_id} (CC {cap[0]}.{cap[1]}) does not support av1_nvenc "
                            "(requires Ada Lovelace CC >= 8.9); falling back to hevc_nvenc."
                        )
                        sdr_codec = "hevc"

                if sdr_codec == "h264":
                    args.extend(
                        [
                            "-c:v",
                            "h264_nvenc",
                            "-gpu",
                            str(resolved_gpu_id),
                            "-preset",
                            sdr_preset,
                            "-profile:v",
                            "high",
                            "-cq",
                            str(ffquality),
                            "-pix_fmt",
                            "yuv420p",
                            "-colorspace",
                            "bt709",
                            "-color_primaries",
                            "bt709",
                            "-color_trc",
                            "bt709",
                            "-color_range",
                            "tv",
                            "-spatial-aq",
                            str(int(control.get("FFSpatialAQToggle", 0))),
                            "-temporal-aq",
                            str(int(control.get("FFTemporalAQToggle", 0))),
                        ]
                    )
                elif sdr_codec == "av1":
                    args.extend(
                        [
                            "-c:v",
                            "av1_nvenc",
                            "-gpu",
                            str(resolved_gpu_id),
                            "-preset",
                            sdr_preset,
                            "-cq",
                            str(ffquality),
                            "-pix_fmt",
                            sdr_pixel_format,
                            "-colorspace",
                            "bt709",
                            "-color_primaries",
                            "bt709",
                            "-color_trc",
                            "bt709",
                            "-color_range",
                            "tv",
                            "-spatial-aq",
                            str(int(control.get("FFSpatialAQToggle", 0))),
                            "-temporal-aq",
                            str(int(control.get("FFTemporalAQToggle", 0))),
                        ]
                    )
                else:
                    args.extend(
                        [
                            "-c:v",
                            "hevc_nvenc",
                            "-gpu",
                            str(resolved_gpu_id),
                            "-preset",
                            sdr_preset,
                            "-profile:v",
                            "main" if native_sdr_settings else "main10",
                            "-cq",
                            str(ffquality),
                            "-pix_fmt",
                            sdr_pixel_format,
                            "-colorspace",
                            "bt709",
                            "-color_primaries",
                            "bt709",
                            "-color_trc",
                            "bt709",
                            "-color_range",
                            "tv",
                            "-spatial-aq",
                            str(int(control.get("FFSpatialAQToggle", 0))),
                            "-temporal-aq",
                            str(int(control.get("FFTemporalAQToggle", 0))),
                            "-tier",
                            "high",
                            "-tag:v",
                            "hvc1",
                        ]
                    )
            else:
                if sdr_codec == "h264":
                    if is_macos:
                        if platform_support.has_videotoolbox_encoder(
                            "h264_videotoolbox"
                        ):
                            args.extend(
                                [
                                    "-c:v",
                                    "h264_videotoolbox",
                                    "-allow_sw",
                                    "1",
                                    "-q:v",
                                    str(videotoolbox_quality(ffquality)),
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-colorspace",
                                    "bt709",
                                    "-color_primaries",
                                    "bt709",
                                    "-color_trc",
                                    "bt709",
                                    "-color_range",
                                    "tv",
                                ]
                            )
                        else:
                            args.extend(
                                [
                                    "-c:v",
                                    "libx264",
                                    "-preset",
                                    NVENC_TO_X265_PRESET.get(sdr_preset, "fast"),
                                    "-crf",
                                    str(ffquality),
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-colorspace",
                                    "bt709",
                                    "-color_primaries",
                                    "bt709",
                                    "-color_trc",
                                    "bt709",
                                    "-color_range",
                                    "tv",
                                ]
                            )
                    else:
                        args.extend(
                            [
                                "-c:v",
                                "libx264",
                                "-preset",
                                "medium",
                                "-crf",
                                str(ffquality),
                                "-pix_fmt",
                                "yuv420p",
                                "-colorspace",
                                "bt709",
                                "-color_primaries",
                                "bt709",
                                "-color_trc",
                                "bt709",
                                "-color_range",
                                "tv",
                            ]
                        )
                elif sdr_codec == "av1":
                    args.extend(
                        [
                            "-c:v",
                            "libsvtav1",
                            "-crf",
                            str(ffquality),
                            "-pix_fmt",
                            "yuv420p10le",
                            "-colorspace",
                            "bt709",
                            "-color_primaries",
                            "bt709",
                            "-color_trc",
                            "bt709",
                            "-color_range",
                            "tv",
                        ]
                    )
                else:
                    if is_macos:
                        if platform_support.has_videotoolbox_encoder(
                            "hevc_videotoolbox"
                        ):
                            args.extend(
                                [
                                    "-c:v",
                                    "hevc_videotoolbox",
                                    "-allow_sw",
                                    "1",
                                    "-q:v",
                                    str(videotoolbox_quality(ffquality)),
                                    "-profile:v",
                                    "main" if native_sdr_settings else "main10",
                                    "-pix_fmt",
                                    "yuv420p" if native_sdr_settings else "p010le",
                                    "-colorspace",
                                    "bt709",
                                    "-color_primaries",
                                    "bt709",
                                    "-color_trc",
                                    "bt709",
                                    "-color_range",
                                    "tv",
                                    "-tag:v",
                                    "hvc1",
                                ]
                            )
                        else:
                            spatial_aq = int(control.get("FFSpatialAQToggle", 0))
                            temporal_aq = int(control.get("FFTemporalAQToggle", 0))
                            args.extend(
                                [
                                    "-c:v",
                                    "libx265",
                                    "-preset",
                                    NVENC_TO_X265_PRESET.get(sdr_preset, "fast"),
                                    "-crf",
                                    str(ffquality),
                                    "-x265-params",
                                    f"log-level=error:aq-mode={spatial_aq}:cutree={temporal_aq}",
                                    "-profile:v",
                                    "main" if native_sdr_settings else "main10",
                                    "-pix_fmt",
                                    sdr_pixel_format,
                                    "-colorspace",
                                    "bt709",
                                    "-color_primaries",
                                    "bt709",
                                    "-color_trc",
                                    "bt709",
                                    "-color_range",
                                    "tv",
                                    "-tag:v",
                                    "hvc1",
                                ]
                            )
                    else:
                        args.extend(
                            [
                                "-c:v",
                                "libx265",
                                "-preset",
                                "medium",
                                "-crf",
                                str(ffquality),
                                "-pix_fmt",
                                "yuv420p10le",
                                "-colorspace",
                                "bt709",
                                "-color_primaries",
                                "bt709",
                                "-color_trc",
                                "bt709",
                                "-color_range",
                                "tv",
                                "-tag:v",
                                "hvc1",
                            ]
                        )

        is_hdr = bool(control.get("HDREncodeToggle"))
        if is_hdr and _ffmpeg_has_filter("zscale"):
            # Proper inverse tone-mapping: full-range SDR BT.709 bgr24 -> limited-range
            # HDR10 BT.2020 PQ (smpte2084) at standard 203-nit SDR reference white.
            zscale_core = (
                "pin=709:tin=709:min=gbr:rin=full:"
                "p=2020:t=smpte2084:m=2020_ncl:r=limited:npl=203"
            )
            if control.get("FrameEnhancerDownToggle"):
                vf_filter = (
                    f"zscale=w={frame_width_down}:h={frame_height_down}:f=lanczos:"
                    f"{zscale_core},format=yuv420p10le"
                )
            else:
                vf_filter = f"zscale={zscale_core},format=yuv420p10le"
        else:
            if is_hdr:
                print(
                    "[WARN] FFmpeg build lacks the 'zscale' (libzimg) filter; "
                    "cannot apply SDR BT.709 -> HDR10 BT.2020 PQ transfer/gamut conversion. "
                    "Falling back to swscale matrix conversion."
                )
            target_matrix = "bt2020nc" if is_hdr else "bt709"
            scale_params = f"in_range=pc:out_range=tv:out_color_matrix={target_matrix}"
            if control.get("FrameEnhancerDownToggle"):
                vf_filter = (
                    f"scale={frame_width_down}x{frame_height_down}:{scale_params}:"
                    "flags=lanczos+accurate_rnd+full_chroma_int"
                )
            else:
                vf_filter = f"scale={scale_params}:flags=accurate_rnd+full_chroma_int"
        if out_width % 2 != 0 or out_height % 2 != 0:
            vf_filter = f"{vf_filter},pad=ceil(iw/2)*2:ceil(ih/2)*2"
        args.extend(["-vf", vf_filter])

        if fragmented:
            gop_seconds = key_frame_seconds(control)
            gop_frames = max(1, round(fps * gop_seconds))
            resolved_vcodec = args[args.index("-c:v") + 1] if "-c:v" in args else ""
            is_nvenc_codec = resolved_vcodec.endswith("_nvenc")
            if native_sdr_settings and is_nvenc_codec:
                tuning = {
                    "high_quality": "hq",
                    "low_latency": "ll",
                    "ultra_low_latency": "ull",
                    "lossless": "lossless",
                }.get(str(control.get("NvEncTuningSelection") or ""), "hq")
                if sdr_codec == "av1" and (tuning == "lossless" or ffquality == 0):
                    args.extend(["-tune", "hq", "-rc", "constqp", "-qp", "1"])
                else:
                    args.extend(["-tune", tuning])
                    if tuning == "lossless" or ffquality == 0:
                        args.extend(["-rc", "constqp", "-qp", "0"])
                args.extend(["-colorspace", "bt709"])
                bsf = bt709_vui_bsf_for_codec(sdr_codec)
                if bsf:
                    args.extend(["-bsf:v", bsf])
            frag_args = ["-g", str(gop_frames)]
            if is_nvenc_codec:
                frag_args.extend(["-forced-idr", "1"])
            frag_args.extend(
                [
                    "-force_key_frames",
                    f"expr:gte(t,n_forced*{gop_seconds})",
                    "-movflags",
                    "+empty_moov+default_base_moof+frag_keyframe",
                    "-flush_packets",
                    "1",
                ]
            )
            args.extend(frag_args)
        else:
            args.extend(["-g", str(key_frame_gop(control, fps))])
            if "-c:v" in args and args[args.index("-c:v") + 1].endswith("_nvenc"):
                args.extend(["-forced-idr", "1"])
            args.extend(
                [
                    "-force_key_frames",
                    f"expr:gte(t,n_forced*{key_frame_seconds(control)})",
                ]
            )
        args.append(output_filename)

        try:
            self.recording_sp = subprocess.Popen(
                args, stdin=subprocess.PIPE, bufsize=-1
            )
            self._fragmented_output = fragmented
            self.frames_written = 0
            if fragmented:
                backend = args[args.index("-c:v") + 1]
                print(
                    f"[INFO] Recovery: FFmpeg fMP4 encoder {backend}, "
                    f"{fps:.3f} fps, GOP {gop_frames} frame(s).",
                    flush=True,
                )
            return True
        except FileNotFoundError:
            print(
                "[ERROR] FFmpeg command not found. Ensure FFmpeg is installed and in system PATH."
            )
            return False
        except Exception as e:
            print(f"[ERROR] Failed to start FFmpeg subprocess: {e}")
            return False

    def write_frame(self, frame: Union[torch.Tensor, numpy.ndarray]) -> bool:
        """Encodes a CUDA RGB CHW tensor directly via NVENC or writes BGR to FFmpeg."""
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            if self._nv_encoder is not None and self._nv_encoder.is_running():
                if isinstance(frame, torch.Tensor):
                    ok = self._nv_encoder.write_frame_gpu(frame)
                else:
                    ok = self._nv_encoder.write_frame_cpu_bgr(frame)
                if ok:
                    self.frames_written += 1
                return ok

            if (
                self.recording_sp
                and self.recording_sp.stdin
                and not self.recording_sp.stdin.closed
            ):
                try:
                    if isinstance(frame, torch.Tensor):
                        # Fallback conversion: GPU RGB [3, H, W] -> CPU BGR [H, W, 3]
                        frame_np = (
                            frame[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()
                        )
                        self.recording_sp.stdin.write(memoryview(frame_np))
                    else:
                        self.recording_sp.stdin.write(
                            memoryview(numpy.ascontiguousarray(frame))
                        )
                    self.frames_written += 1
                    return True
                except OSError as e:
                    print(f"[WARN] Error writing frame to FFmpeg stdin: {e}")
                    return False
            return False
        finally:
            if lock is not None:
                lock.release()

    def close_process(
        self,
        timeout: int = 120,
        *,
        abort: bool = False,
        skip_vui_remux: bool = False,
    ) -> None:
        """Flushes and closes the active NVENC or FFmpeg encoder session."""
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            self.last_audio_mux_warning: Optional[str] = None
            if self._nv_encoder is not None:
                try:
                    self._nv_encoder.close(abort=abort, skip_vui_remux=skip_vui_remux)
                    self.last_audio_mux_warning = getattr(
                        self._nv_encoder, "last_audio_mux_warning", None
                    )
                except Exception as e:
                    print(f"[ERROR] Error closing PyNvVideoCodec encoder: {e}")
                self._nv_encoder = None

            if not self.recording_sp:
                return

            # 1. Graceful Shutdown Request (Send EOF via stdin)
            if self.recording_sp.stdin and not self.recording_sp.stdin.closed:
                try:
                    self.recording_sp.stdin.close()
                except OSError as e:
                    print(f"[WARN] Error closing FFmpeg stdin: {e}")

            # 2. Wait for natural finalization
            try:
                # Wait up to 'timeout' seconds for FFmpeg to safely flush buffers and write the MOOV atom.
                # Crucial for 4K/8K/VR180 where I/O flushing takes time.
                self.recording_sp.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                print(
                    f"[WARN] FFmpeg subprocess timed out after {timeout}s. Attempting graceful terminate..."
                )

                # 3. Escalation Step 1: SIGTERM (Polite request to stop)
                self.recording_sp.terminate()
                try:
                    # Give FFmpeg 5 seconds to respond to the terminate signal and write headers
                    self.recording_sp.wait(timeout=5)
                    print("[INFO] FFmpeg closed cleanly after terminate signal.")
                except subprocess.TimeoutExpired:
                    # 4. Escalation Step 2: SIGKILL (Forceful destruction)
                    print(
                        "[ERROR] FFmpeg ignored terminate signal and is hanging. Forcing kill (SIGKILL)."
                    )
                    self.recording_sp.kill()
                    self.recording_sp.wait(timeout=5)
            except Exception as e:
                print(f"[ERROR] Error waiting for FFmpeg subprocess: {e}")

            exit_code = self.recording_sp.returncode
            self.recording_sp = None
            fragmented = self._fragmented_output
            self._fragmented_output = False
            if fragmented and not abort and exit_code != 0:
                raise RuntimeError(
                    f"FFmpeg fMP4 encoder did not finish cleanly (exit code {exit_code})"
                )
        finally:
            if lock is not None:
                lock.release()

    def is_running(self) -> bool:
        """Check if either NVENC or the FFmpeg subprocess is currently active."""
        if self._nv_encoder is not None and self._nv_encoder.is_running():
            return True
        return self.recording_sp is not None and self.recording_sp.poll() is None


class FFmpegPostProcessor:
    """
    Handles stateless post-processing operations via FFmpeg:
    Audio extraction, audio concatenation, and fallback video-only muxing.
    """

    @staticmethod
    def validate_audio_file(audio_file_path: str) -> bool:
        """Validate that an audio file can be properly decoded by FFmpeg."""
        if not os.path.exists(audio_file_path):
            print(f"[ERROR] Audio file does not exist: {audio_file_path}")
            return False

        try:
            args = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                audio_file_path,
            ]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                print(f"[WARN] ffprobe failed for {audio_file_path}: {result.stderr}")
                return False

            probe_data = json.loads(result.stdout)
            audio_streams = [
                s
                for s in probe_data.get("streams", [])
                if s.get("codec_type") == "audio"
            ]

            if not audio_streams:
                print(f"[WARN] No audio stream found in {audio_file_path}")
                return False

            format_info = probe_data.get("format", {})
            duration = format_info.get("duration")
            if duration is None or float(duration) <= 0:
                print(f"[WARN] Invalid or zero duration in {audio_file_path}")
                return False

            print(f"[INFO] Audio validation passed: {duration}s duration")
            return True

        except subprocess.TimeoutExpired:
            print(f"[WARN] Audio validation timed out for {audio_file_path}")
            return False
        except json.JSONDecodeError:
            print(f"[WARN] Invalid ffprobe output for {audio_file_path}")
            return False
        except Exception as e:
            print(f"[WARN] Audio validation failed for {audio_file_path}: {e}")
            return False

    @staticmethod
    def extract_audio_segments(
        media_path: str,
        fps: float,
        segments: List[Tuple[int, int]],
        temp_audio_dir: str,
        frame_origin: int = 0,
        time_offset_sec: float = 0.0,
    ) -> Tuple[bool, List[str]]:
        """Extract audio from the original media for each frame segment."""
        audio_files = []
        for idx, (start_frame, end_frame) in enumerate(segments):
            if fps > 0:
                start_time = time_offset_sec + max(
                    0.0, (start_frame - frame_origin) / fps
                )
                end_time = time_offset_sec + max(
                    0.0, ((end_frame + 1) - frame_origin) / fps
                )
            else:
                start_time = time_offset_sec
                end_time = time_offset_sec

            if start_time >= end_time:
                continue

            audio_file = os.path.join(temp_audio_dir, f"audio_segment_{idx:04d}.m4a")
            audio_files.append(audio_file)

            args = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-err_detect",
                "ignore_err",
                "-i",
                media_path,
                "-ss",
                str(start_time),
                "-to",
                str(end_time),
                "-vn",
                "-map",
                "0:a:0?",
                "-af",
                "aresample=async=1:first_pts=0",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-y",
                audio_file,
            ]

            try:
                print(
                    f"[INFO] Extracting audio segment {idx + 1}/{len(segments)}: {start_time:.3f}s → {end_time:.3f}s"
                )
                subprocess.run(
                    args, check=True, capture_output=True, text=True, timeout=600
                )

                if not FFmpegPostProcessor.validate_audio_file(audio_file):
                    print(
                        f"[WARN] Validation failed for segment {idx + 1}, retrying extraction once"
                    )
                    subprocess.run(
                        args, check=True, capture_output=True, text=True, timeout=600
                    )
                    if not FFmpegPostProcessor.validate_audio_file(audio_file):
                        print(
                            f"[ERROR] Retried segment {idx + 1} is still invalid after validation"
                        )
                        for audio in audio_files:
                            try:
                                os.remove(audio)
                            except OSError:
                                pass
                        return False, []

                print(f"[INFO] Segment {idx + 1} extracted successfully")
            except Exception as e:
                print(f"[ERROR] Failed to extract audio segment {idx + 1}: {e}")
                for audio in audio_files:
                    try:
                        os.remove(audio)
                    except OSError:
                        pass
                return False, []

        print(f"[INFO] All {len(segments)} audio segment(s) extracted successfully")
        return True, audio_files

    @staticmethod
    def concatenate_audio_segments(
        audio_files: List[str], temp_audio_dir: str
    ) -> Optional[str]:
        """Concatenate multiple audio files into a single audio file."""
        if not audio_files:
            return None
        if len(audio_files) == 1:
            return audio_files[0]

        concat_file = os.path.join(temp_audio_dir, "concat_manifest.txt")
        try:
            with open(concat_file, "w", encoding="utf-8") as f:
                for audio_file in audio_files:
                    abs_path = os.path.abspath(audio_file)
                    formatted_path = abs_path.replace("\\", "/").replace("'", "'\\''")
                    f.write(f"file '{formatted_path}'\n")
        except OSError as e:
            print(f"[ERROR] Failed to create concat manifest: {e}")
            return None

        output_audio = os.path.join(temp_audio_dir, "audio_concatenated.m4a")
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_file,
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-y",
            output_audio,
        ]

        try:
            print(f"[INFO] Concatenating {len(audio_files)} audio segment(s)...")
            subprocess.run(args, check=True, timeout=600)
            print("[INFO] ✓ Successfully concatenated audio segments")
            return output_audio
        except Exception as e:
            print(f"[ERROR] Failed to concatenate audio segments: {e}")
            return None

    @staticmethod
    def write_video_only_output(
        source_video: str,
        output_video: str,
        nv_codec: Optional[str] = None,
        hvc1_tag: bool = False,
    ) -> bool:
        """Fallback writer: produce a playable video-only output when audio handling fails."""
        if not source_video or not os.path.exists(source_video):
            print(f"[ERROR] Video-only fallback source missing: {source_video}")
            return False

        if output_video and os.path.exists(output_video):
            try:
                os.remove(output_video)
            except OSError:
                pass

        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            source_video,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
        ]
        if nv_codec:
            bsf = bt709_vui_bsf_for_codec(nv_codec)
            if bsf:
                args.extend(["-bsf:v", bsf])
            if nv_codec == "hevc":
                args.extend(["-tag:v", "hvc1"])
        elif hvc1_tag:
            args.extend(["-tag:v", "hvc1"])
        args.extend(
            [
                "-an",
                "-y",
                output_video,
            ]
        )

        try:
            subprocess.run(args, check=True, timeout=600)
            print(
                f"[WARN] Audio processing failed; emitted video-only output: {output_video}"
            )
            return True
        except Exception as e:
            print(f"[ERROR] Video-only remux fallback failed: {e}")
            return False

    @staticmethod
    def concatenate_segments_video_only(
        list_file_path: str, final_file_path: str
    ) -> bool:
        """Fallback concatenation for segment mode when audio concat fails."""
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_file_path,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-y",
            final_file_path,
        ]

        try:
            subprocess.run(args, check=True, timeout=600)
            print(
                f"[WARN] Segment audio concat failed; emitted video-only output: {final_file_path}"
            )
            return True
        except Exception as e:
            print(f"[ERROR] Segment video-only fallback concat failed: {e}")
            return False
