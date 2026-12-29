"""Tests for optional PyNvVideoCodec VRAM decode/encode pipeline and OpenCV/FFmpeg fallbacks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch

import app.helpers.miscellaneous as misc_helpers
from app.helpers.vr_utils import EquirectangularConverter, PerspectiveConverter
from app.processors.video_processor import VideoProcessor
from app.processors.video_utils import nv_video_codec
from app.processors.video_utils.nv_video_codec import (
    HdVideoCapture,
    NvVideoCapture,
    NvVideoEncoder,
    VideoProbeInfo,
    apply_gpu_rotation,
    has_bt709_colors,
    is_pynv_available,
    open_video_capture,
    reset_pynv_availability_cache,
    resize_gpu_chw,
)
from app.processors.video_utils.sequential_detector import SequentialDetector
from app.processors.video_utils.video_encoding import FFmpegEncoder
from app.processors.workers.frame_worker import FrameWorker
from app.ui.widgets.actions import control_actions


def _requires_pynv():
    if not is_pynv_available():
        pytest.skip("PyNvVideoCodec + CUDA not available in this environment")


def _base_sdr_control(**overrides):
    ctrl = {
        "PyNvVideoCodecEncodeToggle": True,
        "HDREncodeToggle": False,
        "FrameEnhancerEnableToggle": False,
        "FrameEnhancerDownToggle": False,
        "FFMpegOptionsToggle": True,
        "FFAutoMatchSourceQualityToggle": False,
        "NvEncCodecSelection": "hevc",
        "NvEncTuningSelection": "high_quality",
        "FFPresetsSDRSelection": "p4",
        "FFQualitySlider": 18,
        "FFSpatialAQToggle": True,
        "FFTemporalAQToggle": True,
    }
    ctrl.update(overrides)
    return ctrl


def test_network_opencv_preview_uses_bounded_ffmpeg_open(monkeypatch):
    from app.processors.video_utils.nv_video_codec import open_opencv_video_capture

    capture = MagicMock()
    monkeypatch.setattr(cv2, "VideoCapture", capture)
    monkeypatch.setattr(
        cv2.videoio_registry, "hasBackend", lambda backend: backend == cv2.CAP_FFMPEG
    )
    path = r"\\server\share\video.mp4"

    open_video_capture(path, prefer_gpu=False, opencv_open_timeout_ms=15000)
    assert capture.call_args.args == (
        path,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000],
    )
    open_opencv_video_capture(path, open_timeout_ms=5000, thumbnail=True)
    assert capture.call_args.args[:2] == (path, cv2.CAP_FFMPEG)
    params = capture.call_args.args[2]
    assert params[:4] == [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        5000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        5000,
    ]
    open_video_capture("local.mp4", prefer_gpu=False)
    capture.assert_called_with("local.mp4")


# ---------------------------------------------------------------------------
# Pure tensor helpers (run on CPU or CUDA)
# ---------------------------------------------------------------------------


def test_apply_gpu_rotation_angles():
    t = torch.zeros((3, 2, 4), dtype=torch.uint8)
    t[:, 0, 0] = torch.tensor([10, 20, 30], dtype=torch.uint8)
    t[:, 0, 3] = torch.tensor([40, 50, 60], dtype=torch.uint8)

    assert torch.equal(apply_gpu_rotation(t, 0), t)

    r90 = apply_gpu_rotation(t, 90)
    assert r90.shape == (3, 4, 2)
    assert r90[:, 0, 1].tolist() == [10, 20, 30]

    r180 = apply_gpu_rotation(t, 180)
    assert r180.shape == (3, 2, 4)
    assert r180[:, 1, 3].tolist() == [10, 20, 30]

    r270 = apply_gpu_rotation(t, 270)
    assert r270.shape == (3, 4, 2)
    assert r270[:, 3, 0].tolist() == [10, 20, 30]


def test_resize_gpu_chw_even_width_alignment():
    t = torch.full((3, 720, 1280), 128, dtype=torch.uint8)
    out = resize_gpu_chw(t, target_height=360)
    assert out.shape == (3, 360, 640)
    assert out.dtype == torch.uint8

    t_odd = torch.full((3, 300, 301), 64, dtype=torch.uint8)
    out_odd = resize_gpu_chw(t_odd, target_height=150)
    assert out_odd.shape[1] == 150
    assert out_odd.shape[2] % 2 == 0


# ---------------------------------------------------------------------------
# Missing PyNvVideoCodec module (un-updated venv) graceful fallback test
# ---------------------------------------------------------------------------


def test_missing_pynv_module_does_not_crash_and_falls_back(tmp_path, monkeypatch):
    """Simulates a user venv without PyNvVideoCodec installed: zero crashes, clean OpenCV/FFmpeg fallback."""
    test_mp4 = str(tmp_path / "no_pynv_src.mp4")
    writer = cv2.VideoWriter(
        test_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180)
    )
    for i in range(6):
        writer.write(np.full((180, 320, 3), (i * 40) % 256, dtype=np.uint8))
    writer.release()

    # Setting sys.modules["PyNvVideoCodec"] = None causes Python import to raise ModuleNotFoundError
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", None)
    reset_pynv_availability_cache()
    try:
        assert is_pynv_available() is False

        # Decoding gracefully falls back to OpenCV even with prefer_gpu=True
        cap = open_video_capture(test_mp4, prefer_gpu=True)
        try:
            assert isinstance(cap, cv2.VideoCapture)
            assert getattr(cap, "is_gpu_backed", False) is False
            assert cap.isOpened() is True
            ok, frame = misc_helpers.read_frame_gpu(cap)
            assert ok is True and isinstance(frame, np.ndarray)
            assert frame.shape == (180, 320, 3)
        finally:
            misc_helpers.release_capture(cap)

        # Encoding gracefully declines NVENC so FFmpegEncoder uses FFmpeg subprocess
        nv_enc = NvVideoEncoder()
        assert (
            nv_enc.start(
                output_filename=str(tmp_path / "no_pynv_out.mp4"),
                out_width=320,
                out_height=180,
                fps=25.0,
                control=_base_sdr_control(PyNvVideoCodecEncodeToggle=True),
                ffquality=20,
            )
            is False
        )
    finally:
        monkeypatch.undo()
        reset_pynv_availability_cache()


# ---------------------------------------------------------------------------
# End-to-end GPU NVENC -> MP4 -> GPU NVDEC round-trip
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_nv_vram_encode_and_decode_roundtrip(tmp_path, monkeypatch):
    _requires_pynv()

    out_mp4 = str(tmp_path / "vram_roundtrip.mp4")
    width, height = 640, 360
    num_frames = 30
    fps = 29.97002997

    encoder = FFmpegEncoder()
    assert encoder.start_process(
        output_filename=out_mp4,
        frame_width=width,
        frame_height=height,
        fps=fps,
        control=_base_sdr_control(),
        is_segment=False,
    )
    assert encoder.is_gpu_encoder is True
    assert encoder.is_running() is True

    for i in range(num_frames):
        frame_gpu = torch.zeros((3, height, width), dtype=torch.uint8, device="cuda")
        frame_gpu[0].fill_((i * 8) % 256)
        frame_gpu[1].fill_(120)
        frame_gpu[2].fill_(255 - ((i * 8) % 256))
        assert encoder.write_frame(frame_gpu) is True

    encoder.close_process()
    assert encoder.is_running() is False
    assert os.path.isfile(out_mp4)
    assert os.path.getsize(out_mp4) > 0

    if shutil.which("ffprobe"):
        probe = json.loads(
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_streams",
                    "-count_frames",
                    out_mp4,
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        stream = probe["streams"][0]
        assert stream["codec_name"] == "hevc"
        assert stream.get("codec_tag_string") == "hvc1"
        assert stream.get("color_space") == "bt709"
        assert stream.get("color_transfer") == "bt709"
        assert stream.get("color_primaries") == "bt709"
        assert int(stream["nb_read_frames"]) == num_frames
        assert stream["avg_frame_rate"] == "30000/1001"

    from PyNvVideoCodec import SimpleDecoder

    native_seeks = []
    native_seek = SimpleDecoder.seek_to_index

    def track_seek(decoder, frame):
        native_seeks.append(frame)
        return native_seek(decoder, frame)

    monkeypatch.setattr(SimpleDecoder, "seek_to_index", track_seek)
    cap = open_video_capture(out_mp4)
    try:
        assert isinstance(cap, NvVideoCapture)
        assert cap.isOpened() is True
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == num_frames
        assert abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.05
        assert misc_helpers.seek_frame(cap, 0) is True
        assert native_seeks == []

        decoded_count = 0
        for i in range(num_frames):
            ok, tensor_gpu = misc_helpers.read_frame_gpu(cap)
            assert ok is True
            assert isinstance(tensor_gpu, torch.Tensor)
            assert tensor_gpu.is_cuda is True
            assert tensor_gpu.shape == (3, height, width)
            assert tensor_gpu.dtype == torch.uint8

            px = tensor_gpu[:, height // 2, width // 2].tolist()
            expected = [(i * 8) % 256, 120, 255 - ((i * 8) % 256)]
            for c in range(3):
                assert abs(px[c] - expected[c]) <= 6, (
                    f"Frame {i} channel {c} mismatch: got {px}, expected {expected}"
                )
            decoded_count += 1

        assert decoded_count == num_frames
        eof_ok, eof_frame = misc_helpers.read_frame_gpu(cap)
        assert eof_ok is False
        assert eof_frame is None

        assert misc_helpers.seek_frame(cap, 15) is True
        ok15, t15 = misc_helpers.read_frame_gpu(cap)
        assert ok15 is True and isinstance(t15, torch.Tensor)
        px15 = t15[:, height // 2, width // 2].tolist()
        exp15 = [(15 * 8) % 256, 120, 255 - ((15 * 8) % 256)]
        for c in range(3):
            assert abs(px15[c] - exp15[c]) <= 6

        assert misc_helpers.seek_frame(cap, 0) is True
        ok_r, t_resized = misc_helpers.read_frame_gpu(cap, preview_target_height=180)
        assert ok_r is True and isinstance(t_resized, torch.Tensor)
        assert t_resized.shape == (3, 180, 320)

        assert misc_helpers.seek_frame(cap, 0) is True
        ok_cpu, frame_bgr = misc_helpers.read_frame(cap, preview_target_height=180)
        assert ok_cpu is True and isinstance(frame_bgr, np.ndarray)
        assert frame_bgr.shape == (180, 320, 3)
        bgr_px = frame_bgr[90, 160].tolist()
        assert abs(bgr_px[0] - 255) <= 6
        assert abs(bgr_px[1] - 120) <= 6
        assert abs(bgr_px[2] - 0) <= 6
    finally:
        misc_helpers.release_capture(cap)
        assert cap.isOpened() is False


@pytest.mark.gpu
def test_nv_encoder_downscale_and_segment_mode(tmp_path):
    _requires_pynv()

    src_mp4 = str(tmp_path / "src.mp4")
    seg_mp4 = str(tmp_path / "segment_000.mp4")

    enc_src = FFmpegEncoder()
    assert enc_src.start_process(
        output_filename=src_mp4,
        frame_width=640,
        frame_height=360,
        fps=30.0,
        control=_base_sdr_control(),
    )
    for _ in range(10):
        assert enc_src.write_frame(
            torch.full((3, 360, 640), 100, dtype=torch.uint8, device="cuda")
        )
    enc_src.close_process()

    enc_seg = FFmpegEncoder()
    assert enc_seg.start_process(
        output_filename=seg_mp4,
        frame_width=2560,
        frame_height=1440,
        fps=30.0,
        control=_base_sdr_control(FrameEnhancerDownToggle=True),
        is_segment=True,
        media_path=src_mp4,
        start_time_sec=0.0,
        end_time_sec=0.33,
    )
    assert enc_seg.is_gpu_encoder is True
    for _ in range(8):
        assert enc_seg.write_frame(
            torch.full((3, 1440, 2560), 180, dtype=torch.uint8, device="cuda")
        )
    enc_seg.close_process()

    assert os.path.isfile(seg_mp4)
    cap = open_video_capture(seg_mp4)
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1920
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 1080
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 8
    finally:
        misc_helpers.release_capture(cap)


# ---------------------------------------------------------------------------
# Automatic Fallback Tests (OpenCV & FFmpeg subprocess)
# ---------------------------------------------------------------------------


def test_disable_env_triggers_clean_opencv_and_ffmpeg_fallback(tmp_path, monkeypatch):
    test_mp4 = str(tmp_path / "fallback_src.mp4")
    writer = cv2.VideoWriter(
        test_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180)
    )
    for i in range(6):
        img = np.full((180, 320, 3), (i * 30) % 256, dtype=np.uint8)
        writer.write(img)
    writer.release()

    monkeypatch.setenv("VISOMASTER_DISABLE_PYNV", "1")
    reset_pynv_availability_cache()
    try:
        assert is_pynv_available() is False

        cap = open_video_capture(test_mp4)
        try:
            assert isinstance(cap, cv2.VideoCapture)
            assert getattr(cap, "is_gpu_backed", False) is False
            assert cap.isOpened() is True
            ok, frame = misc_helpers.read_frame_gpu(cap)
            assert ok is True
            assert isinstance(frame, np.ndarray)
            assert frame.shape == (180, 320, 3)
        finally:
            misc_helpers.release_capture(cap)

        nv_enc = NvVideoEncoder()
        assert (
            nv_enc.start(
                output_filename=str(tmp_path / "should_decline.mp4"),
                out_width=320,
                out_height=180,
                fps=25.0,
                control=_base_sdr_control(),
                ffquality=20,
            )
            is False
        )
    finally:
        monkeypatch.delenv("VISOMASTER_DISABLE_PYNV", raising=False)
        reset_pynv_availability_cache()


def test_hdr_encode_declines_nv_encoder_for_libx265_fallback(tmp_path):
    nv_enc = NvVideoEncoder()
    assert (
        nv_enc.start(
            output_filename=str(tmp_path / "hdr.mp4"),
            out_width=640,
            out_height=360,
            fps=30.0,
            control=_base_sdr_control(HDREncodeToggle=True),
            ffquality=18,
        )
        is False
    )


def test_pynv_encode_toggle_disabled_declines_nv_encoder(tmp_path):
    nv_enc = NvVideoEncoder()
    assert (
        nv_enc.start(
            output_filename=str(tmp_path / "disabled_nvenc.mp4"),
            out_width=640,
            out_height=360,
            fps=30.0,
            control=_base_sdr_control(PyNvVideoCodecEncodeToggle=False),
            ffquality=18,
        )
        is False
    )


@pytest.mark.gpu
def test_unsupported_codec_falls_back_to_opencv(tmp_path):
    _requires_pynv()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to synthesize FFV1 test clip")

    ffv1_avi = str(tmp_path / "unsupported_ffv1.avi")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:d=0.2:r=25",
            "-c:v",
            "ffv1",
            ffv1_avi,
        ],
        check=True,
    )

    cap = open_video_capture(ffv1_avi)
    try:
        assert isinstance(cap, cv2.VideoCapture)
        assert cap.isOpened() is True
        ok, frame = misc_helpers.read_frame_gpu(cap)
        assert ok is True
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (180, 320, 3)
    finally:
        misc_helpers.release_capture(cap)


# ---------------------------------------------------------------------------
# Codecs, Tuning Modes, and UI Toggle Integration
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    "codec,tuning",
    [
        ("h264", "high_quality"),
        ("hevc", "low_latency"),
        ("av1", "high_quality"),
        ("av1", "lossless"),
    ],
)
def test_nv_encoder_codecs_and_tuning_modes(tmp_path, codec, tuning):
    _requires_pynv()

    out_mp4 = str(tmp_path / f"test_{codec}_{tuning}.mp4")
    enc = FFmpegEncoder()
    assert enc.start_process(
        output_filename=out_mp4,
        frame_width=640,
        frame_height=360,
        fps=30.0,
        control=_base_sdr_control(
            PyNvVideoCodecEncodeToggle=True,
            NvEncCodecSelection=codec,
            NvEncTuningSelection=tuning,
        ),
    )
    assert enc.is_gpu_encoder is True
    for i in range(8):
        frame_gpu = torch.full(
            (3, 360, 640), (i * 25) % 256, dtype=torch.uint8, device="cuda"
        )
        assert enc.write_frame(frame_gpu) is True
    enc.close_process()

    assert os.path.isfile(out_mp4)
    cap = open_video_capture(out_mp4)
    try:
        assert isinstance(cap, NvVideoCapture)
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 8
    finally:
        misc_helpers.release_capture(cap)


def test_handle_pynv_decode_toggle_switches_capture_live():
    import app.ui.widgets.actions.common_actions  # noqa: F401
    from app.ui.widgets.actions.control_actions import handle_pynv_decode_toggle

    reopen_calls = []

    class DummyVP:
        file_type = "video"
        media_path = "clip.mp4"
        processing = False
        is_processing_segments = False
        current_frame_number = 42
        media_capture = SimpleNamespace(is_gpu_backed=True, isOpened=lambda: True)
        _cached_raw_frame_bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        _cached_raw_frame_number = 42
        _seek_cached_frame = (42, np.zeros((10, 10, 3), dtype=np.uint8))

        def _reopen_video_capture(self, frame_idx: int) -> bool:
            reopen_calls.append(frame_idx)
            self.media_capture = SimpleNamespace(
                is_gpu_backed=False, isOpened=lambda: True
            )
            return True

    vp = DummyVP()
    mw = SimpleNamespace(
        control={"PyNvVideoCodecDecodeToggle": True}, video_processor=vp
    )

    handle_pynv_decode_toggle(mw, False)
    assert mw.control["PyNvVideoCodecDecodeToggle"] is False
    assert reopen_calls == [42]
    assert vp._cached_raw_frame_bgr is None
    assert vp._seek_cached_frame is None

    # Calling again when capture already matches requested backend skips redundant reopen (M11)
    handle_pynv_decode_toggle(mw, False)
    assert reopen_calls == [42]
    assert vp._cached_raw_frame_number is None


# ---------------------------------------------------------------------------
# Pipeline integration: SequentialDetector, FrameWorker, VR converters
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_sequential_detector_gpu_downscale_without_cpu_frame():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    captured_inputs = []

    def fake_run_detect(img_tensor, *args, **kwargs):
        captured_inputs.append(tuple(img_tensor.shape))
        bboxes = np.array([[100.0, 50.0, 200.0, 150.0]], dtype=np.float32)
        kpss_5 = np.array(
            [
                [
                    [120.0, 80.0],
                    [180.0, 80.0],
                    [150.0, 100.0],
                    [130.0, 130.0],
                    [170.0, 130.0],
                ]
            ],
            dtype=np.float32,
        )
        return bboxes, kpss_5, np.empty((0, 5, 2), dtype=np.float32)

    fn_worker = SimpleNamespace(
        run_detect=fake_run_detect,
        run_recognize_direct=lambda *a, **k: (np.ones(512, dtype=np.float32), None),
        run_detect_landmark=lambda *a, **k: (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            None,
        ),
        reset_face_tracker=lambda: None,
    )
    main_window = SimpleNamespace(
        models_processor=SimpleNamespace(device=torch.device("cuda")),
        function_worker=fn_worker,
        target_faces={},
        default_parameters=SimpleNamespace(data={}),
    )

    det = SequentialDetector(main_window)
    frame_4k_gpu = torch.zeros((3, 2160, 3840), dtype=torch.uint8, device="cuda")

    bboxes, kpss_5, _, _ = det.run(
        frame_rgb=None,
        local_control_for_worker={
            "DetectorModelSelection": "RetinaFace",
            "LandmarkDetectToggle": False,
            "ShowAllDetectedFacesBBoxToggle": True,
            "ForceSwapToggle": True,
        },
        frame_tensor=frame_4k_gpu,
        frame_number=0,
    )

    assert captured_inputs == [(3, 288, 512)]
    assert bboxes.shape == (1, 4)
    assert abs(float(bboxes[0, 0]) - 750.0) < 1.0
    assert abs(float(bboxes[0, 1]) - 375.0) < 1.0


@pytest.mark.gpu
def test_frame_worker_zero_copy_gpu_tensor_inout():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    main_window = SimpleNamespace(
        models_processor=SimpleNamespace(
            device=torch.device("cuda"), device_type="cuda"
        ),
        video_processor=SimpleNamespace(
            file_type="video",
            recording=True,
            is_processing_segments=False,
            encoder=SimpleNamespace(is_gpu_encoder=True),
        ),
        function_worker=SimpleNamespace(
            set_frame_edits_transforms=lambda *a, **k: None,
        ),
        swapfacesButton=SimpleNamespace(isChecked=lambda: True),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        faceCompareCheckBox=SimpleNamespace(isChecked=lambda: False),
        faceMaskCheckBox=SimpleNamespace(isChecked=lambda: False),
        target_faces={},
        default_parameters=SimpleNamespace(data={}),
    )

    worker = FrameWorker(main_window=main_window, is_single_frame=False)
    worker.standard_processor.process_standard_frame = MagicMock(
        side_effect=lambda t, ctrl, ev: t
    )

    gpu_in = torch.full((3, 720, 1280), 42, dtype=torch.uint8, device="cuda")
    worker.frame = gpu_in
    worker.frame_number = 0
    control = {
        "VR180ModeEnableToggle": False,
        "FrameEnhancerEnableToggle": False,
        "get_cropped_face_kpsTypeSelection": "BILINEAR",
        "original_face_128_384TypeSelection": "BILINEAR",
        "original_face_512TypeSelection": "BILINEAR",
        "UntransformTypeSelection": "BILINEAR",
        "ScalebackFrameTypeSelection": "BILINEAR",
        "expression_faceeditor_t256TypeSelection": "BILINEAR",
        "expression_faceeditor_backTypeSelection": "BILINEAR",
        "block_shiftTypeSelection": "BILINEAR",
        "AntialiasTypeSelection": False,
    }

    out_gpu = worker.process_frame(control, threading.Event(), keep_output_on_gpu=True)
    assert isinstance(out_gpu, torch.Tensor)
    assert out_gpu.is_cuda is True
    assert out_gpu.shape == (3, 720, 1280)

    out_cpu = worker.process_frame(control, threading.Event(), keep_output_on_gpu=False)
    assert isinstance(out_cpu, np.ndarray)
    assert out_cpu.shape == (720, 1280, 3)
    assert out_cpu.dtype == np.uint8


@pytest.mark.gpu
def test_vr_converters_accept_gpu_tensor_directly():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    device = torch.device("cuda")
    eq_gpu = torch.zeros((3, 360, 720), dtype=torch.uint8, device=device)

    e2p = EquirectangularConverter(eq_gpu, device=device)
    assert e2p.height == 360 and e2p.width == 720
    assert e2p.equirect_tensor_cxhxw_rgb_uint8.is_cuda is True

    p2e = PerspectiveConverter(eq_gpu, device=device)
    assert p2e.orig_height == 360 and p2e.orig_width == 720 and p2e.orig_channels == 3


def test_auto_mouth_handles_chw_tensor_frame(monkeypatch):
    """C2 regression: _detect_mouth_action_score must support CHW torch.Tensor frames."""
    from app.processors.mouth_action_detector import MouthActionDetector
    from app.processors.workers.frame_worker_pipeline import PipelineProcessor

    captured_shapes: list[tuple[int, ...]] = []

    class _DummyDetector:
        available = True
        load_error = None

        def score(self, img_chw_np):
            assert isinstance(img_chw_np, np.ndarray)
            assert img_chw_np.dtype == np.uint8
            captured_shapes.append(img_chw_np.shape)
            return 0.75

    monkeypatch.setattr(
        MouthActionDetector, "get", staticmethod(lambda: _DummyDetector())
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frame_chw = torch.full((3, 720, 1280), 123, dtype=torch.uint8, device=dev)
    worker = SimpleNamespace(frame=frame_chw)
    proc = PipelineProcessor.__new__(PipelineProcessor)
    proc.worker = worker
    proc._mouth_action_detector_warned = False

    # Cropped bbox path
    score = proc._detect_mouth_action_score(
        face_bbox=np.array([100.0, 100.0, 300.0, 300.0], dtype=np.float32)
    )
    assert score == pytest.approx(0.75)
    assert captured_shapes[-1][0] == 3 and captured_shapes[-1][1] > 100

    # Full-frame fallback path
    score_full = proc._detect_mouth_action_score(face_bbox=None)
    assert score_full == pytest.approx(0.75)
    assert captured_shapes[-1] == (3, 720, 1280)


def test_portrait_rotation_matches_opencv_orientation_auto(tmp_path):
    """H1 regression: probe_video_rotation_ffprobe + apply_gpu_rotation matches OpenCV."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe required for rotation parity test")
    from app.processors.video_utils.nv_video_codec import probe_video_rotation_ffprobe

    src = str(tmp_path / "rot_src.mp4")
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 32))
    img = np.zeros((32, 64, 3), dtype=np.uint8)
    img[:8, :8] = (0, 0, 255)  # Red block at top-left
    img[:8, -8:] = (0, 255, 0)  # Green block at top-right
    for _ in range(4):
        w.write(img)
    w.release()

    for disp_rot in (-90, 90, 180):
        rot_mp4 = str(tmp_path / f"rot_{disp_rot}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-display_rotation",
                str(disp_rot),
                "-i",
                src,
                "-c",
                "copy",
                rot_mp4,
            ],
            check=True,
        )
        cap = cv2.VideoCapture(rot_mp4)
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        ok, frame_cv = cap.read()
        cap.release()
        assert ok and frame_cv is not None

        cw_angle = probe_video_rotation_ffprobe(rot_mp4)
        tensor_rgb = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)
        rot_bgr = (
            apply_gpu_rotation(tensor_rgb, cw_angle)
            .permute(1, 2, 0)
            .numpy()[:, :, ::-1]
        )
        assert rot_bgr.shape == frame_cv.shape
        # Red and green quadrant centers must match OpenCV's auto-oriented frame
        cv_ry, cv_rx = np.unravel_index(
            np.argmax(frame_cv[:, :, 2]), frame_cv.shape[:2]
        )
        gpu_ry, gpu_rx = np.unravel_index(
            np.argmax(rot_bgr[:, :, 2]), rot_bgr.shape[:2]
        )
        assert abs(int(cv_ry) - int(gpu_ry)) <= 8
        assert abs(int(cv_rx) - int(gpu_rx)) <= 8


def test_nv_video_encoder_passes_gpu_id_to_create_encoder(monkeypatch, tmp_path):
    """M4 regression: NvVideoEncoder.start passes resolved gpu_id to nvc.CreateEncoder."""
    import types

    from app.processors.video_utils import nv_video_codec

    captured_kwargs: dict = {}

    class _FakeEncoder:
        def GetNumBFrames(self):
            return 0

        def GetSequenceParams(self):
            return b""

        def EndEncode(self):
            return []

    def _fake_create_encoder(w, h, fmt, use_cpu, **kwargs):
        captured_kwargs.update(kwargs)
        return _FakeEncoder()

    def _stop_after_create(*args, **kwargs):
        raise RuntimeError("stop-after-create")

    class _FakeStream:
        cuda_stream = 12345

        def __init__(self, device=None):
            self.device = device

    fake_nvc = types.SimpleNamespace(
        CreateEncoder=_fake_create_encoder,
        FFmpegMuxer=_stop_after_create,
        MEDIA_FORMAT=types.SimpleNamespace(MP4=0),
    )
    monkeypatch.setattr(nv_video_codec, "_PYNV_AVAILABLE", True)
    monkeypatch.setattr(nv_video_codec, "_PYNV_MODULE", fake_nvc)
    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)

    out_path = str(tmp_path / "out.mp4")
    enc = nv_video_codec.NvVideoEncoder()
    ok = enc.start(
        output_filename=out_path,
        out_width=64,
        out_height=64,
        fps=30.0,
        control={"PyNvVideoCodecEncodeToggle": True, "NvEncCodecSelection": "h264"},
        ffquality=18,
        gpu_id=2,
    )
    assert ok is False
    assert captured_kwargs.get("gpu_id") == 2


def test_stripped_rgb_to_nv12_matches_bt709_across_strip_boundaries():
    from app.processors.video_utils.nv_video_codec import (
        _downsample_rgb_chroma_left_cosited,
        _rgb_chw_to_nv12_bt709,
        _rgb_chw_to_p010_bt709,
    )

    # Height > 512 (strip boundary) and even -> verifies multi-strip stitching
    h, w = 520, 64
    rgb = torch.randint(0, 256, (3, h, w), dtype=torch.uint8)
    nv12 = torch.empty((h * 3 // 2, w), dtype=torch.uint8)

    with torch.enable_grad():
        _rgb_chw_to_nv12_bt709(rgb, nv12)

    src_f = rgb.float()
    y_ref = (
        (
            16.0
            + (0.2126 * src_f[0] + 0.7152 * src_f[1] + 0.0722 * src_f[2])
            * (219.0 / 255.0)
        )
        .round()
        .clamp(16.0, 235.0)
        .to(torch.uint8)
    )
    assert torch.max(torch.abs(nv12[:h, :].int() - y_ref.int())).item() <= 1

    chroma_rgb = _downsample_rgb_chroma_left_cosited(src_f)
    c_scale = 224.0 / 255.0
    u_ref = (
        (
            128.0
            + (
                -0.114572 * chroma_rgb[0]
                - 0.385428 * chroma_rgb[1]
                + 0.5 * chroma_rgb[2]
            )
            * c_scale
        )
        .round()
        .clamp(16.0, 240.0)
        .to(torch.uint8)
    )
    v_ref = (
        (
            128.0
            + (
                0.5 * chroma_rgb[0]
                - 0.454153 * chroma_rgb[1]
                - 0.045847 * chroma_rgb[2]
            )
            * c_scale
        )
        .round()
        .clamp(16.0, 240.0)
        .to(torch.uint8)
    )
    uv_plane = nv12[h:, :]
    assert torch.max(torch.abs(uv_plane[:, 0::2].int() - u_ref.int())).item() <= 1
    assert torch.max(torch.abs(uv_plane[:, 1::2].int() - v_ref.int())).item() <= 1

    # Verify 10-bit P010 strip conversion produces MSB-aligned BT.709 10-bit values
    p010_dtype = getattr(torch, "uint16", torch.int16)
    p010 = torch.empty((h * 3 // 2, w), dtype=p010_dtype)
    _rgb_chw_to_p010_bt709(rgb, p010)
    y10_actual = p010[:h, :].to(torch.int32) & 0xFFFF
    y10_ref = (
        64.0
        + (0.2126 * src_f[0] + 0.7152 * src_f[1] + 0.0722 * src_f[2]) * (876.0 / 255.0)
    ).round().clamp(64.0, 940.0).to(torch.int32) << 6
    assert torch.max(torch.abs(y10_actual - y10_ref)).item() <= 64
    assert int((y10_actual & 0x3F).max().item()) == 0


def test_nv_video_encoder_prefers_p010_for_hevc_and_falls_back_to_nv12(
    monkeypatch, tmp_path
):
    import types
    from app.processors.video_utils import nv_video_codec

    tried_formats: list[str] = []

    class _FakeEncoder:
        def GetNumBFrames(self):
            return 0

        def GetSequenceParams(self):
            return b""

        def EndEncode(self):
            return []

    def _fake_create_encoder(w, h, fmt, use_cpu, **kwargs):
        tried_formats.append(fmt)
        if fmt == "P010":
            raise RuntimeError("P010 unsupported")
        return _FakeEncoder()

    def _stop_after_create(*args, **kwargs):
        raise RuntimeError("stop-after-create")

    class _FakeStream:
        cuda_stream = 12345

        def __init__(self, device=None):
            self.device = device

    fake_nvc = types.SimpleNamespace(
        CreateEncoder=_fake_create_encoder,
        FFmpegMuxer=_stop_after_create,
        MEDIA_FORMAT=types.SimpleNamespace(MP4=0),
    )
    monkeypatch.setattr(nv_video_codec, "_PYNV_AVAILABLE", True)
    monkeypatch.setattr(nv_video_codec, "_PYNV_MODULE", fake_nvc)
    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)

    enc = nv_video_codec.NvVideoEncoder()
    enc.start(
        output_filename=str(tmp_path / "out_hevc.mp4"),
        out_width=64,
        out_height=64,
        fps=30.0,
        control={"PyNvVideoCodecEncodeToggle": True, "NvEncCodecSelection": "hevc"},
        ffquality=18,
    )
    assert tried_formats == ["P010", "NV12"]


@pytest.mark.parametrize(
    "seconds,fps,expected",
    [
        (None, 24.0, 240),
        (10, 60.0, 600),
        ("bad", 24.0, 240),
        (99, 24.0, 240),
        (1, 23.976, 24),
        (0, 24.0, 24),
        (3, 24.0, 72),
        (3, 60.0, 180),
    ],
)
def test_key_frame_gop(seconds, fps, expected):
    from app.processors.video_utils.nv_video_codec import key_frame_gop

    control = {} if seconds is None else {"KeyFrameIntervalSlider": seconds}
    assert key_frame_gop(control, fps) == expected


def test_nvenc_remux_timeout_minimum_and_large_file_scaling(tmp_path, monkeypatch):
    import os
    from app.processors.video_utils.nv_video_codec import NvVideoEncoder

    small = tmp_path / "small.mp4"
    small.write_bytes(b"\x00" * 1024)
    t_small = NvVideoEncoder._remux_timeout_for_file(str(small))
    assert t_small >= 120

    # Simulated 20 GiB file scales timeout strictly above the minimum floor
    monkeypatch.setattr(os.path, "getsize", lambda _p: 20 * 1024 * 1024 * 1024)
    t_large = NvVideoEncoder._remux_timeout_for_file(str(small))
    assert t_large > t_small


# ---------------------------------------------------------------------------
# PyNvVideoCodec 3.0.0: 10/12-bit uint16 RGBP, List[dict] packets, & fallbacks
# ---------------------------------------------------------------------------


def test_decoded_rgbp_to_uint8_chw_10bit_rounding_and_shapes():
    from app.processors.video_utils.nv_video_codec import _decoded_rgbp_to_uint8_chw

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        # uint8 detaches cleanly via clone
        src_u8 = torch.randint(0, 256, (3, 32, 48), dtype=torch.uint8, device=dev)
        out_u8 = _decoded_rgbp_to_uint8_chw(src_u8)
        assert out_u8.dtype == torch.uint8
        assert out_u8.shape == (3, 32, 48)
        assert out_u8.data_ptr() != src_u8.data_ptr()
        assert torch.equal(out_u8, src_u8)

        # uint16 multi-strip (> 512 rows) converts v << 8 with 0 error and clamps 65535 -> 255
        vals_8 = torch.arange(256, dtype=torch.int32, device=dev)
        vals_16 = (vals_8 << 8).to(torch.uint16)
        grid_16 = vals_16.view(1, 1, 256).expand(3, 520, 256).contiguous()
        out_from_16 = _decoded_rgbp_to_uint8_chw(grid_16)
        assert out_from_16.dtype == torch.uint8
        assert out_from_16.shape == (3, 520, 256)
        expected_8 = vals_8.to(torch.uint8).view(1, 1, 256).expand(3, 520, 256)
        assert torch.equal(out_from_16, expected_8)

        # Rounding and saturation boundary values
        edge_16 = (
            torch.tensor(
                [0, 127, 128, 32762, 65280, 65407, 65408, 65535],
                dtype=torch.uint16,
                device=dev,
            )
            .view(1, 1, 8)
            .expand(3, 2, 8)
            .contiguous()
        )
        out_edge = _decoded_rgbp_to_uint8_chw(edge_16)
        assert out_edge[0, 0].cpu().tolist() == [0, 0, 1, 128, 255, 255, 255, 255]

    # Unsupported dtype and shape raise RuntimeError
    with pytest.raises(RuntimeError, match="Unsupported decoded tensor dtype"):
        _decoded_rgbp_to_uint8_chw(torch.zeros((3, 16, 16), dtype=torch.float32))
    with pytest.raises(RuntimeError, match="Unexpected decoded tensor shape"):
        _decoded_rgbp_to_uint8_chw(torch.zeros((4, 16, 16), dtype=torch.uint8))


def test_nv_video_encoder_mux_packets_v3_list_of_dicts_and_mux_error():
    muxed: list[tuple] = []

    class _FakeMuxer:
        def __init__(self, fail_on_idx: int | None = None):
            self.fail_on_idx = fail_on_idx

        def Mux(self, data, pts, dts, duration, stream_idx, is_key, numb):
            if self.fail_on_idx is not None and numb == self.fail_on_idx:
                return False
            muxed.append((data, pts, dts, duration, stream_idx, is_key, numb))
            return True

    enc = NvVideoEncoder()
    enc._muxer = _FakeMuxer()
    enc._pts_inc = 3000
    enc._num_b_frames = 3
    enc._out_packet_idx = 0

    # Empty list is a no-op
    enc._mux_packets([])
    assert muxed == []

    # PyNvVideoCodec 3.0 List[dict] packets with B-frame reorder timestamps & keyframe types
    enc._mux_packets(
        [
            {"data": b"\x00\x01idr", "timestamp": 0, "picture_type": 3, "stats": {}},
            {"data": b"", "timestamp": 1, "picture_type": 0},  # empty data skipped
            {"data": b"\x00\x01p", "timestamp": 4, "picture_type": 0},
            {"data": b"\x00\x01i", "timestamp": 2, "picture_type": 2},
        ]
    )
    assert len(muxed) == 3
    assert muxed[0] == (b"\x00\x01idr", 0, -9000, 3000, 0, 1, 0)
    assert muxed[1] == (b"\x00\x01p", 12000, -6000, 3000, 0, 0, 1)
    assert muxed[2] == (b"\x00\x01i", 6000, -3000, 3000, 0, 1, 2)

    # Defensive handling of legacy raw bytes
    enc._mux_packets(b"\x00\x01legacy")
    assert len(muxed) == 4
    assert muxed[3][0] == b"\x00\x01legacy"

    # Mux() returning False surfaces RuntimeError
    enc._muxer = _FakeMuxer(fail_on_idx=4)
    with pytest.raises(RuntimeError, match="FFmpegMuxer.Mux returned False"):
        enc._mux_packets([{"data": b"\x00\x01bad", "timestamp": 5, "picture_type": 0}])


def _write_colored_test_mp4(
    path: str, num_frames: int = 12, w: int = 160, h: int = 96
) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    for i in range(num_frames):
        frame = np.full((h, w, 3), (i * 20) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _install_mock_simple_decoder(monkeypatch, decoder_cls):
    import contextlib
    import types
    from app.processors.utils import platform_support
    from app.processors.video_utils import nv_video_codec

    class _FakeStream:
        cuda_stream = 98765

        def __init__(self, device=None):
            self.device = device

        def synchronize(self):
            pass

    fake_nvc = types.SimpleNamespace(
        SimpleDecoder=decoder_cls,
        OutputColorType=types.SimpleNamespace(RGBP=2),
    )
    monkeypatch.setattr(nv_video_codec, "_PYNV_AVAILABLE", True)
    monkeypatch.setattr(nv_video_codec, "_PYNV_MODULE", fake_nvc)
    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)
    monkeypatch.setattr(
        nv_video_codec,
        "probe_video_info_ffprobe",
        lambda _p: nv_video_codec.VideoProbeInfo(
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            codec_name="h264",
            width=160,
            height=96,
            rotation=0,
            has_video=True,
            probed=True,
        ),
    )
    monkeypatch.setattr(nv_video_codec, "probe_video_rotation_ffprobe", lambda _p: 0)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch, "from_dlpack", lambda x: x)
    monkeypatch.setattr(
        platform_support, "blocking_stream_sync", lambda stream=None: None
    )


def test_nv_video_capture_midstream_read_error_falls_back_to_opencv(
    tmp_path, monkeypatch
):
    src_mp4 = str(tmp_path / "midstream_fail.mp4")
    _write_colored_test_mp4(src_mp4, num_frames=12)

    class _FailingMidstreamDecoder:
        def __init__(self, path, **kwargs):
            self.pos = 0

        def get_stream_metadata(self):
            return SimpleNamespace(
                width=160,
                height=96,
                num_frames=12,
                average_fps=25.0,
                bitrate=0,
                codec_name="h264",
            )

        def seek_to_index(self, idx):
            self.pos = int(idx)

        def get_batch_frames(self, n):
            if self.pos >= 2:
                raise RuntimeError("simulated NVDEC decode error at frame 2")
            t = torch.full((3, 96, 160), (self.pos * 20) % 256, dtype=torch.uint8)
            self.pos += 1
            return [t]

    _install_mock_simple_decoder(monkeypatch, _FailingMidstreamDecoder)

    # 1. Verify read_frame_gpu transitions seamlessly from GPU tensor to OpenCV ndarray at frame 2
    cap = open_video_capture(src_mp4, prefer_gpu=True)
    try:
        assert isinstance(cap, NvVideoCapture)
        assert cap.is_gpu_backed is True

        ok0, f0 = misc_helpers.read_frame_gpu(cap)
        assert ok0 is True and isinstance(f0, torch.Tensor)
        ok1, f1 = misc_helpers.read_frame_gpu(cap)
        assert ok1 is True and isinstance(f1, torch.Tensor)

        # Frame 2 fails on NVDEC -> transparent OpenCV fallback returns CPU BGR frame 2
        ok2, f2 = misc_helpers.read_frame_gpu(cap)
        assert ok2 is True and isinstance(f2, np.ndarray)
        assert f2.shape == (96, 160, 3)
        assert cap.is_gpu_backed is False
        assert cap.isOpened() is True
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 160
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 96

        # Subsequent reads and seeks continue working via OpenCV
        assert misc_helpers.seek_frame(cap, 5) is True
        ok5, f5 = misc_helpers.read_frame(cap)
        assert ok5 is True and isinstance(f5, np.ndarray)
        assert f5.shape == (96, 160, 3)
    finally:
        misc_helpers.release_capture(cap)
        assert cap.isOpened() is False

    # 2. Verify misc_helpers.read_frame also retries seamlessly on mid-stream fallback
    cap2 = open_video_capture(src_mp4, prefer_gpu=True)
    try:
        assert cap2.is_gpu_backed is True
        for _ in range(3):
            ok, frame_bgr = misc_helpers.read_frame(cap2)
            assert ok is True and isinstance(frame_bgr, np.ndarray)
            assert frame_bgr.shape == (96, 160, 3)
        assert cap2.is_gpu_backed is False
    finally:
        misc_helpers.release_capture(cap2)


def test_nv_video_capture_gives_the_time_of_an_irregular_video(tmp_path, monkeypatch):
    from app.processors.video_utils import nv_video_codec

    src_mp4 = str(tmp_path / "irregular.mp4")
    _write_colored_test_mp4(src_mp4, num_frames=12)
    times = [7000, 7500, 9000]  # in 1/15000 s, the first picture is not at 0

    class _Decoder:
        def __init__(self, path, **kwargs):
            self.pos = 0

        def get_stream_metadata(self):
            return SimpleNamespace(
                width=160,
                height=96,
                num_frames=12,
                average_fps=25.0,
                bitrate=0,
                codec_name="h264",
            )

        def seek_to_index(self, idx):
            self.pos = int(idx)

        def get_batch_frames(self, n):
            picture = torch.zeros((3, 96, 160), dtype=torch.uint8)
            picture.timestamp = times[self.pos]
            self.pos += 1
            return [picture]

    demuxer = SimpleNamespace(
        GetTimebaseNum=lambda: 1.0, GetTimebaseDen=lambda: 15000.0
    )
    for known in (True, False):
        _install_mock_simple_decoder(monkeypatch, _Decoder)
        if known:
            nvc = nv_video_codec._PYNV_MODULE
            nvc.CreateDemuxer = lambda filename: demuxer
        cap = NvVideoCapture(src_mp4)
        shown = []
        for _ in times:
            assert cap.read_gpu()[0]
            shown.append(round(cap.get(cv2.CAP_PROP_POS_MSEC), 1))
        assert shown == ([0.0, 33.3, 133.3] if known else [0.0, 0.0, 0.0])
        cap.release()


def test_nv_video_capture_seek_error_falls_back_to_opencv(tmp_path, monkeypatch):
    src_mp4 = str(tmp_path / "seek_fail.mp4")
    _write_colored_test_mp4(src_mp4, num_frames=12)

    class _FailingSeekDecoder:
        def __init__(self, path, **kwargs):
            self.pos = 0

        def get_stream_metadata(self):
            return SimpleNamespace(
                width=160,
                height=96,
                num_frames=12,
                average_fps=25.0,
                bitrate=0,
                codec_name="h264",
            )

        def seek_to_index(self, idx):
            if idx >= 12:
                raise IndexError("past EOF")
            if idx == 6:
                raise RuntimeError("simulated seek failure at frame 6")
            self.pos = int(idx)

        def get_batch_frames(self, n):
            t = torch.full((3, 96, 160), 50, dtype=torch.uint8)
            self.pos += 1
            return [t]

    _install_mock_simple_decoder(monkeypatch, _FailingSeekDecoder)

    cap = open_video_capture(src_mp4, prefer_gpu=True)
    try:
        assert isinstance(cap, NvVideoCapture)
        assert cap.is_gpu_backed is True

        # Seeking past EOF must NOT spuriously trigger OpenCV fallback
        assert misc_helpers.seek_frame(cap, 15) is True
        assert cap.is_gpu_backed is True
        eof_ok, eof_f = misc_helpers.read_frame_gpu(cap)
        assert eof_ok is False and eof_f is None
        assert cap.is_gpu_backed is True

        # Seeking to a valid in-range index that fails in NVDEC activates OpenCV fallback
        assert misc_helpers.seek_frame(cap, 6) is True
        assert cap.is_gpu_backed is False
        ok6, f6 = misc_helpers.read_frame_gpu(cap)
        assert ok6 is True and isinstance(f6, np.ndarray)
        assert f6.shape == (96, 160, 3)
    finally:
        misc_helpers.release_capture(cap)


def test_reopen_video_capture_falls_back_to_opencv_after_gpu_read_failure(
    tmp_path, monkeypatch
):
    from app.processors.video_processor import VideoProcessor

    src_mp4 = str(tmp_path / "reopen_fallback.mp4")
    _write_colored_test_mp4(src_mp4, num_frames=10)

    open_calls: list[bool] = []
    seek_calls: list[tuple[bool, int]] = []

    class _BrokenGpuCap:
        is_gpu_backed = True

        def isOpened(self):
            return True

        def set(self, prop_id, val):
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                seek_calls.append((True, int(val)))
            return True

        def read_gpu(self, rotation=0, target_height=None):
            return False, None

        def release(self):
            pass

    real_cv_open = cv2.VideoCapture

    def _fake_open_video_capture(path, prefer_gpu=True, gpu_id=None):
        open_calls.append(bool(prefer_gpu))
        if prefer_gpu:
            return _BrokenGpuCap()
        cap = real_cv_open(path)
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        return cap

    orig_seek = misc_helpers.seek_frame

    def _spy_seek(cap, frame_num):
        if not getattr(cap, "is_gpu_backed", False):
            seek_calls.append((False, int(frame_num)))
        return orig_seek(cap, frame_num)

    monkeypatch.setattr(misc_helpers, "open_video_capture", _fake_open_video_capture)
    monkeypatch.setattr(misc_helpers, "seek_frame", _spy_seek)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    vp = VideoProcessor.__new__(VideoProcessor)
    vp.media_path = src_mp4
    vp.media_capture = None
    vp.current_frame_number = 0
    vp.next_frame_to_display = 0
    vp.main_window = SimpleNamespace(
        control={"PyNvVideoCodecDecodeToggle": True},
        models_processor=SimpleNamespace(gpu_id=0),
    )

    try:
        assert vp._reopen_video_capture(seek_frame=5) is True
        # Attempt 1 tried GPU, failed test read; Attempt 2 immediately fell back to OpenCV at exact frame 5
        assert open_calls == [True, False]
        assert (False, 5) in seek_calls
        assert getattr(vp.media_capture, "is_gpu_backed", False) is False
        assert vp.current_frame_number == 5
    finally:
        if vp.media_capture is not None:
            misc_helpers.release_capture(vp.media_capture)


@pytest.mark.gpu
def test_mpegts_and_gif_capture_behavior(tmp_path):
    _requires_pynv()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to synthesize MPEG-TS and GIF test clips")

    assert ".ts" in misc_helpers.video_extensions

    ts_path = str(tmp_path / "sample_stream.ts")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:duration=0.4:rate=25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mpegts",
            ts_path,
        ],
        check=True,
    )
    cap_ts = open_video_capture(ts_path, prefer_gpu=True)
    try:
        assert isinstance(cap_ts, NvVideoCapture)
        assert cap_ts.is_gpu_backed is True
        ok, frame_gpu = misc_helpers.read_frame_gpu(cap_ts)
        assert ok is True and isinstance(frame_gpu, torch.Tensor)
        assert frame_gpu.shape == (3, 180, 320)
        assert frame_gpu.dtype == torch.uint8
    finally:
        misc_helpers.release_capture(cap_ts)

    gif_path = str(tmp_path / "anim.gif")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x90:d=0.3:r=10",
            gif_path,
        ],
        check=True,
    )
    cap_gif = open_video_capture(gif_path, prefer_gpu=True)
    try:
        assert isinstance(cap_gif, cv2.VideoCapture)
        assert cap_gif.isOpened() is True
        ok_g, frame_g = misc_helpers.read_frame_gpu(cap_gif)
        assert ok_g is True and isinstance(frame_g, np.ndarray)
    finally:
        misc_helpers.release_capture(cap_gif)


@pytest.mark.gpu
def test_10bit_hevc_and_h264_444_fallback(tmp_path):
    _requires_pynv()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to synthesize 10-bit HEVC and fallback clips")

    # 1. 10-bit HEVC should decode directly on GPU via NvVideoCapture returning uint8 CUDA tensor
    hevc10_mp4 = str(tmp_path / "hevc_10bit.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x8040C0:s=320x180:d=0.3:r=30",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            hevc10_mp4,
        ],
        check=True,
    )
    cap10 = open_video_capture(hevc10_mp4, prefer_gpu=True)
    try:
        assert isinstance(cap10, NvVideoCapture)
        assert cap10.is_gpu_backed is True
        ok, t = misc_helpers.read_frame_gpu(cap10)
        assert ok is True and isinstance(t, torch.Tensor)
        assert t.is_cuda is True
        assert t.dtype == torch.uint8
        assert t.shape == (3, 180, 320)
    finally:
        misc_helpers.release_capture(cap10)

    # 2. Unsupported H.264 4:4:4 and tiny <144px HEVC must fall back cleanly to OpenCV
    for name, size, args in [
        ("h264_444.mp4", "320x180", ["-c:v", "libx264", "-pix_fmt", "yuv444p"]),
        ("tiny_hevc.mp4", "320x64", ["-c:v", "libx265", "-pix_fmt", "yuv420p"]),
    ]:
        clip = str(tmp_path / name)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=green:s={size}:d=0.2:r=25",
                *args,
                clip,
            ],
            check=True,
        )
        cap_fb = open_video_capture(clip, prefer_gpu=True)
        try:
            assert isinstance(cap_fb, cv2.VideoCapture)
            assert cap_fb.isOpened() is True
            ok_fb, frame_fb = misc_helpers.read_frame_gpu(cap_fb)
            assert ok_fb is True and isinstance(frame_fb, np.ndarray)
        finally:
            misc_helpers.release_capture(cap_fb)


def test_nv_video_capture_caches_frame0_and_skips_redundant_seeks(
    tmp_path, monkeypatch
):
    src_mp4 = str(tmp_path / "cached_f0.mp4")
    _write_colored_test_mp4(src_mp4, num_frames=10)

    seek_calls: list[int] = []
    decode_calls: list[int] = []

    class _SpyDecoder:
        def __init__(self, path, **kwargs):
            self.pos = 0

        def get_stream_metadata(self):
            return SimpleNamespace(
                width=160,
                height=96,
                num_frames=10,
                average_fps=25.0,
                bitrate=0,
                codec_name="h264",
            )

        def seek_to_index(self, idx):
            seek_calls.append(int(idx))
            self.pos = int(idx)

        def get_batch_frames(self, n):
            decode_calls.append(self.pos)
            t = torch.full((3, 96, 160), (self.pos * 25) % 256, dtype=torch.uint8)
            self.pos += 1
            return [t]

    _install_mock_simple_decoder(monkeypatch, _SpyDecoder)

    cap = open_video_capture(src_mp4, prefer_gpu=True)
    try:
        assert isinstance(cap, NvVideoCapture)
        # Open decoded frame 0 once and did NOT call seek_to_index(0)
        assert decode_calls == [0]
        assert seek_calls == []

        # Redundant set(0) right after open is a no-op and preserves cached frame 0
        assert misc_helpers.seek_frame(cap, 0) is True
        assert seek_calls == []

        # First read serves cached frame 0 (with resize) without re-decoding
        ok0, f0 = misc_helpers.read_frame_gpu(cap, preview_target_height=48)
        assert ok0 is True and isinstance(f0, torch.Tensor)
        assert f0.shape == (3, 48, 80)
        assert int(f0[0, 0, 0].item()) == 0
        assert decode_calls == [0]
        assert seek_calls == []

        # Frame 1 decodes directly from decoder position 1 with zero seeks
        ok1, f1 = misc_helpers.read_frame_gpu(cap)
        assert ok1 is True and isinstance(f1, torch.Tensor)
        assert int(f1[0, 0, 0].item()) == 25
        assert decode_calls == [0, 1]
        assert seek_calls == []

        # Redundant set(2) when already at pos 2 is skipped
        assert misc_helpers.seek_frame(cap, 2) is True
        assert seek_calls == []
        ok2, f2 = misc_helpers.read_frame_gpu(cap)
        assert ok2 is True and isinstance(f2, torch.Tensor)
        assert int(f2[0, 0, 0].item()) == 50
        assert decode_calls == [0, 1, 2]
        assert seek_calls == []

        # Backward seek to 0 AFTER advancing DOES call seek_to_index(0)
        assert misc_helpers.seek_frame(cap, 0) is True
        assert seek_calls == [0]
        ok0_again, f0_again = misc_helpers.read_frame_gpu(cap)
        assert ok0_again is True and isinstance(f0_again, torch.Tensor)
        assert int(f0_again[0, 0, 0].item()) == 0
    finally:
        misc_helpers.release_capture(cap)


def test_open_video_capture_skips_mkv_webm_flv_and_misnamed_mkv(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe required for container routing tests")

    from app.processors.video_utils import nv_video_codec

    nv_video_codec.reset_video_probe_cache()

    nv_construct_calls: list[str] = []

    def _forbid_nv_capture(media_path, **kwargs):
        nv_construct_calls.append(str(media_path))
        raise AssertionError(
            f"NvVideoCapture should not be constructed for {media_path}"
        )

    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)
    monkeypatch.setattr(nv_video_codec, "NvVideoCapture", _forbid_nv_capture)

    # 1. Standard .mkv, .webm, .flv containers route straight to OpenCV
    for name, ff_args in [
        ("clip.mkv", ["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
        (
            "clip.webm",
            ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"],
        ),
        ("clip.flv", ["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
    ]:
        p = str(tmp_path / name)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x96:d=0.2:r=25",
                *ff_args,
                p,
            ],
            check=True,
        )
        cap = open_video_capture(p, prefer_gpu=True)
        try:
            assert isinstance(cap, cv2.VideoCapture)
            assert cap.isOpened() is True
            ok, frame = misc_helpers.read_frame_gpu(cap)
            assert ok is True and isinstance(frame, np.ndarray)
        finally:
            misc_helpers.release_capture(cap)

    # 2. Misnamed MKV with .mp4 extension is caught by ffprobe container check
    disguised = str(tmp_path / "disguised_mkv.mp4")
    shutil.copyfile(str(tmp_path / "clip.mkv"), disguised)
    cap_d = open_video_capture(disguised, prefer_gpu=True)
    try:
        assert isinstance(cap_d, cv2.VideoCapture)
        assert cap_d.isOpened() is True
        ok_d, frame_d = misc_helpers.read_frame_gpu(cap_d)
        assert ok_d is True and isinstance(frame_d, np.ndarray)
    finally:
        misc_helpers.release_capture(cap_d)

    # 3. Audio-only MP4 is caught by ffprobe before SimpleDecoder touches it (and unlinks cleanly)
    audio_mp4 = str(tmp_path / "audio_only.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.2",
            "-c:a",
            "aac",
            audio_mp4,
        ],
        check=True,
    )
    cap_a = open_video_capture(audio_mp4, prefer_gpu=True)
    try:
        assert isinstance(cap_a, cv2.VideoCapture)
    finally:
        misc_helpers.release_capture(cap_a)
    os.remove(audio_mp4)

    assert nv_construct_calls == []


def test_probe_video_info_ffprobe_reused_without_double_spawn(tmp_path, monkeypatch):
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe required for probe caching test")

    from app.processors.video_utils import nv_video_codec

    nv_video_codec.reset_video_probe_cache()
    src_mp4 = str(tmp_path / "single_probe.mp4")
    _write_colored_test_mp4(src_mp4, num_frames=6)

    class _SimpleMockDecoder:
        def __init__(self, path, **kwargs):
            self.pos = 0

        def get_stream_metadata(self):
            return SimpleNamespace(
                width=160,
                height=96,
                num_frames=6,
                average_fps=25.0,
                bitrate=0,
                codec_name="mpeg4",
            )

        def seek_to_index(self, idx):
            self.pos = int(idx)

        def get_batch_frames(self, n):
            t = torch.full((3, 96, 160), 42, dtype=torch.uint8)
            self.pos += 1
            return [t]

    _install_mock_simple_decoder(monkeypatch, _SimpleMockDecoder)
    # Restore real probe_video_info_ffprobe / probe_video_rotation_ffprobe for this test
    monkeypatch.undo()

    # Re-apply only the decoder/cuda mocks without overriding probe_video_info_ffprobe
    import contextlib
    import types
    from app.processors.utils import platform_support

    class _FakeStream:
        cuda_stream = 11111

        def __init__(self, device=None):
            self.device = device

        def synchronize(self):
            pass

    fake_nvc = types.SimpleNamespace(
        SimpleDecoder=_SimpleMockDecoder,
        OutputColorType=types.SimpleNamespace(RGBP=2),
    )
    monkeypatch.setattr(nv_video_codec, "_PYNV_AVAILABLE", True)
    monkeypatch.setattr(nv_video_codec, "_PYNV_MODULE", fake_nvc)
    monkeypatch.setattr(nv_video_codec, "is_pynv_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch, "from_dlpack", lambda x: x)
    monkeypatch.setattr(
        platform_support, "blocking_stream_sync", lambda stream=None: None
    )

    ffprobe_calls = 0
    real_run = subprocess.run

    def _counting_run(cmd, *args, **kwargs):
        nonlocal ffprobe_calls
        if cmd and str(cmd[0]).lower().endswith("ffprobe"):
            ffprobe_calls += 1
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _counting_run)

    cap = open_video_capture(src_mp4, prefer_gpu=True)
    try:
        assert isinstance(cap, NvVideoCapture)
        assert ffprobe_calls == 1
        # Second open hits cache without spawning ffprobe again
        cap2 = open_video_capture(src_mp4, prefer_gpu=True)
        try:
            assert isinstance(cap2, NvVideoCapture)
            assert ffprobe_calls == 1
        finally:
            misc_helpers.release_capture(cap2)
    finally:
        misc_helpers.release_capture(cap)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="needs ffmpeg and ffprobe",
)
@pytest.mark.parametrize(
    "size, written, tag, corrected",
    [
        ("1280x720", "bt709", "bt709", True),
        ("1280x720", "bt709", None, True),  # no tag: HD size, HD colors
        ("640x360", "bt709", "bt709", True),
        ("640x360", "bt601", None, False),
        ("1280x720", "bt601", "smpte170m", False),
    ],
)
def test_opencv_reads_the_right_colors(
    tmp_path, monkeypatch, size, written, tag, corrected
):
    monkeypatch.setattr(nv_video_codec, "_correct_colors", lambda: True)
    path = str(tmp_path / "color.mp4")
    red, green, blue = 200, 60, 90
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    color = f"0x{red:02x}{green:02x}{blue:02x}"
    command += [f"color={color}:s={size}:r=25:d=0.2,format=gbrp"]
    command += ["-vf", f"scale=out_color_matrix={written}:out_range=tv,format=yuv420p"]
    command += ["-c:v", "libx264", "-crf", "1"]
    if tag:
        command += ["-colorspace", tag]
    if tag is None:
        command += ["-bsf:v", "h264_metadata=matrix_coefficients=2"]
    subprocess.run(command + [path], check=True)

    cap = open_video_capture(path, prefer_gpu=False)
    try:
        assert isinstance(cap, HdVideoCapture) is corrected
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok
    # OpenCV rounds by up to 3 levels; the wrong colors are 15 levels off.
    assert np.abs(frame.mean((0, 1)) - (blue, green, red)).max() < 4


@pytest.mark.parametrize("network", [False, True])
def test_the_media_list_never_runs_ffprobe(tmp_path, monkeypatch, network):
    from app.ui.widgets.actions import common_actions

    path = str(tmp_path / "video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (1280, 720))
    for _ in range(4):
        writer.write(np.full((720, 1280, 3), 128, dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(misc_helpers, "is_network_media_path", lambda _: network)
    probe = MagicMock(return_value=VideoProbeInfo())
    monkeypatch.setattr(nv_video_codec, "probe_video_info_ffprobe", probe)

    window = MagicMock()
    window.thumbnail_manager.find_existing_thumbnail.return_value = None
    image = common_actions.extract_frame_as_image(
        window, path, "video", cache_thumbnail=False
    )
    assert image is not None
    probe.assert_not_called()


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
@pytest.mark.parametrize("space", ["bt2020nc", "unknown", ""])
def test_hdr_videos_are_not_read_in_bt709(transfer, space):
    info = VideoProbeInfo(
        pix_fmt="yuv420p10le",
        width=3840,
        height=2160,
        has_video=True,
        color_space=space,
        color_transfer=transfer,
    )
    assert not has_bt709_colors(info)


def test_the_color_option_acts_on_an_open_video(monkeypatch):
    raw = np.full((4, 4, 3), (90, 60, 200), np.uint8)
    cap = HdVideoCapture(SimpleNamespace(read=lambda: (True, raw.copy())))
    for on in (True, False, True):
        monkeypatch.setattr(nv_video_codec, "_correct_colors", lambda on=on: on)
        assert np.array_equal(cap.read()[1], raw) is not on


@pytest.mark.parametrize(
    "control, on",
    [
        ({}, True),
        ({"HdVideoColorsToggle": True}, True),
        ({"HdVideoColorsToggle": False}, False),
    ],
)
def test_the_colors_are_corrected_unless_turned_off(control, on):
    vp = SimpleNamespace(main_window=SimpleNamespace(control=control))
    assert VideoProcessor._correct_colors(vp) is on


def test_the_color_option_forgets_the_frame_already_read():
    vp = SimpleNamespace(
        file_type="video",
        _cached_raw_frame_bgr=object(),
        _cached_raw_frame_number=12,
        _seek_cached_frame=(12, object()),
    )
    control_actions.handle_correct_colors_toggle(
        SimpleNamespace(video_processor=vp), False
    )
    assert vp._cached_raw_frame_bgr is None
    assert vp._cached_raw_frame_number is None
    assert vp._seek_cached_frame is None
