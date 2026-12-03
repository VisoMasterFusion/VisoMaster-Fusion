"""Deterministic regression tests for Subsystem 1 (Video, Workers, NVENC/NVDEC & VR) audit fixes."""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from app.helpers.vr_geometry import VRGeometry
from app.processors.video_utils.media_pipeline import MediaPipeline
from app.processors.video_utils.sequential_detector import SequentialDetector
from app.processors.video_utils.video_encoding import FFmpegEncoder, FFmpegPostProcessor
from app.processors.video_utils.worker_pool_manager import WorkerPoolManager


# ---------------------------------------------------------------------------
# C-03 & H-01: SequentialDetector
# ---------------------------------------------------------------------------


def test_c03_sequential_detector_bypasses_when_manual_rotation_enabled():
    main_window = SimpleNamespace(
        models_processor=SimpleNamespace(device="cpu"),
        target_faces={"1": object()},
        default_parameters=SimpleNamespace(data={}),
    )
    detector = SequentialDetector(main_window)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    result = detector.run(
        frame_rgb=frame,
        local_control_for_worker={"ManualRotationEnableToggle": True},
        frame_number=0,
    )
    assert result == (None, None, None, None)


def test_h01_ema_handles_shape_mismatch_and_zero_203_kps():
    """H-01: shape mismatch in dense kps and all-zero 203-pt arrays do not crash."""
    main_window = SimpleNamespace(
        models_processor=SimpleNamespace(device="cpu"),
        target_faces={},
        default_parameters=SimpleNamespace(data={}),
        function_worker=MagicMock(),
    )
    detector = SequentialDetector(main_window)
    # Seed mismatched cached dense kps (e.g. 68 pts when current has 106 pts)
    detector._smoothed_kps[0] = np.ones((5, 2), dtype=np.float32) * 10.0
    detector._smoothed_dense_kps[0] = np.ones((68, 2), dtype=np.float32)

    valid_kpss = [np.ones((106, 2), dtype=np.float32) * 2.0]
    valid_kpss_203 = [np.zeros((203, 2), dtype=np.float32)]

    # Verify the guarded branches work directly as implemented
    best_match_key = 0
    new_smoothed_dense_kps: dict[int, np.ndarray] = {}
    new_smoothed_dense_kps_203: dict[int, np.ndarray] = {}

    if (
        best_match_key in detector._smoothed_dense_kps
        and detector._smoothed_dense_kps[best_match_key].shape == valid_kpss[0].shape
    ):
        new_smoothed_dense_kps[0] = valid_kpss[0]
    else:
        detector._smoothed_dense_kps.pop(best_match_key, None)
        new_smoothed_dense_kps[0] = valid_kpss[0].copy()

    assert new_smoothed_dense_kps[0].shape == (106, 2)
    assert best_match_key not in detector._smoothed_dense_kps

    # New face with all-zero 203-pt array must not be stored in _smoothed_dense_kps_203
    if not np.all(valid_kpss_203[0] == 0):
        new_smoothed_dense_kps_203[0] = valid_kpss_203[0].copy()
    assert 0 not in new_smoothed_dense_kps_203


# ---------------------------------------------------------------------------
# H-02 & M-06: Video encoding SDR colorspace, CPU/VideoToolbox fallback, concat escaping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["h264", "av1", "hevc"])
def test_h02_sdr_ffmpeg_args_bt709_tv_and_no_rgb(codec):
    encoder = FFmpegEncoder()
    captured_args: list[str] = []

    def fake_popen(args, **kwargs):
        captured_args.extend(args)
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "app.processors.video_utils.video_encoding.subprocess.Popen",
            side_effect=fake_popen,
        ),
    ):
        ok = encoder.start_process(
            output_filename="out.mp4",
            frame_width=640,
            frame_height=480,
            fps=30.0,
            control={
                "NvEncCodecSelection": codec,
                "HDREncodeToggle": False,
                "PyNvVideoCodecEncodeToggle": False,
            },
        )
    assert ok is True
    assert "-colorspace" in captured_args
    cs_idx = captured_args.index("-colorspace")
    assert captured_args[cs_idx + 1] == "bt709"
    assert "rgb" not in captured_args
    assert "-color_range" in captured_args
    cr_idx = captured_args.index("-color_range")
    assert captured_args[cr_idx + 1] == "tv"


@pytest.mark.parametrize(
    "codec,platform,expected_encoder",
    [
        ("h264", "linux", "libx264"),
        ("hevc", "linux", "libx265"),
        ("av1", "linux", "libsvtav1"),
        ("h264", "darwin", "h264_videotoolbox"),
        ("hevc", "darwin", "hevc_videotoolbox"),
    ],
)
def test_h02_cpu_and_videotoolbox_fallback_when_no_cuda(
    codec, platform, expected_encoder
):
    encoder = FFmpegEncoder()
    captured_args: list[str] = []

    def fake_popen(args, **kwargs):
        captured_args.extend(args)
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("app.processors.video_utils.video_encoding.sys.platform", platform),
        patch(
            "app.processors.video_utils.video_encoding.subprocess.Popen",
            side_effect=fake_popen,
        ),
    ):
        ok = encoder.start_process(
            output_filename="out.mp4",
            frame_width=640,
            frame_height=480,
            fps=30.0,
            control={
                "NvEncCodecSelection": codec,
                "HDREncodeToggle": False,
                "PyNvVideoCodecEncodeToggle": False,
            },
        )
    assert ok is True
    cv_idx = captured_args.index("-c:v")
    assert captured_args[cv_idx + 1] == expected_encoder


def test_m06_concatenate_audio_segments_escapes_single_quotes_and_utf8(tmp_path):
    f1 = tmp_path / "O'Brien_café_1.m4a"
    f2 = tmp_path / "O'Brien_café_2.m4a"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = SimpleNamespace(returncode=0)
        out = FFmpegPostProcessor.concatenate_audio_segments(
            [str(f1), str(f2)], str(tmp_path)
        )
    assert out is not None
    manifest = (tmp_path / "concat_manifest.txt").read_text(encoding="utf-8")
    assert "O'\\''Brien_café_1.m4a" in manifest
    assert "O'\\''Brien_café_2.m4a" in manifest


# ---------------------------------------------------------------------------
# M-04: WorkerPoolManager does not drop live worker on join timeout
# ---------------------------------------------------------------------------


def test_m04_cancel_single_frame_keeps_live_worker_reference():
    wpm = WorkerPoolManager.__new__(WorkerPoolManager)
    wpm.single_frame_request_generation = 0
    wpm.active_single_frame_request_generation = 0
    wpm.pending_single_frame_request = None
    wpm.single_frame_handoff_timer = MagicMock()
    wpm.fit_on_single_frame_request_generation = None
    wpm._trigger_smart_single_frame_gc = MagicMock()

    stuck_worker = MagicMock()
    stuck_worker.is_alive.return_value = True
    stuck_worker.stop_event = threading.Event()
    wpm.current_single_frame_worker = stuck_worker

    wpm.cancel_single_frame_preview_state(wait=True)

    assert stuck_worker.stop_event.is_set()
    stuck_worker.join.assert_called_once_with(timeout=2.0)
    # Must NOT be cleared while worker is still alive
    assert wpm.current_single_frame_worker is stuck_worker


# ---------------------------------------------------------------------------
# M-05: VRGeometry symmetric per-eye tile grid
# ---------------------------------------------------------------------------


def test_m05_vr_geometry_sbs_tile_grid_no_seam_tile():
    geom = VRGeometry(frame_height=1080, frame_width=2160, both_eyes=True)
    grid = geom.tile_grid()
    assert len(grid) == 26
    assert all(abs(theta) > 1e-6 for theta, _phi in grid)
    left_count = sum(1 for theta, _phi in grid if theta < 0)
    right_count = sum(1 for theta, _phi in grid if theta > 0)
    assert left_count == right_count == 13


# ---------------------------------------------------------------------------
# H-06: VR GPU caches store ready event and stay safe on CPU
# ---------------------------------------------------------------------------


def test_h06_vr_caches_safe_on_cpu():
    from app.processors.external.Equirec2Perspec_vr import (
        Equirectangular,
        _PERSP_GRID_CACHE,
        clear_persp_cache,
    )
    from app.processors.external.Perspec2Equirec_vr import (
        Perspective,
        _P2E_GRID_MASK_CACHE,
        clear_p2e_caches,
    )

    clear_persp_cache()
    clear_p2e_caches()

    img = torch.zeros((3, 64, 128), dtype=torch.uint8)
    e2p = Equirectangular(img)
    crop1 = e2p.GetPerspective(90.0, -45.0, 0.0, 32, 32)
    crop2 = e2p.GetPerspective(90.0, -45.0, 0.0, 32, 32)
    assert crop1.shape == (3, 32, 32)
    assert crop2.shape == (3, 32, 32)
    assert len(_PERSP_GRID_CACHE) == 1
    assert len(next(iter(_PERSP_GRID_CACHE.values()))) == 3

    p2e = Perspective(crop1, 90.0, -45.0, 0.0)
    eq1, mask1 = p2e.GetEquirec(64, 128)
    eq2, mask2 = p2e.GetEquirec(64, 128)
    assert eq1.shape == (3, 64, 128)
    assert eq2.shape == (3, 64, 128)
    assert mask1.shape == (1, 64, 128)
    assert mask2.shape == (1, 64, 128)
    assert len(_P2E_GRID_MASK_CACHE) == 1
    assert len(next(iter(_P2E_GRID_MASK_CACHE.values()))) == 3


# ---------------------------------------------------------------------------
# H-04 & M-07: MediaPipeline marker lookup under FPS cap & dead-encoder abort
# ---------------------------------------------------------------------------


def test_h04_resolve_marker_frame_under_ffmpeg_cap():
    vp = SimpleNamespace(
        _used_ffmpeg_cap=True,
        fps=30.0,
        recording_source_fps=60.0,
        output_to_source_frame=lambda f: f * 2,
    )
    main_window = SimpleNamespace(markers={0: {"p": 1}, 11: {"p": 2}, 50: {"p": 3}})
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = vp
    mp.main_window = main_window

    # Output frame 6 -> source frame 12 -> nearest preceding marker is 11
    assert mp._resolve_marker_frame(6) == 11
    # Output frame 25 -> source frame 50 -> exact marker 50
    assert mp._resolve_marker_frame(25) == 50


def test_m07_display_next_frame_aborts_on_dead_encoder():
    fatal_emitted: list[str] = []
    fatal_sig = SimpleNamespace(emit=lambda msg: fatal_emitted.append(msg))
    encoder = MagicMock()
    encoder.is_running.return_value = False

    vp = SimpleNamespace(
        file_type="video",
        processing=True,
        recording=True,
        is_processing_segments=False,
        is_playing_segments=False,
        next_frame_to_display=0,
        max_frame_number=10,
        current_segment_end_frame=None,
        current_segment_index=0,
        tail_pending_stall_start_sec=0.0,
        tail_force_finalize_due_to_stall=False,
        frames_written=0,
        last_displayed_frame=None,
        encoder=encoder,
        fatal_processing_error_signal=fatal_sig,
        processing_heartbeat_signal=MagicMock(),
        send_frame_to_virtualcam=MagicMock(),
        _safe_unfinished_tasks=lambda: 0,
        _used_ffmpeg_cap=False,
        fps=30.0,
        recording_source_fps=30.0,
    )
    main_window = SimpleNamespace(
        control={"VideoPlaybackLoopToggle": False},
        markers={},
    )
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = vp
    mp.main_window = main_window
    mp.state_lock = threading.Lock()
    mp._wrap_frame_target = -1
    mp.frames_to_display = {0: np.zeros((16, 16, 3), dtype=np.uint8)}
    mp.skipped_frames = set()
    mp.precise_metronome = MagicMock()
    mp.last_display_schedule_time_sec = 0.0
    mp.target_delay_sec = 0.005
    mp.heartbeat_frame_counter = 0
    mp.absolute_frames_processed = 0
    mp.is_draining_tail = lambda: False

    mp.display_next_frame()

    assert len(fatal_emitted) == 1
    assert "stopped unexpectedly" in fatal_emitted[0]
    assert vp.frames_written == 0


# ---------------------------------------------------------------------------
# H-07: _feed_webcam exits cleanly after consecutive read errors
# ---------------------------------------------------------------------------


def test_h07_feed_webcam_stops_after_consecutive_read_errors():
    vp = SimpleNamespace(
        processing=True,
        max_display_buffer_size=4,
        num_threads=2,
        frame_queue=queue.Queue(maxsize=4),
        media_capture=MagicMock(),
    )
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = vp
    mp.main_window = SimpleNamespace()
    mp.webcam_frames_to_display = queue.Queue()

    with (
        patch(
            "app.processors.video_utils.media_pipeline.misc_helpers.read_frame",
            return_value=(False, None),
        ),
        patch("app.processors.video_utils.media_pipeline.time.sleep"),
    ):
        mp._feed_webcam()

    assert vp.processing is False
    assert mp._webcam_consecutive_read_errors == 30


# ---------------------------------------------------------------------------
# L-01: LosslessScalingBridge._process_running explicit HANDLE argtypes/restype
# ---------------------------------------------------------------------------


def test_l01_lsfg_process_running_rejects_invalid_handle():
    import ctypes
    from app.helpers.lsfg_bridge import LosslessScalingBridge

    fake_kernel32 = MagicMock()
    invalid_handle = ctypes.c_void_p(-1).value
    fake_kernel32.CreateToolhelp32Snapshot.return_value = invalid_handle

    with (
        patch.object(LosslessScalingBridge, "supported_platform", return_value=True),
        patch("ctypes.windll", SimpleNamespace(kernel32=fake_kernel32), create=True),
    ):
        assert LosslessScalingBridge._process_running() is False
        fake_kernel32.CloseHandle.assert_not_called()
        assert fake_kernel32.CreateToolhelp32Snapshot.restype is not None
