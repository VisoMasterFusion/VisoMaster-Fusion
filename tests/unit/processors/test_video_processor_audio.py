from __future__ import annotations

import queue
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch
import numpy as np
import cv2
import pytest
import torch

from app.processors.video_processor import VideoProcessor
from app.processors.video_utils.media_pipeline import MediaPipeline
from app.processors.video_utils.video_encoding import FFmpegPostProcessor


def test_failed_checkpoint_export_prints_retry_command(monkeypatch, tmp_path, capsys):
    manifest = tmp_path / "recording checkpoint.json"
    output_dir = tmp_path / "output videos"
    failure = RuntimeError("mux failed")
    checkpoint = SimpleNamespace(
        manifest=manifest, finalize=MagicMock(side_effect=failure)
    )
    processor = SimpleNamespace(processing_heartbeat_signal=MagicMock())
    monkeypatch.setattr(
        VideoProcessor, "_run_blocking_off_gui", lambda operation, **_: operation()
    )

    with pytest.raises(RuntimeError) as error:
        VideoProcessor._export_checkpoint(
            processor, checkpoint, output_dir / "output.mp4", 30
        )

    assert error.value is failure
    hint = capsys.readouterr().out
    assert "export_recording_checkpoint.py" in hint
    assert f'"{manifest}" "{output_dir}"' in hint
    assert "output.mp4" not in hint


@pytest.mark.parametrize(
    ("seek_ok", "reported_frame", "expected"),
    [(True, 347, True), (True, 346, False), (False, 347, False)],
)
def test_checkpoint_seek_requires_matching_capture_position(
    seek_ok, reported_frame, expected
):
    capture = SimpleNamespace(set=lambda *_: seek_ok, get=lambda _: reported_frame)
    vp = SimpleNamespace(media_capture=capture)
    assert VideoProcessor._seek_to_checkpoint_frame(vp, 347) is expected


@pytest.mark.parametrize(
    ("container", "origin", "target_fps"),
    [("mp4", 0, 17), ("mp4", 3, 12.5), ("mpegts", 0, 12.5), ("mpegts", 3, 17)],
)
def test_capped_recording_resume_uses_original_sampling_grid(
    tmp_path, origin, target_fps, container
):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required")
    media = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x32:rate=25:duration=5",
            "-c:v",
            "mpeg4" if container == "mp4" else "mpeg2video",
            "-g",
            "50",
            "-bf",
            "2",
            "-f",
            container,
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    capture = MagicMock()
    capture.get.side_effect = {
        cv2.CAP_PROP_FRAME_WIDTH: 32,
        cv2.CAP_PROP_FRAME_HEIGHT: 32,
    }.__getitem__
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.media_capture = capture
    vp.media_path = str(media)
    vp.ffmpeg_input_sp = None

    def read_frames(start_frame, checkpoint_origin=None):
        assert vp._start_recording_ffmpeg_input_stream(
            start_frame,
            target_fps,
            None,
            checkpoint_origin=checkpoint_origin,
        )
        try:
            frames = []
            while True:
                ok, frame = vp._read_frame_from_ffmpeg_input_stream()
                if not ok:
                    return frames
                frames.append(frame)
        finally:
            vp._stop_recording_ffmpeg_input_stream()

    uninterrupted = read_frames(origin)
    if origin == 0:
        assert len(uninterrupted) == (85 if target_fps == 17 else 63)
    np.testing.assert_array_equal(read_frames(origin, origin), uninterrupted)
    for boundary in (7, 53):
        resumed = read_frames(boundary, origin)
        np.testing.assert_array_equal(resumed, uninterrupted[boundary - origin :])


@pytest.mark.parametrize(("source_rate", "fps"), [("60", 30), ("30000/1001", 17)])
def test_fast_capped_resume_matches_uninterrupted_output(tmp_path, source_rate, fps):
    from app.processors.video_utils.recording_checkpoint import RecordingCheckpoint

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required")
    media = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=96x64:rate={source_rate}:duration=10",
            "-c:v",
            "mpeg4",
            "-g",
            "90",
            "-bf",
            "2",
            str(media),
        ],
        check=True,
        capture_output=True,
    )
    workspace = tmp_path / "workspace.json"
    workspace.write_text("{}", encoding="utf-8")
    checkpoint = RecordingCheckpoint.create(
        tmp_path / "recording.json",
        media,
        workspace,
        [(0, 10 * fps - 1)],
        work_directory=tmp_path / "parts",
    )
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.fps = fps
    vp.media_path = str(media)
    vp.media_capture = MagicMock()
    vp.media_capture.get.side_effect = {
        cv2.CAP_PROP_FRAME_WIDTH: 96,
        cv2.CAP_PROP_FRAME_HEIGHT: 64,
    }.__getitem__
    vp.ffmpeg_input_sp = None
    resume_frame = 7 * fps + 3

    def read_tail():
        frames = []
        while True:
            ok, frame = vp._read_frame_from_ffmpeg_input_stream()
            if not ok:
                return frames
            frames.append(frame)

    try:
        assert vp._start_recording_ffmpeg_input_stream(
            0, fps, None, checkpoint_origin=0
        )
        full = read_tail()
        assert len(full) > resume_frame
        for number in range(0, resume_frame, fps):
            checkpoint.remember_fps_frame(number, full[number])
        ok, first = vp._try_fast_capped_resume(checkpoint, resume_frame, None)
        assert ok
        np.testing.assert_array_equal([first, *read_tail()], full[resume_frame:])

        checkpoint.remember_fps_frame(7 * fps, np.zeros_like(first))
        assert vp._try_fast_capped_resume(checkpoint, resume_frame, None) == (
            False,
            None,
        )
        assert vp.ffmpeg_input_sp is None
    finally:
        vp._stop_recording_ffmpeg_input_stream()


@pytest.mark.parametrize(
    ("source_fps", "output_fps", "source_frame", "output_frame", "mapped_back"),
    [(60, 24, 17, 7, 18), (25, 12.5, 1, 1, 2), (30, 30, 37, 37, 37)],
)
def test_frame_space_conversion_uses_rates_and_ffmpeg_half_tick_rounding(
    source_fps,
    output_fps,
    source_frame,
    output_frame,
    mapped_back,
):
    vp = SimpleNamespace(recording_source_fps=source_fps, fps=output_fps)
    assert (
        VideoProcessor.source_to_output_frame(vp, source_frame, ffmpeg_rounding=True)
        == output_frame
    )
    assert VideoProcessor.source_to_output_frame(vp, source_frame) == round(
        source_frame * output_fps / source_fps
    )
    assert VideoProcessor.output_to_source_frame(vp, output_frame) == mapped_back


@pytest.mark.parametrize("encoder_running", [True, False])
@pytest.mark.parametrize("checkpointed", [True, False])
def test_recording_encoder_failure_sets_error_and_stops(encoder_running, checkpointed):
    encoder = MagicMock()
    encoder.is_running.return_value = encoder_running
    encoder.write_frame.return_value = False
    vp = SimpleNamespace(
        encoder=encoder,
        frames_written=3,
        is_processing_segments=not encoder_running,
        current_segment_index=1,
        segment_checkpoint=MagicMock() if checkpointed else None,
        last_displayed_frame=11,
        last_processing_error=None,
        stop_processing=MagicMock(),
    )
    pipe = SimpleNamespace(vp=vp)
    assert MediaPipeline._write_recording_frame(pipe, object(), 12) is not checkpointed
    assert vp.frames_written == 3
    assert encoder.write_frame.call_count == int(encoder_running)
    if checkpointed:
        assert "frame 12" in vp.last_processing_error
        if not encoder_running:
            assert "segment 2" in vp.last_processing_error
        vp.stop_processing.assert_called_once()
    else:
        assert vp.last_processing_error is None
        vp.stop_processing.assert_not_called()


def test_recording_encoder_success_advances_only_after_write():
    encoder = MagicMock()
    encoder.is_running.return_value = True
    encoder.write_frame.return_value = True
    vp = SimpleNamespace(encoder=encoder, frames_written=3)
    pipe = SimpleNamespace(vp=vp)
    frame = object()
    assert MediaPipeline._write_recording_frame(pipe, frame, 12)
    encoder.write_frame.assert_called_once_with(frame)
    assert vp.frames_written == 4
    assert vp.last_displayed_frame == 12


def test_selected_recording_journals_gap_before_encoding():
    checkpoint = MagicMock()
    encoder = MagicMock()
    encoder.is_running.return_value = True
    encoder.write_frame.return_value = True
    calls = MagicMock()
    calls.attach_mock(checkpoint, "checkpoint")
    calls.attach_mock(encoder, "encoder")
    vp = SimpleNamespace(
        encoder=encoder,
        rolling_recording=None,
        segment_checkpoint=checkpoint,
        segments_to_process=[(5, 20)],
        last_displayed_frame=9,
        frames_written=3,
        is_processing_segments=True,
        current_segment_index=0,
    )
    pipe = SimpleNamespace(vp=vp)
    frame = object()

    assert MediaPipeline._write_recording_frame(pipe, frame, 12)

    assert [call[0] for call in calls.mock_calls][:3] == [
        "checkpoint.record_gap",
        "encoder.is_running",
        "encoder.write_frame",
    ]
    checkpoint.record_gap.assert_called_once_with(10, 11)
    encoder.write_frame.assert_called_once_with(frame)
    assert vp.frames_written == 4
    assert vp.last_displayed_frame == 12


class _RunResult:
    def __init__(self, returncode: int = 0, stderr: str = "", stdout: str = ""):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout


class _FakePostProcessor:
    """Stand-in for the FFmpegPostProcessor facade used by VideoProcessor.

    The audio helpers moved out of VideoProcessor into FFmpegPostProcessor, so
    the finalization tests record the calls made against this module-level
    collaborator instead of patching methods onto the processor itself.
    """

    def __init__(self, audio_files=None, concat_output=None):
        self.extract_calls: list[dict] = []
        self.concat_calls: list[dict] = []
        self.audio_files = list(audio_files or [])
        self.concat_output = concat_output

    def extract_audio_segments(
        self,
        *,
        media_path,
        fps,
        segments,
        temp_audio_dir,
        frame_origin=0,
        time_offset_sec=0.0,
    ):
        self.extract_calls.append(
            {
                "media_path": media_path,
                "fps": fps,
                "segments": list(segments),
                "temp_audio_dir": temp_audio_dir,
                "frame_origin": frame_origin,
                "time_offset_sec": time_offset_sec,
            }
        )
        return bool(self.audio_files), list(self.audio_files)

    def concatenate_audio_segments(self, *, audio_files, temp_audio_dir):
        self.concat_calls.append(
            {"audio_files": list(audio_files), "temp_audio_dir": temp_audio_dir}
        )
        return self.concat_output

    @staticmethod
    def write_video_only_output(*, source_video, output_video, **_kwargs):
        return True


def test_clear_single_frame_preview_caches_resets_all_preview_state():
    dummy = SimpleNamespace(
        _last_requested_frame_num=7,
        _cached_raw_frame_media_path="video_a.mp4",
        _cached_raw_frame_number=12,
        _cached_raw_frame_target_height=720,
        _cached_raw_frame_bgr=np.zeros((2, 2, 3), dtype=np.uint8),
        _cached_raw_image_version=("image_a.png", 1, 1, 1),
        _cached_raw_image_target_height=1080,
        _cached_raw_image_bgr=np.ones((2, 2, 3), dtype=np.uint8),
        _seek_cached_frame=(12, np.ones((2, 2, 3), dtype=np.uint8)),
    )

    VideoProcessor._clear_single_frame_preview_caches(dummy)

    assert dummy._last_requested_frame_num is None
    assert dummy._cached_raw_frame_media_path is None
    assert dummy._cached_raw_frame_number is None
    assert dummy._cached_raw_frame_target_height is None
    assert dummy._cached_raw_frame_bgr is None
    assert dummy._cached_raw_image_version is None
    assert dummy._cached_raw_image_target_height is None
    assert dummy._cached_raw_image_bgr is None
    assert dummy._seek_cached_frame is None


def test_process_current_frame_ignores_cached_video_frame_from_other_media(monkeypatch):
    read_calls = []
    displayed_frames = []
    started_workers = []
    fresh_frame_bgr = np.full((2, 3, 3), 77, dtype=np.uint8)

    dummy = SimpleNamespace(
        processing=False,
        is_processing_segments=False,
        main_window=SimpleNamespace(
            control={"DenoiserBaseSeedSlider": 220},
            videoSeekSlider=SimpleNamespace(value=lambda: 0),
            last_seek_read_failed=False,
        ),
        file_type="video",
        media_capture=object(),
        current_frame_number=0,
        next_frame_to_display=0,
        media_path="video_b.mp4",
        media_rotation=0,
        max_frame_number=20,
        _last_requested_frame_num=None,
        _cached_raw_frame_media_path="video_a.mp4",
        _cached_raw_frame_number=0,
        _cached_raw_frame_target_height=None,
        _cached_raw_frame_bgr=np.full((2, 3, 3), 11, dtype=np.uint8),
        _seek_cached_frame=None,
        _get_target_input_height=lambda: None,
        display_current_frame=lambda **kwargs: displayed_frames.append(kwargs),
        start_frame_worker=lambda frame_number, frame, is_single_frame, synchronous, fit_on_complete, debounce=True: (
            started_workers.append(
                (
                    frame_number,
                    frame.copy(),
                    is_single_frame,
                    synchronous,
                    fit_on_complete,
                )
            )
            or "worker"
        ),
    )

    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.seek_frame",
        lambda *_args, **_kwargs: None,
    )

    def fake_read_frame(*_args, **_kwargs):
        read_calls.append(True)
        return True, fresh_frame_bgr.copy()

    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.read_frame", fake_read_frame
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    result = VideoProcessor.process_current_frame(dummy, synchronous=True)

    assert result == "worker"
    assert read_calls == [True]
    assert dummy._cached_raw_frame_media_path == "video_b.mp4"
    assert len(displayed_frames) == 1
    assert np.array_equal(displayed_frames[0]["frame"], fresh_frame_bgr)
    assert len(started_workers) == 1
    assert np.array_equal(started_workers[0][1], fresh_frame_bgr[..., ::-1])


def test_mark_skipped_frame_tracks_reason_counts():
    dummy = SimpleNamespace(
        skipped_frames=set(),
        total_skipped_frames=0,
        manual_dropped_skip_count=0,
        read_error_skip_count=0,
    )

    # Skip bookkeeping now lives on the MediaPipeline, not the VideoProcessor.
    MediaPipeline._mark_skipped_frame(dummy, 10, "manual_drop")
    MediaPipeline._mark_skipped_frame(dummy, 11, "read_error")

    assert dummy.skipped_frames == {10, 11}
    assert dummy.total_skipped_frames == 2
    assert dummy.manual_dropped_skip_count == 1
    assert dummy.read_error_skip_count == 1


def test_identify_frame_segments_without_skips_uses_processing_start_frame():
    dummy = SimpleNamespace(processing_start_frame=100, skipped_frames=set())

    segments = VideoProcessor._identify_frame_segments(dummy, 120)

    assert segments == [(100, 120)]


def test_identify_frame_segments_handles_boundary_and_pre_start_skips():
    dummy = SimpleNamespace(
        processing_start_frame=100,
        skipped_frames={95, 100, 101, 105, 112},
    )

    segments = VideoProcessor._identify_frame_segments(dummy, 112)

    assert segments == [(102, 104), (106, 111)]


def test_extract_audio_segments_always_normalizes_to_containerized_aac(
    tmp_path, monkeypatch
):
    calls: list[list[str]] = []
    validation_results = iter([False, True])

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return _RunResult()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        FFmpegPostProcessor,
        "validate_audio_file",
        staticmethod(lambda _path: next(validation_results)),
    )

    ok, audio_files = FFmpegPostProcessor.extract_audio_segments(
        media_path=str(tmp_path / "input.mkv"),
        fps=30.0,
        segments=[(0, 29)],
        temp_audio_dir=str(tmp_path),
    )

    assert ok is True
    assert len(audio_files) == 1
    assert audio_files[0].endswith(".m4a")

    first_call = calls[0]
    retry_call = calls[1]

    assert first_call[-1].endswith(".m4a")
    assert first_call[first_call.index("-c:a") + 1] == "aac"
    assert first_call[first_call.index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert first_call[first_call.index("-map") + 1] == "0:a:0?"

    assert retry_call[-1].endswith(".m4a")
    assert retry_call[retry_call.index("-c:a") + 1] == "aac"
    assert retry_call[retry_call.index("-af") + 1] == "aresample=async=1:first_pts=0"


def test_extract_audio_segments_returns_failure_after_double_validation_failure(
    tmp_path, monkeypatch
):
    calls: list[list[str]] = []
    removed_paths: list[str] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return _RunResult()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("os.remove", lambda path: removed_paths.append(path))
    monkeypatch.setattr(
        FFmpegPostProcessor, "validate_audio_file", staticmethod(lambda _path: False)
    )

    ok, audio_files = FFmpegPostProcessor.extract_audio_segments(
        media_path=str(tmp_path / "input.mkv"),
        fps=30.0,
        segments=[(0, 29)],
        temp_audio_dir=str(tmp_path),
    )

    assert ok is False
    assert audio_files == []
    assert len(calls) == 2
    assert removed_paths == [str(tmp_path / "audio_segment_0000.m4a")]


def test_concatenate_audio_segments_reencodes_concat_output_to_m4a(
    tmp_path, monkeypatch
):
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return _RunResult()

    audio_files = []
    for name in ("seg_a.m4a", "seg_b.m4a"):
        path = tmp_path / name
        path.write_bytes(b"stub")
        audio_files.append(str(path))

    monkeypatch.setattr("subprocess.run", fake_run)

    output_path = FFmpegPostProcessor.concatenate_audio_segments(
        audio_files=audio_files, temp_audio_dir=str(tmp_path)
    )

    assert output_path == str(tmp_path / "audio_concatenated.m4a")
    assert len(calls) == 1

    concat_call = calls[0]
    manifest_path = Path(tmp_path / "concat_manifest.txt")
    manifest_text = manifest_path.read_text(encoding="utf-8")

    assert "file '" in manifest_text
    assert concat_call[concat_call.index("-c:a") + 1] == "aac"
    assert concat_call[concat_call.index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert concat_call[-1].endswith(".m4a")


def _make_finalize_default_style_recording_dummy(
    tmp_path,
    *,
    active_output_folder="",
    auto_save=False,
    total_skipped_frames=0,
    segments=((10, 29),),
    identify_calls=None,
):
    """Build a VideoProcessor stand-in wired for _finalize_default_style_recording.

    The finalizer now drives an encoder object, the media pipeline and the
    FFmpegPostProcessor facade, so those collaborators have to be present on the
    dummy alongside the timing state.
    """
    temp_file = tmp_path / "temp_output.mp4"
    temp_file.write_bytes(b"temp-video")

    def identify_frame_segments(actual_end_frame, *, start_frame=None):
        if identify_calls is not None:
            identify_calls.append(actual_end_frame)
        return [tuple(segment) for segment in segments]

    dummy = SimpleNamespace(
        # --- threads, queues and the encoder ---
        last_processing_error=None,
        feeder_thread=None,
        detector_thread=None,
        frames_to_display={},
        frame_queue=queue.Queue(),
        media_pipeline=SimpleNamespace(absolute_frames_processed=30),
        join_and_clear_threads=lambda: None,
        gpu_memory_update_timer=SimpleNamespace(stop=lambda: None),
        preroll_timer=SimpleNamespace(stop=lambda: None),
        stop_live_sound=lambda: None,
        _stop_recording_ffmpeg_input_stream=lambda: None,
        media_capture=None,
        recording_sp=None,
        encoder=SimpleNamespace(is_running=lambda: True, close_process=lambda: None),
        _log_hevc_thumbnail_hint_once=lambda: None,
        # --- recording / timing state ---
        recording=True,
        processing=True,
        is_processing_segments=False,
        next_frame_to_display=31,
        max_frame_number=100,
        frames_written=30,
        fps=30.0,
        recording_source_fps=30.0,
        _used_ffmpeg_cap=False,
        output_to_source_frame=lambda frame_number: frame_number,
        play_start_time=0.0,
        play_end_time=0.0,
        total_skipped_frames=total_skipped_frames,
        manual_dropped_skip_count=0,
        read_error_skip_count=0,
        consecutive_read_errors=0,
        stopped_by_error_limit=False,
        triggered_by_job_manager=False,
        processing_start_frame=10,
        last_displayed_frame=29,
        tail_pending_stall_start_sec=0.0,
        tail_force_finalize_due_to_stall=False,
        temp_file=str(temp_file),
        media_path=str(tmp_path / "input.mkv"),
        active_output_folder=active_output_folder,
        start_time=0.0,
        end_time=0.0,
        file_type="image",
        main_window=SimpleNamespace(
            control={
                "OutputMediaFolder": str(tmp_path / "fallback-output"),
                "AutoSaveWorkspaceToggle": auto_save,
                "OpenOutputToggle": False,
                # Toasts need a real QWidget parent, so keep them switched off.
                "EnableMediaToastToggle": False,
            }
        ),
        _probe_video_duration=lambda _path: None,
        _apply_job_timestamp_to_output_name=lambda *args: (None, None),
        _identify_frame_segments=identify_frame_segments,
        _log_processing_summary=lambda *args: None,
        disable_virtualcam=lambda: None,
        processing_stopped_signal=SimpleNamespace(emit=lambda: None),
    )
    dummy._compute_play_end = lambda: VideoProcessor._compute_play_end(dummy)
    dummy._purge_queues_and_buffers = lambda: VideoProcessor._purge_queues_and_buffers(
        dummy
    )
    dummy._auto_save_workspace_for_output = lambda final_file_path: (
        VideoProcessor._auto_save_workspace_for_output(dummy, final_file_path)
    )
    return dummy


def _patch_default_style_finalize_dependencies(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.video_control_actions.reset_media_buttons",
        lambda *args, **kwargs: None,
    )


def test_finalize_marks_missing_video_as_failure(tmp_path, monkeypatch):
    dummy = _make_finalize_default_style_recording_dummy(tmp_path)
    Path(dummy.temp_file).unlink()
    dummy._compute_play_end = lambda: (1.0, 29, 30, None)
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    assert dummy.last_processing_error == "Recording output file is missing or empty."


def test_finalize_reports_unexpected_error(tmp_path, monkeypatch):
    dummy = _make_finalize_default_style_recording_dummy(tmp_path)

    def fail():
        raise RuntimeError("cleanup failed")

    dummy._purge_queues_and_buffers = fail
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    assert (
        dummy.last_processing_error == "Recording finalization failed: cleanup failed"
    )


def test_batch_input_failure_can_be_skipped_before_any_output(monkeypatch):
    from app.processors.video_utils import recovery_bridge

    processor = SimpleNamespace(
        recording=True,
        triggered_by_job_manager=True,
        main_window=SimpleNamespace(),
        recovery_state={"strategy": "resume"},
        last_processing_error="Cannot read first frame",
    )
    end = MagicMock()
    monkeypatch.setattr(recovery_bridge, "end_recording", end)

    assert VideoProcessor._skip_batch_input_failure(processor)
    assert processor.last_recording_incomplete
    end.assert_called_once_with(cancelled=True, incomplete=True)


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_journal_close_releases_recording_state(monkeypatch, cancelled):
    from app.processors.video_utils import recovery_bridge

    processor = SimpleNamespace(
        recovery_state={"strategy": "resume"}, last_processing_error=None
    )
    close = MagicMock(side_effect=OSError("journal write failed"))
    cancel = MagicMock()
    monkeypatch.setattr(recovery_bridge, "end_recording", close)
    monkeypatch.setattr(recovery_bridge, "cancel_recovery", cancel)

    VideoProcessor._close_recording_journal(processor, cancelled=cancelled)

    assert processor.recovery_state is None
    assert "journal write failed" in processor.last_processing_error
    if cancelled:
        cancel.assert_called_once_with(preserve=True)
    else:
        cancel.assert_not_called()


def test_finalize_marks_stalled_recording_as_failed(tmp_path, monkeypatch):
    dummy = _make_finalize_default_style_recording_dummy(tmp_path)
    dummy.tail_force_finalize_due_to_stall = True
    final_output = tmp_path / "final.mp4"
    monkeypatch.setattr("subprocess.run", _successful_segment_mux)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *_args, **_kwargs: str(final_output),
    )
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    assert dummy.last_processing_error == (
        "Recording ended after the processing pipeline stalled."
    )


@pytest.mark.parametrize(
    "failure", ["close", "stall", "before_eof", "no_frames", "mux"]
)
def test_fragmented_tail_fallback(tmp_path, monkeypatch, failure):
    from app.processors.video_utils import recovery_bridge

    dummy = _make_finalize_default_style_recording_dummy(tmp_path)
    dummy.processing_heartbeat_signal = MagicMock()
    output = tmp_path / "final.mp4"
    dummy.recovery_state = {"output": str(output)}
    dummy.media_pipeline.recording_input_eof = failure != "before_eof"
    dummy.tail_force_finalize_due_to_stall = failure == "stall"
    dummy.last_recording_incomplete = False
    rolling = dummy.rolling_recording = MagicMock()
    rolling.completed_frames = 0 if failure == "no_frames" else 30
    rolling.checkpoint.data = {"completed": [{}], "segments": [[0, 29]]}
    if failure != "stall":
        rolling.finish_partial.side_effect = RuntimeError("encoder close failed")
    if failure == "mux":
        rolling.checkpoint.finalize.side_effect = RuntimeError("mux failed")
    close = MagicMock()
    monkeypatch.setattr(recovery_bridge, "end_recording", close)
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    if failure == "before_eof":
        rolling.checkpoint.recover_fragment.assert_not_called()
    else:
        rolling.checkpoint.recover_fragment.assert_called_once_with(
            last_input_frame=100
        )
    if failure in {"close", "stall", "mux"}:
        rolling.checkpoint.finalize.assert_called_once_with(
            tmp_path / "final_incomplete.mp4",
            30.0,
            allow_partial=True,
            progress=dummy.processing_heartbeat_signal.emit,
        )
    else:
        rolling.checkpoint.finalize.assert_not_called()
    if failure in {"close", "stall"}:
        assert dummy.last_recording_incomplete
        close.assert_called_once_with(cancelled=True, incomplete=True, preserve=True)
    elif failure == "before_eof":
        assert not dummy.last_recording_incomplete
        close.assert_called_once_with(cancelled=True, preserve=True)
    else:
        assert not dummy.last_recording_incomplete
        close.assert_called_once_with(cancelled=True, preserve=True)
    rolling.checkpoint.discard_work_files.assert_not_called()


@pytest.mark.parametrize("short_tail", [True, False])
def test_readable_tail_exports_with_correct_status(tmp_path, monkeypatch, short_tail):
    from app.processors.video_utils import recovery_bridge

    dummy = _make_finalize_default_style_recording_dummy(tmp_path)
    dummy.processing_heartbeat_signal = MagicMock()
    output = tmp_path / "final.mp4"
    dummy.recovery_state = {"output": str(output)}
    dummy.media_pipeline.recording_input_eof = short_tail
    dummy.media_pipeline.recording_tail_shortfall = 1 if short_tail else 0
    dummy.stopped_by_error_limit = not short_tail
    dummy.consecutive_read_errors = 0 if short_tail else 3
    dummy.triggered_by_job_manager = True
    dummy.last_recording_incomplete = False
    rolling = dummy.rolling_recording = MagicMock()
    rolling.checkpoint.finalize.return_value = 30
    close = MagicMock()
    monkeypatch.setattr(recovery_bridge, "end_recording", close)
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    rolling.finish_partial.assert_called_once_with(
        video_end=None, keep_tail=not short_tail
    )
    if short_tail:
        rolling.checkpoint.finalize.assert_called_once_with(
            output,
            30.0,
            allow_partial=False,
            progress=dummy.processing_heartbeat_signal.emit,
        )
        rolling.checkpoint.discard_work_files.assert_called_once()
        close.assert_called_once_with(published_frames=30)
    else:
        rolling.checkpoint.finalize.assert_called_once_with(
            tmp_path / "final_incomplete.mp4",
            30.0,
            allow_partial=True,
            progress=dummy.processing_heartbeat_signal.emit,
        )
        rolling.checkpoint.discard_work_files.assert_not_called()
        close.assert_called_once_with(cancelled=True, incomplete=True, preserve=True)
    assert dummy.last_recording_incomplete is not short_tail


@pytest.mark.parametrize("capped", [False, True])
def test_finalize_default_style_recording_uses_rebuilt_audio_when_frames_skipped(
    tmp_path, monkeypatch, capped
):
    rebuilt_audio = tmp_path / "rebuilt_audio.m4a"
    rebuilt_audio.write_bytes(b"temp-audio")
    final_output = tmp_path / "final_output.mp4"

    identify_calls: list[int] = []
    ffmpeg_calls: list[list[str]] = []
    post_processor = _FakePostProcessor(
        audio_files=[str(tmp_path / "seg_0000.m4a"), str(tmp_path / "seg_0001.m4a")],
        concat_output=str(rebuilt_audio),
    )

    dummy = _make_finalize_default_style_recording_dummy(
        tmp_path,
        total_skipped_frames=2,
        segments=((10, 14), (16, 29)),
        identify_calls=identify_calls,
    )
    dummy.manual_dropped_skip_count = 1
    dummy.read_error_skip_count = 1
    if capped:
        dummy._used_ffmpeg_cap = True
        dummy.processing_start_frame = 20
        dummy.recording_source_fps = 60.0
        dummy.play_start_time = 20 / 60
        dummy.source_to_output_frame = lambda frame: frame // 2
        dummy.output_to_source_frame = lambda frame: frame * 2
    temp_file = dummy.temp_file

    def fake_run(args, **kwargs):
        ffmpeg_calls.append(list(args))
        Path(args[-1]).write_bytes(b"muxed-video")
        return _RunResult()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.FFmpegPostProcessor", post_processor
    )
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(final_output),
    )
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    assert identify_calls == [29]
    assert len(post_processor.extract_calls) == 1
    assert post_processor.extract_calls[0]["segments"] == [(10, 14), (16, 29)]
    assert post_processor.extract_calls[0]["fps"] == 30.0
    assert post_processor.extract_calls[0]["frame_origin"] == 10
    assert post_processor.concat_calls

    final_mux_call = ffmpeg_calls[-1]
    assert str(rebuilt_audio) in final_mux_call
    assert temp_file in final_mux_call
    assert "-ss" not in final_mux_call
    assert "-shortest" in final_mux_call
    assert dummy.temp_file == ""


def test_finalize_default_style_recording_uses_active_output_folder_for_output_and_autosave(
    tmp_path, monkeypatch
):
    resolved_output_folder = str(tmp_path / "clustered" / "Embedding A")
    dummy = _make_finalize_default_style_recording_dummy(
        tmp_path,
        active_output_folder=resolved_output_folder,
        auto_save=True,
    )
    ffmpeg_calls: list[list[str]] = []
    output_path_calls: list[dict] = []
    saved_workspaces: list[str] = []

    def fake_run(args, **kwargs):
        ffmpeg_calls.append(list(args))
        Path(args[-1]).write_bytes(b"muxed-video")
        return _RunResult()

    def fake_get_output_file_path(media_path, output_folder, **kwargs):
        output_path_calls.append(
            {
                "media_path": media_path,
                "output_folder": output_folder,
                "kwargs": kwargs,
            }
        )
        return str(Path(output_folder) / "resolved_output.mp4")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        fake_get_output_file_path,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.save_load_actions.save_current_workspace",
        lambda _main_window, json_path: saved_workspaces.append(json_path),
    )
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    assert [call["output_folder"] for call in output_path_calls] == [
        resolved_output_folder,
    ]
    assert Path(ffmpeg_calls[-1][-1]).parent == Path(resolved_output_folder)
    assert (
        Path(resolved_output_folder) / "resolved_output.mp4"
    ).read_bytes() == b"muxed-video"
    assert saved_workspaces == [
        str(Path(resolved_output_folder) / "resolved_output.mp4.json")
    ]


def test_finalize_default_style_recording_falls_back_to_output_media_folder_when_active_output_folder_empty(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_default_style_recording_dummy(
        tmp_path,
        active_output_folder="",
        auto_save=False,
    )
    output_path_calls: list[str] = []

    def fake_run(args, **kwargs):
        Path(args[-1]).write_bytes(b"muxed-video")
        return _RunResult()

    def fake_get_output_file_path(media_path, output_folder, **kwargs):
        output_path_calls.append(output_folder)
        return str(Path(output_folder) / "resolved_output.mp4")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        fake_get_output_file_path,
    )
    _patch_default_style_finalize_dependencies(monkeypatch)

    VideoProcessor._finalize_default_style_recording(dummy)

    assert output_path_calls == [str(tmp_path / "fallback-output")]


def _make_finalize_segment_concatenation_dummy(
    tmp_path,
    *,
    auto_save=False,
    stopped_by_error_limit=False,
):
    segment_dir = tmp_path / "segments"
    segment_dir.mkdir()
    segment_file = segment_dir / "segment_000.mp4"
    segment_file.write_bytes(b"segment-video")
    q = queue.Queue()

    dummy = SimpleNamespace(
        recording_sp=None,
        encoder=SimpleNamespace(is_running=lambda: False, close_process=lambda: None),
        current_segment_index=1,
        last_processing_error=None,
        triggered_by_job_manager=False,
        processing=True,
        is_processing_segments=True,
        recording=False,
        temp_segment_files=[str(segment_file)],
        segment_temp_dir=str(segment_dir),
        segments_to_process=[(10, 20)],
        current_segment_end_frame=20,
        active_output_folder=str(tmp_path / "output"),
        media_path=str(tmp_path / "input.mkv"),
        stopped_by_error_limit=stopped_by_error_limit,
        consecutive_read_errors=1 if stopped_by_error_limit else 0,
        read_error_skip_count=0,
        total_skipped_frames=0,
        frames_to_display={},
        frame_queue=q,
        media_pipeline=SimpleNamespace(absolute_frames_processed=10),
        start_time=0.0,
        end_time=0.0,
        file_type="image",
        main_window=SimpleNamespace(
            control={
                "AutoSaveWorkspaceToggle": auto_save,
                "OpenOutputToggle": False,
                # Toasts need a real QWidget parent, so keep them switched off.
                "EnableMediaToastToggle": False,
            },
            display_messagebox_signal=SimpleNamespace(emit=lambda *args: None),
        ),
        _apply_job_timestamp_to_output_name=lambda *args: (None, None),
        _attempt_segment_video_only_fallback=lambda *args, **kwargs: False,
        _cleanup_temp_dir=lambda: setattr(dummy, "segment_temp_dir", None),
        _format_duration=lambda seconds: f"{seconds:.2f}s",
        _log_processing_summary=lambda *args: None,
        processing_stopped_signal=SimpleNamespace(emit=lambda: None),
    )
    dummy._purge_queues_and_buffers = lambda: VideoProcessor._purge_queues_and_buffers(
        dummy
    )
    dummy._auto_save_workspace_for_output = lambda final_file_path: (
        VideoProcessor._auto_save_workspace_for_output(dummy, final_file_path)
    )
    return dummy


def _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.video_control_actions.reset_media_buttons",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.save_load_actions.save_current_workspace",
        lambda _main_window, json_path: saved_workspaces.append(json_path),
    )


def _successful_segment_mux(args, **_kwargs):
    Path(args[-1]).write_bytes(b"muxed-segments")
    return _RunResult()


def test_manual_segment_stop_cleans_up_when_encoder_close_fails(tmp_path):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path)
    dummy.feeder_thread = None
    dummy.detector_thread = None
    dummy.join_and_clear_threads = MagicMock()
    dummy.stop_processing = MagicMock()
    dummy.encoder.is_running = lambda: True
    dummy.encoder.close_process = MagicMock(side_effect=OSError("encoder close failed"))

    VideoProcessor.finalize_segment_concatenation(dummy)

    dummy.join_and_clear_threads.assert_called_once()
    dummy.stop_processing.assert_called_once()
    assert "encoder close failed" in dummy.last_processing_error


def test_finalize_segment_concatenation_autosaves_after_successful_concat(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=True)
    final_output = tmp_path / "output" / "final_output.mp4"
    saved_workspaces: list[str] = []

    monkeypatch.setattr("subprocess.run", _successful_segment_mux)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(final_output),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == [f"{final_output}.json"]


def test_finalize_segment_concatenation_skips_autosave_when_disabled(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=False)
    saved_workspaces: list[str] = []

    monkeypatch.setattr("subprocess.run", _successful_segment_mux)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(tmp_path / "output" / "final_output.mp4"),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == []


def test_finalize_segment_concatenation_skips_autosave_when_concat_fails(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=True)
    saved_workspaces: list[str] = []

    def fake_run(*args, **kwargs):
        raise RuntimeError("concat failed")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(tmp_path / "output" / "final_output.mp4"),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == []


def test_finalize_segments_rejects_missing_segment_and_emits_stop(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=False)
    dummy.segment_checkpoint = object()
    segment_file = Path(dummy.temp_segment_files[0])
    dummy.temp_segment_files.append(str(segment_file.parent / "missing.mp4"))
    dummy.processing_stopped_signal = MagicMock()
    _patch_segment_finalize_dependencies(monkeypatch, [])
    monkeypatch.setattr(
        "app.processors.video_processor.common_widget_actions.create_and_show_toast_message",
        lambda *_args, **_kwargs: None,
    )

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert "missing or empty" in dummy.last_processing_error
    assert segment_file.read_bytes() == b"segment-video"
    dummy.processing_stopped_signal.emit.assert_called_once()


@pytest.mark.parametrize("journal_failure", [False, True])
def test_finalize_checkpointed_segments_keeps_batch_session(
    tmp_path, monkeypatch, journal_failure
):
    from app.processors.video_utils import recovery_bridge

    dummy = _make_finalize_segment_concatenation_dummy(tmp_path)
    segment = Path(dummy.temp_segment_files[0])
    session = tmp_path / "recovery"
    session.mkdir()
    manifest = session / "session.json"
    manifest.write_text("{}", encoding="utf-8")
    output = tmp_path / "result.mp4"
    dummy.segment_temp_dir = str(session)
    dummy._cleanup_temp_dir = lambda: VideoProcessor._cleanup_temp_dir(dummy)
    dummy.recovery_state = {"output": str(output), "strategy": "resume"}
    dummy.fps = 30.0
    dummy.processing_heartbeat_signal = MagicMock()
    checkpoint = dummy.segment_checkpoint = MagicMock()
    checkpoint.finalize.return_value = 11
    checkpoint.discard_work_files.side_effect = segment.unlink
    close = MagicMock(
        side_effect=OSError("cannot save journal") if journal_failure else None
    )
    monkeypatch.setattr(recovery_bridge, "end_recording", close)
    _patch_segment_finalize_dependencies(monkeypatch, [])

    VideoProcessor.finalize_segment_concatenation(dummy)

    close.assert_called_once_with(published_frames=11)
    assert manifest.is_file()
    assert segment.is_file() is journal_failure


def test_finalize_segments_publishes_valid_video_with_real_ffmpeg(
    tmp_path, monkeypatch
):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=False)
    segment_file = Path(dummy.temp_segment_files[0])
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x32:rate=5",
            "-frames:v",
            "5",
            "-c:v",
            "mpeg4",
            "-y",
            str(segment_file),
        ],
        check=True,
        capture_output=True,
    )
    final_output = tmp_path / "output" / "final_output.mp4"
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *_args, **_kwargs: str(final_output),
    )
    _patch_segment_finalize_dependencies(monkeypatch, [])

    VideoProcessor.finalize_segment_concatenation(dummy)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(final_output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.stdout.strip() == "5"


def test_finalize_segment_concatenation_autosave_uses_incomplete_output_suffix(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(
        tmp_path,
        auto_save=True,
        stopped_by_error_limit=True,
    )
    saved_workspaces: list[str] = []

    monkeypatch.setattr("subprocess.run", _successful_segment_mux)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(tmp_path / "output" / "final_output.mp4"),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == [
        str(tmp_path / "output" / "final_output_incomplete.mp4.json")
    ]
    assert (
        dummy.last_processing_error
        == "Segment recording stopped after video read errors."
    )


def _make_store_frame_pipeline(next_frame: int = 5754, max_size: int = 8):
    import threading

    pipe = MediaPipeline.__new__(MediaPipeline)
    pipe.state_lock = threading.Lock()
    pipe.frames_to_display = {}
    pipe.max_frames_to_display_size = max_size
    pipe._wrap_frame_target = -1
    pipe.segment_jumps = {}
    pipe._pending_display_signals = 0
    pipe.feeder_thread = None
    pipe.detector_thread = None
    pipe.vp = cast(
        Any,
        SimpleNamespace(
            processing=True,
            is_processing_segments=False,
            recording=False,
            file_type="video",
            next_frame_to_display=next_frame,
        ),
    )
    return pipe


def test_legacy_manual_drop_failed_seek_still_reads_available_frames(monkeypatch):
    from app.processors.video_utils import media_pipeline

    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(control={}, dropped_frames={50})
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    vp = pipe.vp
    vp.recording = True
    vp.current_frame_number = 50
    vp.max_frame_number = 53
    vp.ffmpeg_input_sp = None
    vp.media_capture = object()
    vp.media_rotation = 0
    vp._get_target_input_height = lambda: None
    monkeypatch.setattr(media_pipeline.misc_helpers, "seek_frame", lambda *_args: False)
    monkeypatch.setattr(
        media_pipeline.misc_helpers,
        "read_frame_gpu",
        lambda *_a, **_kw: (True, object()),
    )

    pipe._decode_loop()

    assert [item[0] for item in pipe.raw_frame_queue.queue if item is not None] == [
        51,
        52,
        53,
    ]
    assert pipe.skipped_frames == {50}


@pytest.mark.parametrize(
    ("earlier_frame_pending", "later_frame_buffered"),
    [(True, True), (False, True), (False, False)],
)
def test_checkpoint_drains_tail_in_order(
    monkeypatch, earlier_frame_pending, later_frame_buffered
):
    from app.processors.video_utils import media_pipeline

    earlier, later = 41618, 41619
    pipe = _make_store_frame_pipeline(next_frame=earlier)
    pipe.feeder_thread = SimpleNamespace(is_alive=lambda: False)
    pipe.main_window = SimpleNamespace(
        control={},
        markers={},
        models_processor=MagicMock(),
        videoSeekSlider=MagicMock(),
        videoSeekLineEdit=MagicMock(),
    )
    pipe.recording_input_eof = True
    pipe._last_gpu_preview_update_sec = 0.0
    pipe.last_display_schedule_time_sec = 0.0
    pipe.target_delay_sec = 0.005
    pipe.precise_metronome = MagicMock()
    pipe.skipped_frames = set()
    pipe.heartbeat_frame_counter = 0
    pipe._update_playback_fps_display = MagicMock()
    vp = pipe.vp
    vp.recording = True
    vp.max_frame_number = later
    vp.tail_pending_stall_start_sec = 0.0
    vp.tail_force_finalize_due_to_stall = False
    vp._safe_unfinished_tasks = lambda: 0
    vp._used_ffmpeg_cap = False
    vp.send_frame_to_virtualcam = MagicMock()
    vp._finalize_default_style_recording = MagicMock()
    vp.rolling_recording = MagicMock()
    vp.frames_written = 0
    monkeypatch.setattr(
        media_pipeline.common_widget_actions, "get_pixmap_from_frame", MagicMock()
    )
    monkeypatch.setattr(
        media_pipeline.graphics_view_actions, "update_graphics_view", MagicMock()
    )
    monkeypatch.setattr(
        media_pipeline.video_control_actions, "update_video_time_line_edit", MagicMock()
    )

    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    if not later_frame_buffered:
        pipe.display_next_frame()
        vp._finalize_default_style_recording.assert_called_once()
        vp.rolling_recording.write.assert_not_called()
        assert "tail frame 41618" in vp.last_processing_error
        return
    pipe.store_frame_to_display(later, frame, from_signal=False)
    if earlier_frame_pending:
        pipe.mark_frame_signal_queued()
        pipe.display_next_frame()
        vp.rolling_recording.write.assert_not_called()
        pipe.store_frame_to_display(earlier, frame)
        pipe.display_next_frame()
    pipe.display_next_frame()
    assert vp.next_frame_to_display == later + 1

    # A late stale frame must never be written on a subsequent drain tick.
    pipe.store_frame_to_display(earlier, frame, from_signal=False)
    pipe.display_next_frame()
    expected = [earlier, later] if earlier_frame_pending else [later]
    assert [
        call.args[1] for call in vp.rolling_recording.write.call_args_list
    ] == expected
    vp._finalize_default_style_recording.assert_called_once()


@pytest.mark.parametrize(
    ("planned_end", "exit_code", "early_error"),
    [(55, 0, False), (400, 0, True), (55, 1, False)],
)
def test_capped_eof_drains_output_frames(planned_end, exit_code, early_error):
    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(control={}, dropped_frames=set())
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    vp = pipe.vp
    vp.recording = True
    vp.rolling_recording = None
    vp.current_frame_number = 50
    vp.max_frame_number = planned_end
    vp.ffmpeg_input_sp = SimpleNamespace(wait=lambda **_: exit_code)
    vp._get_target_input_height = lambda: None
    vp._read_frame_from_ffmpeg_input_stream = MagicMock(
        side_effect=[(True, object()), (True, object()), (False, None)]
    )

    pipe._decode_loop()

    queued = list(pipe.raw_frame_queue.queue)
    assert [number for number, _frame in queued[:-1]] == [50, 51]
    assert queued[-1] is None
    assert vp.max_frame_number == 51
    assert vp.next_frame_to_display == 50
    assert pipe.skipped_frames == ({52} if early_error else set())


@pytest.mark.parametrize(
    ("planned_end", "exit_code", "clean_eof"),
    [(50, 0, True), (52, 0, True), (53, 0, False), (51, 1, False)],
)
@pytest.mark.parametrize("drop_failed_frame", [False, True])
def test_recoverable_cap_uses_actual_eof(
    planned_end, exit_code, clean_eof, drop_failed_frame
):
    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(
        control={}, dropped_frames={52} if drop_failed_frame else set()
    )
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    pipe.stopped_by_error_limit = False
    vp = pipe.vp
    vp.recording = True
    vp.rolling_recording = object()
    vp.current_frame_number = 50
    vp.max_frame_number = planned_end
    vp.ffmpeg_input_sp = SimpleNamespace(wait=lambda **_: exit_code)
    vp._get_target_input_height = lambda: None
    vp._read_frame_from_ffmpeg_input_stream = MagicMock(
        side_effect=[(True, object()), (True, object()), (False, None)]
    )

    pipe._decode_loop()

    assert [number for number, _ in list(pipe.raw_frame_queue.queue)[:-1]] == [50, 51]
    assert vp.max_frame_number == 51
    assert pipe.recording_input_eof is clean_eof
    assert pipe.stopped_by_error_limit is not clean_eof
    assert pipe.manual_dropped_skip_count == 0


@pytest.mark.parametrize(
    ("source_end", "queued_frames", "skipped"),
    [(133, [100, *range(102, 134)], {101}), (103, [100, 102, 103], {101})],
)
@pytest.mark.parametrize("selected_range", [False, True])
def test_bad_frame_uses_original_recording_end(
    monkeypatch,
    source_end,
    queued_frames,
    skipped,
    selected_range,
):
    from app.processors.video_utils import media_pipeline

    pipe = _make_store_frame_pipeline(next_frame=100)
    pipe.main_window = SimpleNamespace(control={}, dropped_frames=set())
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    vp = pipe.vp
    vp.is_processing_segments = selected_range
    vp.recording = not selected_range
    vp.segment_checkpoint = object() if selected_range else None
    vp.rolling_recording = None if selected_range else object()
    vp.max_frame_number = source_end
    vp.current_segment_index = 0
    vp.current_segment_end_frame = source_end
    vp.current_frame_number = 100
    vp.media_capture = object()
    vp.media_rotation = 0
    vp.ffmpeg_input_sp = None
    vp._get_target_input_height = lambda: None
    monkeypatch.setattr(media_pipeline.misc_helpers, "seek_frame", lambda *_: True)
    monkeypatch.setattr(
        media_pipeline.misc_helpers,
        "read_frame_gpu",
        lambda *_a, **_kw: (
            vp.current_frame_number <= source_end and vp.current_frame_number != 101,
            object(),
        ),
    )

    pipe._decode_loop()

    queued = list(pipe.raw_frame_queue.queue)
    assert queued[-1] is None
    assert [number for number, _frame in queued[:-1]] == queued_frames
    assert pipe.skipped_frames == skipped
    assert pipe.read_error_skip_count == len(skipped)
    assert vp.next_frame_to_display == 100


@pytest.mark.parametrize(
    ("estimated_end", "expected_eof", "last_attempt"),
    [(51, True, 56), (55, False, 56)],
)
def test_uncapped_checkpoint_drains_to_actual_end_with_bounded_retries(
    monkeypatch, estimated_end, expected_eof, last_attempt
):
    from app.processors.video_utils import media_pipeline

    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(control={}, dropped_frames=set())
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    pipe.stopped_by_error_limit = False
    vp = pipe.vp
    vp.recording = True
    vp.rolling_recording = object()
    vp.current_frame_number = 50
    vp.max_frame_number = estimated_end
    vp.media_capture = object()
    vp.media_rotation = 0
    vp.ffmpeg_input_sp = None
    vp._get_target_input_height = lambda: None
    attempts = []

    def read(*_args, **_kwargs):
        attempts.append(vp.current_frame_number)
        return vp.current_frame_number <= 53, object()

    monkeypatch.setattr(media_pipeline.misc_helpers, "seek_frame", lambda *_: True)
    monkeypatch.setattr(media_pipeline.misc_helpers, "read_frame_gpu", read)

    pipe._decode_loop()

    assert attempts == list(range(50, last_attempt + 1))
    assert [number for number, _ in list(pipe.raw_frame_queue.queue)[:-1]] == [
        50,
        51,
        52,
        53,
    ]
    assert vp.max_frame_number == 53
    assert pipe.recording_input_eof is expected_eof
    assert pipe.stopped_by_error_limit is not expected_eof


def test_uncapped_bad_frame_past_estimate_does_not_truncate(monkeypatch):
    from app.processors.video_utils import media_pipeline

    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(control={}, dropped_frames=set())
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    vp = pipe.vp
    vp.recording = True
    vp.rolling_recording = object()
    vp.current_frame_number = vp.max_frame_number = 50
    vp.media_capture = object()
    vp.media_rotation = 0
    vp.ffmpeg_input_sp = None
    vp._get_target_input_height = lambda: None
    monkeypatch.setattr(media_pipeline.misc_helpers, "seek_frame", lambda *_: True)
    monkeypatch.setattr(
        media_pipeline.misc_helpers,
        "read_frame_gpu",
        lambda *_a, **_kw: (vp.current_frame_number in {50, 52, 53}, object()),
    )

    pipe._decode_loop()

    assert [number for number, _ in list(pipe.raw_frame_queue.queue)[:-1]] == [
        50,
        52,
        53,
    ]
    assert pipe.skipped_frames == {51}
    assert vp.max_frame_number == 53
    assert pipe.recording_input_eof is True


@pytest.mark.parametrize(
    ("expected_end", "software_end", "verified", "shortfall", "bad_frame"),
    [
        (54, 53, True, 1, None),
        (55, 55, True, 0, None),
        (83, 53, True, 30, None),
        (84, 53, True, None, None),
        (54, 53, False, None, None),
        (56, 56, True, 0, 54),
    ],
)
def test_uncapped_tail_verification(
    monkeypatch, expected_end, software_end, verified, shortfall, bad_frame
):
    from app.processors.video_utils import media_pipeline

    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(control={}, dropped_frames=set())
    pipe.raw_frame_queue = queue.Queue()
    pipe.skipped_frames = set()
    pipe.stopped_by_error_limit = False
    vp = pipe.vp
    vp.recording = True
    vp.rolling_recording = object()
    vp.current_frame_number = 50
    vp.max_frame_number = expected_end
    vp.media_capture = object()
    vp.media_rotation = 0
    vp.ffmpeg_input_sp = None
    vp._get_target_input_height = lambda: None
    software = object()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    def read(capture, *_args, **_kwargs):
        end = software_end if capture is software else 53
        return (
            vp.current_frame_number <= end and vp.current_frame_number != bad_frame,
            frame,
        )

    verify = MagicMock(return_value=software if verified else None)
    monkeypatch.setattr(pipe, "_open_verified_software_tail", verify)
    monkeypatch.setattr(media_pipeline.misc_helpers, "seek_frame", lambda *_: True)
    monkeypatch.setattr(media_pipeline.misc_helpers, "read_frame", read)
    monkeypatch.setattr(media_pipeline.misc_helpers, "read_frame_gpu", read)
    release = MagicMock()
    monkeypatch.setattr(media_pipeline.misc_helpers, "release_capture", release)

    pipe._decode_loop()

    last = software_end if shortfall is not None else 53
    assert [number for number, _ in list(pipe.raw_frame_queue.queue)[:-1]] == [
        i for i in range(50, last + 1) if i != bad_frame
    ]
    assert pipe.skipped_frames == ({bad_frame} if bad_frame is not None else set())
    assert vp.max_frame_number == last
    assert pipe.recording_input_eof is (shortfall is not None)
    assert pipe.stopped_by_error_limit is (shortfall is None)
    assert pipe.recording_tail_shortfall == (shortfall or 0)
    if expected_end == 84:
        verify.assert_not_called()
    else:
        assert verify.call_count == 1
        assert verify.call_args.args[0] == 54
        assert verify.call_args.args[1] is frame
    if shortfall is not None:
        release.assert_called_once_with(software)


def test_encoder_probe_can_read_past_bad_checkpoint_start(monkeypatch):
    from app.processors import video_processor

    capture = object()
    vp = SimpleNamespace(media_capture=capture, media_rotation=0)
    frame = object()
    seek = MagicMock()
    read = MagicMock(side_effect=[(False, None), (True, frame)])
    monkeypatch.setattr(video_processor.misc_helpers, "seek_frame", seek)
    monkeypatch.setattr(video_processor.misc_helpers, "read_frame", read)

    assert VideoProcessor._probe_readable_recording_frame(vp, 100, 104, None) == (
        True,
        frame,
    )
    assert [call.args for call in seek.call_args_list] == [
        (capture, 101),
        (capture, 102),
    ]


def test_store_frame_to_display_never_evicts_future_frames_past_60_frame_burst():
    """Regression test: a GUI-thread stall (e.g. QMediaPlayer.setSource on video
    switch) can deliver >60 queued future frames in a burst. Future frames >= curr
    must never be evicted as stale, or display_next_frame() freezes forever on the
    evicted frame number (e.g. curr + 60 = 5814)."""
    pipe = _make_store_frame_pipeline(next_frame=5754, max_size=8)

    # Pre-seed an actually stale frame behind the playhead plus a 75-frame burst.
    pipe.frames_to_display[5750] = np.zeros((2, 2, 3), dtype=np.uint8)
    for fn in range(5754, 5829):
        pipe.mark_frame_signal_queued()
        pipe.store_frame_to_display(fn, np.full((2, 2, 3), fn % 255, dtype=np.uint8))

    assert pipe._pending_display_signals == 0
    # Stale frame behind curr was evicted once buffer exceeded soft cap.
    assert 5750 not in pipe.frames_to_display
    # Every future frame — including frame 5814 (curr + 60) — MUST remain buffered.
    for fn in range(5754, 5829):
        assert fn in pipe.frames_to_display


def test_loop_keeps_the_first_frames_once_the_last_one_has_been_shown():
    """The frames of the start arrive between the last frame and the wrap."""
    pipe = _make_store_frame_pipeline(next_frame=1000, max_size=4)
    pipe._wrap_frame_target = 999

    for fn in range(10):
        pipe.store_frame_to_display(fn, np.zeros((2, 2, 3), dtype=np.uint8))

    assert sorted(pipe.frames_to_display) == list(range(10))


def test_looped_segment_keeps_its_first_frames_once_the_last_one_has_been_shown():
    pipe = _make_store_frame_pipeline(next_frame=601, max_size=4)
    pipe._wrap_frame_target = 600
    pipe.segment_jumps = {600: 500}

    for fn in range(500, 510):
        pipe.store_frame_to_display(fn, np.zeros((2, 2, 3), dtype=np.uint8))

    assert sorted(pipe.frames_to_display) == list(range(500, 510))


def test_store_frame_to_display_preserves_future_frames_across_loop_wrap():
    pipe = _make_store_frame_pipeline(next_frame=995, max_size=8)
    pipe._wrap_frame_target = 999
    pipe.frames_to_display[900] = np.zeros((2, 2, 3), dtype=np.uint8)

    # Deliver frames up to wrap_target and 70 frames after wrapping back to 0.
    for fn in list(range(995, 1000)) + list(range(0, 70)):
        pipe.store_frame_to_display(fn, np.zeros((2, 2, 3), dtype=np.uint8))

    assert 900 not in pipe.frames_to_display
    for fn in list(range(995, 1000)) + list(range(0, 70)):
        assert fn in pipe.frames_to_display


def test_pending_audio_seek_ignored_after_stop_or_new_session():
    from PySide6.QtMultimedia import QMediaPlayer

    seek_calls: list[int] = []
    source_calls: list[object] = []

    class _DummyUrl:
        def __init__(self, empty: bool = False):
            self._empty = empty

        def isEmpty(self) -> bool:
            return self._empty

    class _DummyPlayer:
        def __init__(self):
            self._source = _DummyUrl(empty=False)
            self._status = QMediaPlayer.MediaStatus.LoadingMedia
            self._state = QMediaPlayer.PlaybackState.PlayingState
            self.stopped = 0

        def mediaStatus(self):
            return self._status

        def playbackState(self):
            return self._state

        def stop(self):
            self.stopped += 1
            self._state = QMediaPlayer.PlaybackState.StoppedState

        def setPosition(self, ms: int):
            seek_calls.append(ms)

        def source(self):
            return self._source

        def setSource(self, url):
            source_calls.append(url)
            self._source = _DummyUrl(empty=True)

    player = _DummyPlayer()
    pipe = MediaPipeline.__new__(MediaPipeline)
    pipe.media_player = cast(Any, player)
    pipe.vp = cast(Any, SimpleNamespace(processing=True))
    pipe._audio_session_id = 3
    pipe._pending_audio_seek_ms = 95883
    pipe._pending_audio_seek_session = 3

    # Stale session ID must not seek.
    pipe._apply_pending_audio_seek(2)
    assert seek_calls == []

    # While still LoadingMedia, pending seek stays armed instead of being dropped.
    pipe._apply_pending_audio_seek(3)
    assert seek_calls == []
    assert pipe._pending_audio_seek_ms == 95883

    # LoadedMedia alone does not consume the seek before buffering completes.
    player._status = QMediaPlayer.MediaStatus.LoadedMedia
    pipe._on_media_player_status_changed(QMediaPlayer.MediaStatus.LoadedMedia)
    assert seek_calls == []
    assert pipe._pending_audio_seek_ms == 95883

    # Once BufferedMedia is reached while playing, pending seek executes once.
    player._status = QMediaPlayer.MediaStatus.BufferedMedia
    pipe._on_media_player_status_changed(QMediaPlayer.MediaStatus.BufferedMedia)
    assert seek_calls == [95883]
    assert pipe._pending_audio_seek_ms is None

    # Re-arming and stopping invalidates pending seek and increments session ID.
    pipe._pending_audio_seek_ms = 12345
    pipe._pending_audio_seek_session = 3
    pipe.stop_live_sound()
    assert pipe._pending_audio_seek_ms is None
    assert pipe._audio_session_id == 4
    pipe._apply_pending_audio_seek(3)
    assert seek_calls == [95883]

    # Releasing source unloads the loaded media URL.
    pipe.release_live_sound_source()
    assert len(source_calls) == 1
    assert source_calls[0].isEmpty()


# ---------------------------------------------------------------------------
# FFmpegEncoder & FFmpegPostProcessor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["h264", "av1", "hevc"])
def test_sdr_ffmpeg_args_bt709_tv_and_no_rgb(codec):
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    encoder = FFmpegEncoder()
    captured_args: list[str] = []

    def fake_popen(args, **_kwargs):
        captured_args.extend(args)
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 9)),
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
    assert captured_args[captured_args.index("-c:v") + 1] == f"{codec}_nvenc"
    assert captured_args[captured_args.index("-colorspace") + 1] == "bt709"
    assert "rgb" not in captured_args
    assert captured_args[captured_args.index("-color_range") + 1] == "tv"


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
def test_cpu_and_videotoolbox_fallback_when_no_cuda(codec, platform, expected_encoder):
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    encoder = FFmpegEncoder()
    captured_args: list[str] = []

    def fake_popen(args, **_kwargs):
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
    assert captured_args[captured_args.index("-c:v") + 1] == expected_encoder


def test_rocm_skips_nvenc_and_odd_dims_pad(monkeypatch, tmp_path):
    import torch
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    enc = FFmpegEncoder()
    captured_args: list[str] = []

    class _DummyPopen:
        def __init__(self, args, **_kwargs):
            captured_args.extend(args)
            self.stdin = MagicMock()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    monkeypatch.setattr("subprocess.Popen", _DummyPopen)

    ok = enc.start_process(
        output_filename=str(tmp_path / "out.mp4"),
        frame_width=641,
        frame_height=481,
        fps=30.0,
        control={
            "PyNvVideoCodecEncodeToggle": False,
            "FFVideoCodecSelection": "H264",
            "FFQualitySlider": 20,
        },
        gpu_id=1,
    )
    assert ok is True
    assert "nvenc" not in captured_args[captured_args.index("-c:v") + 1]
    assert (
        "pad=ceil(iw/2)*2:ceil(ih/2)*2" in captured_args[captured_args.index("-vf") + 1]
    )


def test_pre_ada_av1_falls_back_to_hevc_and_passes_gpu_id(monkeypatch, tmp_path):
    import torch
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    enc = FFmpegEncoder()
    captured_args: list[str] = []

    class _DummyPopen:
        def __init__(self, args, **_kwargs):
            captured_args.extend(args)
            self.stdin = MagicMock()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _gid=0: (8, 6))
    monkeypatch.setattr("subprocess.Popen", _DummyPopen)

    ok = enc.start_process(
        output_filename=str(tmp_path / "out.mp4"),
        frame_width=640,
        frame_height=480,
        fps=30.0,
        control={
            "PyNvVideoCodecEncodeToggle": False,
            "FFVideoCodecSelection": "AV1",
            "FFQualitySlider": 20,
        },
        gpu_id=2,
    )
    assert ok is True
    assert captured_args[captured_args.index("-c:v") + 1] == "hevc_nvenc"
    assert captured_args[captured_args.index("-gpu") + 1] == "2"


def test_hdr_x265_params_sanitized(monkeypatch, tmp_path):
    import torch
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    enc = FFmpegEncoder()
    captured_args: list[str] = []

    class _DummyPopen:
        def __init__(self, args, **_kwargs):
            captured_args.extend(args)
            self.stdin = MagicMock()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("subprocess.Popen", _DummyPopen)

    ok = enc.start_process(
        output_filename=str(tmp_path / "hdr.mp4"),
        frame_width=640,
        frame_height=480,
        fps=30.0,
        control={
            "PyNvVideoCodecEncodeToggle": False,
            "HDREncodeToggle": True,
            "FFQualitySlider": 20,
        },
    )
    assert ok is True
    x265_val = captured_args[captured_args.index("-x265-params") + 1]
    assert "'" not in x265_val
    assert "t-aq=" not in x265_val
    vf_val = captured_args[captured_args.index("-vf") + 1]
    from app.processors.video_utils.video_encoding import _ffmpeg_has_filter

    if _ffmpeg_has_filter("zscale"):
        assert "zscale=" in vf_val
        assert "min=gbr" in vf_val
        assert "t=smpte2084" in vf_val
        assert "npl=203" in vf_val
    else:
        assert "out_color_matrix=bt2020nc" in vf_val


def test_probe_source_video_metrics_cache_lru_and_mtime_invalidation(
    monkeypatch, tmp_path
):
    import json
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    enc = FFmpegEncoder()
    enc._source_metrics_cache_max = 2
    calls = {"n": 0}

    def _fake_run(_args, **_kwargs):
        calls["n"] += 1
        payload = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "bit_rate": str(1_000_000 * calls["n"]),
                    "avg_frame_rate": "30/1",
                }
            ]
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload))

    monkeypatch.setattr("subprocess.run", _fake_run)

    f1 = tmp_path / "v1.mp4"
    f2 = tmp_path / "v2.mp4"
    f3 = tmp_path / "v3.mp4"
    for f in (f1, f2, f3):
        f.write_bytes(b"0123")

    m1 = enc.probe_source_video_metrics(str(f1))
    assert m1 is not None and calls["n"] == 1
    assert enc.probe_source_video_metrics(str(f1)) == m1
    assert calls["n"] == 1

    f1.write_bytes(b"0123456789")
    m1_new = enc.probe_source_video_metrics(str(f1))
    assert calls["n"] == 2
    assert m1_new["bit_rate"] != m1["bit_rate"]

    enc.probe_source_video_metrics(str(f2))
    enc.probe_source_video_metrics(str(f3))
    assert len(enc._source_metrics_cache) <= 2


def test_concatenate_audio_segments_escapes_single_quotes_and_utf8(tmp_path):
    from app.processors.video_utils.video_encoding import FFmpegPostProcessor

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
# MediaPipeline: marker lookup, dead encoder, tail drain, decode & webcam
# ---------------------------------------------------------------------------


def test_resolve_marker_frame_under_ffmpeg_cap():
    vp = SimpleNamespace(
        _used_ffmpeg_cap=True,
        fps=30.0,
        recording_source_fps=60.0,
        output_to_source_frame=lambda f: f * 2,
    )
    main_window = SimpleNamespace(markers={0: {"p": 1}, 11: {"p": 2}, 50: {"p": 3}})
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = cast(Any, vp)
    mp.main_window = cast(Any, main_window)

    assert mp._resolve_marker_frame(6) == 11
    assert mp._resolve_marker_frame(25) == 50


def test_recovery_marker_uses_original_range_and_capped_grid():
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.main_window = SimpleNamespace(markers={1: {}, 2: {}, 5: {}, 8: {}})
    mp.vp = SimpleNamespace(
        _used_ffmpeg_cap=False,
        fps=30.0,
        recording_source_fps=50.0,
        rolling_recording=SimpleNamespace(
            checkpoint=SimpleNamespace(data={"segments": [[2, 100]]})
        ),
    )

    assert mp._resolve_marker_frame(4) is None
    assert mp._resolve_marker_frame(4, include_preceding=True) == 2
    assert mp._resolve_marker_frame(6, include_preceding=True) == 5
    assert mp._resolve_marker_frame(1, include_preceding=True) is None

    mp.vp._used_ffmpeg_cap = True
    mp._capped_markers = {1: 1, 2: 2, 3: 5, 5: 8}
    mp._capped_marker_frames = list(mp._capped_markers)
    assert mp._resolve_marker_frame(1) is None
    assert mp._resolve_marker_frame(3) == 5
    assert mp._resolve_marker_frame(4) == 5


@pytest.mark.parametrize(
    ("recording", "segments"), [(False, False), (True, False), (False, True)]
)
def test_marker_refreshes_the_widgets_while_recording(monkeypatch, recording, segments):
    """The switches must follow a marker during a recording as in playback."""
    from app.processors.video_utils import media_pipeline

    pipe = _make_store_frame_pipeline(next_frame=50)
    pipe.main_window = SimpleNamespace(
        control={},
        markers={50: {"parameters": {}}},
        models_processor=MagicMock(),
        videoSeekSlider=MagicMock(),
        videoSeekLineEdit=MagicMock(),
    )
    pipe._wrap_frame_target = -1
    pipe._last_gpu_preview_update_sec = 0.0
    pipe.last_display_schedule_time_sec = 0.0
    pipe.target_delay_sec = 0.005
    pipe.precise_metronome = MagicMock()
    pipe.skipped_frames = set()
    pipe.heartbeat_frame_counter = 0
    pipe._update_playback_fps_display = MagicMock()
    vp = pipe.vp
    vp.recording = recording
    vp.is_processing_segments = segments
    vp.current_segment_index = 0
    vp.current_segment_end_frame = 100
    vp.max_frame_number = 100
    vp._used_ffmpeg_cap = False
    vp.send_frame_to_virtualcam = MagicMock()
    vp.rolling_recording = MagicMock()
    vp.rolling_recording.checkpoint.data = {"segments": [(0, 100)]}
    vp.recording_sp = MagicMock()
    vp.frames_written = 0
    monkeypatch.setattr(
        media_pipeline.common_widget_actions, "get_pixmap_from_frame", MagicMock()
    )
    monkeypatch.setattr(
        media_pipeline.graphics_view_actions, "update_graphics_view", MagicMock()
    )
    calls = MagicMock()
    for name in (
        "update_video_time_line_edit",
        "update_parameters_and_control_from_marker",
        "update_widget_values_from_markers",
    ):
        monkeypatch.setattr(
            media_pipeline.video_control_actions, name, getattr(calls, name)
        )

    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    for number in (50, 51):
        pipe.store_frame_to_display(number, frame, from_signal=False)
        pipe.display_next_frame()

    assert vp.next_frame_to_display == 52
    calls.update_parameters_and_control_from_marker.assert_called_once_with(
        pipe.main_window, 50
    )
    calls.update_widget_values_from_markers.assert_called_once_with(
        pipe.main_window, 50
    )


def test_process_next_segment_refreshes_widgets_for_preceding_marker(monkeypatch):
    """Starting a recorded segment after a marker must refresh widgets too."""
    from unittest.mock import call
    from app.processors import video_processor as vp_mod

    vp = vp_mod.VideoProcessor.__new__(vp_mod.VideoProcessor)
    vp.current_segment_index = -1
    vp.segments_to_process = [(50, 100)]
    vp.current_segment_end_frame = None
    vp.media_capture = MagicMock(isOpened=MagicMock(return_value=True))
    vp.media_rotation = 0
    vp.segment_checkpoint = None
    vp.last_processing_error = None
    vp.main_window = SimpleNamespace(markers={10: {"parameters": {}}})
    vp._get_target_input_height = MagicMock(return_value=None)
    vp._skip_batch_input_failure = MagicMock()
    vp.stop_processing = MagicMock()

    calls = MagicMock()
    monkeypatch.setattr(
        vp_mod.video_control_actions,
        "update_parameters_and_control_from_marker",
        calls.update_parameters_and_control_from_marker,
    )
    monkeypatch.setattr(
        vp_mod.video_control_actions,
        "update_widget_values_from_markers",
        calls.update_widget_values_from_markers,
    )
    monkeypatch.setattr(vp_mod.misc_helpers, "seek_frame", MagicMock())
    monkeypatch.setattr(
        vp_mod.misc_helpers, "read_frame", MagicMock(return_value=(False, None))
    )

    vp.process_next_segment(first_in_run=True)

    assert calls.mock_calls == [
        call.update_parameters_and_control_from_marker(vp.main_window, 50),
        call.update_widget_values_from_markers(vp.main_window, 50),
    ]


def test_display_next_frame_aborts_on_dead_encoder():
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
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = cast(Any, vp)
    mp.main_window = cast(
        Any, SimpleNamespace(control={"VideoPlaybackLoopToggle": False}, markers={})
    )
    mp.state_lock = threading.Lock()
    mp._wrap_frame_target = -1
    mp.frames_to_display = {0: np.zeros((16, 16, 3), dtype=np.uint8)}
    mp.skipped_frames = set()
    mp.precise_metronome = MagicMock()
    mp.last_display_schedule_time_sec = 0.0
    mp.target_delay_sec = 0.005
    mp.heartbeat_frame_counter = 0
    mp.absolute_frames_processed = 0
    mp.is_draining_tail = lambda: False  # type: ignore[method-assign]

    mp.display_next_frame()

    assert len(fatal_emitted) == 1
    assert "stopped unexpectedly" in fatal_emitted[0]
    assert vp.frames_written == 0


def _make_tail_pipeline(
    *, recording=True, is_segments=False, pending_tasks=0, pending_signals=0
):
    vp = SimpleNamespace(
        file_type="video",
        processing=True,
        recording=recording,
        is_processing_segments=is_segments,
        is_playing_segments=False,
        next_frame_to_display=10,
        max_frame_number=10,
        current_segment_end_frame=10 if is_segments else None,
        current_segment_index=0,
        tail_pending_stall_start_sec=0.0,
        tail_force_finalize_due_to_stall=False,
        frames_written=0,
        last_displayed_frame=None,
        encoder=MagicMock(is_running=lambda: True),
        processing_heartbeat_signal=MagicMock(),
        send_frame_to_virtualcam=MagicMock(),
        _safe_unfinished_tasks=lambda: pending_tasks,
        _used_ffmpeg_cap=False,
        fps=30.0,
        recording_source_fps=30.0,
        stop_current_segment=MagicMock(),
        _finalize_default_style_recording=MagicMock(),
        stop_processing=MagicMock(),
    )
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = cast(Any, vp)
    mp.main_window = cast(
        Any,
        SimpleNamespace(
            control={"VideoPlaybackLoopToggle": False},
            markers={},
            videoSeekSlider=MagicMock(),
            models_processor=SimpleNamespace(check_deferred_unloads=MagicMock()),
        ),
    )
    mp.state_lock = threading.Lock()
    mp._wrap_frame_target = -1
    mp._pending_display_signals = pending_signals
    mp.segment_jumps = {}
    mp.frames_to_display = {}
    mp.skipped_frames = set()
    mp.precise_metronome = MagicMock()
    mp.last_display_schedule_time_sec = 0.0
    mp.target_delay_sec = 0.005
    mp.heartbeat_frame_counter = 0
    mp.absolute_frames_processed = 0
    mp._update_playback_fps_display = MagicMock()  # type: ignore[method-assign]
    mp.is_draining_tail = lambda: True  # type: ignore[method-assign]
    return mp, vp


def test_tail_drain_finalizes_immediately_and_after_stall_and_rejects_stale_frame():
    import time
    from app.processors.video_utils.media_pipeline import TAIL_PENDING_STALL_TIMEOUT_SEC

    mp, vp = _make_tail_pipeline(recording=True, pending_tasks=0, pending_signals=0)
    mp.display_next_frame()
    vp._finalize_default_style_recording.assert_called_once()

    mp_stall, vp_stall = _make_tail_pipeline(
        recording=True, pending_tasks=2, pending_signals=0
    )
    vp_stall.tail_pending_stall_start_sec = time.perf_counter() - (
        TAIL_PENDING_STALL_TIMEOUT_SEC + 1.0
    )
    mp_stall.display_next_frame()
    assert vp_stall.tail_force_finalize_due_to_stall is True
    vp_stall._finalize_default_style_recording.assert_called_once()

    mp_stale, vp_stale = _make_tail_pipeline(recording=True)
    vp_stale.next_frame_to_display = 10
    mp_stale.store_frame_to_display(
        5, np.zeros((8, 8, 3), dtype=np.uint8), from_signal=False
    )
    assert 5 not in mp_stale.frames_to_display


def test_tail_drain_waits_for_pending_signals_and_advances_next_frame_past_gap(qapp):
    # 1. With _pending_display_signals=1 and frame 10 missing while frame 12 is buffered:
    #    must wait without jumping to 12 or finalizing!
    mp_wait, vp_wait = _make_tail_pipeline(
        recording=False, pending_tasks=0, pending_signals=1
    )
    vp_wait.next_frame_to_display = 10
    vp_wait.max_frame_number = 12
    mp_wait.frames_to_display = {12: np.zeros((8, 8, 3), dtype=np.uint8)}
    mp_wait.display_next_frame()
    assert vp_wait.next_frame_to_display == 10
    assert 12 in mp_wait.frames_to_display
    vp_wait.stop_processing.assert_not_called()

    # 2. Once _pending_display_signals=0 and no unfinished tasks:
    #    jumps to frame 12, displays it, and advances next_frame_to_display to 13!
    mp_wait._pending_display_signals = 0
    vp_wait.display_current_frame_signal = MagicMock()
    with patch(
        "app.processors.video_utils.media_pipeline.graphics_view_actions.update_graphics_view"
    ):
        mp_wait.display_next_frame()
    assert 12 not in mp_wait.frames_to_display
    assert vp_wait.next_frame_to_display == 13


def test_decode_loop_preserves_premarked_segment_start_drop():
    import queue

    vp = SimpleNamespace(
        is_processing_segments=False,
        is_playing_segments=False,
        processing=False,
        _get_target_input_height=lambda: None,
    )
    mp = MediaPipeline.__new__(MediaPipeline)
    mp.vp = cast(Any, vp)
    mp.main_window = cast(Any, SimpleNamespace(control={}))
    mp.skipped_frames = {100}
    mp.total_skipped_frames = 1
    mp.manual_dropped_skip_count = 1
    mp.read_error_skip_count = 0
    mp.consecutive_read_errors = 0
    mp._preserve_skip_counts_on_start = True
    mp.raw_frame_queue = queue.Queue()

    mp._decode_loop()

    assert 100 in mp.skipped_frames
    assert mp.manual_dropped_skip_count == 1
    assert mp.total_skipped_frames == 1
    assert mp._preserve_skip_counts_on_start is False


def test_feed_webcam_emits_fatal_signal_or_clears_processing_after_read_errors():
    import queue

    # 1. With fatal_processing_error_signal present: emits signal and keeps vp.processing=True for teardown
    fatal_msgs: list[str] = []
    vp_sig = SimpleNamespace(
        processing=True,
        max_display_buffer_size=4,
        num_threads=2,
        frame_queue=queue.Queue(maxsize=4),
        media_capture=MagicMock(),
        fatal_processing_error_signal=SimpleNamespace(emit=fatal_msgs.append),
    )
    mp_sig = MediaPipeline.__new__(MediaPipeline)
    mp_sig.vp = cast(Any, vp_sig)
    mp_sig.main_window = cast(Any, SimpleNamespace())
    mp_sig.webcam_frames_to_display = queue.Queue()

    with (
        patch(
            "app.processors.video_utils.media_pipeline.misc_helpers.read_frame",
            return_value=(False, None),
        ),
        patch("app.processors.video_utils.media_pipeline.time.sleep"),
    ):
        mp_sig._feed_webcam()

    assert len(fatal_msgs) == 1
    assert "30 consecutive read errors" in fatal_msgs[0]
    assert vp_sig.processing is True
    assert mp_sig._webcam_consecutive_read_errors == 30

    # 2. Without fatal_processing_error_signal: falls back to setting vp.processing=False
    vp_no_sig = SimpleNamespace(
        processing=True,
        max_display_buffer_size=4,
        num_threads=2,
        frame_queue=queue.Queue(maxsize=4),
        media_capture=MagicMock(),
    )
    mp_no_sig = MediaPipeline.__new__(MediaPipeline)
    mp_no_sig.vp = cast(Any, vp_no_sig)
    mp_no_sig.main_window = cast(Any, SimpleNamespace())
    mp_no_sig.webcam_frames_to_display = queue.Queue()

    with (
        patch(
            "app.processors.video_utils.media_pipeline.misc_helpers.read_frame",
            return_value=(False, None),
        ),
        patch("app.processors.video_utils.media_pipeline.time.sleep"),
    ):
        mp_no_sig._feed_webcam()

    assert vp_no_sig.processing is False
    assert mp_no_sig._webcam_consecutive_read_errors == 30


# ---------------------------------------------------------------------------
# VideoProcessor: duplicate guard, stop_processing, segments & virtualcam
# ---------------------------------------------------------------------------


def test_duplicate_process_video_does_not_clobber_active_recording():
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.processing = True
    vp.recording = True
    vp.is_processing_segments = False
    vp.main_window = cast(Any, SimpleNamespace())

    with patch(
        "app.processors.video_processor.video_control_actions.reset_media_buttons"
    ) as mock_reset:
        vp.process_video()

    assert vp.recording is True
    mock_reset.assert_not_called()


def test_stop_processing_respects_refresh_flag_and_preserves_segment_frames_written():
    import time

    vp = VideoProcessor.__new__(VideoProcessor)
    vp.processing = True
    vp.is_processing_segments = False
    vp.recording = False
    vp.segment_frames_written_total = 50
    vp.file_type = "video"
    vp.media_path = None
    vp.media_capture = None
    vp.media_pipeline = cast(
        Any,
        SimpleNamespace(
            feeder_thread=None,
            detector_thread=None,
            preroll_timer=MagicMock(),
            reset_playback_buffers_state=MagicMock(),
            release_pinned_ring_buffers=MagicMock(),
            absolute_frames_processed=0,
            frames_to_display={},
            webcam_frames_to_display=SimpleNamespace(empty=lambda: True),
            raw_frame_queue=SimpleNamespace(
                mutex=threading.Lock(),
                queue=MagicMock(),
                not_full=MagicMock(),
                all_tasks_done=MagicMock(),
            ),
        ),
    )
    vp.gpu_memory_update_timer = MagicMock()
    vp.sequential_detector = MagicMock()
    vp.worker_pool_manager = cast(
        Any,
        SimpleNamespace(
            frame_queue=SimpleNamespace(
                mutex=threading.Lock(),
                queue=MagicMock(),
                not_full=MagicMock(),
                all_tasks_done=MagicMock(),
            )
        ),
    )
    vp.encoder = cast(Any, SimpleNamespace(is_running=lambda: False))
    vp.stop_live_sound = MagicMock()
    vp._stop_recording_ffmpeg_input_stream = MagicMock()
    vp._cancel_single_frame_preview_state = MagicMock()
    vp._clear_single_frame_preview_caches = MagicMock()
    vp.join_and_clear_threads = MagicMock()
    vp._cleanup_temp_dir = MagicMock()
    vp.disable_virtualcam = MagicMock()
    vp._compute_play_end = MagicMock(return_value=(0.0, 0, 0, None))
    vp._log_processing_summary = MagicMock()
    vp.process_current_frame = MagicMock()
    vp.processing_stopped_signal = MagicMock()
    vp.start_time = time.perf_counter()
    vp.main_window = cast(
        Any,
        SimpleNamespace(
            models_processor=SimpleNamespace(execute_all_deferred_unloads=MagicMock()),
            control={},
        ),
    )

    with (
        patch(
            "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget"
        ),
        patch(
            "app.processors.video_processor.video_control_actions.reset_media_buttons"
        ),
    ):
        vp.stop_processing(refresh_current_frame=False)

    vp.process_current_frame.assert_not_called()
    assert vp.segment_frames_written_total == 50


def test_finalize_segment_concatenation_cleans_up_on_early_return(tmp_path):
    import queue

    released_rings: list[bool] = []
    deferred_execs: list[bool] = []
    seq_resets: list[bool] = []
    emitted: list[bool] = []

    dummy = SimpleNamespace(
        encoder=SimpleNamespace(is_running=lambda: False, close_process=lambda: None),
        current_segment_index=0,
        triggered_by_job_manager=False,
        processing=True,
        is_processing_segments=True,
        recording=True,
        temp_segment_files=[],
        segment_temp_dir=str(tmp_path),
        segments_to_process=[(0, 10)],
        current_segment_end_frame=10,
        active_output_folder=str(tmp_path),
        media_path=None,
        stopped_by_error_limit=False,
        consecutive_read_errors=0,
        read_error_skip_count=0,
        total_skipped_frames=0,
        frames_to_display={},
        frame_queue=queue.Queue(),
        file_type="image",
        worker_pool_manager=SimpleNamespace(worker_threads=[]),
        media_pipeline=SimpleNamespace(
            release_pinned_ring_buffers=lambda: released_rings.append(True),
            reset_playback_buffers_state=lambda: None,
        ),
        sequential_detector=SimpleNamespace(
            reset_state=lambda: seq_resets.append(True)
        ),
        main_window=SimpleNamespace(
            control={"EnableMediaToastToggle": False, "OpenOutputToggle": False},
            models_processor=SimpleNamespace(
                execute_all_deferred_unloads=lambda: deferred_execs.append(True)
            ),
        ),
        _cleanup_temp_dir=lambda: None,
        _purge_queues_and_buffers=lambda: None,
        processing_stopped_signal=SimpleNamespace(emit=lambda: emitted.append(True)),
    )

    with (
        patch(
            "app.processors.video_processor.torch.cuda.is_available",
            return_value=False,
        ),
        patch(
            "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget"
        ),
        patch(
            "app.processors.video_processor.video_control_actions.reset_media_buttons"
        ),
    ):
        VideoProcessor.finalize_segment_concatenation(cast(Any, dummy))

    assert released_rings == [True]
    assert deferred_execs == [True]
    assert seq_resets == [True]
    assert emitted == [True]


def test_virtualcam_send_failure_keeps_error_latch_true():
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.virtcam_lock = threading.RLock()
    vp._virtcam_error_latch = False
    vp.main_window = cast(
        Any, SimpleNamespace(control={"SendVirtCamFramesEnableToggle": True})
    )

    broken_cam = MagicMock()
    broken_cam.height = 16
    broken_cam.width = 16
    broken_cam.send.side_effect = RuntimeError("OBS driver disconnected")
    vp.virtcam = broken_cam

    def fake_disable():
        vp.virtcam = None
        vp._virtcam_error_latch = False

    vp.disable_virtualcam = MagicMock(side_effect=fake_disable)  # type: ignore[method-assign]

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    vp.send_frame_to_virtualcam(frame)

    vp.disable_virtualcam.assert_called_once()
    assert vp._virtcam_error_latch is True


def test_video_processor_total_frames_written_is_cumulative_across_segments():
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.is_processing_segments = True
    vp.frames_written = 50
    vp.segment_frames_written_total = 0
    assert vp.total_frames_written == 50

    vp.segment_frames_written_total += vp.frames_written
    vp.frames_written = 0
    assert vp.total_frames_written == 50

    vp.frames_written = 40
    assert vp.total_frames_written == 90


# ---------------------------------------------------------------------------
# P0 Coverage: video_encoding FPS parsing, adaptive quality & video-only concat
# ---------------------------------------------------------------------------


def test_ffmpeg_encoder_parse_ffprobe_fps_and_adaptive_quality():
    from app.processors.video_utils.video_encoding import FFmpegEncoder

    assert FFmpegEncoder._parse_ffprobe_fps("30000/1001") == pytest.approx(
        30000.0 / 1001.0
    )
    assert FFmpegEncoder._parse_ffprobe_fps("60") == pytest.approx(60.0)
    assert FFmpegEncoder._parse_ffprobe_fps("0/0") is None
    assert FFmpegEncoder._parse_ffprobe_fps("-24") is None
    assert FFmpegEncoder._parse_ffprobe_fps("not_a_number") is None
    assert FFmpegEncoder._parse_ffprobe_fps(None) is None

    enc = FFmpegEncoder()
    # Manual passthrough when toggles disabled or source_metrics missing
    assert enc.get_adaptive_recording_quality({}, 21, 1920, 1080, None) == 21
    auto_ctl = {
        "FFMpegOptionsToggle": True,
        "FFAutoMatchSourceQualityToggle": True,
    }
    assert enc.get_adaptive_recording_quality(auto_ctl, 21, 1920, 1080, None) == 21

    # High-bitrate AV1 source yields better quality (lower CRF) than low-bitrate H.264 source
    high_metrics = {
        "width": 1920.0,
        "height": 1080.0,
        "fps": 30.0,
        "bit_rate": 30_000_000.0,
        "codec_name": "av1",
    }
    low_metrics = {
        "width": 1920.0,
        "height": 1080.0,
        "fps": 30.0,
        "bit_rate": 800_000.0,
        "codec_name": "h264",
    }
    q_high = enc.get_adaptive_recording_quality(
        auto_ctl, 23, 1920, 1080, high_metrics, output_fps=30.0
    )
    q_low = enc.get_adaptive_recording_quality(
        auto_ctl, 23, 1920, 1080, low_metrics, output_fps=30.0
    )
    assert 12 <= q_high < q_low <= 36

    # Upscaling increases target bpppf -> lower or equal CRF than downscaling
    q_up = enc.get_adaptive_recording_quality(
        auto_ctl, 23, 3840, 2160, low_metrics, output_fps=30.0
    )
    q_down = enc.get_adaptive_recording_quality(
        auto_ctl, 23, 960, 540, low_metrics, output_fps=30.0
    )
    assert 12 <= q_up <= q_down <= 36


def test_ffmpeg_postprocessor_concatenate_segments_video_only(monkeypatch):
    import subprocess
    from app.processors.video_utils import video_encoding
    from app.processors.video_utils.video_encoding import FFmpegPostProcessor

    captured: list[list[str]] = []

    def _ok_run(args, **_kwargs):
        captured.append(list(args))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(video_encoding.subprocess, "run", _ok_run)
    assert (
        FFmpegPostProcessor.concatenate_segments_video_only("list.txt", "out.mp4")
        is True
    )
    assert "-an" in captured[0]
    assert "-c:v" in captured[0]
    assert "copy" in captured[0]

    def _fail_run(args, **_kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(video_encoding.subprocess, "run", _fail_run)
    assert (
        FFmpegPostProcessor.concatenate_segments_video_only("list.txt", "out.mp4")
        is False
    )


def test_target_still_reuses_decode_across_sizes_and_refreshes_on_replacement(
    tmp_path, monkeypatch
):
    from app.helpers import miscellaneous

    path = tmp_path / "target.png"
    path.write_bytes(b"first")
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    decode = MagicMock(return_value=frame)
    monkeypatch.setattr(miscellaneous, "read_image_file", decode)
    processor = SimpleNamespace(_cached_raw_image_version=None)

    assert VideoProcessor.read_target_image(processor, path) is frame
    preview = VideoProcessor.read_target_image(processor, path, 32)
    assert preview.shape == (32, 48, 3)
    assert VideoProcessor.read_target_image(processor, path, 32) is preview
    assert VideoProcessor.read_target_image(processor, path, 16).shape == (16, 24, 3)
    decode.assert_called_once_with(path)

    path.write_bytes(b"replacement")
    VideoProcessor.read_target_image(processor, path)
    assert decode.call_count == 2
