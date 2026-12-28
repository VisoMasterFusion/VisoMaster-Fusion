"""Tests for the compact source/playback FPS display."""

from __future__ import annotations

import threading
from collections import deque
from types import SimpleNamespace

import pytest

from app.processors.video_utils.media_pipeline import MediaPipeline


class _TextField:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = text


def _pipeline(source_fps: float = 24.0) -> tuple[MediaPipeline, _TextField]:
    field = _TextField()
    pipeline = MediaPipeline.__new__(MediaPipeline)
    pipeline.vp = SimpleNamespace(  # type: ignore[assignment]
        recording_source_fps=source_fps,
        fps=source_fps,
        media_capture=None,
    )
    pipeline.main_window = SimpleNamespace(videoFpsLineEdit=field)  # type: ignore[assignment]
    pipeline._fps_window_start_sec = 0.0
    pipeline._fps_window_frames = 0
    pipeline._display_fps_ema = 0.0
    return pipeline, field


def test_fps_display_starts_with_source_and_zero_playback() -> None:
    pipeline, field = _pipeline(23.976)

    pipeline._reset_playback_fps_display(now_sec=1.0)

    assert field.text == "24/0"


def test_fps_display_reports_rolling_display_throughput() -> None:
    pipeline, field = _pipeline(24.0)
    pipeline._reset_playback_fps_display(now_sec=1.0)

    for frame_number in range(1, 19):
        pipeline._update_playback_fps_display(now_sec=1.0 + frame_number / 18.0)

    assert field.text == "24/18"


def test_fps_display_holds_until_the_measurement_window_closes() -> None:
    pipeline, field = _pipeline(30.0)
    pipeline._reset_playback_fps_display(now_sec=1.0)

    for frame_number in range(1, 16):
        pipeline._update_playback_fps_display(now_sec=1.0 + frame_number / 30.0)

    # 15 frames in 0.5 s is still inside the 0.75 s window, so nothing is
    # published yet and the readout keeps its reset value.
    assert field.text == "30/0"


def test_fps_display_does_not_query_the_live_capture() -> None:
    class CaptureMustNotBeRead:
        def get(self, _property):
            raise AssertionError("live capture was queried")

    pipeline, field = _pipeline(30.0)
    pipeline.vp.media_capture = CaptureMustNotBeRead()

    pipeline._reset_playback_fps_display(now_sec=1.0)

    assert field.text == "30/0"


def test_fps_display_is_a_noop_without_the_widget() -> None:
    pipeline, _field = _pipeline(30.0)
    pipeline.main_window = SimpleNamespace()  # type: ignore[assignment]

    pipeline._reset_playback_fps_display(now_sec=1.0)
    pipeline._update_playback_fps_display(now_sec=2.0)

    assert pipeline._display_fps_ema > 0.0


def _steady_pipeline(times, waiting=0, recording=False):
    pipeline = MediaPipeline.__new__(MediaPipeline)
    pipeline.vp = SimpleNamespace(  # type: ignore[assignment]
        file_type="video", recording=recording, is_processing_segments=False
    )
    pipeline.state_lock = threading.RLock()
    pipeline._ready_times = deque(times)
    pipeline.frames_to_display = dict.fromkeys(range(waiting))
    pipeline.target_delay_sec = 1 / 24
    return pipeline


def test_groups_of_frames_are_shown_at_an_even_pace() -> None:
    # Four frames at once, every 0.4 s: 10 frames per second.
    times = [group * 0.4 for group in range(6) for _ in range(4)]

    delay = _steady_pipeline(times)._display_delay_sec()
    assert delay == pytest.approx(0.087, abs=0.01)


def test_the_display_catches_up_when_frames_pile_up() -> None:
    times = [n * 0.1 for n in range(24)]
    slow = _steady_pipeline(times, waiting=6)._display_delay_sec()
    fast = _steady_pipeline(times, waiting=12)._display_delay_sec()

    assert slow == pytest.approx(0.1)
    assert fast == pytest.approx(0.05)


def test_the_video_is_never_shown_faster_or_a_recording_slowed() -> None:
    fast = _steady_pipeline([n * 0.01 for n in range(24)])
    assert fast._display_delay_sec() == 1 / 24
    slow = [n * 0.2 for n in range(24)]
    assert _steady_pipeline(slow, recording=True)._display_delay_sec() == 1 / 24
    assert _steady_pipeline(slow[:3])._display_delay_sec() == 1 / 24
