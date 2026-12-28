"""The live sound follows the picture: position, speed, no holes, no pitch change."""

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from app.processors.video_utils import live_sound
from app.processors.video_utils.live_sound import (
    HOP,
    RATE,
    PictureClock,
    SoundStretcher,
)
from app.processors.video_utils.media_pipeline import MediaPipeline
from app.ui.widgets.actions import video_control_actions


def _show(clock: PictureClock, speed: float, count: int, start=0.0, now=10.0, fps=30):
    for i in range(count):
        clock.shown(start + i / fps, now + i / fps / speed)
    return start + (count - 1) / fps, now + (count - 1) / fps / speed


@pytest.mark.parametrize("speed", [1.0, 0.6, 0.3, 1.8])
def test_clock_gives_the_speed_and_the_place_of_the_picture(speed):
    clock = PictureClock()
    position, now = _show(clock, speed, 40)
    there = clock.at(now + 0.1, now)
    assert there is not None
    assert there[1] == pytest.approx(speed, rel=0.01)
    assert there[0] == pytest.approx(position + 0.1 * speed, abs=0.002)


def test_clock_is_silent_before_the_first_frame_and_when_the_picture_stops():
    clock = PictureClock()
    assert clock.at(10.1, 10.0) is None
    _, now = _show(clock, 1.0, 40)
    assert clock.at(now + 0.3, now + 0.2) is not None
    assert clock.at(now + 1.1, now + 1.0) is None


def test_clock_waits_until_the_speed_is_known():
    clock = PictureClock()
    _, now = _show(clock, 0.2, 3)
    assert clock.at(now + 0.1, now) is None
    _, now = _show(clock, 0.2, 3, start=0.1, now=now + 1 / 6)
    there = clock.at(now, now)
    assert there is not None and there[1] == pytest.approx(0.2, rel=0.05)


def test_clock_follows_a_jump_at_once():
    clock = PictureClock()
    _, now = _show(clock, 1.0, 40, start=50.0)
    assert clock.at(now, now) is not None
    clock.shown(0.0, now + 0.03)
    there = clock.at(now + 0.13, now + 0.03)
    assert there is not None and there[0] == pytest.approx(0.1, abs=0.01)


def _tone(start: int, count: int) -> np.ndarray:
    t = np.arange(start, start + count) / RATE
    return np.repeat(np.sin(2 * np.pi * 440 * t)[:, None], 2, 1).astype(np.float32)


def _play(speed: float, blocks: int, start=5.0) -> np.ndarray:
    stretcher = SoundStretcher(_tone)
    step = HOP / RATE * speed
    return np.concatenate(
        [stretcher.next_block((start + i * step, speed)) for i in range(blocks)]
    )


def test_normal_speed_gives_the_original_sound():
    sound = _play(1.0, 60)
    np.testing.assert_allclose(sound[HOP:], _tone(5 * RATE + HOP, 59 * HOP), atol=1e-5)


@pytest.mark.parametrize("speed", [0.9, 0.6, 0.35, 1.5])
def test_other_speeds_keep_the_pitch_and_leave_no_hole(speed):
    sound = _play(speed, 200)[HOP:, 0]
    spectrum = np.abs(np.fft.rfft(sound * np.hanning(len(sound))))
    pitch = np.fft.rfftfreq(len(sound), 1 / RATE)[spectrum.argmax()]
    assert pitch == pytest.approx(440, abs=8)
    level = np.sqrt((sound[: len(sound) // 480 * 480].reshape(-1, 480) ** 2).mean(1))
    assert level.min() > 0.6 and level.max() < 0.8
    assert np.abs(np.diff(sound)).max() < 0.08  # no click


@pytest.mark.parametrize("speed", [1.0, 0.6, 0.35])
def test_what_is_heard_is_what_the_picture_shows(speed):
    asked = []

    def ramp(start, count):  # the value of a sample is its place
        asked.append((start, count))
        return np.repeat(np.arange(start, start + count)[:, None], 2, 1) / RATE

    stretcher = SoundStretcher(ramp)
    step = HOP / RATE * speed
    for i in range(300):
        block = stretcher.next_block((7 + i * step, speed))
        if i:
            assert abs(block[0, 0] - (7 + i * step)) < 0.03


def test_silence_fades_out_then_the_sound_starts_again():
    stretcher = SoundStretcher(_tone)
    stretcher.next_block((1.0, 1.0))
    fading = stretcher.next_block(None)
    assert np.abs(fading[:100]).max() > 0.3 and np.abs(fading[-20:]).max() < 0.01
    assert not stretcher.playing and not stretcher.next_block(None).any()
    stretcher.next_block((3.0, 1.0))
    assert stretcher.playing


def test_reader_gives_the_exact_moment_and_zeros_elsewhere(monkeypatch):
    samples = _tone(0, RATE)

    class _Process:
        def __init__(self, *_a, **_k):
            import io

            self.stdout = io.BytesIO(samples.tobytes())

        def kill(self): ...

        def wait(self, timeout=None): ...

    monkeypatch.setattr(live_sound.subprocess, "Popen", _Process)
    reader = live_sound.SoundReader("a.mp4", 2.0)
    reader._thread.join(2)
    np.testing.assert_array_equal(reader.fetch(2 * RATE + 100, 50), samples[100:150])
    assert reader.covers(2.5) and reader.covers(9.0) and not reader.covers(1.0)
    assert not reader.fetch(4 * RATE, 50).any()
    assert not reader.covers(2.5)  # too far behind, forgotten
    reader.close()


def _pipeline(times: dict[int, float]) -> tuple[Any, list[float]]:
    heard: list[float] = []
    pipe = cast(Any, MediaPipeline.__new__(MediaPipeline))
    pipe.vp = SimpleNamespace(recording_source_fps=25.0, fps=25.0)
    pipe.main_window = SimpleNamespace(control={"LiveSoundVolumeDecimalSlider": 0.5})
    pipe.live_sound = SimpleNamespace(
        playing=True, volume=1.0, frame_shown=heard.append
    )
    pipe._frame_times = times
    return pipe, heard


def test_frame_time_comes_from_the_file_when_it_is_known():
    pipe, heard = _pipeline({10: 0.9})
    pipe._tell_live_sound(10)
    pipe._tell_live_sound(11)
    assert heard == [0.9, 11 / 25]
    assert pipe.live_sound.volume == 0.5 and not pipe._frame_times


def test_sound_button_does_not_restart_the_playback():
    calls: list[str] = []
    vp = SimpleNamespace(
        processing=True,
        file_type="video",
        recording=False,
        is_processing_segments=False,
        media_pipeline=SimpleNamespace(
            start_live_sound=lambda: calls.append("start"),
            stop_live_sound=lambda: calls.append("stop"),
        ),
    )
    window = cast(Any, SimpleNamespace(video_processor=vp))
    video_control_actions.toggle_live_sound(window, True)
    video_control_actions.toggle_live_sound(window, False)
    vp.recording = True
    video_control_actions.toggle_live_sound(window, True)
    assert calls == ["start", "stop"]
