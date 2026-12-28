"""The live sound follows the picture: position, speed, no holes, no pitch change."""

import io
import threading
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


@pytest.mark.parametrize("fps", [1.5, 2, 4])
def test_clock_knows_the_speed_of_a_very_slow_picture(fps):
    speed = fps / 24
    clock = PictureClock()
    position, now = _show(clock, speed, 12, fps=24)
    there = clock.at(now + 0.1, now + 0.05)
    assert there is not None and there[1] == pytest.approx(speed, rel=0.01)
    assert there[0] == pytest.approx(position + 0.1 * speed, abs=0.01)


def test_clock_follows_a_picture_that_becomes_very_slow():
    clock = PictureClock()
    position, now = _show(clock, 1.0, 60, fps=24)
    for _ in range(8):  # 3 images per second
        position, now = position + 1 / 24, now + 1 / 3
        clock.shown(position, now)
    there = clock.at(now + 0.1, now)
    assert there is not None and there[1] == pytest.approx(3 / 24, rel=0.1)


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
            self.stdout = io.BytesIO(samples.tobytes())

        def kill(self): ...

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(live_sound.subprocess, "Popen", _Process)
    reader = live_sound.SoundReader("a.mp4", 2.0)
    reader._thread.join(2)
    np.testing.assert_array_equal(reader.fetch(2 * RATE + 100, 50), samples[100:150])
    assert reader.covers(2.5) and reader.covers(9.0) and not reader.covers(1.0)
    assert not reader.fetch(4 * RATE, 50).any()
    assert not reader.covers(2.5)  # too far behind, forgotten
    reader.close()


class _SlowProcess:
    """FFmpeg on a slow disk: nothing comes before `ready` is set."""

    code = 0
    content = b""
    opened = 0

    def __init__(self, *_a, **_k):
        type(self).opened += 1
        self.ready = threading.Event()
        self.stdout = self
        self._pipe = io.BytesIO(self.content)

    def read(self, size):
        self.ready.wait(5)
        return self._pipe.read(size)

    def close(self): ...

    def kill(self):
        self.ready.set()

    def wait(self, timeout=None):
        return self.code


def test_a_slow_ffmpeg_is_not_started_again(monkeypatch):
    process = type("P", (_SlowProcess,), {"content": _tone(0, 5 * RATE).tobytes()})
    monkeypatch.setattr(live_sound.subprocess, "Popen", process)
    reader = live_sound.SoundReader("a.mkv", 10.0)
    # The picture is played at 3x and FFmpeg needs 2 seconds to open the file
    assert all(reader.covers(10.5 + 3 * t) for t in (0, 0.5, 1, 2))
    assert not reader.covers(300.0) and not reader.covers(9.0)
    reader.close()


@pytest.mark.parametrize("code, silent", [(1, True), (0, False)])
def test_a_file_without_sound_is_noticed(monkeypatch, code, silent):
    monkeypatch.setattr(
        live_sound.subprocess, "Popen", type("P", (_SlowProcess,), {"code": code})
    )
    reader = live_sound.SoundReader("a.mp4", 0.0)
    assert not reader.silent
    cast(Any, reader._process).ready.set()
    reader._thread.join(2)
    assert reader.finished and reader.silent is silent
    reader.close()


class _Sink:
    """An audio output, whose state is the one of the test."""

    def __init__(self, output=True, size=4 * 8 * HOP, free=None, error="NoError"):
        self.written: list[bytes] = []
        self.stopped = 0
        self._output = self if output else None
        self._size, self._free, self._error = size, free, error

    def start(self):
        return self._output

    def stop(self):
        self.stopped += 1

    def error(self):
        return getattr(live_sound.QtAudio.Error, self._error)

    def format(self):
        return SimpleNamespace(bytesPerFrame=lambda: 8)

    def bufferSize(self):
        return self._size

    def bytesFree(self):
        return self._size if self._free is None else self._free

    def write(self, data):
        self.written.append(data)


def _play_with(monkeypatch, sink, blocks=5, **process):
    process = type("P", (_SlowProcess,), {"opened": 0, **process})
    monkeypatch.setattr(live_sound.subprocess, "Popen", process)
    monkeypatch.setattr(live_sound, "_open_output", lambda: (sink, np.float32))
    stop = threading.Event()
    monkeypatch.setattr(
        sink,
        "write",
        lambda d: (sink.written.append(d), len(sink.written) >= blocks and stop.set()),
    )
    sound = live_sound.LiveSound()
    sound._clock = cast(Any, SimpleNamespace(at=lambda *_a: (-0.01, 1.0)))
    player = threading.Thread(target=sound._play, args=("a.mp4", 0.0, stop))
    player.start()
    player.join(3)
    ended = not player.is_alive()
    stop.set()
    player.join(3)
    return ended, process.opened


def test_more_room_than_the_buffer_and_a_time_before_zero_are_harmless(monkeypatch):
    sink = _Sink(free=10**6)
    ended, opened = _play_with(monkeypatch, sink)
    assert ended and opened == 1 and len(sink.written) == 5 and sink.stopped == 1


@pytest.mark.parametrize(
    "state, message",
    [
        ({"output": False}, "audio output"),
        ({"size": 100}, "too small"),
        ({"error": "IOError"}, "audio output"),
    ],
)
def test_an_output_that_fails_is_closed(monkeypatch, capsys, state, message):
    sink = _Sink(**state)
    ended, _opened = _play_with(monkeypatch, sink)
    assert ended and not sink.written and sink.stopped == 1
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("kinds", [("Float", "Int16"), ("Int16",), ()])
def test_the_output_takes_the_sound_as_it_wants_it(monkeypatch, kinds):
    wanted = [getattr(live_sound.QAudioFormat.SampleFormat, k) for k in kinds]
    device = SimpleNamespace(
        isNull=lambda: False, isFormatSupported=lambda f: f.sampleFormat() in wanted
    )
    monkeypatch.setattr(
        live_sound,
        "QMediaDevices",
        SimpleNamespace(defaultAudioOutput=lambda: device),
    )
    made: list[Any] = []

    def make(_device, sound_format):
        made.append(sound_format)
        return SimpleNamespace(setBufferSize=lambda _size: None)

    monkeypatch.setattr(live_sound, "QAudioSink", make)
    if not kinds:
        with pytest.raises(RuntimeError, match="48 kHz"):
            live_sound._open_output()
        return
    _sink, sample_type = live_sound._open_output()
    assert made[0].sampleFormat() == wanted[0]
    loud = np.array([[2.0, -2.0]], np.float32)
    data = np.frombuffer(live_sound._to_bytes(loud, sample_type), sample_type)
    assert data.tolist() == ([2.0, -2.0] if "Float" in kinds else [32767, -32767])


def _pipeline(times: dict[int, float]) -> tuple[Any, list[float]]:
    heard: list[float] = []
    pipe = cast(Any, MediaPipeline.__new__(MediaPipeline))
    pipe.vp = SimpleNamespace(recording_source_fps=25.0, fps=25.0)
    pipe.main_window = SimpleNamespace(control={"LiveSoundVolumeDecimalSlider": 0.5})
    pipe.live_sound = SimpleNamespace(
        playing=True, volume=1.0, frame_shown=heard.append
    )
    pipe._frame_times = times
    pipe.state_lock = threading.RLock()
    return pipe, heard


def test_frame_time_comes_from_the_file_when_it_is_known():
    pipe, heard = _pipeline({10: 0.9})
    pipe._tell_live_sound(10)
    pipe._tell_live_sound(11)
    assert heard == [0.9, 11 / 25]
    assert pipe.live_sound.volume == 0.5 and not pipe._frame_times


def test_a_video_without_a_known_frame_rate():
    pipe, heard = _pipeline({})
    pipe.vp = SimpleNamespace(recording_source_fps=0.0, fps=0.0)
    pipe._tell_live_sound(60)
    assert heard == [2.0]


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
