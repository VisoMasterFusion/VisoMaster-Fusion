"""Sound of the live preview.

The frames are shown when they are ready: the picture can run slower than the video,
and its speed changes all the time. A sound played at its own speed runs away from it.
Here the picture leads: each block of sound is read where the picture will be when the
block is heard, and is stretched without changing the pitch of the voices.
"""

import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio

RATE = 48000
CHANNELS = 2
HOP = 960  # 20 ms: a block of sound
_SEARCH = 480  # 10 ms: how far a block may move to join the previous one cleanly
_COARSE = 4
_KEEP_ON = 384  # 8 ms: below this distance the sound goes on untouched
_JUMP_SEC = 0.4  # further than this from the picture, the sound jumps to it
_CATCH_UP_SEC = 0.4
_MAX_SPEED = 3.0
_MIN_SPEED = 0.05  # slower than this the picture is considered stopped

_SINK_SEC = 0.12  # sound given to the system in advance
_DEVICE_SEC = 0.065  # and what the system itself adds (measured on Windows)
_READ_AHEAD_SEC = 10.0
_KEEP_BEHIND_SEC = 1.0
_OPEN_BEFORE_SEC = 0.5


class PictureClock:
    """Where the picture is in the video, in seconds, now or in a moment."""

    WINDOW_SEC = 1.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shown: deque[tuple[float, float]] = deque(maxlen=240)
        self._speed: float | None = None  # unknown until a few frames are shown

    def reset(self) -> None:
        with self._lock:
            self._shown.clear()
            self._speed = None

    def shown(self, position: float, now: float) -> None:
        """A frame has just been shown."""
        with self._lock:
            if self._shown and not 0 <= position - self._shown[-1][1] < 1:
                self._shown.clear()  # the playback jumped: loop, next segment...
            self._shown.append((now, position))

    def at(self, when: float, now: float) -> tuple[float, float] | None:
        """(position, speed) at that time, None if the picture is not moving."""
        with self._lock:
            shown = [p for p in self._shown if now - p[0] <= self.WINDOW_SEC]
            last = self._shown[-1] if self._shown else None
            speed = self._speed
        if last is None:
            return None
        gap = 0.0
        if len(shown) > 1:
            gap = (shown[-1][0] - shown[0][0]) / (len(shown) - 1)
        if now - last[0] > max(0.25, 3 * gap):
            return None
        if len(shown) >= 5 and shown[-1][0] - shown[0][0] > 0.12:
            t, p = np.array(shown).T
            weight = np.exp((t - t[-1]) / 0.35)
            weight /= weight.sum()
            mean_t, mean_p = float(weight @ t), float(weight @ p)
            spread = float(weight @ (t - mean_t) ** 2)
            speed = float(weight @ ((t - mean_t) * (p - mean_p))) / spread
            position = mean_p + (when - mean_t) * speed
            with self._lock:
                self._speed = speed
        elif speed is not None:  # just after a jump: the speed has not changed
            position = last[1] + (when - last[0]) * speed
        else:
            return None
        return (position, speed) if speed >= _MIN_SPEED else None


class SoundStretcher:
    """Reads the sound at the asked position, whatever its speed, without holes.

    `fetch(start, count)` returns `count` samples (float32, 2 channels) from `start`.
    """

    def __init__(self, fetch: Callable[[int, int], np.ndarray]) -> None:
        self._fetch = fetch
        self._position: float | None = None  # next block, in samples
        self._natural = 0  # where the sound would go on by itself
        self._tail = np.zeros((HOP, CHANNELS), np.float32)
        ramp = np.sin(np.linspace(0, np.pi / 2, HOP, endpoint=False)) ** 2
        self._rise = ramp.astype(np.float32)[:, None]

    @property
    def playing(self) -> bool:
        return self._position is not None

    def next_block(self, target: tuple[float, float] | None) -> np.ndarray:
        """20 ms of sound for the given (position in seconds, speed), None = silence."""
        if target is None:
            block = self._tail * (1 - self._rise)
            self._tail = np.zeros_like(self._tail)
            self._position = None
            return block

        wanted, speed = target[0] * RATE, target[1]
        if self._position is None or abs(wanted - self._position) > _JUMP_SEC * RATE:
            self._position = wanted
            start = round(wanted)
        else:
            start = self._natural
            if abs(self._position - start) > _KEEP_ON:
                start = self._best_start(round(self._position))
        speed += (wanted - self._position) / RATE / _CATCH_UP_SEC
        self._position += min(max(speed, 0.0), _MAX_SPEED) * HOP

        sound = self._fetch(start, 2 * HOP)
        block = self._tail * (1 - self._rise) + sound[:HOP] * self._rise
        self._tail = sound[HOP:]
        self._natural = start + HOP
        return block

    def _best_start(self, wanted: int) -> int:
        """The place near `wanted` that looks most like the end of the last block."""
        tail = self._tail.sum(1)
        if not tail.any():
            return wanted
        first = wanted - _SEARCH
        around = self._fetch(first, 2 * _SEARCH + HOP).sum(1)
        small = around.reshape(-1, _COARSE).mean(1)
        model = tail.reshape(-1, _COARSE).mean(1)
        best = self._closest(small, model) * _COARSE
        low = max(0, best - _COARSE)
        high = min(2 * _SEARCH, best + _COARSE)
        return first + low + self._closest(around[low : high + HOP], tail)

    @staticmethod
    def _closest(sound: np.ndarray, model: np.ndarray) -> int:
        score = np.correlate(sound, model, "valid")
        energy = np.cumsum(np.concatenate(([0.0], sound.astype(np.float64) ** 2)))
        energy = energy[len(model) :] - energy[: -len(model)]
        return int(np.argmax(score / np.sqrt(np.maximum(energy, 0) + 1e-9)))


class SoundReader:
    """Decodes the sound of a file with FFmpeg, a few seconds ahead of the reading."""

    def __init__(self, path: str, start_sec: float) -> None:
        self.first = max(0, round(start_sec * RATE))
        self._lock = threading.Condition()
        self._blocks: deque[tuple[int, np.ndarray]] = deque()
        self._end = self.first
        self._wanted = self.first
        self._closed = False
        self.finished = False
        args = ["ffmpeg", "-v", "error", "-nostdin", "-vn", "-sn", "-dn"]
        args += ["-ss", f"{self.first / RATE:.6f}", "-i", path, "-map", "0:a:0"]
        args += ["-af", "aresample=async=1:first_pts=0", "-ac", str(CHANNELS)]
        args += ["-ar", str(RATE), "-f", "f32le", "pipe:1"]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )
        self._thread = threading.Thread(
            target=self._run, name="LiveSoundReader", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        size = 4 * CHANNELS * RATE // 5
        pipe = self._process.stdout
        assert pipe is not None
        try:
            while data := pipe.read(size):
                samples = np.frombuffer(data[: len(data) // 8 * 8], np.float32)
                with self._lock:
                    self._blocks.append((self._end, samples.reshape(-1, CHANNELS)))
                    self._end += len(samples) // CHANNELS
                    self._lock.wait_for(
                        lambda: (
                            self._closed
                            or self._end - self._wanted < _READ_AHEAD_SEC * RATE
                        )
                    )
                    if self._closed:
                        return
        except (OSError, ValueError):
            pass  # closed while reading
        finally:
            with self._lock:
                self.finished = True

    def fetch(self, start: int, count: int) -> np.ndarray:
        """The samples from `start`, zeros where there is nothing (yet)."""
        sound = np.zeros((count, CHANNELS), np.float32)
        with self._lock:
            self._wanted = max(self._wanted, start)
            oldest = start - _KEEP_BEHIND_SEC * RATE
            while self._blocks:
                first, block = self._blocks[0]
                if first + len(block) >= oldest:
                    break
                self._blocks.popleft()
                self.first = first + len(block)
            for first, block in self._blocks:
                low = max(start, first)
                size = min(start + count, first + len(block)) - low
                if size > 0:
                    sound[low - start :][:size] = block[low - first :][:size]
            self._lock.notify_all()
        return sound

    def covers(self, position_sec: float) -> bool:
        """Whether the sound of that moment is here, or about to be."""
        sample = position_sec * RATE
        with self._lock:
            if sample < self.first:
                return False
            return self.finished or sample <= self._end + RATE

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._lock.notify_all()
        self._process.kill()
        self._thread.join(timeout=2)
        if self._process.stdout is not None:
            self._process.stdout.close()
        self._process.wait(timeout=2)


class LiveSound:
    """Plays the sound of the previewed video at the pace of the picture."""

    def __init__(self) -> None:
        self.volume = 1.0
        self._clock = PictureClock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, path: str, position_sec: float) -> None:
        """The sound begins with the next frame shown, expected at that position."""
        self.stop()
        self._clock.reset()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._play,
            args=(path, position_sec, self._stop),
            name="LiveSound",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def frame_shown(self, position_sec: float) -> None:
        self._clock.shown(position_sec, time.perf_counter())

    def _play(self, path: str, position_sec: float, stop: threading.Event) -> None:
        reader = None
        try:
            reader = _open(path, position_sec)
            sink, frame_bytes = _open_output()
            output = sink.start()
            stretcher = SoundStretcher(lambda start, count: reader.fetch(start, count))
            while not stop.is_set():
                if sink.error() not in (
                    QtAudio.Error.NoError,
                    QtAudio.Error.UnderrunError,
                ):
                    raise RuntimeError(f"audio output: {sink.error()}")
                free = sink.bytesFree()
                if free < HOP * frame_bytes:
                    stop.wait(0.004)
                    continue
                now = time.perf_counter()
                waiting = (sink.bufferSize() - free) / frame_bytes / RATE
                target = self._clock.at(now + waiting + _DEVICE_SEC, now)
                if target is not None and not reader.covers(target[0]):
                    reader.close()
                    reader = _open(path, target[0])
                block = stretcher.next_block(target) * self.volume
                output.write(block.astype(np.float32).tobytes())
            sink.stop()
        except Exception as e:  # never let the sound break the preview
            print(f"[WARN] Live sound stopped: {e}")
        finally:
            if reader is not None:
                reader.close()


def _open(path: str, position_sec: float) -> SoundReader:
    return SoundReader(path, position_sec - _OPEN_BEFORE_SEC)


def _open_output() -> tuple[QAudioSink, int]:
    device = QMediaDevices.defaultAudioOutput()
    if device.isNull():
        raise RuntimeError("no audio output")
    sound_format = QAudioFormat()
    sound_format.setSampleRate(RATE)
    sound_format.setChannelCount(CHANNELS)
    sound_format.setSampleFormat(QAudioFormat.SampleFormat.Float)
    sink = QAudioSink(device, sound_format)
    frame_bytes = sound_format.bytesPerFrame()
    sink.setBufferSize(int(_SINK_SEC * RATE) * frame_bytes)
    return sink, frame_bytes
