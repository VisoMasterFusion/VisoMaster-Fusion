"""How long each step of a frame takes, while everything keeps running.

The card works behind the program: a step is only over once the card has finished it.
Waiting for the card after every step of every frame would slow everything down, so
only one frame out of a few is followed that way, and the others are not touched.

Several frames share the card. A small step then waits for the big models of the other
frames, and looks heavier than it is. So, once in a while, a frame runs its models with
nothing else on the card: that is what they really cost.

On pause nothing is timed: the card falls asleep between two pictures, and the same
picture can take twice as long as a moment before.
"""

import functools
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Iterator

from app.processors.utils import platform_support

OTHER = "Other"
TRACKING = "Face Tracking"

_FOLLOW_ONE_IN = 12  # frames
_KEPT = 12  # frames followed that make the average
_FPS_SECONDS = 4.0
_FORGET_SECONDS = 15.0
_ALONE_EVERY_SECONDS = 10.0  # it slows the other frames down for a moment
_STOPPED_SECONDS = 3.0  # without a finished frame, the video is not playing any more
# Outside of the models, the card is mostly waiting for the program: turning such steps
# off gives back about half of their share of the time.
_REST = 0.5


class _Sample:
    __slots__ = ("labels", "last", "times", "models", "loads", "alone", "really_alone")

    def __init__(self, label: str, loads: int, alone: bool) -> None:
        self.labels = [label]
        self.times: dict[str, float] = {}
        self.models: dict[str, float] = {}
        self.loads = loads
        self.alone = alone
        self.really_alone = True
        platform_support.blocking_stream_sync()
        self.last = time.perf_counter()

    def cut(self, *, model: bool = False) -> None:
        """Give the time since the last cut to the step in progress."""
        platform_support.blocking_stream_sync()
        now = time.perf_counter()
        label = self.labels[-1]
        times = self.models if model else self.times
        times[label] = times.get(label, 0.0) + now - self.last
        self.last = time.perf_counter()


class StepTimes:
    """One per program. Off, it costs nothing: the steps only look at one variable."""

    def __init__(self) -> None:
        self.enabled = False
        self._lock = threading.Lock()
        self._parts: dict[str, deque[tuple[float, _Sample]]] = {}
        self._models: dict[str, float] = {}  # seconds of each step, alone on the card
        self._models_at: dict[str, float] = {}
        self._models_known: set[str] = set()
        self._alone: set[str] = set()  # parts with a frame that runs alone right now
        self._turns: dict[str, int] = {}
        self._finished: deque[float] = deque(maxlen=400)
        self._loads = 0
        self._last_fps = 0.0

    def set_enabled(self, enabled: bool) -> None:
        if enabled != self.enabled:
            self.clear()
            self.enabled = enabled

    def clear(self) -> None:
        with self._lock:
            self._parts.clear()
            self._models.clear()
            self._models_at.clear()
            self._models_known.clear()
            self._turns.clear()
            self._finished.clear()
            self._last_fps = 0.0

    def model_loaded(self) -> None:
        """A frame that waited for a model says nothing about the cost of its steps."""
        self._loads += 1

    @contextmanager
    def part(self, name: str, label: str, *, paused: bool = False) -> Iterator[None]:
        """One of the parts of a frame that run on different threads.

        ``paused``: work done while the video is not playing, which is not timed.
        """
        if getattr(_local, "paused", False):
            yield
            return
        if paused:  # even when off: it can be turned on before the end
            _local.paused = True
            try:
                yield
            finally:
                _local.paused = False
            return
        if not self.enabled:
            yield
            return
        if getattr(_local, "sample", None) is not None:
            with step(label):
                yield
            return
        with self._lock:
            turn = self._turns.get(name, 0)
            self._turns[name] = turn + 1
            followed = turn % _FOLLOW_ONE_IN == 0
            alone = False
            if followed and name not in self._alone:
                at = self._models_at.get(name)
                alone = at is None or time.perf_counter() - at > _ALONE_EVERY_SECONDS
            if alone:
                self._alone.add(name)
        sample = None
        try:
            if followed:
                sample = _Sample(label, self._loads, alone)
                _local.sample = sample
            yield
            if sample is not None:
                sample.cut()
                self._keep(name, sample)
        finally:
            _local.sample = None
            if alone:
                with self._lock:
                    self._alone.discard(name)

    def _keep(self, name: str, sample: _Sample) -> None:
        if sample.loads != self._loads:
            return
        with self._lock:
            if sample.alone:
                self._models_at[name] = sample.last
                self._models_known.update(sample.models)
                if sample.really_alone:
                    self._models.update(sample.models)
                return
            if not self._models_known.issuperset(sample.models):
                self._models_at.pop(name, None)  # a model that was just turned on
            kept = self._parts.setdefault(name, deque(maxlen=_KEPT))
            kept.append((sample.last, sample))

    def frame_finished(self) -> None:
        if self.enabled:
            now = time.perf_counter()
            with self._lock:
                if self._finished and now - self._finished[-1] > _STOPPED_SECONDS:
                    # It plays again, maybe with other settings: start over.
                    self._parts.clear()
                    self._finished.clear()
                    self._turns.clear()
                self._finished.append(now)

    def playing(self) -> bool:
        with self._lock:
            last = self._finished[-1] if self._finished else float("-inf")
        return time.perf_counter() - last < _STOPPED_SECONDS

    def read(self) -> tuple[float, dict[str, float]]:
        """Frames per second and the milliseconds of each step.

        Once the video is stopped, they stay those of the last seconds it played.

        The time of a frame is shared between its steps: the models for what they take
        alone on the card, and the rest for a part of what was measured.
        """
        with self._lock:
            if not self._finished:
                return 0.0, {}
            last = self._finished[-1]
            recent = [t for t in self._finished if last - t < _FPS_SECONDS]
            if len(recent) >= 2:
                self._last_fps = (len(recent) - 1) / max(last - recent[0], 1e-6)
            fps = self._last_fps
            times: dict[str, float] = {}
            models: dict[str, float] = {}
            runs: dict[str, float] = {}
            newest = max((k[-1][0] for k in self._parts.values() if k), default=0.0)
            for part in self._parts.values():
                # A part that is not used any more must not stay in the average.
                kept = [one for at, one in part if newest - at < _FORGET_SECONDS]
                for one in kept:
                    for label, seconds in one.times.items():
                        times[label] = times.get(label, 0.0) + seconds / len(kept)
                    for label, seconds in one.models.items():
                        models[label] = models.get(label, 0.0) + seconds / len(kept)
                        runs[label] = runs.get(label, 0.0) + 1 / len(kept)
            known = dict(self._models)
        spent = sum(times.values()) + sum(models.values())
        if not spent or not fps:
            return 0.0, {}
        together = max(1.0, spent * fps)  # frames in progress at the same time
        costs = {label: _REST * seconds / together for label, seconds in times.items()}
        for label, seconds in models.items():
            cost = known[label] * runs[label] if label in known else seconds / together
            costs[label] = costs.get(label, 0.0) + cost
        total = sum(costs.values())
        if not total:
            return 0.0, {}
        return fps, {k: v / total * 1000 / fps for k, v in costs.items()}


step_times = StepTimes()
_local = threading.local()


@contextmanager
def step(label: str) -> Iterator[None]:
    """Count what is inside as this step, and not as the step around it."""
    sample = getattr(_local, "sample", None)
    if sample is None:
        yield
        return
    sample.cut()
    sample.labels.append(label)
    try:
        yield
    finally:
        sample.cut()
        sample.labels.pop()


def phase(label: str) -> None:
    """From here on, the function in progress is at this step."""
    sample = getattr(_local, "sample", None)
    if sample is not None and sample.labels[-1] != label:
        sample.cut()
        sample.labels[-1] = label


def timed(label: str | Callable[..., str], *, detection: bool = False) -> Callable:
    """``step`` for a whole function.

    ``detection``: a step of its own only when the faces of the frame are searched.
    Elsewhere, it belongs to the option that asked for it, like a restorer.
    """

    def decorate(function: Callable) -> Callable:
        @functools.wraps(function)
        def run(*args: Any, **kwargs: Any) -> Any:
            sample = getattr(_local, "sample", None)
            if sample is None or (
                detection and sample.labels[-1] not in (TRACKING, OTHER)
            ):
                return function(*args, **kwargs)
            with step(label if isinstance(label, str) else label(*args, **kwargs)):
                return function(*args, **kwargs)

        return run

    return decorate


@contextmanager
def model_run() -> Iterator[None]:
    """Around the run of a model, whatever the step it belongs to."""
    sample = getattr(_local, "sample", None)
    if sample is None:
        yield
        return
    sample.cut()
    try:
        yield
    finally:
        sample.cut(model=True)


def model_must_be_alone() -> bool:
    """Whether the next model must run with nothing else on the card."""
    sample = getattr(_local, "sample", None)
    return sample is not None and sample.alone


def model_starts(alone: bool) -> None:
    """The model starts now: having waited for its turn is not part of its cost."""
    sample = getattr(_local, "sample", None)
    if sample is not None and sample.alone:
        sample.really_alone = sample.really_alone and alone
        sample.last = time.perf_counter()
