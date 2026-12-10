"""Tests for ThumbnailTrackWidget caching, resize reuse, and CPU decoding."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtGui, QtWidgets

from app.ui.widgets.actions import video_seek_actions


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class _DummySignal:
    def __init__(self):
        self._slots = []

    def connect(self, fn):
        self._slots.append(fn)

    def disconnect(self, fn):
        if fn in self._slots:
            self._slots.remove(fn)


class _FakeWorker:
    def __init__(
        self,
        media_path,
        frame_intervals,
        target_height,
        rotation_angle=None,
        prefer_gpu=False,
        parent=None,
    ):
        self.media_path = media_path
        self.frame_intervals = list(frame_intervals)
        self.requested_frames = frozenset(self.frame_intervals)
        self.target_height = target_height
        self.rotation_angle = rotation_angle
        self.prefer_gpu = bool(prefer_gpu)
        self.parent = parent
        self.thumbnail_ready = _DummySignal()
        self.finished = _DummySignal()
        self.cancelled = False
        self.started = False
        self._running = False

    def start(self):
        self.started = True
        self._running = True

    def isRunning(self):
        return self._running

    def cancel(self):
        self.cancelled = True
        self._running = False


def _make_window(
    *,
    media_path: str = "H:/videos/clip.mp4",
    max_frame_number: int = 9000,
    fps: float = 30.0,
    pynv_enabled: bool = True,
):
    vp = SimpleNamespace(
        file_type="video",
        media_path=media_path,
        max_frame_number=max_frame_number,
        media_rotation=0,
        fps=fps,
    )
    return SimpleNamespace(
        video_processor=vp,
        control={
            "ShowSeekBarThumbnailsToggle": True,
            "PyNvVideoCodecDecodeToggle": pynv_enabled,
        },
        timelineScrollArea=None,
    )


def _populate_cache(track: video_seek_actions.ThumbnailTrackWidget, frames: list[int]):
    img = QtGui.QImage(71, 40, QtGui.QImage.Format.Format_RGB888)
    img.fill(QtGui.QColor("#336699"))
    for f in frames:
        track.on_thumbnail_ready(f, img)


def test_thumbnail_worker_uses_cpu_opencv_even_when_nvdec_enabled(qapp, monkeypatch):
    spawned: list[_FakeWorker] = []

    def _factory(*args, **kwargs):
        w = _FakeWorker(*args, **kwargs)
        spawned.append(w)
        return w

    monkeypatch.setattr(video_seek_actions, "ThumbnailExtractionWorker", _factory)

    track = video_seek_actions.ThumbnailTrackWidget()
    track.resize(1000, 40)
    track.setup(_make_window(pynv_enabled=True))

    track.request_thumbnails()

    assert len(spawned) == 1
    assert spawned[0].prefer_gpu is False
    assert spawned[0].started is True


def test_panel_resize_reuses_cached_thumbnails_without_respawning_worker(
    qapp, monkeypatch
):
    spawned: list[_FakeWorker] = []

    def _factory(*args, **kwargs):
        w = _FakeWorker(*args, **kwargs)
        spawned.append(w)
        return w

    monkeypatch.setattr(video_seek_actions, "ThumbnailExtractionWorker", _factory)

    track = video_seek_actions.ThumbnailTrackWidget()
    track.resize(1000, 40)
    track.setup(_make_window(max_frame_number=9000))

    # Initial population at width=1000
    track.request_thumbnails()
    assert len(spawned) == 1
    initial_frames = list(spawned[0].frame_intervals)
    _populate_cache(track, initial_frames)
    spawned[0]._running = False

    # Shrink panel by 180px and widen slightly by 40px: all slots should hit nearby cached frames
    for new_width in (995, 920, 820, 1020):
        track.resize(new_width, 40)
        track.request_thumbnails()
        assert len(spawned) == 1, f"Unexpected worker respawn at width={new_width}"
        # No two adjacent slots should reuse the exact same cached frame
        assert all(
            a != b
            for a, b in zip(track.expected_intervals, track.expected_intervals[1:])
        )


def test_zoom_in_reuses_existing_frames_and_only_decodes_intermediate_slots(
    qapp, monkeypatch
):
    spawned: list[_FakeWorker] = []

    def _factory(*args, **kwargs):
        w = _FakeWorker(*args, **kwargs)
        spawned.append(w)
        return w

    monkeypatch.setattr(video_seek_actions, "ThumbnailExtractionWorker", _factory)

    track = video_seek_actions.ThumbnailTrackWidget()
    track.resize(1000, 40)
    track.setup(_make_window(max_frame_number=9000))

    track.request_thumbnails()
    assert len(spawned) == 1
    initial_frames = set(spawned[0].frame_intervals)
    _populate_cache(track, sorted(initial_frames))
    spawned[0]._running = False

    # Zoom in 2x: existing frames should be reused; only intermediate frames requested
    track.resize(2000, 40)
    track.request_thumbnails()

    assert len(spawned) == 2
    newly_requested = set(spawned[1].frame_intervals)
    assert newly_requested
    assert newly_requested.isdisjoint(initial_frames)
    # Existing cached frames should still appear in expected_intervals
    assert (
        len(initial_frames.intersection(track.expected_intervals))
        >= len(initial_frames) - 1
    )


def test_does_not_restart_running_worker_when_same_frames_still_pending(
    qapp, monkeypatch
):
    spawned: list[_FakeWorker] = []

    def _factory(*args, **kwargs):
        w = _FakeWorker(*args, **kwargs)
        spawned.append(w)
        return w

    monkeypatch.setattr(video_seek_actions, "ThumbnailExtractionWorker", _factory)

    track = video_seek_actions.ThumbnailTrackWidget()
    track.resize(1000, 40)
    track.setup(_make_window(max_frame_number=9000))

    track.request_thumbnails()
    assert len(spawned) == 1
    first_worker = spawned[0]
    assert first_worker.isRunning()

    # Simulate partial arrival followed by debounced resizeEvent firing
    _populate_cache(track, first_worker.frame_intervals[:3])
    track.request_thumbnails()

    assert len(spawned) == 1
    assert first_worker.cancelled is False


def test_paint_event_uses_nearest_cached_fallback_without_blank_flicker(
    qapp, monkeypatch
):
    monkeypatch.setattr(video_seek_actions, "ThumbnailExtractionWorker", _FakeWorker)

    track = video_seek_actions.ThumbnailTrackWidget()
    track.resize(200, 40)
    track.setup(_make_window(max_frame_number=1000))

    # Populate only frame 0, then ask to paint intervals containing an uncached frame 500
    img = QtGui.QImage(71, 40, QtGui.QImage.Format.Format_RGB888)
    img.fill(QtGui.QColor("#22aa44"))
    track.on_thumbnail_ready(0, img)
    track.expected_intervals = [0, 500]

    rendered = QtGui.QImage(200, 40, QtGui.QImage.Format.Format_RGB32)
    rendered.fill(QtGui.QColor("#000000"))
    track.render(rendered)

    # Pixel inside slot 1 (x=71..141, y=5 above the 14px timestamp bar) should show
    # the fallback green thumbnail rather than the dark #1e1e1e background.
    sample = rendered.pixelColor(90, 5)
    assert sample == QtGui.QColor("#22aa44")


def test_stop_workers_cancels_and_waits_on_active_and_retiring_workers(
    qapp, monkeypatch
):
    """H6 regression: stop_workers() cancels and waits on active & retiring QThreads."""
    wait_calls: list[int] = []

    class _TrackingWorker(_FakeWorker):
        def cancel(self):
            self.cancelled = True

        def wait(self, ms=0):
            wait_calls.append(ms)
            self._running = False
            return True

    monkeypatch.setattr(
        video_seek_actions, "ThumbnailExtractionWorker", _TrackingWorker
    )

    track = video_seek_actions.ThumbnailTrackWidget()
    track.resize(200, 40)
    track.setup(_make_window(max_frame_number=100))

    track.request_thumbnails()
    first = track.worker
    assert first is not None
    # Retire first worker, then spawn a second
    track._retire_active_worker()
    assert first in track._retiring_workers
    track.request_thumbnails()
    second = track.worker
    assert second is not None and second is not first

    track.stop_workers(timeout_ms=1500)
    assert track.worker is None
    assert not track._retiring_workers
    assert first.cancelled is True
    assert second.cancelled is True
    assert wait_calls == [1500, 1500]


def test_on_thumbnail_ready_ignores_stale_worker_sender(qapp, monkeypatch):
    """Regression: queued thumbnail_ready from a retiring worker is ignored."""
    from PySide6 import QtCore

    class _SignalingWorker(QtCore.QObject):
        thumbnail_ready = QtCore.Signal(int, QtGui.QImage)

    track = video_seek_actions.ThumbnailTrackWidget()
    stale_worker = _SignalingWorker()
    active_worker = _SignalingWorker()
    track.worker = active_worker

    stale_worker.thumbnail_ready.connect(track.on_thumbnail_ready)
    active_worker.thumbnail_ready.connect(track.on_thumbnail_ready)

    img = QtGui.QImage(10, 10, QtGui.QImage.Format.Format_RGB888)
    stale_worker.thumbnail_ready.emit(5, img)
    assert 5 not in track.thumbnail_cache

    active_worker.thumbnail_ready.emit(10, img)
    assert 10 in track.thumbnail_cache


# --- Bisect marker insertion & playback thumbnail suppression tests ---
from types import SimpleNamespace
from unittest.mock import MagicMock
from app.ui.widgets.actions.video_seek_actions import (
    ThumbnailTrackWidget,
    TimelineSeekSlider,
)


def test_timeline_slider_bisect_and_thumbnail_suppression_during_playback():
    slider = TimelineSeekSlider.__new__(TimelineSeekSlider)
    mset: set[int] = set()
    mlist: list[int] = []
    for v in (50, 10, 30, 10, 20, 40):
        slider._add_sorted_marker(mset, mlist, v)
    assert mlist == [10, 20, 30, 40, 50]

    # Thumbnail suppression when video_processor.processing or is_processing_segments is True
    thumb = ThumbnailTrackWidget.__new__(ThumbnailTrackWidget)
    thumb.setVisible = MagicMock()
    thumb._retire_active_worker = MagicMock()
    thumb.main_window = SimpleNamespace(
        control={"ShowSeekBarThumbnailsToggle": True},
        video_processor=SimpleNamespace(
            processing=True,
            is_processing_segments=False,
            file_type="video",
            media_path="dummy.mp4",
            max_frame_number=100,
        ),
    )
    thumb.request_thumbnails()
    # Retires any active worker and marks deferred refresh until processing stops
    assert thumb._retire_active_worker.call_count == 1
    assert thumb._pending_refresh_after_processing is True
