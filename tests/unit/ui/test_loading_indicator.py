from types import SimpleNamespace
from typing import Any

import pytest
from PySide6 import QtWidgets

# Follow the application import order: UI action/layout modules are cyclic.
from app.ui.main_ui import LoadingIndicator
from app.ui.widgets import loading_indicator


@pytest.fixture
def state(monkeypatch) -> Any:
    monkeypatch.setattr(loading_indicator, "SHOW_AFTER_SECONDS", 0)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    parent = QtWidgets.QWidget()
    parent.resize(800, 600)
    previews = SimpleNamespace(
        current_single_frame_worker=None, pending_single_frame_request=None
    )
    window: Any = SimpleNamespace(
        models_processor=SimpleNamespace(_models_loading=set()),
        video_processor=SimpleNamespace(
            processing=False,
            is_processing_segments=False,
            worker_pool_manager=previews,
        ),
    )
    indicator = LoadingIndicator(window, parent)
    indicator._timer.stop()
    yield SimpleNamespace(
        app=app, parent=parent, window=window, previews=previews, indicator=indicator
    )
    parent.deleteLater()


def test_it_goes_from_the_load_to_the_new_picture_then_disappears(state):
    state.window.models_processor._models_loading = {"GFPGANv1.4"}
    state.previews.pending_single_frame_request = {}
    state.indicator.refresh()
    assert not state.indicator.isHidden()
    assert state.indicator.text() == "Loading GFPGAN-v1.4..."

    state.window.models_processor._models_loading = set()
    state.previews.pending_single_frame_request = None
    state.previews.current_single_frame_worker = SimpleNamespace(is_alive=lambda: True)
    state.indicator.refresh()
    assert state.indicator.text() == "Updating the picture..."

    state.previews.current_single_frame_worker = SimpleNamespace(is_alive=lambda: False)
    state.indicator.refresh()
    assert state.indicator.isHidden()


def test_the_parts_of_a_restorer_are_shown_as_one_name(state):
    state.window.models_processor._models_loading = {
        "OSDFaceUNet",
        "OSDFaceVAEEncoder",
        "XSeg",
    }
    assert state.indicator.current_text() == "Loading OSDFace, XSeg..."


def test_a_quick_preview_shows_nothing(state, monkeypatch):
    monkeypatch.setattr(loading_indicator, "SHOW_AFTER_SECONDS", 60)
    state.previews.pending_single_frame_request = {}
    state.indicator.refresh()
    assert state.indicator.isHidden()


def test_playback_shows_only_the_loads(state):
    state.window.video_processor.processing = True
    state.previews.pending_single_frame_request = {}
    assert state.indicator.current_text() == ""
    state.window.models_processor._models_loading = {"XSeg"}
    assert state.indicator.current_text() == "Loading XSeg..."


def test_a_segment_recording_hides_the_previews_too(state):
    state.window.video_processor.is_processing_segments = True
    state.previews.pending_single_frame_request = {}
    assert state.indicator.current_text() == ""


def test_it_survives_a_window_being_built_or_closed(state):
    state.window.models_processor = state.window.video_processor = None
    state.indicator.refresh()
    assert state.indicator.isHidden()
    state.indicator._timer.start(1000)
    state.indicator.stop()
    assert not state.indicator._timer.isActive()


def test_a_long_text_stays_inside_a_narrow_picture(state):
    state.parent.resize(120, 100)
    state.window.models_processor._models_loading = {"GFPGANv1.4", "GPENBFR2048"}
    state.indicator.refresh()
    assert state.indicator.text().endswith("…")
    assert state.indicator.geometry().right() < 120
    state.parent.resize(800, 600)
    state.indicator.refresh()
    assert state.indicator.text() == "Loading GFPGAN-v1.4, GPEN-2048..."


def test_the_time_per_step_is_only_shown_when_asked_for(state, monkeypatch):
    monkeypatch.setattr(
        loading_indicator.step_times,
        "read",
        lambda: (20.0, {"Swap (Inswapper128)": 10.0, "GPEN-1024": 39.96, "Tiny": 0.04}),
    )
    shown = loading_indicator.StepTimesIndicator(state.parent)
    shown._timer.stop()
    shown.refresh()
    assert shown.isHidden()

    loading_indicator.step_times.set_enabled(True)
    shown.refresh()
    assert not shown.isHidden()
    text = shown.text()
    assert "50 ms per frame (20.0 fps), last playback" in text
    assert text.index("GPEN-1024") < text.index("Swap (Inswapper128)")
    assert "Tiny" not in text

    monkeypatch.setattr(loading_indicator.step_times, "playing", lambda: True)
    shown.refresh()
    assert "50 ms per frame (20.0 fps)" in shown.text()
    assert "last playback" not in shown.text()

    # On the right, away from the text about the models being loaded.
    assert shown.x() + shown.width() == state.parent.width() - 6
    state.parent.resize(1000, 600)
    shown.refresh()
    assert shown.x() + shown.width() == 1000 - 6

    shown.stop()
    assert shown.isHidden()
    assert not loading_indicator.step_times.enabled
