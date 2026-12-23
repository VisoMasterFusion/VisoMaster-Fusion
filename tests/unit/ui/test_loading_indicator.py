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
    previews = SimpleNamespace(
        current_single_frame_worker=None, pending_single_frame_request=None
    )
    window: Any = SimpleNamespace(
        models_processor=SimpleNamespace(_models_loading=set()),
        video_processor=SimpleNamespace(processing=False, worker_pool_manager=previews),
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
