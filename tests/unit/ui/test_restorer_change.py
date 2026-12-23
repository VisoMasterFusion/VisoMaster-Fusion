"""Changing the face restorer must never make the interface wait."""

import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

# Follow the application import order: UI action/layout modules are cyclic.
from app.ui.main_ui import control_actions

MODELS = {
    "CodeFormer": "CodeFormer",
    "GPEN-512": "GPENBFR512",
    "GFPGAN-v1.4": "GFPGANv1.4",
}


@pytest.fixture
def window(monkeypatch) -> Any:
    monkeypatch.setattr(control_actions, "RESTORER_SETTLE_SECONDS", 0.05)
    monkeypatch.setattr(control_actions, "common_widget_actions", MagicMock())
    restorers = SimpleNamespace(
        model_map=MODELS,
        _slot_lock=threading.Lock(),
        active_model_slot1=None,
        active_model_slot2=None,
    )
    return SimpleNamespace(
        models_processor=MagicMock(),
        function_worker=SimpleNamespace(face_restorers=restorers),
        current_widget_parameters={},
    )


def _choose(window, name: str) -> None:
    window.current_widget_parameters.update(
        FaceRestorerEnableToggle=True, FaceRestorerTypeSelection=name
    )
    control_actions.handle_model_selection_change(
        window, name, "FaceRestorerTypeSelection"
    )


def _wait_for_updates() -> None:
    for thread in threading.enumerate():
        if thread.name == "RestorerUpdate":
            thread.join(10)
            assert not thread.is_alive()


def _loaded(window) -> list[str]:
    return [call.args[0] for call in window.models_processor.load_model.call_args_list]


def test_only_the_last_choice_is_loaded(window):
    for name in MODELS:
        _choose(window, name)
    assert window.function_worker.face_restorers.active_model_slot1 == "GFPGANv1.4"
    _wait_for_updates()
    assert _loaded(window) == ["GFPGANv1.4"]


def test_a_slow_load_neither_blocks_the_interface_nor_the_next_choices(window):
    loading, finish = threading.Event(), threading.Event()

    def load(name):
        if name == "CodeFormer":
            loading.set()
            assert finish.wait(10)

    window.models_processor.load_model.side_effect = load
    _choose(window, "CodeFormer")
    assert loading.wait(10)
    started = time.perf_counter()
    _choose(window, "GPEN-512")
    _choose(window, "GFPGAN-v1.4")
    assert time.perf_counter() - started < 1
    finish.set()
    _wait_for_updates()
    assert _loaded(window) == ["CodeFormer", "GFPGANv1.4"]


def test_the_previous_restorer_is_released_before_the_next_load(window):
    _choose(window, "CodeFormer")
    _wait_for_updates()
    calls = [call[0] for call in window.models_processor.method_calls]
    assert calls == ["purge_unused_restorers", "load_model", "purge_unused_restorers"]


def test_switching_off_releases_without_loading(window):
    window.current_widget_parameters.update(
        FaceRestorerEnableToggle=False, FaceRestorerTypeSelection="CodeFormer"
    )
    window.function_worker.face_restorers.active_model_slot1 = "CodeFormer"
    control_actions.handle_restorer_state_change(
        window, False, "FaceRestorerEnableToggle"
    )
    _wait_for_updates()
    assert window.function_worker.face_restorers.active_model_slot1 is None
    assert _loaded(window) == []
    window.models_processor.purge_unused_restorers.assert_called()


def test_a_model_shared_by_both_slots_is_loaded_once(window):
    window.current_widget_parameters.update(
        FaceRestorerEnable2Toggle=True, FaceRestorerType2Selection="CodeFormer"
    )
    _choose(window, "CodeFormer")
    _wait_for_updates()
    assert _loaded(window) == ["CodeFormer"]


def test_a_failed_load_does_not_prevent_the_next_one(window, capsys):
    window.models_processor.load_model.side_effect = [RuntimeError("no memory"), None]
    _choose(window, "CodeFormer")
    _wait_for_updates()
    assert "no memory" in capsys.readouterr().out
    _choose(window, "GPEN-512")
    _wait_for_updates()
    assert _loaded(window) == ["CodeFormer", "GPENBFR512"]
