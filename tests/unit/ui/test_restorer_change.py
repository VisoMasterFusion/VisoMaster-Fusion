"""Changing the face restorer must never make the interface wait."""

import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

# Follow the application import order: UI action/layout modules are cyclic.
from app.ui.main_ui import control_actions
from app.processors import restorer_updater
from app.processors.video_utils import worker_pool_manager

MODELS = {
    "CodeFormer": "CodeFormer",
    "GPEN-512": "GPENBFR512",
    "GFPGAN-v1.4": "GFPGANv1.4",
    "OSDFace": "OSDFace",
}


@pytest.fixture
def window(monkeypatch) -> Any:
    monkeypatch.setattr(restorer_updater, "SETTLE_SECONDS", 0.05)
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
        video_processor=SimpleNamespace(
            processing=False,
            worker_pool_manager=SimpleNamespace(current_single_frame_worker=None),
        ),
    )


def _choose(window, name: str) -> None:
    window.current_widget_parameters.update(
        FaceRestorerEnableToggle=True, FaceRestorerTypeSelection=name
    )
    control_actions.handle_model_selection_change(
        window, name, "FaceRestorerTypeSelection"
    )


def _wait_for_updates(window) -> None:
    thread = window._restorer_updater._thread
    if thread is not None:
        thread.join(10)
        assert not thread.is_alive()
    assert not window._restorer_updater.pending


def _loaded(window) -> list[str]:
    return [call.args[0] for call in window.models_processor.load_model.call_args_list]


def test_only_the_last_choice_is_loaded_by_a_single_thread(window):
    for name in MODELS:
        _choose(window, name)
    _choose(window, "GFPGAN-v1.4")
    assert [t.name for t in threading.enumerate()].count("RestorerUpdate") == 1
    assert window.function_worker.face_restorers.active_model_slot1 == "GFPGANv1.4"
    _wait_for_updates(window)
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
    _wait_for_updates(window)
    assert _loaded(window) == ["CodeFormer", "GFPGANv1.4"]


def test_the_previous_restorer_is_released_before_the_next_load(window):
    _choose(window, "CodeFormer")
    _wait_for_updates(window)
    calls = [call[0] for call in window.models_processor.method_calls]
    assert calls == ["purge_unused_restorers", "is_model_active_in_ui", "load_model"]


def test_the_release_waits_for_the_preview_still_running(window):
    finish = threading.Event()
    preview = threading.Thread(target=finish.wait, args=(10,))
    preview.start()
    window.video_processor.worker_pool_manager.current_single_frame_worker = preview
    _choose(window, "CodeFormer")
    time.sleep(0.3)
    window.models_processor.purge_unused_restorers.assert_not_called()
    finish.set()
    _wait_for_updates(window)
    assert _loaded(window) == ["CodeFormer"]


def test_the_next_preview_starts_once_the_restorer_is_changed(window, monkeypatch):
    """Started before, it would load the new restorer next to the old one."""
    finish = threading.Event()
    window.models_processor.load_model.side_effect = lambda _name: finish.wait(10)
    _choose(window, "CodeFormer")

    launched = []
    previews: Any = SimpleNamespace(
        main_window=window,
        pending_single_frame_request={"frame_number": 1, "frame": 0, "generation": 1},
        current_single_frame_worker=None,
        single_frame_handoff_timer=MagicMock(),
        _trigger_smart_single_frame_gc=lambda: None,
        _launch_async_single_frame_worker=lambda *args: launched.append(args),
    )
    tick = worker_pool_manager.WorkerPoolManager._try_start_pending_single_frame_worker
    tick(previews)
    assert launched == [] and previews.pending_single_frame_request is not None
    previews.single_frame_handoff_timer.stop.assert_not_called()
    finish.set()
    _wait_for_updates(window)
    tick(previews)
    assert launched == [(1, 0, 1)]


def test_a_new_choice_stops_a_restorer_made_of_several_models(window):
    def load(name):
        if name.startswith("OSDFace"):
            _choose(window, "GPEN-512")

    window.models_processor.load_model.side_effect = lambda name: load(name) or object()
    _choose(window, "OSDFace")
    _wait_for_updates(window)
    assert len(_loaded(window)) == 2
    assert _loaded(window)[-1] == "GPENBFR512"


def test_a_cancelled_change_loads_nothing(window):
    _choose(window, "CodeFormer")
    restorer_updater.cancel_restorer_update(window)
    _wait_for_updates(window)
    assert window.models_processor.method_calls == []


def test_a_recording_releases_the_old_restorer_before_it_starts(window):
    _choose(window, "CodeFormer")
    restorer_updater.finish_restorer_update(window)
    window.models_processor.purge_unused_restorers.assert_called_once_with()
    assert not restorer_updater.is_restorer_update_pending(window)
    _wait_for_updates(window)
    window.models_processor.purge_unused_restorers.assert_called_once_with()
    restorer_updater.finish_restorer_update(window)  # Nothing left to do
    window.models_processor.purge_unused_restorers.assert_called_once_with()


def test_closing_waits_for_the_load_and_starts_no_other(window):
    loading, ended = threading.Event(), threading.Event()

    def load(_name):
        loading.set()
        time.sleep(0.2)
        ended.set()
        return object()

    window.models_processor.load_model.side_effect = load
    _choose(window, "OSDFace")
    assert loading.wait(10)
    restorer_updater.close_restorer_updater(window)
    assert ended.is_set() and len(_loaded(window)) == 1


def test_settings_applied_as_a_batch_are_read_once_complete(window):
    window._batch_update_in_progress = True
    _choose(window, "CodeFormer")
    time.sleep(0.2)
    assert window.models_processor.method_calls == []
    window.current_widget_parameters = {  # A workspace replaces the parameters
        "FaceRestorerEnableToggle": True,
        "FaceRestorerTypeSelection": "GPEN-512",
    }
    window._batch_update_in_progress = False
    _wait_for_updates(window)
    assert _loaded(window) == ["GPENBFR512"]


def test_a_restorer_no_longer_active_is_not_loaded(window):
    window.models_processor.is_model_active_in_ui.return_value = False
    _choose(window, "CodeFormer")
    _wait_for_updates(window)
    assert _loaded(window) == []


def test_clearing_the_memory_cancels_the_change(window):
    window.video_processor.stop_processing = MagicMock()
    window.function_worker.clear_gpu_memory = MagicMock()
    window.swapfacesButton = window.editFacesButton = MagicMock()
    window.videoSeekSlider = MagicMock()
    _choose(window, "CodeFormer")
    control_actions.clear_gpu_memory(window)
    assert not window._restorer_updater.pending
    _wait_for_updates(window)
    assert _loaded(window) == []


def test_switching_off_releases_without_loading(window):
    window.current_widget_parameters.update(
        FaceRestorerEnableToggle=False, FaceRestorerTypeSelection="CodeFormer"
    )
    window.function_worker.face_restorers.active_model_slot1 = "CodeFormer"
    control_actions.handle_restorer_state_change(
        window, False, "FaceRestorerEnableToggle"
    )
    _wait_for_updates(window)
    assert window.function_worker.face_restorers.active_model_slot1 is None
    assert _loaded(window) == []
    window.models_processor.purge_unused_restorers.assert_called()


def test_a_model_shared_by_both_slots_is_loaded_once(window):
    window.current_widget_parameters.update(
        FaceRestorerEnable2Toggle=True, FaceRestorerType2Selection="CodeFormer"
    )
    _choose(window, "CodeFormer")
    _wait_for_updates(window)
    assert _loaded(window) == ["CodeFormer"]


def test_a_failed_load_does_not_prevent_the_next_one(window, capsys):
    window.models_processor.load_model.side_effect = [RuntimeError("no memory"), None]
    _choose(window, "CodeFormer")
    _wait_for_updates(window)
    assert "no memory" in capsys.readouterr().out
    _choose(window, "GPEN-512")
    _wait_for_updates(window)
    assert _loaded(window) == ["CodeFormer", "GPENBFR512"]
