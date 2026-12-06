"""Unit tests for MainWindow key handling, closeEvent, dock restore, and model lists."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from PySide6 import QtCore

from app.ui import main_ui


def test_escape_exits_theatre_mode_directly_when_combined_mode_is_enabled(monkeypatch):
    theatre_toggle = MagicMock()
    fullscreen_toggle = MagicMock()
    monkeypatch.setattr(
        main_ui.video_control_actions, "toggle_theatre_mode", theatre_toggle
    )
    monkeypatch.setattr(
        main_ui.video_control_actions, "view_fullscreen", fullscreen_toggle
    )

    main_window = SimpleNamespace(
        control={"TheatreModeUsesFullscreenToggle": True},
        is_theatre_mode=True,
        isFullScreen=lambda: True,
    )
    event = SimpleNamespace(key=lambda: QtCore.Qt.Key_Escape)

    main_ui.MainWindow.keyPressEvent(main_window, event)

    theatre_toggle.assert_called_once_with(main_window)
    fullscreen_toggle.assert_not_called()


def test_escape_keeps_existing_fullscreen_behavior_when_combined_mode_is_disabled(
    monkeypatch,
):
    theatre_toggle = MagicMock()
    fullscreen_toggle = MagicMock()
    monkeypatch.setattr(
        main_ui.video_control_actions, "toggle_theatre_mode", theatre_toggle
    )
    monkeypatch.setattr(
        main_ui.video_control_actions, "view_fullscreen", fullscreen_toggle
    )

    main_window = SimpleNamespace(
        control={"TheatreModeUsesFullscreenToggle": False},
        is_theatre_mode=True,
        isFullScreen=lambda: True,
    )
    event = SimpleNamespace(key=lambda: QtCore.Qt.Key_Escape)

    main_ui.MainWindow.keyPressEvent(main_window, event)

    fullscreen_toggle.assert_called_once_with(main_window)
    theatre_toggle.assert_not_called()


def _create_isolated_main_window(monkeypatch, tmp_path):
    """Instantiate a real MainWindow with processor stubs and isolated workspace path."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class _DummySignal:
        def connect(self, *_args, **_kwargs):
            pass

    class _StubModelsProcessor:
        def __init__(self, _mw):
            self.show_build_dialog = _DummySignal()
            self.hide_build_dialog = _DummySignal()
            self.provider_name = "CPU"
            self.device = "cpu"
            self.dfm_models = {}
            self.current_landmark_model_name = None

        def get_gpu_memory(self):
            return 0, 0

        def __getattr__(self, _name):
            return MagicMock()

    class _StubFunctionWorker:
        def __init__(self, _mp):
            self.face_restorers = MagicMock()

        def __getattr__(self, _name):
            return MagicMock()

    class _StubVideoProcessor:
        def __init__(self, _mw):
            self.processing = False
            self.recording = False
            self.media_path = None
            self.file_type = None
            self.media_capture = None
            self.current_frame_number = 0
            self.max_frame_number = 0
            self.frame_display_signal = _DummySignal()
            self.webcam_frame_display_signal = _DummySignal()
            self.single_frame_display_signal = _DummySignal()
            self.play_timer = QtCore.QTimer()
            self.fps = 30.0
            self.num_threads = 1

        def stop_processing(self, *_args, **_kwargs):
            return False

        def stop_capturing(self):
            pass

        def process_current_frame(self):
            pass

        def stop_live_sound(self):
            pass

        def set_number_of_threads(self, n):
            self.num_threads = n

        def __getattr__(self, _name):
            return MagicMock()

    monkeypatch.setattr(main_ui, "ModelsProcessor", _StubModelsProcessor)
    monkeypatch.setattr(main_ui, "FunctionWorker", _StubFunctionWorker)
    monkeypatch.setattr(main_ui, "VideoProcessor", _StubVideoProcessor)
    monkeypatch.setattr(main_ui.MainWindow, "load_last_workspace", lambda self: None)

    window = main_ui.MainWindow(gpu_id=0)
    window.quit_without_saving = True
    window.last_workspace_path = tmp_path / "last_workspace.json"
    return app, window


def test_dock_layout_restores_left_and_right_widths_after_async_maximize(
    monkeypatch, tmp_path
):
    app, w1 = _create_isolated_main_window(monkeypatch, tmp_path)
    w2 = None
    try:
        w1.resize(2560, 1369)
        w1.show()
        for _ in range(5):
            app.processEvents()
        w1.resizeDocks(
            [w1.input_Target_DockWidget, w1.controlOptionsDockWidget],
            [420, 600],
            QtCore.Qt.Orientation.Horizontal,
        )
        for _ in range(5):
            app.processEvents()
        assert w1.input_Target_DockWidget.width() == 420
        assert w1.controlOptionsDockWidget.width() == 600
        saved_state = w1.saveState()

        _, w2 = _create_isolated_main_window(monkeypatch, tmp_path)
        fake_screen = SimpleNamespace(
            availableGeometry=lambda: QtCore.QRect(0, 0, 2560, 1400),
            geometry=lambda: QtCore.QRect(0, 0, 2560, 1440),
        )
        monkeypatch.setattr(w2, "screen", lambda: fake_screen)
        monkeypatch.setattr(w2, "isMaximized", lambda: True)
        monkeypatch.setattr(w2, "isFullScreen", lambda: False)

        w2.resize(1690, 1010)
        w2.show()
        w2.schedule_dock_state_restore(
            saved_state,
            expect_maximized=True,
            expect_fullscreen=False,
        )
        for _ in range(5):
            app.processEvents()
        assert w2._pending_dock_state is not None

        w2.resize(2560, 1369)
        for _ in range(10):
            app.processEvents()

        assert w2._pending_dock_state is None
        assert w2.input_Target_DockWidget.width() == 420
        assert w2.controlOptionsDockWidget.width() == 600

        w2.resizeDocks(
            [w2.input_Target_DockWidget, w2.controlOptionsDockWidget],
            [310, 480],
            QtCore.Qt.Orientation.Horizontal,
        )
        for _ in range(10):
            app.processEvents()
        assert w2.input_Target_DockWidget.width() == 310
        assert w2.controlOptionsDockWidget.width() == 480
    finally:
        for win in (w1, w2):
            if win is not None:
                win.quit_without_saving = True
                win.hide()
                win.deleteLater()
        app.processEvents()


def test_close_event_stops_background_tasks_and_closes_editor(qapp, monkeypatch):
    from PySide6 import QtGui
    from app.ui.widgets.actions import list_view_actions

    monkeypatch.setattr(list_view_actions, "stop_filter_workers", lambda *a: None)
    monkeypatch.setattr(
        list_view_actions, "clear_stop_loading_input_media", lambda *a, **k: None
    )
    monkeypatch.setattr(
        list_view_actions, "clear_stop_loading_target_media", lambda *a, **k: None
    )
    monkeypatch.setattr(
        list_view_actions, "wait_for_retiring_loader_workers", lambda *a: None
    )
    monkeypatch.setattr(
        list_view_actions, "_dispose_target_media_buttons", lambda *a: None
    )

    watch_timer = MagicMock()
    poll_timer = MagicMock()
    scan_worker = MagicMock(isRunning=MagicMock(return_value=True))
    job_proc = MagicMock(isRunning=MagicMock(return_value=True))
    emb_editor = MagicMock()

    mw = SimpleNamespace(
        _target_folder_watch_timer=watch_timer,
        _target_folder_poll_timer=poll_timer,
        scan_issue_worker=scan_worker,
        job_processor=job_proc,
        embedding_editor_window=emb_editor,
        video_processor=MagicMock(),
        quit_without_saving=True,
    )
    ev = QtGui.QCloseEvent()
    main_ui.MainWindow.closeEvent(mw, ev)
    assert ev.isAccepted()
    watch_timer.stop.assert_called_once()
    poll_timer.stop.assert_called_once()
    scan_worker.cancel.assert_called_once()
    job_proc.request_cancel.assert_called_once()
    emb_editor.close.assert_called_once()


def test_populate_model_file_selection_widget_no_unbound_placeholder(qapp, tmp_path):
    from app.ui.widgets import widget_components

    (tmp_path / "model_a.dfm").write_bytes(b"a")
    (tmp_path / "model_b.dfm").write_bytes(b"b")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    mw = main_ui.MainWindow.__new__(main_ui.MainWindow)
    mw.control = {}
    mw.parameter_widgets = {}
    combo = widget_components.SelectionBox(
        main_window=mw, widget_name="DFMModelSelection", group_layout_data={}
    )
    mw.parameter_widgets["DFMModelSelection"] = combo

    main_ui.MainWindow._populate_model_file_selection_widget(
        mw, "DFMModelSelection", tmp_path, "", ".dfm"
    )
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "model_a.dfm",
        "model_b.dfm",
    ]
    assert mw.control["DFMModelSelection"] == "model_a.dfm"
    assert combo.currentText() == "model_a.dfm"

    main_ui.MainWindow._populate_model_file_selection_widget(
        mw, "DFMModelSelection", empty_dir, "", ".dfm"
    )
    assert mw.control["DFMModelSelection"] == ""
    assert combo.currentText() == "No dfm models found"
