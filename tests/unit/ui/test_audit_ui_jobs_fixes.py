"""Regression tests for Subsystem 4 (UI, State Management, Jobs, Presets & Card Manager) audit fixes."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PySide6 import QtCore, QtGui, QtWidgets

from app.helpers.miscellaneous import ParametersDict


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# C-10: FaceAlignmentInterpolationSelection & unrecognized widget guard
# ---------------------------------------------------------------------------
def test_c10_swapper_layout_uses_selection_suffix_and_layout_rejects_unknown_key(qapp):
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA
    from app.ui.widgets.actions import layout_actions

    swapper_group = SWAPPER_LAYOUT_DATA["Swapper"]
    assert "FaceAlignmentInterpolationSelection" in swapper_group
    assert "FaceAlignmentInterpolation" not in swapper_group

    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *a, **k: None,
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    bad_layout = {
        "BadGroup": {
            "MysteryWidget": {
                "level": 1,
                "label": "Mystery",
                "default": "x",
                "help": "help",
            }
        }
    }
    with pytest.raises(
        ValueError, match="Unrecognized widget type for key: MysteryWidget"
    ):
        layout_actions.add_widgets_to_tab_layout(
            mw, bad_layout, layout_widget, "parameter"
        )


# ---------------------------------------------------------------------------
# H-24: onchange_int_slider reads slider.value() and blocks line_edit signals
# ---------------------------------------------------------------------------
def test_h24_int_slider_debounce_reads_actual_value_and_blocks_line_edit_signals(
    qapp, monkeypatch
):
    from app.ui.widgets.actions import common_actions, layout_actions

    recorded = []
    monkeypatch.setattr(
        common_actions,
        "update_parameter",
        lambda mw, name, val, **kw: recorded.append((name, val, kw)),
    )

    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *a, **k: None,
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    layout_data = {
        "Group": {
            "TestIntSlider": {
                "level": 1,
                "label": "Test Int",
                "min_value": "0",
                "max_value": "100",
                "default": "10",
                "step": 1,
                "help": "help",
            }
        }
    }
    layout_actions.add_widgets_to_tab_layout(
        mw, layout_data, layout_widget, "parameter"
    )
    slider = mw.parameter_widgets["TestIntSlider"]
    slider.setValue(42)
    recorded.clear()
    text_changed_calls = []
    slider.line_edit.textChanged.connect(lambda txt: text_changed_calls.append(txt))

    # Fire debounce timeout directly (passes no args -> default new_value=False)
    slider.debounce_timer.timeout.emit()

    assert recorded == [("TestIntSlider", 42, {"enable_refresh_frame": True})]
    assert slider.line_edit.text() == "42"
    assert text_changed_calls == []


# ---------------------------------------------------------------------------
# H-25: cur_selected_target_face_button cleared to None & safely guarded
# ---------------------------------------------------------------------------
def test_h25_clear_target_faces_and_reaging_guards(qapp, monkeypatch):
    from app.ui.widgets.actions import (
        card_actions,
        control_actions,
        common_actions,
        video_control_actions,
    )

    monkeypatch.setattr(
        common_actions,
        "set_widgets_values_using_face_id_parameters",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(common_actions, "refresh_frame", lambda *a, **k: None)
    monkeypatch.setattr(
        video_control_actions, "update_scan_review_button_states", lambda *a, **k: None
    )
    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *a, **k: False
    )

    mw = SimpleNamespace(
        target_faces={},
        parameters={},
        targetFacesList=MagicMock(),
        cur_selected_target_face_button=MagicMock(),
        current_kv_tensors_map={"k": "v"},
        selected_target_face_id="f1",
        video_processor=SimpleNamespace(ui_state_is_dirty=False, processing=False),
        swapfacesButton=MagicMock(isChecked=MagicMock(return_value=True)),
    )
    card_actions.clear_target_faces(mw, refresh_frame=False)
    assert mw.cur_selected_target_face_button is None
    assert mw.current_kv_tensors_map is None

    # Safe when None or legacy False
    mw.cur_selected_target_face_button = None
    control_actions.apply_face_reaging(mw)
    control_actions.handle_face_reaging_toggle_change(mw, False)

    mw.cur_selected_target_face_button = False
    control_actions.apply_face_reaging(mw)
    control_actions.handle_face_reaging_toggle_change(mw, False)


# ---------------------------------------------------------------------------
# H-26a: ParameterText gets data_type, exec_function, exec_function_args
# ---------------------------------------------------------------------------
def test_h26a_parameter_text_attributes_populated(qapp):
    from app.ui.widgets.actions import layout_actions

    sentinel_fn = lambda *a: None
    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *a, **k: None,
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    layout_data = {
        "Group": {
            "SampleText": {
                "level": 1,
                "label": "Sample",
                "default": "abc",
                "width": 100,
                "help": "help",
                "exec_function": sentinel_fn,
                "exec_function_args": ["arg1"],
            }
        }
    }
    layout_actions.add_widgets_to_tab_layout(mw, layout_data, layout_widget, "control")
    widget = mw.parameter_widgets["SampleText"]
    assert widget.data_type == "control"
    assert widget.exec_function is sentinel_fn
    assert widget.exec_function_args == ["arg1"]


# ---------------------------------------------------------------------------
# H-26c: handle_unload_request keeps active primary + secondary ArcFace models
# ---------------------------------------------------------------------------
def test_h26c_handle_unload_request_keeps_active_swapper_arcface_models(monkeypatch):
    from app.ui import main_ui
    from app.ui.widgets.actions import common_actions

    monkeypatch.setattr(
        common_actions, "update_gpu_memory_progressbar", lambda mw: None
    )

    arcface_map = {
        "CSCS": "CSCSArcFace",
        "Inswapper128": "Inswapper128ArcFace",
        "SimSwap512": "SimSwapArcFace",
    }
    unloaded = []
    mw = SimpleNamespace(
        parameters={
            "f1": {
                "SwapModelSelection": "CSCS",
                "SecondarySwapperEnableToggle": True,
                "SecondarySwapModelSelection": "Inswapper128",
            }
        },
        current_widget_parameters={"SwapModelSelection": "Inswapper128"},
        function_worker=SimpleNamespace(get_arcface_model=lambda s: arcface_map[s]),
        models_processor=SimpleNamespace(unload_model=lambda m: unloaded.append(m)),
    )

    main_ui.MainWindow.handle_unload_request(
        mw,
        ["CSCSArcFace", "CSCSIDArcFace", "Inswapper128ArcFace", "SimSwapArcFace"],
    )
    assert unloaded == ["SimSwapArcFace"]


# ---------------------------------------------------------------------------
# H-27: JobProcessor finally all_jobs_done_signal, load error abort, queued stop
# ---------------------------------------------------------------------------
def test_h27_job_processor_always_emits_done_and_aborts_on_load_error(qapp, tmp_path):
    from app.ui.widgets.actions import job_manager_actions

    mw = SimpleNamespace(
        project_root_path=tmp_path,
        video_processor=SimpleNamespace(
            processing_started_signal=MagicMock(),
            processing_stopped_signal=MagicMock(),
            processing_heartbeat_signal=MagicMock(),
            stop_processing=MagicMock(),
        ),
        buttonMediaRecord=QtWidgets.QPushButton(),
    )
    proc = job_manager_actions.JobProcessor(mw, jobs_to_process=["job1"])
    proc.MASTER_ASSETS_LOAD_TIMEOUT = 0.05
    proc.JOB_START_TIMEOUT = 0.05

    done_calls = []
    failed_calls = []
    stop_calls = []
    proc.all_jobs_done_signal.connect(lambda: done_calls.append(True))
    proc.job_failed_signal.connect(lambda j, m: failed_calls.append((j, m)))
    proc.stop_processing_signal.connect(lambda untoggle: stop_calls.append(untoggle))

    # 1. Start timeout marshals stop_processing via signal instead of calling directly
    ok = proc._trigger_and_wait_for_processing("job1")
    assert ok is False
    assert stop_calls == [True]
    mw.video_processor.stop_processing.assert_not_called()

    # 2. Master asset load error aborts and still emits all_jobs_done_signal
    proc._analyze_job_batch = lambda: {
        "target_medias_data": [],
        "input_faces_data": {},
        "embeddings_data": {},
    }
    proc.job_data_list = [{"job_name_internal": "job1"}]

    def fail_master_load(_data):
        proc.master_assets_load_error = "boom"
        proc.master_assets_loaded_event.set()

    proc.load_master_assets_signal.connect(fail_master_load)
    proc.run()
    assert len(done_calls) == 1
    assert any("boom" in msg for _, msg in failed_calls)


# ---------------------------------------------------------------------------
# H-28: kv_map_list & multi-tab embeddings serialization/deserialization
# ---------------------------------------------------------------------------
def test_h28_job_embeddings_preserve_kv_map_list_and_tabs(tmp_path, monkeypatch):
    from app.ui.widgets.actions import (
        job_manager_actions,
        list_view_actions,
        save_load_actions,
    )

    monkeypatch.setattr(
        save_load_actions, "sanitize_markers_dictionary", lambda mw, m: m
    )
    monkeypatch.setattr(save_load_actions, "sanitize_state_dictionary", lambda d, s: d)

    emb_tab0 = SimpleNamespace(
        embedding_name="Emb0",
        embedding_store={"arc": np.array([1.0, 2.0])},
        kv_map_list=[{"layer0": torch.tensor([1.0])}],
        kv_map=None,
    )
    emb_tab1 = SimpleNamespace(
        embedding_name="Emb1",
        embedding_store={"arc": np.array([3.0, 4.0])},
        kv_map_list=None,
        kv_map={"layer0": torch.tensor([2.0])},
    )

    mw = SimpleNamespace(
        project_root_path=tmp_path,
        input_faces={},
        target_faces={},
        target_videos={},
        merged_embeddings={"e0": emb_tab0},
        embedding_tab_states=[
            {"filename": "tab0.json", "embeddings": {"e0": emb_tab0}},
            {"filename": "tab1.json", "embeddings": {"e1": emb_tab1}},
        ],
        embeddingTabs=None,
        selected_video_button=None,
        selected_target_face_id=None,
        markers={},
        control={},
        issue_frames_by_face={},
        dropped_frames=set(),
        parameter_section_states={},
        job_marker_pairs=[],
        swapfacesButton=MagicMock(isChecked=MagicMock(return_value=False)),
        editFacesButton=MagicMock(isChecked=MagicMock(return_value=False)),
        last_target_media_folder_path="",
        last_input_media_folder_path="",
        loaded_embedding_filename="",
    )

    data = job_manager_actions._serialize_job_data(mw)
    assert set(data["embeddings_data"].keys()) == {"e0", "e1"}
    assert "embedding_tabs_state" in data
    assert len(data["embedding_tabs_state"]["tabs"]) == 2

    # Reload into a fresh mock window
    restored_buttons = {}

    def fake_add_embed(win, name, store, embedding_id=None):
        btn = SimpleNamespace(
            embedding_name=name, embedding_store=store, kv_map=None, kv_map_list=None
        )
        win.merged_embeddings[embedding_id] = btn
        restored_buttons[embedding_id] = btn

    monkeypatch.setattr(
        list_view_actions, "create_and_add_embed_button_to_list", fake_add_embed
    )
    monkeypatch.setattr(
        list_view_actions, "restore_embedding_tabs_state", lambda *a, **k: None
    )

    mw2 = SimpleNamespace(merged_embeddings={}, embedding_tab_states=[])
    job_manager_actions._load_job_embeddings(mw2, data)
    assert restored_buttons["e0"].kv_map_list is not None
    assert restored_buttons["e1"].kv_map is not None


# ---------------------------------------------------------------------------
# H-30: delete_all_target_media_to_trash releases sound & capture before trash
# ---------------------------------------------------------------------------
def test_h30_delete_all_target_media_releases_handles_before_trash(
    tmp_path, monkeypatch
):
    from app.ui.widgets.actions import list_view_actions, target_videos_list_actions

    f = tmp_path / "clip.mp4"
    f.write_bytes(b"data")
    events = []

    fake_cap = SimpleNamespace(
        isOpened=lambda: True, release=lambda: events.append("cap_release")
    )
    btn = SimpleNamespace(
        media_path=str(f),
        is_webcam=False,
        media_capture=fake_cap,
        remove_target_media_from_list=lambda: events.append("remove_btn"),
    )
    mw = SimpleNamespace(
        control={"SkipClearConfirmationToggle": True},
        target_videos={"m1": btn},
        target_faces={},
        selected_video_button=btn,
        targetVideosList=None,
        scene=MagicMock(),
        graphicsViewFrame=MagicMock(),
        placeholder_update_signal=MagicMock(),
        videoSeekSlider=MagicMock(),
        videoSeekLineEdit=MagicMock(),
        video_processor=SimpleNamespace(
            stop_processing=lambda: events.append("stop_proc"),
            media_pipeline=SimpleNamespace(
                release_live_sound_source=lambda: events.append("release_sound")
            ),
            media_capture=None,
            _clear_single_frame_preview_caches=lambda: None,
        ),
    )

    import send2trash as send2trash_mod

    monkeypatch.setattr(
        list_view_actions, "clear_stop_loading_target_media", lambda *a, **k: None
    )
    monkeypatch.setattr(
        send2trash_mod, "send2trash", lambda p: events.append(f"trash:{p}")
    )
    monkeypatch.setattr(
        target_videos_list_actions,
        "update_target_folder_button_tooltip",
        lambda *a: None,
    )

    list_view_actions.delete_all_target_media_to_trash(mw)
    assert events.index("release_sound") < events.index(f"trash:{f}")
    assert events.index("cap_release") < events.index(f"trash:{f}")


# ---------------------------------------------------------------------------
# H-31a: videoSeekSliderLineEditEventFilter clamps & handles non-numeric input
# ---------------------------------------------------------------------------
def test_h31a_seek_line_edit_event_filter_handles_bad_and_out_of_range_values(
    qapp, monkeypatch
):
    from app.ui.widgets import event_filters
    from app.ui.widgets.actions import video_control_actions

    monkeypatch.setattr(video_control_actions, "is_issue_scan_active", lambda mw: False)

    slider = QtWidgets.QSlider()
    slider.setRange(0, 50)
    slider.setValue(12)
    mw = SimpleNamespace(
        videoSeekSlider=slider,
        video_processor=SimpleNamespace(
            max_frame_number=50, process_current_frame=MagicMock()
        ),
    )
    filt = event_filters.videoSeekSliderLineEditEventFilter(mw)
    le = QtWidgets.QLineEdit()
    enter_ev = QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier
    )

    for text, expected in [("", 12), ("abc", 12), ("-5", 0), ("999", 50), ("25", 25)]:
        le.setText(text)
        assert filt.eventFilter(le, enter_ev) is True
        assert slider.value() == expected
        assert le.text() == str(expected)


# ---------------------------------------------------------------------------
# H-31b: prompt_job_name guards missing/None media_path
# ---------------------------------------------------------------------------
def test_h31b_prompt_job_name_guards_missing_media_path(monkeypatch):
    from app.ui.widgets.actions import job_manager_actions

    warnings = []
    monkeypatch.setattr(
        job_manager_actions.QMessageBox,
        "warning",
        lambda *a, **k: warnings.append(a[1]),
    )
    tf = SimpleNamespace(assigned_input_faces={"i1": {}}, assigned_merged_embeddings={})
    mw = SimpleNamespace(
        target_faces={"f1": tf},
        control={"OutputMediaFolder": "/tmp/out"},
        video_processor=SimpleNamespace(media_path=None),
    )
    job_manager_actions.prompt_job_name(mw)
    assert warnings == ["Workspace Not Ready"]


# ---------------------------------------------------------------------------
# H-31c: save_load_actions JSON/dict validation
# ---------------------------------------------------------------------------
def test_h31c_workspace_load_handles_malformed_json_and_non_dict_root(
    tmp_path, monkeypatch
):
    from app.ui.widgets.actions import save_load_actions, video_control_actions

    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *a, **k: False
    )
    mw = SimpleNamespace()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid", encoding="utf-8")
    assert save_load_actions.get_auto_load_workspace_toggle(mw, str(bad_json)) is False
    save_load_actions.load_saved_workspace(mw, str(bad_json))  # Must not raise

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert save_load_actions.get_auto_load_workspace_toggle(mw, str(list_json)) is False
    save_load_actions.load_saved_workspace(mw, str(list_json))  # Must not raise

    bad_ctl = tmp_path / "bad_ctl.json"
    bad_ctl.write_text(json.dumps({"control": "not_a_dict"}), encoding="utf-8")
    assert save_load_actions.get_auto_load_workspace_toggle(mw, str(bad_ctl)) is False
    save_load_actions.load_saved_workspace(mw, str(bad_ctl))  # Must not raise


# ---------------------------------------------------------------------------
# M-21 & M-22: default_value, enable_refresh_frame preservation, batch refresh
# ---------------------------------------------------------------------------
def test_m21_m22_batch_control_update_and_refresh_flag_preservation(qapp, monkeypatch):
    from app.ui.widgets.actions import common_actions, layout_actions

    refreshes = []
    monkeypatch.setattr(
        common_actions, "refresh_frame", lambda mw: refreshes.append(True)
    )

    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *a, **k: None,
        videoSeekSlider=MagicMock(value=MagicMock(return_value=0)),
        markers={},
        video_processor=SimpleNamespace(
            ui_state_is_dirty=False,
            state_lock=threading.Lock(),
            feeder_control={},
        ),
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    layout_data = {
        "Group": {
            "TestToggle": {
                "level": 1,
                "label": "Test Toggle",
                "default": True,
                "help": "help",
            }
        }
    }
    layout_actions.add_widgets_to_tab_layout(mw, layout_data, layout_widget, "control")
    toggle = mw.parameter_widgets["TestToggle"]
    assert toggle.default_value is True

    # M-21: preserve pre-existing enable_refresh_frame=False
    toggle.enable_refresh_frame = False
    refreshes.clear()
    common_actions.set_control_widgets_values(mw, enable_exec_func=False)
    assert toggle.enable_refresh_frame is False
    # M-22: exactly 1 refresh_frame for the whole batch
    assert len(refreshes) == 1

    # Nested batch does not trigger extra refresh
    refreshes.clear()
    mw._batch_update_in_progress = True
    common_actions.set_control_widgets_values(mw, enable_exec_func=False)
    assert mw._batch_update_in_progress is True
    assert len(refreshes) == 0


# ---------------------------------------------------------------------------
# M-23: DRAG_DROP_FOLDER_KEY passed for files_list
# ---------------------------------------------------------------------------
def test_m23_select_media_passes_drag_drop_folder_keys_for_files_list(monkeypatch):
    from app.ui.widgets.actions import list_view_actions, target_videos_list_actions

    sortable_widgets = list_view_actions.sortable_widgets

    captured = {}
    monkeypatch.setattr(
        list_view_actions,
        "_start_target_media_worker",
        lambda mw, **kw: captured.update(kw),
    )
    monkeypatch.setattr(
        list_view_actions, "clear_stop_loading_target_media", lambda *a, **k: None
    )
    monkeypatch.setattr(
        list_view_actions.card_actions, "clear_target_faces", lambda *a, **k: None
    )
    monkeypatch.setattr(
        list_view_actions, "set_target_folder_auto_watch", lambda *a, **k: None
    )
    monkeypatch.setattr(
        target_videos_list_actions,
        "update_target_folder_button_tooltip",
        lambda *a: None,
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileNames",
        lambda *a, **k: (["a.mp4", "b.mp4"], ""),
    )

    mw = SimpleNamespace(
        control={},
        last_target_media_folder_path="",
        _loaded_target_folder_paths=[],
        _dropped_target_file_paths=[],
        targetVideosPathLineEdit=MagicMock(),
    )
    list_view_actions.select_target_medias(mw, source_type="files")
    assert captured["folder_keys"] == [
        sortable_widgets.DRAG_DROP_FOLDER_KEY,
        sortable_widgets.DRAG_DROP_FOLDER_KEY,
    ]


# ---------------------------------------------------------------------------
# M-25: Preset sanitization, OutputMediaFolder exclusion, dirty/feeder sync
# ---------------------------------------------------------------------------
def test_m25_preset_sanitization_and_apply_syncs_feeder_and_excludes_output_folder(
    tmp_path, monkeypatch
):
    from app.ui.widgets.actions import (
        common_actions,
        preset_actions,
        video_control_actions,
    )

    sanitized = preset_actions._sanitize_preset_name("../../evil:name*")
    assert ".." not in sanitized
    assert "/" not in sanitized
    assert ":" not in sanitized
    assert "*" not in sanitized

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    (presets_dir / "p1.json").write_text(json.dumps({"Sharpness": 2}), encoding="utf-8")
    (presets_dir / "p1_ctl.json").write_text(
        json.dumps({"OutputMediaFolder": "/evil/out", "ThreadsSlider": 4}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *a, **k: False
    )
    monkeypatch.setattr(
        common_actions,
        "set_widgets_values_using_face_id_parameters",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        common_actions, "set_control_widgets_values", lambda *a, **k: None
    )
    monkeypatch.setattr(common_actions, "refresh_frame", lambda *a, **k: None)
    monkeypatch.setattr(
        common_actions, "create_and_show_toast_message", lambda *a, **k: None
    )

    vp = SimpleNamespace(
        ui_state_is_dirty=False,
        state_lock=threading.Lock(),
        feeder_control={"OutputMediaFolder": "/safe/out"},
        feeder_parameters={},
    )
    mw = SimpleNamespace(
        project_root_path=tmp_path,
        presetsList=MagicMock(
            currentItem=MagicMock(return_value=SimpleNamespace(text=lambda: "p1"))
        ),
        selected_target_face_id="f1",
        parameters={"f1": ParametersDict({"Sharpness": 1}, {"Sharpness": 1})},
        default_parameters=ParametersDict({"Sharpness": 1}, {"Sharpness": 1}),
        control={"OutputMediaFolder": "/safe/out", "ThreadsSlider": 1},
        controlPresetButton=MagicMock(isChecked=MagicMock(return_value=True)),
        video_processor=vp,
    )
    preset_actions.apply_selected_preset(mw)
    assert mw.control["OutputMediaFolder"] == "/safe/out"
    assert mw.control["ThreadsSlider"] == 4
    assert vp.ui_state_is_dirty is True
    assert vp.feeder_control["ThreadsSlider"] == 4
    assert "f1" in vp.feeder_parameters


# ---------------------------------------------------------------------------
# M-26: closeEvent stops workers/timers & closes editor; IconMode restored
# ---------------------------------------------------------------------------
def test_m26_close_event_stops_background_tasks_and_restores_icon_mode(
    qapp, monkeypatch
):
    from app.ui import main_ui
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


# ---------------------------------------------------------------------------
# M-27: min_value, recursive visibility, ClipEnableToggle, EmbeddingGUI
# ---------------------------------------------------------------------------
def test_m27_lips_threshold_min_recursive_visibility_and_clip_mask(qapp, monkeypatch):
    from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA
    from app.ui.widgets.actions import common_actions, control_actions

    lips = COMMON_LAYOUT_DATA["Face expressions"][
        "FaceExpressionNormalizeLipsThresholdDecimalSlider"
    ]
    assert lips["min_value"] == "0.01"

    # Recursive visibility: Grandparent OFF hides Grandchild even if Parent is checked
    gp = QtWidgets.QCheckBox()
    gp.setChecked(False)
    parent = QtWidgets.QCheckBox()
    parent.setChecked(True)
    child = QtWidgets.QCheckBox()
    group = {
        "GrandparentToggle": {},
        "ParentToggle": {
            "parentToggle": "GrandparentToggle",
            "requiredToggleValue": True,
        },
        "ChildSlider": {"parentToggle": "ParentToggle", "requiredToggleValue": True},
    }
    gp.group_layout_data = group
    mw = SimpleNamespace(
        parameter_widgets={
            "GrandparentToggle": gp,
            "ParentToggle": parent,
            "ChildSlider": child,
        }
    )
    common_actions.show_hide_related_widgets(mw, gp, "GrandparentToggle")
    assert parent.isVisibleTo(parent.parentWidget()) is False
    assert child.isVisibleTo(child.parentWidget()) is False

    # ClipEnableToggle maps to RD64ClipText
    loaded = []
    monkeypatch.setattr(
        common_actions, "update_gpu_memory_progressbar", lambda mw: None
    )
    mw_mask = SimpleNamespace(
        models_processor=SimpleNamespace(
            load_model=lambda m: loaded.append(m),
            unload_model=lambda m: None,
            is_model_active_in_ui=lambda m: False,
        )
    )
    control_actions.handle_face_mask_state_change(mw_mask, True, "ClipEnableToggle")
    assert loaded == ["RD64ClipText"]


def test_m27_embedding_editor_updates_original_order_on_rename(qapp):
    from app.ui.widgets.advanced_embedding_editor import EmbeddingGUI

    gui = EmbeddingGUI()
    try:
        gui.embedding_data = OrderedDict([("a", [1.0]), ("b", [2.0])])
        gui.original_embedding_data = OrderedDict([("a", [1.0]), ("b", [2.0])])
        gui.rename_entry("a", "a_renamed")
        assert list(gui.original_embedding_data.keys()) == ["a_renamed", "b"]
    finally:
        gui.close()


# ---------------------------------------------------------------------------
# L-04: timelineScrollArea height saved/restored to 85px
# ---------------------------------------------------------------------------
def test_l04_timeline_scroll_area_height_restored_to_85(qapp):
    from app.ui.widgets.actions import control_actions

    scroll = QtWidgets.QScrollArea()
    scroll.setMinimumHeight(85)
    scroll.setMaximumHeight(85)
    thumb = MagicMock(thumbnail_cache={}, expected_intervals=set(), worker=None)
    composite = QtWidgets.QWidget()
    composite.setFixedHeight(24)
    composite.thumbnail_track = thumb
    mw = SimpleNamespace(
        compositeTimeline=composite,
        timelineScrollArea=scroll,
        videoSeekSlider=composite,
    )
    control_actions.handle_seek_bar_thumbnails_toggle(mw, False)
    assert scroll.maximumHeight() == 24
    control_actions.handle_seek_bar_thumbnails_toggle(mw, True)
    assert scroll.minimumHeight() == 85
    assert scroll.maximumHeight() == 85


# ---------------------------------------------------------------------------
# L-05: No pt models found placeholder & save_current_job removed
# ---------------------------------------------------------------------------
def test_l05_kv_placeholder_and_dead_save_current_job_removed(tmp_path):
    from app.ui import main_ui
    from app.ui.widgets.actions import save_load_actions

    assert not hasattr(save_load_actions, "save_current_job")

    mw = SimpleNamespace(
        control={},
        previous_kv_file_selection="",
        actual_models_dir_path=tmp_path,
        models_processor=SimpleNamespace(model_lock=threading.Lock()),
        current_kv_tensors_map={"stale": 1},
    )
    main_ui.MainWindow.handle_reference_kv_file_change(mw, "No pt models found")
    assert mw.current_kv_tensors_map is None


# ---------------------------------------------------------------------------
# L-06: MediaCardDelegate._get_scaled_pixmap uses <= for QPixmap branch
# ---------------------------------------------------------------------------
def test_l06_media_card_delegate_does_not_upscale_small_qpixmap(qapp):
    from app.ui.widgets.card_manager import (
        CardDimensions,
        MediaCardDelegate,
    )

    dims = CardDimensions(
        label="M",
        icon_width=100,
        icon_height=100,
        padding_x=4,
        padding_top=4,
        text_height=20,
    )
    delegate = MediaCardDelegate(dims, MagicMock())
    small_pm = QtGui.QPixmap(32, 32)
    small_pm.fill(QtCore.Qt.GlobalColor.red)
    result = delegate._get_scaled_pixmap(small_pm, 100, 100)
    assert result is small_pm
    assert result.width() == 32
    assert result.height() == 32
