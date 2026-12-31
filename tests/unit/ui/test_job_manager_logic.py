"""
Tests for the pure logic in job_manager_actions.py.

Targets:
  - convert_parameters_to_job_type()   — dict/ParametersDict conversion (richer than save_load version)
  - convert_markers_to_job_type()      — deep-copy + nested conversion
  - _validate_job_files_exist()        — pre-flight file-existence check
  - _validate_job_data_for_loading()   — wrapper around the above
  - list_jobs()                        — directory scanning
  - JobProcessor, serialization & workspace snapshot spill
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import sys
from types import SimpleNamespace
import subprocess
import textwrap
from unittest.mock import MagicMock
from pathlib import Path

import pytest

from app.helpers.miscellaneous import ParametersDict


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def test_batch_cancel_can_leave_recording_running_for_finalization():
    script = textwrap.dedent(
        """
        import threading
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from app.ui.widgets.actions.job_manager_actions import JobProcessor
        processor = SimpleNamespace(
            cancel_requested_event=threading.Event(),
            recovery_state=None,
            main_window=SimpleNamespace(video_processor=SimpleNamespace(
                recording=True, stop_processing=MagicMock(),
            )),
            master_assets_loaded_event=threading.Event(),
            job_settings_loaded_event=threading.Event(),
            job_settings_cleared_event=threading.Event(),
            processing_started_event=threading.Event(),
            processing_stopped_event=threading.Event(),
            processing_heartbeat_event=threading.Event(),
            cancel_teardown_complete=threading.Event(),
        )
        JobProcessor.request_cancel(processor, "manual stop", stop_processing=False)
        assert processor.cancel_requested_event.is_set()
        assert not processor.cancel_teardown_complete.is_set()
        processor.main_window.video_processor.stop_processing.assert_not_called()
        JobProcessor.handle_processing_stopped(processor)
        assert processor.cancel_teardown_complete.is_set()
        """
    )
    subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )


@pytest.fixture
def default_params_data() -> dict:
    return {"brightness": 1.0, "contrast": 0.8}


@pytest.fixture
def mock_main_window(default_params_data):
    mw = MagicMock()
    mw.default_parameters = ParametersDict(default_params_data, default_params_data)
    return mw


@pytest.fixture
def pd(default_params_data) -> ParametersDict:
    return ParametersDict({"brightness": 2.0, "contrast": 0.5}, default_params_data)


# ---------------------------------------------------------------------------
# convert_parameters_to_job_type — ParametersDict → dict
# ---------------------------------------------------------------------------


def test_job_convert_parameters_dict_to_dict(mock_main_window, pd):
    from app.ui.widgets.actions.job_manager_actions import (
        convert_parameters_to_job_type,
    )

    result = convert_parameters_to_job_type(mock_main_window, pd, dict)
    assert isinstance(result, dict)
    assert not isinstance(result, ParametersDict)
    assert result["brightness"] == 2.0


def test_job_convert_parameters_dict_to_dict_returns_copy(mock_main_window, pd):
    """The returned dict must be a copy — mutating it must not affect the original PD."""
    from app.ui.widgets.actions.job_manager_actions import (
        convert_parameters_to_job_type,
    )

    result = convert_parameters_to_job_type(mock_main_window, pd, dict)
    result["brightness"] = 999.0
    assert pd["brightness"] == 2.0  # original unchanged


def test_job_convert_plain_dict_to_dict_returns_copy(mock_main_window):
    from app.ui.widgets.actions.job_manager_actions import (
        convert_parameters_to_job_type,
    )

    original = {"brightness": 3.0}
    result = convert_parameters_to_job_type(mock_main_window, original, dict)
    assert result is not original  # different object
    assert result == original


# ---------------------------------------------------------------------------
# convert_parameters_to_job_type — dict → ParametersDict
# ---------------------------------------------------------------------------


def test_job_convert_dict_to_parameters_dict(mock_main_window, default_params_data):
    from app.ui.widgets.actions.job_manager_actions import (
        convert_parameters_to_job_type,
    )

    plain = {"brightness": 1.7}
    result = convert_parameters_to_job_type(mock_main_window, plain, ParametersDict)
    assert isinstance(result, ParametersDict)
    assert result["brightness"] == 1.7


def test_job_convert_parameters_dict_passthrough(mock_main_window, pd):
    from app.ui.widgets.actions.job_manager_actions import (
        convert_parameters_to_job_type,
    )

    result = convert_parameters_to_job_type(mock_main_window, pd, ParametersDict)
    assert result is pd


# ---------------------------------------------------------------------------
# convert_markers_to_job_type — deep copy + nested conversion
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_markers(default_params_data):
    return {
        50: {
            "parameters": {
                "face_1": ParametersDict({"brightness": 1.2}, default_params_data),
            },
            "control": {"VR180ModeEnableToggle": True},
        },
    }


def test_job_convert_markers_to_dict(mock_main_window, sample_markers):
    from app.ui.widgets.actions.job_manager_actions import convert_markers_to_job_type

    result = convert_markers_to_job_type(mock_main_window, sample_markers, dict)
    params = result[50]["parameters"]["face_1"]
    assert isinstance(params, dict)
    assert not isinstance(params, ParametersDict)


def test_job_convert_markers_does_not_mutate_original(mock_main_window, sample_markers):
    """Deep copy must protect the original from mutation."""
    from app.ui.widgets.actions.job_manager_actions import convert_markers_to_job_type

    original_type = type(sample_markers[50]["parameters"]["face_1"])
    convert_markers_to_job_type(mock_main_window, sample_markers, dict)
    assert type(sample_markers[50]["parameters"]["face_1"]) is original_type


def test_job_marker_controls_apply_without_overwriting_global_settings(
    mock_main_window,
):
    from app.ui.widgets.actions import (
        job_manager_actions,
        save_load_actions,
        video_control_actions,
    )

    base = {
        "ForceSwapToggle": False,
        "ConfirmRecordingRecoveryToggle": True,
        "OutputMediaFolder": "current",
        "OutputMaxFpsSlider": 30,
    }
    mock_main_window.control = base
    marker = {
        10: {
            "control": {
                "ForceSwapToggle": True,
                "ConfirmRecordingRecoveryToggle": False,
                "OutputMaxFpsSlider": 15,
            }
        }
    }
    sanitized = save_load_actions.sanitize_markers_dictionary(mock_main_window, marker)
    loaded = job_manager_actions.convert_markers_to_job_type(
        mock_main_window, sanitized, ParametersDict
    )[10]
    assert loaded["control"] == {"ForceSwapToggle": True}
    _, controls = video_control_actions.merge_marker_state(
        {}, base, loaded, {}, mock_main_window.default_parameters, []
    )
    assert controls == {**base, "ForceSwapToggle": True}


def test_job_convert_markers_round_trip(mock_main_window, sample_markers):
    """Markers converted to dict and back to ParametersDict should restore correctly."""
    from app.ui.widgets.actions.job_manager_actions import convert_markers_to_job_type

    as_dict = convert_markers_to_job_type(
        mock_main_window, copy.deepcopy(sample_markers), dict
    )
    restored = convert_markers_to_job_type(mock_main_window, as_dict, ParametersDict)
    assert isinstance(restored[50]["parameters"]["face_1"], ParametersDict)
    assert restored[50]["parameters"]["face_1"]["brightness"] == 1.2


# ---------------------------------------------------------------------------
# _validate_job_files_exist — pre-flight check
# ---------------------------------------------------------------------------


def _make_valid_job_data(tmp_path: Path) -> dict:
    """Build a minimal valid job data dict with real files on disk."""
    media_file = tmp_path / "video.mp4"
    media_file.write_bytes(b"fake")
    face_file = tmp_path / "face.png"
    face_file.write_bytes(b"fake")

    return {
        "selected_media_id": "media_001",
        "target_medias_data": [
            {"media_id": "media_001", "media_path": str(media_file)},
        ],
        "target_faces_data": {
            "face_1": {
                "assigned_input_faces": ["input_face_1"],
                "assigned_merged_embeddings": [],
            }
        },
        "input_faces_data": {
            "input_face_1": {"media_path": str(face_file)},
        },
        "embeddings_data": {},
    }


def test_validate_valid_job_passes(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    data = _make_valid_job_data(tmp_path)
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is True
    assert reason is None


def test_validate_no_selected_media_id_fails():
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    data = {
        "selected_media_id": None,
        "target_medias_data": [],
        "target_faces_data": {},
    }
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is False
    assert reason is not None


def test_validate_media_file_missing_fails(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    data = {
        "selected_media_id": "media_001",
        "target_medias_data": [
            {"media_id": "media_001", "media_path": str(tmp_path / "nonexistent.mp4")},
        ],
        "target_faces_data": {},
        "input_faces_data": {},
        "embeddings_data": {},
    }
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is False
    assert "not found" in reason.lower() or "nonexistent" in reason


def test_validate_selected_media_id_not_in_list_fails():
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    data = {
        "selected_media_id": "media_999",
        "target_medias_data": [
            {"media_id": "media_001", "media_path": "/some/path.mp4"}
        ],
        "target_faces_data": {},
        "input_faces_data": {},
        "embeddings_data": {},
    }
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is False


def test_validate_required_input_face_missing_from_data(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    media_file = tmp_path / "video.mp4"
    media_file.write_bytes(b"fake")
    data = {
        "selected_media_id": "m1",
        "target_medias_data": [{"media_id": "m1", "media_path": str(media_file)}],
        "target_faces_data": {
            "face_1": {
                "assigned_input_faces": ["missing_face_id"],
                "assigned_merged_embeddings": [],
            }
        },
        "input_faces_data": {},  # "missing_face_id" not present
        "embeddings_data": {},
    }
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is False
    assert "missing_face_id" in reason


def test_validate_required_input_face_file_not_on_disk(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    media_file = tmp_path / "video.mp4"
    media_file.write_bytes(b"fake")
    data = {
        "selected_media_id": "m1",
        "target_medias_data": [{"media_id": "m1", "media_path": str(media_file)}],
        "target_faces_data": {
            "face_1": {
                "assigned_input_faces": ["f1"],
                "assigned_merged_embeddings": [],
            }
        },
        "input_faces_data": {"f1": {"media_path": str(tmp_path / "gone.png")}},
        "embeddings_data": {},
    }
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is False


def test_validate_required_embedding_missing_from_data(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import _validate_job_files_exist

    media_file = tmp_path / "video.mp4"
    media_file.write_bytes(b"fake")
    data = {
        "selected_media_id": "m1",
        "target_medias_data": [{"media_id": "m1", "media_path": str(media_file)}],
        "target_faces_data": {
            "face_1": {
                "assigned_input_faces": [],
                "assigned_merged_embeddings": ["embed_999"],  # not in embeddings_data
            }
        },
        "input_faces_data": {},
        "embeddings_data": {},  # embed_999 absent
    }
    is_valid, reason = _validate_job_files_exist(data)
    assert is_valid is False
    assert "embed_999" in reason


# ---------------------------------------------------------------------------
# _validate_job_data_for_loading — wrapper (delegates to _validate_job_files_exist)
# ---------------------------------------------------------------------------


def test_validate_job_data_for_loading_is_wrapper(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import (
        _validate_job_data_for_loading,
    )

    data = _make_valid_job_data(tmp_path)
    is_valid, reason = _validate_job_data_for_loading(data)
    assert is_valid is True
    assert reason is None


def test_validate_job_data_for_loading_invalid(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import (
        _validate_job_data_for_loading,
    )

    data = {
        "selected_media_id": None,
        "target_medias_data": [],
        "target_faces_data": {},
    }
    is_valid, _ = _validate_job_data_for_loading(data)
    assert is_valid is False


# ---------------------------------------------------------------------------
# list_jobs()
# ---------------------------------------------------------------------------


def _mock_mw(project_root: Path) -> MagicMock:
    """Minimal main_window mock with project_root_path set."""
    mw = MagicMock()
    mw.project_root_path = project_root
    return mw


def test_list_jobs_empty_dir(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import list_jobs

    result = list_jobs(_mock_mw(tmp_path))
    assert result == []


def test_list_jobs_returns_names_without_extension(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import list_jobs

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    (jobs_dir / "my_job.json").write_text("{}")
    (jobs_dir / "second.json").write_text("{}")
    result = list_jobs(_mock_mw(tmp_path))
    assert "my_job" in result
    assert "second" in result
    assert len(result) == 2


def test_list_jobs_ignores_non_json_files(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import list_jobs

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    (jobs_dir / "job1.json").write_text("{}")
    (jobs_dir / "readme.txt").write_text("not a job")
    (jobs_dir / "data.csv").write_text("a,b")
    result = list_jobs(_mock_mw(tmp_path))
    assert result == ["job1"]


def test_list_jobs_nonexistent_dir(tmp_path):
    from app.ui.widgets.actions.job_manager_actions import list_jobs

    # No "jobs" subdir created — get_jobs_dir will create it (empty) → returns []
    result = list_jobs(_mock_mw(tmp_path))
    assert result == []


@pytest.mark.parametrize("is_batch_load", [False, True])
def test_job_controls_preserve_current_recording_policy(is_batch_load):
    import app.ui.widgets.actions.job_manager_actions as jma

    window = MagicMock()
    window.control = {
        "ForceFragmentedRecordingToggle": True,
        "AutoSwapToggle": True,
        "KeepFoundFacesToggle": True,
        "ThemeSelection": "current",
    }
    jma._load_job_controls_and_state(
        window,
        {
            "control": {
                "ForceFragmentedRecordingToggle": False,
                "KeepFoundFacesToggle": False,
                "ThemeSelection": "old",
            }
        },
        is_batch_load=is_batch_load,
    )
    assert window.control["ForceFragmentedRecordingToggle"] is True
    assert window.control["KeepFoundFacesToggle"] is True
    assert window.control["ThemeSelection"] == "current"


@pytest.fixture
def media_restore_window(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    window = MagicMock()
    window.target_faces = {}
    window.selected_video_button = None
    for name in (
        "_clear_main_window_state",
        "_apply_job_input_settings",
        "_load_job_target_media",
        "_load_job_input_faces",
        "_wait_for_input_faces_loader",
        "_load_job_embeddings",
        "_load_job_target_faces_and_params",
        "_load_job_markers",
        "_verify_job_face_assignments",
        "_restore_state_and_refresh",
    ):
        monkeypatch.setattr(jma, name, MagicMock())
    monkeypatch.setattr(jma.widget_components, "JobLoadingDialog", MagicMock())
    monkeypatch.setattr(
        jma.layout_actions, "enable_all_parameters_and_control_widget", MagicMock()
    )
    monkeypatch.setattr(jma.face_set_actions, "sync_active_face_set", MagicMock())
    window._syncing_marker_widgets = False
    window.parameters = {}
    window.control = {}
    window.selected_target_face_id = None
    window.videoSeekSlider.value.return_value = 0
    return window


def test_media_restore_skips_preview_and_allows_missing_selection(
    monkeypatch, media_restore_window
):
    import app.ui.widgets.actions.job_manager_actions as jma

    window = media_restore_window
    controls = MagicMock()
    monkeypatch.setattr(jma, "_load_job_controls_and_state", controls)
    data = {"media_batch": {}, "selected_media_id": "webcam"}
    jma._restore_workspace_from_snapshot(
        window, data, strict=True, refresh_preview=False
    )
    controls.assert_called_once_with(
        window, data, is_batch_load=True, preserve_auto_swap=True
    )
    jma._restore_state_and_refresh.assert_not_called()
    with pytest.raises(RuntimeError, match="Could not select recovery media"):
        jma._restore_workspace_from_snapshot(
            window, {"selected_media_id": "webcam"}, strict=True
        )


@pytest.mark.parametrize("selected", ["face", None])
def test_media_restore_retains_recording_values_after_widget_and_kv_sync(
    monkeypatch, media_restore_window, selected
):
    import numpy as np
    import app.ui.widgets.actions.job_manager_actions as jma

    window = media_restore_window
    window.default_parameters = ParametersDict({"Strength": 10}, {})
    window.parameters["face"] = ParametersDict({"Strength": 80}, {})
    window.markers = {0: {"parameters": {"face": {"Strength": 30}}}}
    window.merged_embeddings = {}
    window.input_faces = {}
    window.target_videos = {}
    window.dropped_frames = set()
    window.issue_frames_by_face = {}
    window.job_marker_pairs = []
    window.swapfacesButton.isChecked.return_value = True
    window.editFacesButton.isChecked.return_value = False
    vector = np.array([1.0, 2.0], dtype=np.float32)
    saved = jma.misc_helpers.merge_embeddings([vector])
    target = MagicMock()
    target.embedding_store = {}
    target.cropped_face = np.zeros((1, 1, 3), dtype=np.uint8)
    target.assigned_input_faces = {}
    target.assigned_merged_embeddings = {}
    target.assigned_input_embedding = {"model": saved}
    window.target_faces = {"face": target}
    window.selected_target_face_id = selected
    data = jma._serialize_job_data(window, save_kv_maps=False)
    data["media_batch"] = {"all_faces": False}
    window.selected_target_face_id = None

    def recalculate(*, allow_async_kv):
        assert not allow_async_kv
        # Reloading a JSON embedding with np.array produces float64.
        target.assigned_input_embedding = {
            "model": jma.misc_helpers.merge_embeddings([np.array(vector.tolist())])
        }

    target.calculate_assigned_input_embedding.side_effect = recalculate

    def sync_widgets(main_window, face_id):
        if face_id:
            jma.common_widget_actions.update_parameter(main_window, "Strength", 80)

    widget_sync = MagicMock(side_effect=sync_widgets)
    monkeypatch.setattr(
        jma.common_widget_actions,
        "set_widgets_values_using_face_id_parameters",
        widget_sync,
    )
    preview = MagicMock()
    monkeypatch.setattr(jma.video_control_actions, "process_swap_faces", preview)
    jma._restore_workspace_from_snapshot(
        window, data, strict=True, refresh_preview=False
    )
    widget_sync.assert_called_once_with(window, face_id=selected)
    preview.assert_not_called()
    target.calculate_assigned_input_embedding.assert_called_once()
    restored = jma._serialize_job_data(window, save_kv_maps=False)
    assert restored["selected_target_face_id"] == selected
    assert restored["markers"] == data["markers"]
    assert restored["target_faces_data"] == data["target_faces_data"]
    assert not window._syncing_marker_widgets


def test_batch_job_displays_saved_swapper_resolution_without_writing_parameters(
    monkeypatch,
):
    import app.ui.widgets.actions.job_manager_actions as jma

    window = MagicMock()
    window.control = {}
    window.selected_target_face_id = "target"
    window.parameters = {"target": {"SwapperResSelection": "512"}}
    window.current_widget_parameters = {"SwapperResSelection": "128"}
    window._syncing_marker_widgets = False
    displayed = []

    def sync_widgets(main_window, face_id):
        displayed.append(main_window.parameters[face_id]["SwapperResSelection"])
        jma.common_widget_actions.update_parameter(
            main_window, "SwapperResSelection", "128"
        )

    monkeypatch.setattr(
        jma.common_widget_actions,
        "set_widgets_values_using_face_id_parameters",
        sync_widgets,
    )
    jma._load_job_controls_and_state(window, {}, is_batch_load=True)

    assert displayed == ["512"]
    assert window.parameters["target"]["SwapperResSelection"] == "512"
    assert not window._syncing_marker_widgets


def test_loading_legacy_job_markers_keeps_current_panel_layout(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    window = MagicMock()
    actions = jma.video_control_actions
    set_scan_tools = MagicMock()
    set_dropped_frames = MagicMock()
    monkeypatch.setattr(actions, "set_scan_tools_expanded", set_scan_tools)
    monkeypatch.setattr(actions, "set_dropped_frames", set_dropped_frames)
    monkeypatch.setattr(actions, "set_issue_frames_by_face", MagicMock())
    monkeypatch.setattr(actions, "update_drop_frame_button_label", MagicMock())

    jma._load_job_markers(
        window,
        {
            "scan_tools_expanded": False,
            "parameter_section_states": {"swapper": True},
            "issue_frames_by_face": {},
            "dropped_frames": [12],
            "job_marker_pairs": [[0, 50]],
        },
    )

    set_scan_tools.assert_not_called()
    window.apply_parameter_section_states.assert_not_called()
    set_dropped_frames.assert_called_once_with(window, [12])
    assert window.job_marker_pairs == [[0, 50]]


def test_load_job_settings_restores_selected_target_face_safely(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    face_a = MagicMock()
    face_b = MagicMock()
    mw = MagicMock()
    mw.target_videos = {"m1": MagicMock()}
    mw.target_videos["m1"].media_id = "m1"
    mw.selected_video_button = mw.target_videos["m1"]
    mw.target_faces = {"face_a": face_a, "face_b": face_b}
    mw.selected_target_face_id = None
    mw.cur_selected_target_face_button = None
    mw.job_processor = None

    monkeypatch.setattr(
        jma, "_load_job_target_faces_and_params", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(jma, "_load_job_controls_and_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(jma, "_load_job_markers", lambda *_a, **_kw: None)
    monkeypatch.setattr(jma, "_restore_state_and_refresh", lambda *_a, **_kw: None)

    # 1. Explicit saved face_b is restored
    jma.load_job_settings(
        mw, {"selected_media_id": "m1", "selected_target_face_id": "face_b"}
    )
    assert mw.selected_target_face_id == "face_b"
    assert mw.cur_selected_target_face_button is face_b
    face_b.setChecked.assert_called_with(True)

    # 2. Missing key or None falls back to first available target face without KeyError
    jma.load_job_settings(mw, {"selected_media_id": "m1"})
    assert mw.selected_target_face_id == "face_a"
    assert mw.cur_selected_target_face_button is face_a
    face_a.setChecked.assert_called_with(True)


def test_job_processor_always_emits_done_and_aborts_on_load_error(qapp, tmp_path):
    from types import SimpleNamespace
    from PySide6 import QtWidgets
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

    done_calls: list[bool] = []
    failed_calls: list[tuple[str, str]] = []
    stop_calls: list[bool] = []
    proc.all_jobs_done_signal.connect(lambda: done_calls.append(True))
    proc.job_failed_signal.connect(lambda j, m: failed_calls.append((j, m)))

    def acknowledge_stop(untoggle):
        stop_calls.append(untoggle)
        proc.handle_processing_stopped()

    proc.stop_processing_signal.connect(acknowledge_stop)

    ok = proc._trigger_and_wait_for_processing("job1")
    assert ok is False
    assert stop_calls == [True]
    mw.video_processor.stop_processing.assert_not_called()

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


def test_job_embeddings_preserve_kv_map_list_and_tabs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import torch
    from app.ui.widgets.actions import (
        job_manager_actions,
        list_view_actions,
        save_load_actions,
    )

    monkeypatch.setattr(
        save_load_actions, "sanitize_markers_dictionary", lambda _mw, m: m
    )
    monkeypatch.setattr(save_load_actions, "sanitize_state_dictionary", lambda d, _s: d)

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
    old_path = data["embeddings_data"]["e0"]["kv_map"]
    emb_tab0.kv_map_list = [{"layer0": torch.tensor([3.0])}]
    updated = job_manager_actions._serialize_job_data(mw)
    assert updated["embeddings_data"]["e0"]["kv_map"] != old_path
    field, payload = job_manager_actions._load_embedding_kv(old_path)
    assert field == "kv_map_list"
    assert torch.equal(payload[0]["layer0"], torch.tensor([1.0]))

    mw.parameters = {}
    mw.target_faces = {
        "face": SimpleNamespace(
            cropped_face=np.array([]),
            embedding_store={},
            assigned_input_faces={},
            assigned_merged_embeddings={"e0": emb_tab0},
            assigned_input_embedding={},
        )
    }
    recording = job_manager_actions._serialize_job_data(
        mw,
        recovery_kv_dir=tmp_path / "recording",
        assigned_kv_only=True,
    )
    assert recording["embeddings_data"]["e0"]["kv_map"]
    assert recording["embeddings_data"]["e1"]["kv_map"] is None
    assert len(list((tmp_path / "recording").glob("*.pt"))) == 1
    mw.target_faces = {}

    restored_buttons: dict = {}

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
        list_view_actions, "restore_embedding_tabs_state", lambda *_a, **_k: None
    )

    mw2 = SimpleNamespace(merged_embeddings={}, embedding_tab_states=[])
    job_manager_actions._load_job_embeddings(mw2, data)
    assert restored_buttons["e0"].kv_map_list is not None
    assert restored_buttons["e1"].kv_map is not None


def test_prompt_job_name_guards_missing_media_path_and_snapshot_spill_cleanup(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace
    from typing import Any, cast
    from unittest.mock import patch
    from app.ui.widgets.actions import job_manager_actions

    warnings: list[str] = []
    monkeypatch.setattr(
        job_manager_actions.QMessageBox,
        "warning",
        lambda *a, **_k: warnings.append(a[1]),
    )
    tf = SimpleNamespace(assigned_input_faces={"i1": {}}, assigned_merged_embeddings={})
    mw_warn = SimpleNamespace(
        target_faces={"f1": tf},
        control={"OutputMediaFolder": "/tmp/out"},
        video_processor=SimpleNamespace(media_path=None),
    )
    job_manager_actions.prompt_job_name(mw_warn)
    assert warnings == ["Workspace Not Ready"]

    snap_file = tmp_path / "snap.json"
    snap_file.write_text(json.dumps({"control": {"k": 1}}), encoding="utf-8")
    restored: list[dict] = []
    mw_batch = SimpleNamespace(
        workspace_snapshot_before_batch=str(snap_file),
        job_processor=SimpleNamespace(
            batch_succeeded=True,
            batch_cancelled=False,
            skipped_jobs=[],
            handle_processing_started=lambda: None,
            handle_processing_stopped=lambda: None,
            handle_processing_heartbeat=lambda: None,
        ),
        video_processor=SimpleNamespace(
            processing_started_signal=SimpleNamespace(disconnect=lambda _f: None),
            processing_stopped_signal=SimpleNamespace(disconnect=lambda _f: None),
            processing_heartbeat_signal=SimpleNamespace(disconnect=lambda _f: None),
        ),
    )

    with (
        patch.object(
            job_manager_actions,
            "_restore_workspace_from_snapshot",
            side_effect=lambda _mw, data: restored.append(data),
        ),
        patch.object(job_manager_actions, "QMessageBox"),
        patch.object(job_manager_actions, "update_job_manager_buttons"),
    ):
        job_manager_actions.handle_batch_completion(cast(Any, mw_batch))

    assert restored == [{"control": {"k": 1}}]
    assert mw_batch.workspace_snapshot_before_batch is None
    assert not snap_file.exists()


# --- Job manager lifecycle & cancellation regression tests ---


def test_unload_unused_models_between_jobs_and_keep_alive():
    from app.ui.widgets.actions import job_manager_actions as jma

    unloaded_onnx: list[str] = []
    unloaded_dfm: list[str] = []
    unloaded_clip: list[bool] = []
    safe_empty_calls: list[bool] = []

    active_set = {"RetinaFace", "active.dfm"}
    mp = SimpleNamespace(
        models={"RetinaFace": object(), "GFPGANv1.4": object(), "Empty": None},
        dfm_models={"active.dfm": object(), "stale.dfm": object()},
        clip_session=["clip_model"],
        execute_all_deferred_unloads=MagicMock(),
        is_model_active_in_ui=lambda name: name in active_set,
        unload_model=lambda name, force_immediate=False: unloaded_onnx.append(
            f"{name}:{force_immediate}"
        ),
        unload_dfm_model=lambda name, force_immediate=False: unloaded_dfm.append(
            f"{name}:{force_immediate}"
        ),
        unload_clip_session=lambda force_immediate=False: unloaded_clip.append(
            force_immediate
        ),
    )
    mw = SimpleNamespace(
        models_processor=mp,
        control={"KeepModelsAliveToggle": False},
        function_worker=SimpleNamespace(
            safe_empty_cuda_cache=lambda run_gc=False: safe_empty_calls.append(run_gc)
        ),
    )

    count = jma._unload_unused_models_between_jobs(mw)
    assert count == 3
    assert unloaded_onnx == ["GFPGANv1.4:True"]
    assert unloaded_dfm == ["stale.dfm:True"]
    assert unloaded_clip == [True]
    assert safe_empty_calls == [True]

    # When KeepModelsAliveToggle is True, nothing is unloaded
    mw.control["KeepModelsAliveToggle"] = True
    assert jma._unload_unused_models_between_jobs(mw) == 0


def test_stop_processing_on_main_thread_sets_job_manager_flag_before_uncheck(qapp):
    from PySide6 import QtWidgets
    from app.ui.widgets.actions import job_manager_actions as jma

    btn = QtWidgets.QPushButton()
    btn.setCheckable(True)
    btn.setChecked(True)

    observed_flag_on_toggle: list[bool] = []
    mw = SimpleNamespace(
        buttonMediaRecord=btn,
        job_manager_initiated_record=False,
        video_processor=SimpleNamespace(stop_processing=MagicMock()),
    )
    btn.toggled.connect(
        lambda checked: observed_flag_on_toggle.append(
            (checked, mw.job_manager_initiated_record)
        )
    )

    jma._stop_processing_on_main_thread(mw, untoggle_record_button=True)

    assert btn.isChecked() is False
    assert observed_flag_on_toggle == [(False, True)]
    mw.video_processor.stop_processing.assert_called_once()


def test_handle_batch_completion_defers_while_loading_master_assets(monkeypatch):
    from app.ui.widgets.actions import job_manager_actions as jma

    scheduled: list[object] = []
    monkeypatch.setattr(jma.QTimer, "singleShot", lambda _ms, cb: scheduled.append(cb))

    mw = SimpleNamespace(
        _loading_master_assets=True,
        job_processor=SimpleNamespace(
            batch_succeeded=False, batch_cancelled=True, skipped_jobs=[]
        ),
    )

    jma.handle_batch_completion(mw)

    assert getattr(mw, "_pending_batch_completion", False) is True
    assert len(scheduled) == 0
    assert mw.job_processor is not None


def test_resume_current_job_restores_effective_recording_controls(monkeypatch):
    from app.processors.video_utils import recovery_session
    from app.ui.widgets.actions import job_manager_actions as jma

    window = MagicMock()
    window.control = {"ForceFragmentedRecordingToggle": False}
    window.target_faces = {}
    media = MagicMock(media_id="media")
    window.target_videos = {"media": media}
    window.selected_video_button = media
    window.job_processor.recovery_state = {
        "current_recording": {
            "status": "active",
            "job_name": "job",
            "strategy": "resume",
            "snapshot": {"path": "snapshot"},
        },
    }
    recorded_controls = {
        "OutputFpsCapEnableToggle": True,
        "AutoSwapToggle": False,
        "PyNvVideoCodecDecodeToggle": False,
        "ProvidersPrioritySelection": "CPU",
    }
    window.models_processor = SimpleNamespace(provider_name="CUDA")

    def switch_provider(win, provider):
        win.models_processor.provider_name = provider

    def open_media():
        assert window.models_processor.provider_name == "CPU"
        assert window.control["PyNvVideoCodecDecodeToggle"] is False

    monkeypatch.setattr(
        jma.control_actions, "change_execution_provider", switch_provider
    )
    media.click.side_effect = open_media
    recorded_snapshot = {
        "control": recorded_controls,
        "job_marker_pairs": [[11, 14]],
        "selected_media_id": "media",
        "face_sets": {"saved": []},
    }
    monkeypatch.setattr(recovery_session, "load_snapshot", lambda *_: recorded_snapshot)
    monkeypatch.setattr(jma, "_load_job_target_faces_and_params", MagicMock())
    load_controls = MagicMock()
    monkeypatch.setattr(jma, "_load_job_controls_and_state", load_controls)
    load_markers = MagicMock()
    monkeypatch.setattr(jma, "_load_job_markers", load_markers)
    monkeypatch.setattr(jma, "_restore_state_and_refresh", MagicMock())
    job = {
        "job_name_internal": "job",
        "selected_media_id": "original",
        "control": {"OutputFpsCapEnableToggle": False},
    }

    jma.load_job_settings(window, job)

    assert window.job_processor.job_settings_load_error is None
    assert window.control["ForceFragmentedRecordingToggle"] is False
    assert load_controls.call_args.args[1]["control"] == recorded_controls
    assert (
        load_controls.call_args.args[1]["face_sets"] == recorded_snapshot["face_sets"]
    )
    assert job["selected_media_id"] == "original"
    assert load_controls.call_args.kwargs["preserve_auto_swap"] is True
    assert load_markers.call_args.args[1]["job_marker_pairs"] == [[11, 14]]
    assert job["control"]["OutputFpsCapEnableToggle"] is False
    assert window.job_processor.restored_recording_snapshot == (
        {"path": "snapshot"},
        recorded_snapshot,
    )


@pytest.mark.parametrize("restoring", [True, False])
def test_job_settings_missing_media_never_uses_another_jobs_video(restoring):
    import app.ui.widgets.actions.job_manager_actions as jma

    processor = SimpleNamespace(
        job_settings_load_error=None,
        job_settings_loaded_event=threading.Event(),
        recovery_state={} if restoring else None,
    )
    other_video = MagicMock()
    mw = MagicMock()
    mw.job_processor = processor
    mw._batch_update_in_progress = False
    mw.target_videos = {"other": other_video}
    mw.target_faces = {}

    jma.load_job_settings(mw, {"selected_media_id": "missing"})

    assert processor.job_settings_loaded_event.is_set()
    assert "missing" in processor.job_settings_load_error
    other_video.click.assert_not_called()


def test_job_settings_rejects_missing_face_assignment(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    processor = SimpleNamespace(
        job_settings_load_error=None,
        job_settings_loaded_event=threading.Event(),
        recovery_state={},
    )
    mw = MagicMock()
    mw.job_processor = processor
    mw.target_videos = {"media": MagicMock()}
    mw.selected_video_button = SimpleNamespace(media_id="media")
    mw.target_faces = {
        "face": SimpleNamespace(assigned_input_faces={}, assigned_merged_embeddings={})
    }
    monkeypatch.setattr(
        jma.card_actions,
        "clear_target_faces",
        lambda *_args, **_kw: None,
        raising=False,
    )
    monkeypatch.setattr(jma, "_load_job_target_faces_and_params", lambda *_args: None)
    data = {
        "selected_media_id": "media",
        "target_faces_data": {"face": {"assigned_input_faces": ["missing"]}},
    }

    jma.load_job_settings(mw, data)

    assert processor.job_settings_loaded_event.is_set()
    assert "Could not restore assigned_input_faces" in processor.job_settings_load_error


def test_batch_keeps_each_jobs_assets_when_saved_ids_overlap(tmp_path):
    from copy import deepcopy
    from app.ui.widgets.actions import job_manager_actions as jma

    def make_job(version):
        video = tmp_path / f"video-{version}.mp4"
        face = tmp_path / f"face-{version}.png"
        kv = tmp_path / str(version) / "embedding.pt"
        kv.parent.mkdir()
        for asset in (video, face, kv):
            asset.touch()
        return {
            "selected_media_id": "video",
            "target_medias_data": [{"media_id": "video", "media_path": str(video)}],
            "input_faces_data": {"input": {"media_path": str(face)}},
            "embeddings_data": {
                "embed": {"embedding_store": {"arc": [1]}, "kv_map": str(kv)}
            },
            "target_faces_data": {
                "target": {
                    "assigned_input_faces": ["input"],
                    "assigned_merged_embeddings": ["embed"],
                }
            },
        }

    jobs = {"one": make_job(1), "two": make_job(2)}
    jobs["three"] = deepcopy(jobs["two"])
    jobs["three"]["target_medias_data"][0]["folder_key"] = str(tmp_path)
    jobs["three"]["input_faces_data"]["input"]["folder_key"] = str(tmp_path)
    processor = SimpleNamespace(
        jobs=list(jobs),
        skipped_jobs=[],
        _read_job_file=jobs.get,
        _embedding_signature=jma.JobProcessor._embedding_signature,
    )

    master = jma.JobProcessor._analyze_job_batch(processor)
    first, second, repeated = processor.job_data_list
    assert not processor.skipped_jobs
    assert second["selected_media_id"] != first["selected_media_id"]
    assert second["target_medias_data"][0]["media_path"].endswith("video-2.mp4")
    assert repeated["selected_media_id"] == second["selected_media_id"]
    for assignment, section in (
        ("assigned_input_faces", "input_faces_data"),
        ("assigned_merged_embeddings", "embeddings_data"),
    ):
        (asset_id,) = second["target_faces_data"]["target"][assignment]
        assert asset_id not in first["target_faces_data"]["target"][assignment]
        assert repeated["target_faces_data"]["target"][assignment] == [asset_id]
        if section in master:
            assert master[section][asset_id] == second[section][asset_id]
    assert "input_faces_data" not in master


@pytest.mark.parametrize("legacy_assets", [False, True])
def test_recovered_batch_loads_only_assets_needed_by_remaining_jobs(legacy_assets):
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    jobs = [
        {
            "job_name_internal": name,
            "selected_media_id": name,
            "target_medias_data": [{"media_id": name}],
            "embeddings_data": {
                name: {"kv_map": "offline.pt"} if name == "completed" else {}
            },
            "target_faces_data": {"face": {"assigned_merged_embeddings": [name]}},
        }
        for name in ("completed", "pending")
    ]
    snapshot = {"jobs": jobs}
    expected_embedding = "pending"
    if legacy_assets:
        expected_embedding = "canonical"
        jobs[1]["target_faces_data"]["face"]["assigned_merged_embeddings"] = [
            expected_embedding
        ]
        snapshot["master_data"] = {
            "target_medias_data": [
                {"media_id": name} for name in ("completed", "pending")
            ],
            "embeddings_data": {
                "completed": {"kv_map": "offline.pt"},
                expected_embedding: {},
            },
        }
    processor = SimpleNamespace(
        jobs=["pending"],
        recovery_state={
            "jobs": [
                {"name": name, "sha256": name} for name in ("completed", "pending")
            ]
        },
        cancel_requested_event=threading.Event(),
        master_assets_loaded_event=threading.Event(),
        load_master_assets_signal=MagicMock(),
        MASTER_ASSETS_LOAD_TIMEOUT=1,
        recovered_batch=snapshot,
    )

    def stop_after_load(_assets):
        processor.cancel_requested_event.set()
        processor.master_assets_loaded_event.set()

    processor.load_master_assets_signal.emit.side_effect = stop_after_load
    JobProcessor._run_batch(processor)

    (assets,) = processor.load_master_assets_signal.emit.call_args.args
    assert assets["target_medias_data"] == [{"media_id": "pending"}]
    assert assets["embeddings_data"] == {expected_embedding: {}}


def test_append_retries_skipped_jobs_without_watchdog(tmp_path, monkeypatch):
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    monkeypatch.delenv("VISOMASTER_RECOVERY_DIR", raising=False)
    (tmp_path / "fixed.json").write_text("{}", encoding="utf-8")
    processor = SimpleNamespace(
        jobs=["running", "fixed"],
        job_data_list=[{"job_name_internal": "running"}],
        _appended_jobs=[],
        jobs_dir=tmp_path,
        cancel_requested_event=threading.Event(),
    )
    JobProcessor._set_accepting_jobs(processor, True)
    assert JobProcessor.append_jobs(processor, ["running", "fixed"]) == 1
    assert JobProcessor.append_jobs(processor, ["fixed"]) == 0
    JobProcessor._set_accepting_jobs(processor, False)
    assert JobProcessor.append_jobs(processor, ["later"]) is None


def test_running_queue_appends_selected_jobs_to_recovery_tail(tmp_path, monkeypatch):
    from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
    from app.ui.widgets.actions import job_manager_actions as jma

    for name in ("first", "second", "third"):
        (tmp_path / f"{name}.json").write_text("{}", encoding="utf-8")
    queue = JobRecoveryQueue.create(
        tmp_path / "recovery",
        tmp_path,
        ["first"],
        {"path": str(tmp_path / "snapshot.json")},
    )
    recording = queue.begin(
        {
            "job_name": "first",
            "strategy": "restart",
            "output": str(tmp_path / "out.mp4"),
        }
    )
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(queue.directory))
    processor = SimpleNamespace(
        _accepting_jobs=True,
        _appended_jobs=[],
        _appended_index=0,
        cancel_requested_event=threading.Event(),
        jobs_dir=tmp_path,
        isRunning=lambda: True,
        request_cancel=MagicMock(),
    )
    processor.append_jobs = lambda names: jma.JobProcessor.append_jobs(processor, names)
    window = SimpleNamespace(job_processor=processor)
    info = MagicMock()
    monkeypatch.setattr(jma.QMessageBox, "information", info)

    jma.start_job_processor(window, ["second", "first", "third", "second"])

    processor.request_cancel.assert_not_called()
    assert [item["name"] for item in processor._appended_jobs] == ["second", "third"]
    restored = JobRecoveryQueue.load(queue.directory).data
    assert restored["current_recording"] == recording
    assert restored["completed"] == []
    assert [entry["name"] for entry in restored["jobs"]] == ["first", "second", "third"]
    assert all(entry.get("appended") for entry in restored["jobs"][1:])
    info.assert_called_once_with(
        window, "Job Queue", "Added 2 job(s) to the end of the queue."
    )


@pytest.mark.parametrize(
    "phase", ["recording", "segments", "finalizing", "recovery", "media_batch"]
)
def test_start_jobs_leaves_standalone_recording_alone(tmp_path, monkeypatch, phase):
    from app.processors.video_utils.recovery_session import load_session, save_session
    from app.ui.widgets.actions import job_manager_actions as jma

    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(tmp_path))
    recording = {"version": 1, "kind": "recording", "status": "active"}
    if phase == "recovery":
        save_session(tmp_path, recording)
    processor = SimpleNamespace(
        recording=phase == "recording",
        is_processing_segments=phase == "segments",
        _finalizing_depth=1 if phase == "finalizing" else 0,
        stop_processing=MagicMock(),
    )
    window = SimpleNamespace(
        job_processor=None,
        video_processor=processor,
        is_batch_processing=phase == "media_batch",
    )
    warning = MagicMock()
    serialize = MagicMock()
    monkeypatch.setattr(jma.QMessageBox, "warning", warning)
    monkeypatch.setattr(jma, "_serialize_job_data", serialize)

    jma.start_job_processor(window, ["another"])

    warning.assert_called_once()
    serialize.assert_not_called()
    processor.stop_processing.assert_not_called()
    assert window.job_processor is None
    assert load_session(tmp_path) == (recording if phase == "recovery" else None)


@pytest.mark.parametrize("fault", ["schema", "assets", "active", "timeout"])
def test_appended_job_errors_respect_active_recording_and_loading_state(
    tmp_path, monkeypatch, fault
):
    from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    media = tmp_path / "video.mp4"
    media.touch()
    job = {
        "selected_media_id": "id",
        "target_medias_data": [{"media_id": "id", "media_path": str(media)}],
    }
    for name in ("first", "bad", "last"):
        data = dict(job)
        if name == "bad" and fault == "schema":
            data["target_faces_data"] = None
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    queue = JobRecoveryQueue.create(
        tmp_path / "recovery",
        tmp_path,
        ["first"],
        {"path": str(tmp_path / "snapshot.json")},
    )
    entries = JobRecoveryQueue.job_entries(tmp_path, ["bad", "last"])
    queue.append_jobs(entries)
    queue.skip_incomplete("first")
    if fault == "active":
        queue.begin(
            {
                "job_name": "bad",
                "strategy": "resume",
                "output": str(tmp_path / "out.mp4"),
            }
        )
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(queue.directory))
    processor = SimpleNamespace(
        job_data_list=[],
        jobs_dir=tmp_path,
        job_file_hashes={},
        _appended_jobs=entries,
        _appended_index=0,
        skipped_jobs=[],
        cancel_requested_event=threading.Event(),
        master_assets_loaded_event=threading.Event(),
        recovery_state=queue.data,
        job_failed_signal=MagicMock(),
        load_master_assets_signal=MagicMock(),
        MASTER_ASSETS_LOAD_TIMEOUT=0,
    )
    processor._read_job_file = lambda *args, **kwargs: JobProcessor._read_job_file(
        processor, *args, **kwargs
    )

    def load_assets(_assets):
        if fault == "timeout":
            return
        if processor._appended_index == 1:
            processor.master_assets_load_error = "Cannot load embedding"
        processor.master_assets_loaded_event.set()

    processor.load_master_assets_signal.emit.side_effect = load_assets
    jobs = JobProcessor._iter_batch_jobs(processor)
    if fault in ("active", "timeout"):
        with pytest.raises(RuntimeError):
            next(jobs)
        assert JobRecoveryQueue.load(queue.directory).data == queue.data
    else:
        assert [item["job_name_internal"] for item in jobs] == ["last"]
        assert JobRecoveryQueue.load(queue.directory).data["completed"][-1] == {
            "name": "bad",
            "incomplete": True,
        }
        assert len(processor.skipped_jobs) == 1
        assert (tmp_path / "bad.json").is_file()


def test_recovery_processes_appended_jobs_when_original_queue_is_finished(
    tmp_path, monkeypatch
):
    from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    (tmp_path / "original.json").write_text("{}", encoding="utf-8")
    media = tmp_path / "appended.mp4"
    media.touch()
    (tmp_path / "appended.json").write_text(
        json.dumps(
            {
                "selected_media_id": "shared",
                "target_medias_data": [
                    {"media_id": "shared", "media_path": str(media)}
                ],
            }
        ),
        encoding="utf-8",
    )
    queue = JobRecoveryQueue.create(
        tmp_path / "recovery",
        tmp_path,
        ["original"],
        {"path": str(tmp_path / "snapshot.json")},
    )
    queue.append_jobs(JobRecoveryQueue.job_entries(tmp_path, ["appended"]))
    queue.skip_incomplete("original")
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(queue.directory))
    completed_dir = tmp_path / "completed"
    completed_dir.mkdir()
    processor = SimpleNamespace(
        jobs=["appended"],
        jobs_dir=tmp_path,
        completed_dir=completed_dir,
        recovery_state=JobRecoveryQueue.load(queue.directory).data,
        recovered_batch={"jobs": [{"job_name_internal": "original"}]},
        main_window=SimpleNamespace(video_processor=SimpleNamespace()),
        skipped_jobs=[],
        cancel_requested_event=threading.Event(),
        master_assets_loaded_event=threading.Event(),
        job_settings_loaded_event=threading.Event(),
        job_settings_cleared_event=threading.Event(),
        load_master_assets_signal=MagicMock(),
        load_job_settings_signal=MagicMock(),
        clear_job_settings_signal=MagicMock(),
        job_completed_signal=MagicMock(),
        MASTER_ASSETS_LOAD_TIMEOUT=1,
        JOB_SETTINGS_LOAD_TIMEOUT=1,
        JOB_SETTINGS_CLEAR_TIMEOUT=1,
        msleep=lambda _ms: None,
    )
    processor._read_job_file = lambda *args, **kwargs: JobProcessor._read_job_file(
        processor, *args, **kwargs
    )

    def record(name):
        active = JobRecoveryQueue.load(queue.directory)
        output = tmp_path / "output.mp4"
        active.begin({"job_name": name, "strategy": "restart", "output": str(output)})
        output.write_bytes(b"video")
        active.complete(name, published_frames=1)
        return True

    processor._trigger_and_wait_for_processing = record
    processor.load_master_assets_signal.emit.side_effect = lambda _assets: (
        processor.master_assets_loaded_event.set()
    )
    processor.load_job_settings_signal.emit.side_effect = lambda _job: (
        processor.job_settings_loaded_event.set()
    )
    processor.clear_job_settings_signal.emit.side_effect = (
        processor.job_settings_cleared_event.set
    )
    JobProcessor._run_batch(processor)

    (assets,) = processor.load_master_assets_signal.emit.call_args.args
    assert assets["target_medias_data"] == [
        {"media_id": "shared", "media_path": str(media)}
    ]
    (loaded_job,) = processor.load_job_settings_signal.emit.call_args.args
    assert loaded_job["job_name_internal"] == "appended"
    assert processor.batch_succeeded
    assert (completed_dir / "appended.json").is_file()
    assert [
        item["name"]
        for item in JobRecoveryQueue.load(queue.directory).data["completed"]
    ] == ["original", "appended"]


def test_batch_loads_faces_after_applying_saved_backend_and_reuses_them(monkeypatch):
    from app.ui.widgets.actions import job_manager_actions as jma

    window = MagicMock()
    window.control = {}
    window.models_processor = SimpleNamespace(provider_name="CPU")
    window.job_processor = SimpleNamespace(recovery_state=None)
    window.input_faces = {}
    observed = []

    def switch_provider(win, provider):
        win.models_processor.provider_name = provider

    def load_faces(win, data):
        observed.append(
            (win.models_processor.provider_name, win.control["DetectorScoreSlider"])
        )
        win.input_faces.update(data["input_faces_data"])

    monkeypatch.setattr(
        jma.control_actions, "change_execution_provider", switch_provider
    )
    monkeypatch.setattr(
        jma.card_actions, "clear_input_faces", lambda win: win.input_faces.clear()
    )
    monkeypatch.setattr(jma, "_load_job_input_faces", load_faces)
    monkeypatch.setattr(jma, "_wait_for_input_faces_loader", lambda *_a, **_k: None)
    job = {
        "control": {"ProvidersPrioritySelection": "CUDA", "DetectorScoreSlider": 60},
        "input_faces_data": {"input": {"media_path": "face.png"}},
        "target_faces_data": {"target": {"assigned_input_faces": ["input"]}},
    }

    for provider, score in (("CUDA", 60), ("CUDA", 60), ("CPU", 70)):
        job["control"].update(
            ProvidersPrioritySelection=provider, DetectorScoreSlider=score
        )
        jma._apply_job_input_settings(window, job)
        jma._load_batch_input_faces(window, job)

    assert observed == [("CUDA", 60), ("CPU", 70)]


@pytest.mark.parametrize("recording, segments", [(True, False), (False, True)])
def test_recoverable_recording_locks_live_settings_and_timeline(recording, segments):
    from app.ui.widgets.actions import common_actions, video_control_actions

    window = SimpleNamespace(
        video_processor=SimpleNamespace(
            recovery_state={"strategy": "resume"},
            recording=recording,
            is_processing_segments=segments,
        ),
        control={"setting": True},
        parameters={"face": {"strength": 50}},
        markers={},
        dropped_frames={10},
    )
    callback = MagicMock()
    common_actions.update_control(window, "setting", False, exec_function=callback)
    common_actions.update_parameter(window, "strength", 75)
    video_control_actions.set_dropped_frames(window, {11})
    video_control_actions.toggle_drop_frame(window)
    assert window.control == {"setting": True}
    assert window.parameters == {"face": {"strength": 50}}
    assert window.dropped_frames == {10}
    callback.assert_not_called()
    window.video_processor.recovery_state = {"strategy": "restart"}
    assert not common_actions.recording_parameters_locked(window)


def test_batch_load_failure_is_signalled_to_processor(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    processor = SimpleNamespace(
        master_assets_load_error=None, master_assets_loaded_event=threading.Event()
    )
    mw = MagicMock()
    mw.job_processor = processor
    mw._batch_update_in_progress = False
    monkeypatch.setattr(jma, "_clear_main_window_state", lambda *_args: None)
    monkeypatch.setattr(jma.widget_components, "JobLoadingDialog", MagicMock())

    def fail(_main_window, _data):
        raise RuntimeError("media loading failed")

    monkeypatch.setattr(jma, "_load_job_target_media", fail)
    jma.load_master_assets(mw, {})
    assert processor.master_assets_load_error == "media loading failed"
    assert processor.master_assets_loaded_event.is_set()
    assert mw._batch_update_in_progress is False


def test_job_clear_failure_is_signalled_to_processor(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    processor = SimpleNamespace(
        job_settings_clear_error=None, job_settings_cleared_event=threading.Event()
    )
    mw = MagicMock()
    mw.job_processor = processor

    def fail(*_args, **_kwargs):
        raise RuntimeError("clear failed")

    monkeypatch.setattr(jma.card_actions, "clear_target_faces", fail, raising=False)
    jma.clear_job_settings(mw)
    assert processor.job_settings_clear_error == "clear failed"
    assert processor.job_settings_cleared_event.is_set()


def test_failed_recording_start_wakes_job_processor():
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    processor = SimpleNamespace(
        main_window=SimpleNamespace(
            video_processor=SimpleNamespace(
                last_processing_error="Cannot start encoder"
            )
        ),
        processing_started_event=threading.Event(),
        processing_stopped_event=threading.Event(),
        cancel_requested_event=threading.Event(),
    )
    JobProcessor.handle_processing_stopped(processor)
    assert processor.processing_started_event.is_set()
    assert processor.processing_stopped_event.is_set()


@pytest.mark.parametrize(
    "failure",
    ["incomplete", "encoder", "settings", "edited", "assets", "asset_timeout"],
)
def test_job_processor_continues_without_archiving_failed_or_edited_jobs(
    tmp_path, failure
):
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    jobs = ["first", "second"]
    completed_dir = tmp_path / "completed"
    completed_dir.mkdir()
    first, second = (tmp_path / f"{job}.json" for job in jobs)
    first.touch()
    second.touch()
    vp = SimpleNamespace(last_recording_incomplete=False)
    state = SimpleNamespace(
        jobs=jobs,
        jobs_dir=tmp_path,
        completed_dir=completed_dir,
        main_window=SimpleNamespace(video_processor=vp),
        job_data_list=[{"job_name_internal": name} for name in jobs],
        job_file_hashes=dict.fromkeys(jobs, hashlib.sha256(b"").hexdigest()),
        skipped_jobs=[],
        cancel_requested_event=threading.Event(),
        master_assets_loaded_event=threading.Event(),
        job_settings_loaded_event=threading.Event(),
        job_settings_cleared_event=threading.Event(),
        load_master_assets_signal=MagicMock(),
        load_job_settings_signal=MagicMock(),
        clear_job_settings_signal=MagicMock(),
        job_failed_signal=MagicMock(),
        job_completed_signal=MagicMock(),
        all_jobs_done_signal=MagicMock(),
        _analyze_job_batch=MagicMock(return_value={}),
        _finish_recovery_batch=MagicMock(),
        MASTER_ASSETS_LOAD_TIMEOUT=0,
        JOB_SETTINGS_LOAD_TIMEOUT=0,
        JOB_SETTINGS_CLEAR_TIMEOUT=0,
        msleep=lambda _: None,
    )

    def load_assets(_data):
        if failure != "asset_timeout":
            state.master_assets_load_error = (
                "asset load failed" if failure == "assets" else None
            )
            state.master_assets_loaded_event.set()

    def load_settings(data):
        if data["job_name_internal"] == "first" and failure == "settings":
            state.job_settings_load_error = "invalid settings"
        state.job_settings_loaded_event.set()

    processed = []

    def record(name):
        processed.append(name)
        if name == "second":
            return True
        if failure == "edited":
            first.write_bytes(b"new revision")
            return True
        vp.last_recording_incomplete = failure == "incomplete"
        vp.last_processing_error = "encoder failed" if failure == "encoder" else None
        return False

    state.load_master_assets_signal.emit.side_effect = load_assets
    state.load_job_settings_signal.emit.side_effect = load_settings
    state.clear_job_settings_signal.emit.side_effect = (
        state.job_settings_cleared_event.set
    )
    state._trigger_and_wait_for_processing = record
    state._run_batch = lambda: JobProcessor._run_batch(state)
    JobProcessor.run(state)

    state.all_jobs_done_signal.emit.assert_called_once()
    if failure in {"assets", "asset_timeout"}:
        expected = (
            "asset load failed"
            if failure == "assets"
            else "Timeout waiting for master assets to load."
        )
        state.job_failed_signal.emit.assert_called_once_with("Batch Load", expected)
        state.load_job_settings_signal.emit.assert_not_called()
        assert not processed and not state.batch_succeeded
        return
    state.job_failed_signal.emit.assert_not_called()
    assert processed == (["second"] if failure == "settings" else jobs)
    assert (
        state.batch_succeeded
        and first.is_file()
        and (completed_dir / second.name).is_file()
    )
    if failure == "edited":
        assert not state.skipped_jobs
        assert first.read_bytes() == b"new revision"
        assert not (completed_dir / first.name).exists()
    else:
        reason = {
            "incomplete": "incomplete video",
            "encoder": "encoder failed",
            "settings": "invalid settings",
        }
        assert state.skipped_jobs == ["first: " + reason[failure]]


@pytest.mark.parametrize("strategy", ["restart", "resume"])
def test_timeout_marks_error_before_waiting_for_teardown(strategy):
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    processor = SimpleNamespace(recovery_state={"strategy": strategy})
    job = SimpleNamespace(
        main_window=SimpleNamespace(video_processor=processor),
        processing_stopped_event=MagicMock(),
        cancel_requested_event=threading.Event(),
        stop_processing_signal=MagicMock(),
        job_failed_signal=MagicMock(),
    )

    def stop(_untoggle):
        assert processor.last_processing_error == "no heartbeat"

    job.stop_processing_signal.emit.side_effect = stop
    job.processing_stopped_event.wait.return_value = True

    JobProcessor._stop_failed_recording(job, "example", "no heartbeat")

    job.processing_stopped_event.wait.assert_called_once_with(timeout=180)
    job.job_failed_signal.emit.assert_called_once_with("example", "no heartbeat")


def test_stalled_teardown_keeps_current_job_for_watchdog_restart(tmp_path, monkeypatch):
    from app.processors.video_utils import recovery_session
    from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    for name in ("example", "next"):
        (jobs_dir / f"{name}.json").write_text("{}", encoding="utf-8")
    queue = JobRecoveryQueue.create(
        tmp_path / "recovery",
        jobs_dir,
        ["example", "next"],
        {"path": str(tmp_path / "snapshot.json")},
    )
    recording = queue.begin(
        {
            "job_name": "example",
            "strategy": "resume",
            "output": str(tmp_path / "output.mp4"),
            "checkpoint_path": str(queue.directory / "checkpoint.json"),
        }
    )
    processor = SimpleNamespace(recovery_state=recording)
    job = SimpleNamespace(
        main_window=SimpleNamespace(video_processor=processor),
        processing_stopped_event=MagicMock(),
        cancel_requested_event=threading.Event(),
        stop_processing_signal=MagicMock(),
        job_failed_signal=MagicMock(),
    )
    job.processing_stopped_event.wait.return_value = False
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(queue.directory))
    monkeypatch.setenv("VISOMASTER_WATCHDOG_CHILD", "1")

    def exit_now(code):
        raise SystemExit(code)

    monkeypatch.setattr(recovery_session.os, "_exit", exit_now)
    with pytest.raises(SystemExit) as outcome:
        JobProcessor._stop_failed_recording(job, "example", "no heartbeat")
    assert outcome.value.code == recovery_session.RECORDING_TEARDOWN_EXIT_CODE
    resumed = JobRecoveryQueue.load(queue.directory)
    assert resumed.data["completed"] == []
    assert resumed.data["current_recording"] == recording


def test_job_processor_combines_analysis_and_workspace_snapshot(tmp_path, monkeypatch):
    from app.processors.video_utils import recovery_session
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(tmp_path))
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    (jobs_dir / "first.json").write_bytes(b"{}")
    jobs = [{"job_name_internal": "first"}]
    processor = SimpleNamespace(
        jobs_dir=jobs_dir,
        pending_recovery_snapshot={"selected_media_id": None},
        cancel_requested_event=threading.Event(),
        job_data_list=jobs,
        job_file_hashes={"first": hashlib.sha256(b"{}").hexdigest()},
    )

    JobProcessor._prepare_recovery_queue(processor)

    snapshot = recovery_session.load_snapshot(
        tmp_path, processor.recovery_state["snapshot"]
    )
    assert snapshot["selected_media_id"] is None
    assert snapshot["batch"] == {"jobs": jobs}
    assert recovery_session.load_session(tmp_path)["jobs"][0]["name"] == "first"
    assert not list(tmp_path.rglob("jobs.json"))
    assert not list(tmp_path.rglob("analysis.json"))
    assert processor.pending_recovery_snapshot is None


def test_serialize_job_data_dedups_shared_kv_and_skips_empty_sentinels(
    tmp_path, monkeypatch
):
    """_serialize_job_data deduplicates shared embedding KV payloads and skips {} / []."""
    from types import SimpleNamespace
    import numpy as np
    import torch
    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
    from app.ui.widgets.actions import job_manager_actions, save_load_actions

    shared_kv_list = [{"l0": {"k": torch.full((1, 2), 2.0)}}]
    emb_a = SimpleNamespace(
        embedding_name="EmbA",
        embedding_store={"Inswapper128ArcFace": np.array([1.0, 0.0], dtype=np.float32)},
        kv_map_list=shared_kv_list,
        kv_map=None,
        kv_alignment=KV_ALIGNMENT_VERSION,
    )
    emb_b = SimpleNamespace(
        embedding_name="EmbB",
        embedding_store={"Inswapper128ArcFace": np.array([0.0, 1.0], dtype=np.float32)},
        kv_map_list=shared_kv_list,
        kv_map=None,
        kv_alignment=KV_ALIGNMENT_VERSION,
    )
    emb_empty_dict = SimpleNamespace(
        embedding_name="EmbEmptyDict",
        embedding_store={"Inswapper128ArcFace": np.array([0.5, 0.5], dtype=np.float32)},
        kv_map_list=None,
        kv_map={},
        kv_alignment=KV_ALIGNMENT_VERSION,
    )
    emb_empty_list = SimpleNamespace(
        embedding_name="EmbEmptyList",
        embedding_store={"Inswapper128ArcFace": np.array([0.2, 0.8], dtype=np.float32)},
        kv_map_list=[],
        kv_map=None,
        kv_alignment=KV_ALIGNMENT_VERSION,
    )

    monkeypatch.setattr(
        save_load_actions, "sanitize_markers_dictionary", lambda _mw, m: m
    )
    monkeypatch.setattr(save_load_actions, "sanitize_state_dictionary", lambda d, _s: d)

    mw = SimpleNamespace(
        project_root_path=tmp_path,
        control={},
        parameters={},
        target_faces={},
        input_faces={},
        target_videos={},
        selected_video_button=None,
        selected_target_face_id=None,
        merged_embeddings={
            "ea": emb_a,
            "eb": emb_b,
            "ed": emb_empty_dict,
            "el": emb_empty_list,
        },
        embedding_tab_states=[],
        embeddingTabs=None,
        markers={},
        issue_frames_by_face={},
        dropped_frames=set(),
        parameter_section_states={},
        job_marker_pairs=[],
        loaded_face_sets={},
        swapfacesButton=MagicMock(isChecked=MagicMock(return_value=False)),
        editFacesButton=MagicMock(isChecked=MagicMock(return_value=False)),
        last_target_media_folder_path="",
        last_input_media_folder_path="",
        loaded_embedding_filename="",
        video_processor=SimpleNamespace(media_path=""),
    )

    orig_save = save_load_actions._save_hashed_kv_payload
    save_calls: list[dict] = []

    def _spy_save(*a, **kw):
        save_calls.append(a[1])
        return orig_save(*a, **kw)

    monkeypatch.setattr(save_load_actions, "_save_hashed_kv_payload", _spy_save)

    data = job_manager_actions._serialize_job_data(mw)
    assert len(save_calls) == 1
    assert data["embeddings_data"]["ea"]["kv_map"] is not None
    assert (
        data["embeddings_data"]["ea"]["kv_map"]
        == data["embeddings_data"]["eb"]["kv_map"]
    )
    assert data["embeddings_data"]["ed"]["kv_map"] is None
    assert data["embeddings_data"]["el"]["kv_map"] is None
