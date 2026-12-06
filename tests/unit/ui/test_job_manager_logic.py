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
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.helpers.miscellaneous import ParametersDict


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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


def test_job_convert_markers_control_also_converted(mock_main_window, sample_markers):
    """The 'control' dict within each marker is also processed by convert_parameters_to_job_type."""
    from app.ui.widgets.actions.job_manager_actions import convert_markers_to_job_type

    result = convert_markers_to_job_type(mock_main_window, sample_markers, dict)
    # control should still be accessible after conversion
    assert result[50]["control"]["VR180ModeEnableToggle"] is True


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


def test_load_job_settings_restores_selected_target_face_safely(monkeypatch):
    import app.ui.widgets.actions.job_manager_actions as jma

    face_a = MagicMock()
    face_b = MagicMock()
    mw = MagicMock()
    mw.target_videos = {"m1": MagicMock()}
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
    proc.stop_processing_signal.connect(lambda untoggle: stop_calls.append(untoggle))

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
from types import SimpleNamespace
from unittest.mock import MagicMock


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
    monkeypatch.setattr(
        jma.QTimer, "singleShot", lambda _ms, cb: scheduled.append(cb)
    )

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
