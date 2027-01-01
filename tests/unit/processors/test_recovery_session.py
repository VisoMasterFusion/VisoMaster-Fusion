import json
from pathlib import Path
from unittest.mock import MagicMock
from types import SimpleNamespace

import pytest

from app.processors.video_utils import recovery_bridge, recovery_session
from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
from app.processors.video_utils.recording_checkpoint import (
    CheckpointError,
    _file_hash,
    _resolve_path,
)


@pytest.mark.parametrize(
    ("message", "fatal"),
    [
        ("CUDA error: an illegal memory access was encountered", True),
        ("CUDA failure 715: an illegal instruction was encountered", True),
        ("CUDA out of memory", False),
        ("TensorRT engine could not be built", False),
    ],
)
def test_watchdog_only_restarts_on_fatal_cuda_context_errors(
    monkeypatch, tmp_path, message, fatal
):
    monkeypatch.setenv("VISOMASTER_WATCHDOG_CHILD", "1")
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(tmp_path))
    recovery_session.save_session(tmp_path, {"version": 1, "status": "active"})
    exit_process = MagicMock()
    monkeypatch.setattr(recovery_session.os, "_exit", exit_process)

    recovery_session.exit_on_cuda_error(RuntimeError(message))

    if fatal:
        exit_process.assert_called_once_with(recovery_session.CUDA_FATAL_EXIT_CODE)
    else:
        exit_process.assert_not_called()


def _window(tmp_path, monkeypatch):
    from app.ui.widgets.actions import job_manager_actions, video_control_actions

    media = tmp_path / "source.mp4"
    media.write_bytes(b"media")
    snapshot = {
        "target_medias_data": [{"media_id": "video", "media_path": str(media)}],
        "input_faces_data": {},
        "embeddings_data": {},
        "target_faces_data": {},
        "control": {},
        "markers": {},
        "job_marker_pairs": [],
        "dropped_frames": [],
        "selected_media_id": "video",
    }
    monkeypatch.setattr(
        job_manager_actions, "_serialize_job_data", lambda *_a, **_kw: snapshot
    )
    monkeypatch.setattr(
        video_control_actions,
        "resolve_output_folder",
        lambda *_a: str(tmp_path),
        raising=False,
    )
    monkeypatch.setattr(
        recovery_bridge.misc_helpers,
        "get_output_file_path",
        lambda *_a, **_kw: str(tmp_path / "output.mp4"),
    )
    monkeypatch.setattr(recovery_bridge.shutil, "which", lambda name: name)
    vp = SimpleNamespace(
        media_path=str(media),
        file_type="video",
        max_frame_number=7,
        _apply_job_timestamp_to_output_name=lambda _job, name, _use, out: (name, out),
    )
    window = SimpleNamespace(
        video_processor=vp,
        control={"ForceFragmentedRecordingToggle": True},
        job_marker_pairs=[],
        markers={},
        dropped_frames=[],
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        current_job_name="first",
        use_job_name_for_output=False,
        output_file_name=None,
    )
    return window, snapshot


def test_legacy_media_video_only_requires_selection_when_it_is_the_source(tmp_path):
    selected = tmp_path / "selection.jpg"
    selected.write_bytes(b"original")
    saved = {
        "selected_media_id": "s",
        "target_medias_data": [{"media_id": "s", "media_path": str(selected)}],
        "control": {"Strength": 77},
    }
    reference = recovery_session.save_snapshot(tmp_path, saved)
    selected.unlink()
    base = {"media_batch": {"all_faces": False}}
    video = {"snapshot": reference, "media": str(tmp_path / "queued.mp4")}
    effective = recovery_bridge._media_video_workspace(tmp_path, video, base)
    assert effective == {**saved, **base}
    with pytest.raises(CheckpointError):
        recovery_session.load_snapshot(tmp_path, reference)
    video["media"] = str(selected)
    with pytest.raises(CheckpointError):
        recovery_bridge._media_video_workspace(tmp_path, video, base)


def test_media_video_restores_live_settings_without_original_selection(
    tmp_path, monkeypatch
):
    from app.ui.widgets.actions import job_manager_actions, video_control_actions

    window, live = _window(tmp_path, monkeypatch)
    window.target_faces = {}
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    from app.helpers.miscellaneous import ParametersDict

    window.default_parameters = ParametersDict({}, {})
    live["markers"] = {0: {"parameters": {}, "control": {}}}
    live["job_marker_pairs"] = [(10, 12)]
    original = tmp_path / "old.jpg"
    original.write_bytes(b"old")
    live["target_medias_data"][0]["media_path"] = str(original)
    source = Path(window.video_processor.media_path)
    queue = recovery_bridge.begin_media_batch(
        window, [(source, "video")], {"all_faces": False}
    )
    original.unlink()
    window._recoverable_media_item = queue.data["jobs"][0]
    live["control"] = {"Strength": 90}
    live["target_faces_data"] = {"f": {"embedding_store": {"extra": [1.0]}}}
    recording = recovery_bridge.begin_recording(
        window, job_context=False, batch_processing=True
    )
    assert recording["snapshot"] == queue.data["snapshot"]
    assert set(recording["media_settings"]) == {"control", "target_faces_data"}
    restored = MagicMock()
    monkeypatch.setattr(
        job_manager_actions, "_restore_workspace_from_snapshot", restored
    )
    monkeypatch.setattr(video_control_actions, "process_batch_images", MagicMock())
    base = recovery_session.load_snapshot(directory, queue.data["snapshot"])
    # A removed target may still have an aged embedding in the batch snapshot.
    base["media_batch"]["aged_faces"] = {"obsolete": {"embeddings": {}}}
    recovery_bridge._restore_media_batch(window, base)
    effective = restored.call_args.args[1]
    assert effective["control"] == live["control"]
    assert effective["target_faces_data"] == live["target_faces_data"]
    assert base["control"] == {}
    live["selected_media_id"] = None
    assert (
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=True
        )
        == recording
    )
    from PySide6.QtWidgets import QApplication, QMessageBox

    source.write_bytes(b"replacement")
    close = MagicMock()
    monkeypatch.setattr(QApplication, "exit", close)
    monkeypatch.setattr(QMessageBox, "critical", MagicMock())
    monkeypatch.delenv(recovery_session.MANUAL_RECOVERY_ENV, raising=False)
    restored.reset_mock()
    recovery_bridge.restore_recording(window)
    close.assert_called_once_with(recovery_session.RECOVERY_DEFERRED_EXIT_CODE)
    restored.assert_not_called()
    assert JobRecoveryQueue.load(directory).data["current_recording"] == recording


def test_missing_shared_snapshot_does_not_advance_media_queue(tmp_path, monkeypatch):
    window, _ = _window(tmp_path, monkeypatch)
    window.target_faces = {}
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    queue = recovery_bridge.begin_media_batch(
        window, [(window.video_processor.media_path, "video")], {"all_faces": False}
    )
    window._recoverable_media_item = queue.data["jobs"][0]
    Path(queue.data["snapshot"]["path"]).unlink()
    with pytest.raises(recovery_session.RecoveryDependencyUnavailable):
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=True
        )
    assert JobRecoveryQueue.load(directory).data == queue.data


def test_media_batch_recovers_image_video_and_remaining_image(tmp_path, monkeypatch):
    import numpy as np
    import torch

    from app.ui.widgets.actions import job_manager_actions, video_control_actions

    window, snapshot = _window(tmp_path, monkeypatch)
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    monkeypatch.setenv("VISOMASTER_WATCHDOG_CHILD", "1")
    monkeypatch.delenv(recovery_session.MANUAL_RECOVERY_ENV, raising=False)
    aged_kv = {"layer": {"k": torch.tensor([3.0])}}
    window.target_faces = {
        "face": SimpleNamespace(
            aged_input_embedding={"model": np.asarray([1.0, 2.0], dtype=np.float32)},
            aged_kv_map=aged_kv,
        )
    }
    window.models_processor = SimpleNamespace(device="cpu")
    window._removed_target_face_embeddings = [np.array([0.2, 0.4], dtype=np.float32)]
    image = tmp_path / "照片.jpg"
    image.write_bytes(b"image")
    queue = recovery_bridge.begin_media_batch(
        window,
        [
            (image, "image"),
            (window.video_processor.media_path, "video"),
            (image, "image"),
        ],
        {"all_faces": False},
    )
    assert any(
        path["path"].endswith(".pt") for path in queue.data["snapshot"]["dependencies"]
    )
    exit_process = MagicMock()
    monkeypatch.setattr(recovery_session.os, "_exit", exit_process)
    recovery_session.exit_on_cuda_error(RuntimeError("CUDA illegal memory access"))
    exit_process.assert_called_once_with(recovery_session.CUDA_FATAL_EXIT_CODE)

    target = tmp_path / "image-output.jpg"
    reservation = queue.begin(
        {
            "job_name": "0",
            "strategy": "restart",
            "media": str(image),
            "output": str(target),
        }
    )
    queue = JobRecoveryQueue.load(directory)
    assert queue.data["current_recording"] == reservation
    target.write_bytes(b"published image")
    queue.complete("0", published_frames=None)

    window._recoverable_media_item = queue.data["jobs"][1]
    video = recovery_bridge.begin_recording(
        window, job_context=False, batch_processing=True
    )
    assert video["snapshot"] == queue.data["snapshot"]
    assert video["media_settings"] == {}
    assert len(list(directory.glob("snapshot-*.json"))) == 1
    window._removed_target_face_embeddings = []
    assert video["job_name"] == "1"
    assert video["strategy"] == "resume"
    assert (
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=True
        )
        == video
    )

    restored_face = SimpleNamespace(aged_input_embedding={}, aged_kv_map=None)

    def replace_faces(*_args, **_kwargs):
        window.target_faces = {"face": restored_face}

    restore_workspace = MagicMock(side_effect=replace_faces)
    resume_media = MagicMock()
    monkeypatch.setattr(
        job_manager_actions, "_restore_workspace_from_snapshot", restore_workspace
    )
    monkeypatch.setattr(video_control_actions, "process_batch_images", resume_media)
    recovery_bridge.restore_recording(window)
    restore_workspace.assert_called_once_with(
        window, snapshot, strict=True, refresh_preview=False
    )
    np.testing.assert_array_equal(
        restored_face.aged_input_embedding["model"], [1.0, 2.0]
    )
    assert torch.equal(restored_face.aged_kv_map["layer"]["k"], aged_kv["layer"]["k"])
    np.testing.assert_allclose(window._removed_target_face_embeddings, [[0.2, 0.4]])
    resumed = resume_media.call_args.kwargs["recovery_queue"]
    assert resumed.data["completed"] == [{"name": "0", "output": str(target)}]
    assert resumed.data["current_recording"] == video
    assert resumed.data["jobs"][2]["type"] == "image"

    Path(video["output"]).write_bytes(b"published video")
    recovery_bridge.end_recording(published_frames=5)
    final_queue = JobRecoveryQueue.load(directory)
    last_image = final_queue.begin(
        {
            "job_name": "2",
            "strategy": "restart",
            "media": str(image),
            "output": str(target),
        }
    )
    assert last_image["output"] != str(target)
    Path(last_image["output"]).write_bytes(b"last image")
    final_queue.complete("2", published_frames=None)
    final_queue.finish()
    assert not recovery_session.has_active_recovery(directory)


def test_restore_preserves_files_when_checkpoint_path_is_missing(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(tmp_path))
    dialog = MagicMock()
    monkeypatch.setattr(QMessageBox, "critical", dialog)
    recovery_session.save_session(
        tmp_path,
        {
            "version": 1,
            "kind": "recording",
            "status": "active",
            "strategy": "resume",
        },
    )

    recovery_bridge.restore_recording(SimpleNamespace())

    assert recovery_session.load_session(tmp_path)["status"] == "cancelled"
    assert (tmp_path / recovery_session.KEEP_RECOVERY_FILES).is_file()
    assert "missing its checkpoint path" in dialog.call_args.args[2]


def test_unavailable_source_defers_recovery_without_cancelling(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox

    source = tmp_path / "source.mp4"
    source.write_bytes(b"movie")
    snapshot = {
        "selected_media_id": "video",
        "target_medias_data": [{"media_id": "video", "media_path": str(source)}],
    }
    directory = tmp_path / "recovery"
    reference = recovery_session.save_snapshot(directory, snapshot)
    recovery_session.save_session(
        directory,
        {
            "version": 1,
            "status": "active",
            "kind": "recording",
            "strategy": "resume",
            "checkpoint_path": "checkpoint.json",
            "snapshot": reference,
        },
    )
    source.rename(tmp_path / "offline.mp4")
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    close = MagicMock()
    dialog = MagicMock()
    monkeypatch.setattr(QApplication, "exit", close)
    monkeypatch.setattr(QMessageBox, "critical", dialog)

    recovery_bridge.restore_recording(SimpleNamespace())

    close.assert_called_once_with(recovery_session.RECOVERY_DEFERRED_EXIT_CODE)
    dialog.assert_not_called()
    assert recovery_session.has_active_recovery(directory)
    (tmp_path / "offline.mp4").rename(source)
    assert recovery_bridge.snapshot_for_restore()[1] == snapshot


@pytest.mark.parametrize(
    ("manual_launch", "confirm", "expect_prompt"),
    [(True, None, True), (True, False, False), (False, True, False)],
)
def test_recovery_confirmation_only_on_manual_launch(
    monkeypatch, manual_launch, confirm, expect_prompt
):
    from PySide6.QtWidgets import QApplication, QMessageBox

    state = {"kind": "batch"}
    monkeypatch.delenv(recovery_session.MANUAL_RECOVERY_ENV, raising=False)
    if manual_launch:
        monkeypatch.setenv(recovery_session.MANUAL_RECOVERY_ENV, "1")
    controls = {} if confirm is None else {"ConfirmRecordingRecoveryToggle": confirm}
    monkeypatch.setattr(
        recovery_bridge, "snapshot_for_restore", lambda: (state, {"control": controls})
    )
    question = MagicMock(return_value=QMessageBox.StandardButton.No)
    close = MagicMock()
    restore = MagicMock()
    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(QApplication, "exit", close)
    monkeypatch.setattr(recovery_bridge, "restore_batch", restore)

    recovery_bridge.restore_recording(SimpleNamespace(control={}))

    if not expect_prompt:
        question.assert_not_called()
        close.assert_not_called()
        restore.assert_called_once()
    else:
        assert question.call_args.args[-1] == QMessageBox.StandardButton.Yes
        close.assert_called_once_with(recovery_session.RECOVERY_DEFERRED_EXIT_CODE)
        restore.assert_not_called()


def test_snapshot_validates_only_recording_dependencies(tmp_path):
    face = tmp_path / "assigned.png"
    face.write_bytes(b"original")
    directory = tmp_path / "recovery"
    workspace = {
        "target_faces_data": {"target": {"assigned_input_faces": ["assigned"]}},
        "input_faces_data": {
            "assigned": {"media_path": str(face)},
            "unused": {"media_path": str(tmp_path / "missing.png")},
        },
        "embeddings_data": {"unused": {"kv_map": str(tmp_path / "missing.pt")}},
    }
    recording = recovery_session.save_snapshot(directory, workspace)
    batch = recovery_session.save_snapshot(
        directory, {**workspace, "batch": {"jobs": []}}
    )
    assert [entry["path"] for entry in recording["dependencies"]] == [
        str(face.resolve())
    ]
    assert not batch["dependencies"]
    # Older snapshots could list unassigned assets that disappeared after recording started.
    recording["dependencies"].append(
        {"path": str(tmp_path / "missing.pt"), "sha256": "old"}
    )
    assert recovery_session.load_snapshot(directory, recording) == workspace
    face.write_bytes(b"changed")
    with pytest.raises(CheckpointError, match="dependency changed"):
        recovery_session.load_snapshot(directory, recording)


def test_snapshot_rejects_retargeted_assigned_path(tmp_path, monkeypatch):
    original = tmp_path / "original.png"
    replacement = tmp_path / "replacement.png"
    original.write_bytes(b"face")
    replacement.write_bytes(b"face")
    alias = str(tmp_path / "face-link.png")
    resolve = recovery_session._resolve_path
    resolved = original

    def resolve_alias(path, **kwargs):
        return resolved if path == alias else resolve(path, **kwargs)

    monkeypatch.setattr(recovery_session, "_resolve_path", resolve_alias)
    reference = recovery_session.save_snapshot(
        tmp_path,
        {
            "target_faces_data": {"target": {"assigned_input_faces": ["face"]}},
            "input_faces_data": {"face": {"media_path": alias}},
        },
    )
    resolved = replacement
    with pytest.raises(CheckpointError, match="dependency changed"):
        recovery_session.load_snapshot(tmp_path, reference)


def test_resolve_path_falls_back_for_winerror_1005(tmp_path, monkeypatch):
    path = tmp_path / "network-volume.mp4"
    path.write_bytes(b"media")
    original_resolve = type(path).resolve

    def limited_provider(self, strict=False):
        if self == path:
            error = OSError("This volume has no recognized file system")
            object.__setattr__(error, "winerror", 1005)
            raise error
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(type(path), "resolve", limited_provider)
    assert _resolve_path(path, strict=True) == path.absolute()
    assert _file_hash(_resolve_path(path, strict=True)) == _file_hash(path)


def test_recording_snapshot_samples_source_without_full_hash(tmp_path, monkeypatch):
    from app.processors.video_utils import recovery_session

    source = tmp_path / "large.mp4"
    unrelated = tmp_path / "unrelated.mp4"
    with source.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024)
    snapshot = {
        "selected_media_id": "video",
        "target_medias_data": [
            {"media_id": "video", "media_path": str(source)},
            {"media_id": "unrelated", "media_path": str(unrelated)},
        ],
    }
    full_hash = recovery_session._file_hash

    def hash_without_source(path):
        assert path != source
        return full_hash(path)

    monkeypatch.setattr(recovery_session, "_file_hash", hash_without_source)
    reference = recovery_session.save_snapshot(tmp_path, snapshot)
    assert [item["path"] for item in reference["dependencies"]] == [
        str(source.resolve())
    ]
    assert recovery_session.load_snapshot(tmp_path, reference) == snapshot
    with source.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(CheckpointError, match="Source media changed"):
        recovery_session.load_snapshot(tmp_path, reference)


def test_recording_state_is_committed_and_cancelled(tmp_path, monkeypatch):
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    window, _ = _window(tmp_path, monkeypatch)
    state = recovery_bridge.begin_recording(
        window, job_context=False, batch_processing=False
    )
    assert state["strategy"] == "resume"
    state["fps"] = 5
    recovery_bridge.update_recording(state)
    assert recovery_session.load_session(directory)["fps"] == 5
    recovery_bridge.end_recording(cancelled=True)
    assert not recovery_session.has_active_recovery(directory)


@pytest.mark.parametrize("started", [False, True])
def test_batch_advances_after_failed_job_with_or_without_recording(
    tmp_path, monkeypatch, started
):
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    for name in ("first", "second"):
        (jobs / f"{name}.json").write_text("{}", encoding="utf-8")
    queue = JobRecoveryQueue.create(
        directory, jobs, ["first", "second"], {"path": str(tmp_path / "workspace.json")}
    )
    if started:
        queue.begin(
            {
                "job_name": "first",
                "output": str(tmp_path / "first.mp4"),
                "strategy": "resume",
            }
        )
        recovery_bridge.end_recording(cancelled=True)
    assert recovery_bridge.finish_batch_item("first") is False

    recovered = JobRecoveryQueue.load(directory)
    assert recovered.data["completed"] == [{"name": "first", "incomplete": True}]
    recovered.begin(
        {
            "job_name": "second",
            "output": str(tmp_path / "second.mp4"),
            "strategy": "resume",
        }
    )
    assert recovered.data["current_recording"]["job_name"] == "second"


@pytest.mark.parametrize("saved_setting", [None, False])
def test_missing_ffprobe_does_not_block_original_recording_path(
    tmp_path,
    monkeypatch,
    saved_setting,
):
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    window, _ = _window(tmp_path, monkeypatch)
    if saved_setting is None:
        window.control.pop("ForceFragmentedRecordingToggle")
    else:
        window.control["ForceFragmentedRecordingToggle"] = saved_setting
    monkeypatch.setattr(recovery_bridge.shutil, "which", lambda _name: None)
    state = recovery_bridge.begin_recording(
        window, job_context=False, batch_processing=False
    )
    assert state["strategy"] == "restart"


@pytest.mark.parametrize(
    ("fragmented", "batch"), [(False, True), (True, False), (True, True)]
)
def test_recording_fragmentation_follows_setting(
    tmp_path, monkeypatch, fragmented, batch
):
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(tmp_path / "recovery"))
    window, _ = _window(tmp_path, monkeypatch)
    window.control.update(
        {
            "ForceFragmentedRecordingToggle": fragmented,
            "OutputFpsCapEnableToggle": True,
            "KeepControlsToggle": True,
        }
    )
    window.markers = {1: {}}
    window.job_marker_pairs = [(1, 3)]
    window.dropped_frames = [2]

    state = recovery_bridge.begin_recording(
        window, job_context=batch, batch_processing=batch
    )
    assert state["strategy"] == ("resume" if fragmented else "restart")


def test_standalone_recovery_is_bound_to_the_selected_recording(tmp_path, monkeypatch):
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    monkeypatch.setenv("VISOMASTER_RESUME_RECORDING", "1")
    window, _ = _window(tmp_path, monkeypatch)
    state = recovery_bridge.begin_recording(
        window, job_context=False, batch_processing=True
    )
    checkpoint = Path(state["checkpoint_path"])
    checkpoint.write_text("{}", encoding="utf-8")
    original_media = window.video_processor.media_path
    window._standalone_recording_to_restore = state
    window.video_processor.media_path = str(tmp_path / "other.mp4")

    with pytest.raises(CheckpointError, match="does not match"):
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=True
        )
    with pytest.raises(CheckpointError, match="already active"):
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=True
        )

    window.video_processor.media_path = original_media
    window._standalone_recording_to_restore = state
    assert (
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=True
        )
        == state
    )
    assert window._standalone_recording_to_restore is None

    recovery_bridge.end_recording(cancelled=True, preserve=True)
    archived = json.loads(
        (directory / f"failed-{checkpoint.stem}.json").read_text(encoding="utf-8")
    )
    assert archived["output"] == state["output"]
    next_state = recovery_bridge.begin_recording(
        window, job_context=False, batch_processing=True
    )
    assert next_state["checkpoint_path"] != state["checkpoint_path"]
    assert checkpoint.is_file()


def test_enabled_fragmentation_reports_missing_ffprobe(tmp_path, monkeypatch):
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(tmp_path / "recovery"))
    window, _ = _window(tmp_path, monkeypatch)
    monkeypatch.setattr(
        recovery_bridge.shutil, "which", lambda name: name if name == "ffmpeg" else None
    )
    with pytest.raises(CheckpointError, match="requires FFmpeg and FFprobe"):
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=False
        )


def test_recording_output_must_not_overwrite_other_snapshot_media(
    tmp_path, monkeypatch
):
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    window, snapshot = _window(tmp_path, monkeypatch)
    other = tmp_path / "other.mp4"
    other.write_bytes(b"other media")
    snapshot["target_medias_data"].append(
        {"media_id": "other", "media_path": str(other)}
    )
    monkeypatch.setattr(
        recovery_bridge.misc_helpers,
        "get_output_file_path",
        lambda *_a, **_kw: str(other),
    )
    with pytest.raises(CheckpointError, match="overwrite"):
        recovery_bridge.begin_recording(
            window, job_context=False, batch_processing=False
        )
    assert recovery_session.load_session(directory) is None


def test_batch_recording_update_does_not_replace_batch_journal(tmp_path, monkeypatch):
    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    window, snapshot = _window(tmp_path, monkeypatch)
    reference = recovery_session.save_snapshot(directory, snapshot)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "first.json").write_text("{}", encoding="utf-8")
    JobRecoveryQueue.create(directory, jobs, ["first"], reference)
    state = recovery_bridge.begin_recording(
        window, job_context=True, batch_processing=False
    )
    state["fps"] = 5
    recovery_bridge.update_recording(state)
    journal = recovery_session.load_session(directory)
    assert journal["kind"] == "batch"
    assert journal["current_recording"]["fps"] == 5
    assert journal["current_recording"]["job_name"] == "first"

    output = Path(state["output"])
    output.write_bytes(b"complete output")
    recovery_bridge.end_recording(published_frames=5)
    journal = recovery_session.load_session(directory)
    assert journal["status"] == "active"
    assert journal["current_recording"] is None
    assert journal["completed"][0] == {
        "name": "first",
        "output": str(output),
        "frames": 5,
    }
    assert not list(directory.rglob("jobs.json"))


@pytest.mark.parametrize("reuse_snapshot", [False, True])
def test_resume_checks_recording_controls_and_reports_changed_keys(
    tmp_path, monkeypatch, reuse_snapshot
):
    from app.ui.widgets.actions import job_manager_actions

    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    window, snapshot = _window(tmp_path, monkeypatch)
    serializer = MagicMock(return_value=snapshot)
    monkeypatch.setattr(job_manager_actions, "_serialize_job_data", serializer)
    snapshot["control"] = {
        "ForceFragmentedRecordingToggle": True,
        "OutputFpsCapEnableToggle": True,
        "ThemeSelection": "saved",
    }
    from app.helpers.miscellaneous import ParametersDict

    window.default_parameters = ParametersDict({}, {})
    snapshot["markers"] = {
        12: {
            "control": {
                "ForceFragmentedRecordingToggle": True,
                "OutputFpsCapEnableToggle": False,
            }
        }
    }
    recorded = {
        "status": "active",
        "job_name": "first",
        "strategy": "resume",
        "snapshot": recovery_session.save_snapshot(directory, snapshot),
    }
    recovery_session.save_session(
        directory,
        {
            "version": recovery_session.BATCH_VERSION,
            "status": "active",
            "kind": "batch",
            "current_recording": recorded,
        },
    )
    load_snapshot = MagicMock(wraps=recovery_session.load_snapshot)
    monkeypatch.setattr(recovery_bridge, "load_snapshot", load_snapshot)
    if reuse_snapshot:
        verified = recovery_session.load_snapshot(directory, recorded["snapshot"])
        window.job_processor = SimpleNamespace(
            restored_recording_snapshot=(recorded["snapshot"], verified)
        )
    snapshot["control"].update(
        {
            "ForceFragmentedRecordingToggle": False,
            "ConfirmRecordingRecoveryToggle": True,
            "KeepFoundFacesToggle": False,
            "ThemeSelection": "current",
            "NewOptionToggle": True,
        }
    )
    snapshot["markers"][12]["control"] = {}
    assert (
        recovery_bridge.begin_recording(window, job_context=True, batch_processing=True)
        == recorded
    )
    serializer.assert_called_once_with(window, save_kv_maps=False)
    if reuse_snapshot:
        load_snapshot.assert_not_called()
        assert window.job_processor.restored_recording_snapshot is None
    else:
        load_snapshot.assert_called_once_with(directory, recorded["snapshot"])

    snapshot["control"]["OutputFpsCapEnableToggle"] = False
    with pytest.raises(CheckpointError, match=r"control \(OutputFpsCapEnableToggle\)"):
        recovery_bridge.begin_recording(window, job_context=True, batch_processing=True)


def test_resume_rejects_malformed_saved_parameters():
    with pytest.raises(CheckpointError, match="parameters"):
        recovery_bridge._verify_target_faces(
            SimpleNamespace(),
            {"face": {"parameters": {}}},
            {"face": {"parameters": None}},
        )


def test_resume_allows_new_face_defaults_but_rejects_changed_settings(
    tmp_path, monkeypatch
):
    from app.helpers.miscellaneous import ParametersDict

    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    window, snapshot = _window(tmp_path, monkeypatch)
    defaults = {
        "StrengthSlider": 50,
        "NewBlendSlider": 0.7,
        "NewFeatureToggle": False,
        "NewModeSelection": "Auto",
    }
    window.default_parameters = ParametersDict(defaults, {})
    face = {
        "parameters": {"StrengthSlider": 75},
        "assigned_input_embedding": {"model": [1.0]},
    }
    snapshot["target_faces_data"] = {"face": face}
    recorded = {
        "status": "active",
        "job_name": "first",
        "strategy": "resume",
        "snapshot": recovery_session.save_snapshot(directory, snapshot),
    }
    recovery_session.save_session(
        directory,
        {
            "version": recovery_session.BATCH_VERSION,
            "kind": "batch",
            "status": "active",
            "current_recording": recorded,
        },
    )
    params = face["parameters"] = {**defaults, **face["parameters"]}
    assert (
        recovery_bridge.begin_recording(window, job_context=True, batch_processing=True)
        == recorded
    )

    for name, changed in (
        ("StrengthSlider", 50),
        ("NewBlendSlider", 0.2),
        ("NewFeatureToggle", True),
        ("NewModeSelection", "Manual"),
    ):
        original = params[name]
        params[name] = changed
        with pytest.raises(CheckpointError, match=f"parameters[.]{name}"):
            recovery_bridge.begin_recording(
                window, job_context=True, batch_processing=True
            )
        params[name] = original
    del params["StrengthSlider"]
    with pytest.raises(CheckpointError, match="parameters[.]StrengthSlider"):
        recovery_bridge.begin_recording(window, job_context=True, batch_processing=True)
    params["StrengthSlider"] = 75
    face["assigned_input_embedding"] = {"model": [0.99]}
    with pytest.raises(CheckpointError, match="assigned_input_embedding"):
        recovery_bridge.begin_recording(window, job_context=True, batch_processing=True)


def test_recovery_validates_loaded_kv_payload_across_embedding_tabs(tmp_path):
    import torch

    path = tmp_path / "embedding.pt"
    torch.save({"kv_map_list": [{"layer": torch.tensor([1.0])}]}, path)
    embed = SimpleNamespace(kv_map=None, kv_map_list=[{"layer": torch.tensor([1.0])}])
    window = SimpleNamespace(
        merged_embeddings={}, embedding_tab_states=[{"embeddings": {"embed": embed}}]
    )
    store = {"arcface": [1.0]}
    snapshot = {
        "target_faces_data": {"face": {"assigned_merged_embeddings": ["embed"]}},
        "embeddings_data": {"embed": {"embedding_store": store, "kv_map": str(path)}},
    }
    restored = {"embeddings_data": {"embed": {"embedding_store": store}}}
    recovery_bridge._verify_recovery_assets(window, restored, snapshot)

    embed.kv_map_list = [{"layer": torch.tensor([2.0])}]
    with pytest.raises(CheckpointError, match="K/V data changed"):
        recovery_bridge._verify_recovery_assets(window, restored, snapshot)


@pytest.mark.parametrize("outcome", ["recording", "not_started", "exception"])
def test_restored_file_batch_flag_is_scoped_to_recording(outcome):
    signal = MagicMock()
    processor = SimpleNamespace(
        processing_stopped_signal=signal,
        recording=False,
        processing=False,
        is_processing_segments=False,
    )
    window = SimpleNamespace(is_batch_processing=False, video_processor=processor)

    def start(checked):
        assert checked and window.is_batch_processing
        if outcome == "exception":
            raise RuntimeError("recording startup failed")
        processor.recording = outcome == "recording"

    window.buttonMediaRecord = SimpleNamespace(setChecked=start)
    if outcome == "exception":
        with pytest.raises(RuntimeError, match="recording startup failed"):
            recovery_bridge._start_restored_batch_video(window)
    else:
        recovery_bridge._start_restored_batch_video(window)

    callback = signal.connect.call_args.args[0]
    if outcome == "recording":
        assert window.is_batch_processing
        signal.disconnect.assert_not_called()
        callback()
    assert not window.is_batch_processing
    signal.disconnect.assert_called_once_with(callback)


@pytest.mark.parametrize("incomplete", [False, True])
def test_batch_restore_moves_committed_job_and_resumes_remaining(
    tmp_path, monkeypatch, incomplete
):
    from app.ui.widgets.actions import job_manager_actions

    directory = tmp_path / "recovery"
    monkeypatch.setenv("VISOMASTER_RECOVERY_DIR", str(directory))
    snapshot = {"batch": {"jobs": []}}
    reference = recovery_session.save_snapshot(directory, snapshot)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    for name in ("first", "second", "third"):
        (jobs / f"{name}.json").write_text(json.dumps({"name": name}), encoding="utf-8")
    queue = JobRecoveryQueue.create(
        directory, jobs, ["first", "second", "third"], reference
    )
    output = tmp_path / "first.mp4"
    output.write_bytes(b"finished")
    queue.begin({"job_name": "first", "strategy": "restart", "output": str(output)})
    if incomplete:
        recovery_bridge.end_recording(cancelled=True, incomplete=True)
    else:
        queue.complete("first", published_frames=5)
    calls = []
    monkeypatch.setattr(
        job_manager_actions,
        "start_job_processor",
        lambda _window, **kwargs: calls.append(kwargs),
    )

    recovery_bridge.restore_batch(SimpleNamespace(), snapshot)

    restored = JobRecoveryQueue.load(queue.directory)
    assert [entry["name"] for entry in restored.data["completed"]] == ["first"]
    assert (jobs / "completed" / "first.json").is_file() is not incomplete
    assert (jobs / "first.json").is_file() is incomplete
    assert calls[0]["jobs_to_process"] == ["second", "third"]
    assert recovery_session.load_session(directory)["current_recording"] is None
    restored.begin(
        {
            "job_name": "second",
            "strategy": "restart",
            "output": str(tmp_path / "second.mp4"),
        }
    )
