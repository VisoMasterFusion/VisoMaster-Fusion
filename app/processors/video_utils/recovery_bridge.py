"""Connect UI recording state to the supervised recovery journal."""

from collections.abc import Mapping
import os
from pathlib import Path
import shutil
import time
import uuid

from app.helpers import miscellaneous as misc_helpers
from app.processors.video_utils.recording_checkpoint import (
    CheckpointError,
    RecoveryDependencyUnavailable,
    _resolve_path,
    _source_identity,
    _verify_source_identity,
    _write_json_atomic,
)
from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
from app.processors.video_utils.recovery_session import (
    JOB_RECORDING_SETTINGS,
    KEEP_RECOVERY_FILES,
    MANUAL_RECOVERY_ENV,
    RECORDING_SETTINGS,
    RECOVERY_DEFERRED_EXIT_CODE,
    load_session,
    load_snapshot,
    recovery_directory,
    save_session,
    save_snapshot,
    synchronized,
)


def _same_kv_payload(actual, expected) -> bool:
    import torch

    if isinstance(actual, torch.Tensor) or isinstance(expected, torch.Tensor):
        return (
            isinstance(actual, torch.Tensor)
            and isinstance(expected, torch.Tensor)
            and actual.dtype == expected.dtype
            and torch.equal(actual.detach().cpu(), expected)
        )
    if isinstance(expected, Mapping):
        return (
            isinstance(actual, Mapping)
            and actual.keys() == expected.keys()
            and all(
                _same_kv_payload(actual[key], value) for key, value in expected.items()
            )
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, type(expected))
            and len(actual) == len(expected)
            and all(
                _same_kv_payload(left, right) for left, right in zip(actual, expected)
            )
        )
    return actual == expected


def _changed_keys(actual: dict, expected: dict) -> list[str]:
    return sorted(
        (actual.keys() ^ expected.keys())
        | {
            key
            for key in actual.keys() & expected.keys()
            if actual[key] != expected[key]
        }
    )


def _verify_target_faces(
    main_window, restored: dict | None, saved: dict | None
) -> None:
    """Accept new face parameters only at the defaults used by the workspace loader."""
    if restored is None and saved is None:
        return
    error = "Recovery job settings changed: target_faces_data"
    if restored is None or saved is None or restored.keys() != saved.keys():
        raise CheckpointError(f"{error} (face IDs)")
    for face_id, expected in saved.items():
        actual = restored[face_id]
        changes = _changed_keys(actual, expected)
        if (
            "parameters" in changes
            and isinstance(actual.get("parameters"), dict)
            and isinstance(expected.get("parameters", {}), dict)
        ):
            # Keep all saved keys so removal or a change to an existing value
            # cannot be hidden by sanitizing both sides against the new schema.
            parameters = {
                **main_window.default_parameters.data,
                **expected.get("parameters", {}),
            }
            changes.remove("parameters")
            changes.extend(
                f"parameters.{key}"
                for key in _changed_keys(actual["parameters"], parameters)
            )
        if changes:
            raise CheckpointError(f"{error} ({face_id}: {', '.join(changes)})")


def _verify_recovery_assets(main_window, restored: dict, expected: dict) -> None:
    from app.ui.widgets.actions import job_manager_actions, list_view_actions

    faces = expected.get("target_faces_data") or {}
    input_ids = {
        asset
        for face in faces.values()
        for asset in face.get("assigned_input_faces", [])
    }
    for face_id in input_ids:
        current_face = restored.get("input_faces_data", {}).get(face_id)
        saved_face = expected.get("input_faces_data", {}).get(face_id)
        if (
            not current_face
            or not saved_face
            or _resolve_path(current_face["media_path"])
            != _resolve_path(saved_face["media_path"])
        ):
            raise CheckpointError(f"Recovery input face changed: {face_id}")

    embedding_ids = {
        asset
        for face in faces.values()
        for asset in face.get("assigned_merged_embeddings", [])
    }
    if not embedding_ids:
        return
    loaded = list_view_actions.get_all_merged_embeddings(main_window)
    for embedding_id in embedding_ids:
        embed = loaded.get(embedding_id)
        saved = expected.get("embeddings_data", {}).get(embedding_id)
        actual = restored.get("embeddings_data", {}).get(embedding_id)
        if (
            embed is None
            or not saved
            or not actual
            or actual["embedding_store"] != saved["embedding_store"]
        ):
            raise CheckpointError(f"Recovery embedding changed: {embedding_id}")
        live_field = "kv_map_list" if getattr(embed, "kv_map_list", None) else "kv_map"
        live_payload = getattr(embed, live_field, None)
        if not saved.get("kv_map"):
            if live_payload:
                raise CheckpointError(
                    f"Recovery embedding K/V data changed: {embedding_id}"
                )
            continue
        field, payload = job_manager_actions._load_embedding_kv(saved["kv_map"])
        if field != live_field or not _same_kv_payload(live_payload, payload):
            raise CheckpointError(
                f"Recovery embedding K/V data changed: {embedding_id}"
            )


@synchronized
def begin_media_batch(
    main_window, media_files, options: dict
) -> JobRecoveryQueue | None:
    directory = recovery_directory()
    if directory is None:
        return None
    existing = load_session(directory)
    if existing and existing["status"] == "active":
        raise CheckpointError("A recovery session is already active")

    from app.ui.widgets.actions import job_manager_actions

    snapshot = job_manager_actions._serialize_job_data(
        main_window, recovery_kv_dir=directory / "kv"
    )
    aged_faces = {}
    for face_id, face in main_window.target_faces.items():
        embeddings = getattr(face, "aged_input_embedding", None) or {}
        kv_map = getattr(face, "aged_kv_map", None)
        if not embeddings and not kv_map:
            continue
        path = None
        if kv_map:
            import torch

            kv_directory = directory / "kv"
            kv_directory.mkdir(parents=True, exist_ok=True)
            path = kv_directory / f"aged-{uuid.uuid4().hex}.pt"
            torch.save(kv_map, path)
        aged_faces[str(face_id)] = {
            "embeddings": {
                model: value.tolist() for model, value in embeddings.items()
            },
            "kv_map": str(path) if path is not None else None,
        }
    snapshot["media_batch"] = {
        **options,
        "aged_faces": aged_faces,
        "removed_embeddings": [
            value.tolist()
            for value in (
                getattr(main_window, "_removed_target_face_embeddings", None) or []
            )
        ],
    }
    return JobRecoveryQueue.create_media(
        directory, media_files, save_snapshot(directory, snapshot)
    )


def _media_setting(key: str, value):
    # Match JSON's string keys and arrays when comparing live settings with disk.
    if value and key == "markers":
        return {str(position): marker for position, marker in value.items()}
    if value and key == "job_marker_pairs":
        return [list(pair) for pair in value]
    return value


def _media_video_workspace(directory: Path, recording: dict, base: dict) -> dict:
    # Older media queues saved a complete workspace for each video.
    if "media_settings" not in recording:
        saved = load_snapshot(
            directory, recording["snapshot"], media_batch_source=recording["media"]
        )
        return {**saved, "media_batch": base["media_batch"]}
    source = recording["media_source"]
    if source["path"] != recording["media"]:
        raise CheckpointError("Recovery video source does not match the recording")
    try:
        _verify_source_identity(source)
    except (OSError, CheckpointError) as exc:
        # A temporarily missing or replaced source must not cancel the queue
        # and discard the only reference to the active video's checkpoint.
        raise RecoveryDependencyUnavailable(str(exc)) from exc
    changes = recording["media_settings"]
    if changes.keys() - set(RECORDING_SETTINGS):
        raise CheckpointError("Unexpected media recording settings")
    return {**base, **changes}


def _restore_media_batch(main_window, snapshot: dict) -> None:
    import numpy as np

    from app.ui.widgets.actions import job_manager_actions, video_control_actions

    directory = recovery_directory()
    if directory is None:
        raise CheckpointError("Recovery directory is unavailable")
    queue = JobRecoveryQueue.load(directory)
    current = queue.data["current_recording"]
    if current and queue.data["jobs"][len(queue.data["completed"])]["type"] == "video":
        snapshot = _media_video_workspace(directory, current, snapshot)
    job_manager_actions._restore_workspace_from_snapshot(
        main_window, snapshot, strict=True, refresh_preview=False
    )
    options = snapshot["media_batch"]
    main_window._removed_target_face_embeddings = [
        np.asarray(value, dtype=np.float32)
        for value in options.get("removed_embeddings", [])
    ]
    aged_faces = options.get("aged_faces", {})
    if aged_faces:
        import torch

        for face_id, saved in aged_faces.items():
            face = main_window.target_faces.get(face_id)
            if face is None:
                print(f"[WARN] Recovery: skipping obsolete aged face {face_id}.")
                continue
            face.aged_input_embedding = {
                model: np.asarray(value, dtype=np.float32)
                for model, value in saved["embeddings"].items()
            }
            if saved["kv_map"]:
                face.aged_kv_map = torch.load(
                    saved["kv_map"],
                    map_location=main_window.models_processor.device,
                    weights_only=True,
                )
    video_control_actions.process_batch_images(
        main_window,
        options["all_faces"],
        recovery_queue=queue,
        recovery_options=options,
    )


@synchronized
def begin_recording(
    main_window, *, job_context: bool, batch_processing: bool
) -> dict | None:
    requested = getattr(main_window, "_standalone_recording_to_restore", None)
    if requested is not None:
        main_window._standalone_recording_to_restore = None
    directory = recovery_directory()
    if directory is None:
        return None
    existing = load_session(directory)
    if requested is not None:
        if (
            existing != requested
            or requested.get("kind") != "recording"
            or requested["status"] != "active"
            or requested["job_context"] != job_context
            or requested["batch_processing"] != batch_processing
            or requested["job_name"] != getattr(main_window, "current_job_name", None)
            or _resolve_path(requested["media"])
            != _resolve_path(main_window.video_processor.media_path)
        ):
            raise CheckpointError(
                "The selected recording does not match the saved recovery task"
            )
        return existing
    batch = (
        existing
        if existing
        and existing.get("kind") == "batch"
        and existing["status"] == "active"
        else None
    )
    name = getattr(main_window, "current_job_name", None)
    media_batch = batch is not None and batch.get("queue_type") == "media"
    if batch is not None:
        if media_batch:
            item = getattr(main_window, "_recoverable_media_item", None)
            index = len(batch["completed"])
            if (
                item is None
                or not batch_processing
                or job_context
                or index >= len(batch["jobs"])
                or item != batch["jobs"][index]
                or item["type"] != "video"
                or _resolve_path(item["media"])
                != _resolve_path(main_window.video_processor.media_path)
            ):
                raise CheckpointError("Recording does not match the active media item")
            name = item["name"]
        elif not job_context:
            raise CheckpointError("A batch is already active")
        previous = batch.get("current_recording")
        if previous is not None:
            if previous.get("job_name") != name:
                raise CheckpointError("Recovery batch has a different active job")
            if previous.get("status") != "active":
                raise CheckpointError("Recovery batch job was already finalized")
            restore_started = time.perf_counter()
            print(
                f"[INFO] Recovery: checking saved settings for job '{previous['job_name']}'.",
                flush=True,
            )
            processor = getattr(main_window, "job_processor", None)
            cached = getattr(processor, "restored_recording_snapshot", None)
            if media_batch:
                expected = _media_video_workspace(
                    directory, previous, load_snapshot(directory, batch["snapshot"])
                )
            elif (
                processor is not None
                and isinstance(cached, tuple)
                and cached[0] == previous["snapshot"]
            ):
                expected = cached[1]
                processor.restored_recording_snapshot = None
            else:
                expected = load_snapshot(directory, previous["snapshot"])
            from app.ui.widgets.actions import (
                job_manager_actions,
                save_load_actions,
                video_control_actions,
            )

            restored = job_manager_actions._serialize_job_data(
                main_window, save_kv_maps=False
            )
            if previous.get("media") and (
                _resolve_path(main_window.video_processor.media_path)
                != _resolve_path(previous["media"])
            ):
                raise CheckpointError("Recovery job source video changed")
            settings_keys = (
                RECORDING_SETTINGS if media_batch else JOB_RECORDING_SETTINGS
            )
            for key in settings_keys:
                actual_value, expected_value = restored.get(key), expected.get(key)
                if media_batch:
                    actual_value = _media_setting(key, actual_value)
                if key == "control":
                    actual_value = actual_value or {}
                    expected_value = expected_value or {}
                    changed = sorted(
                        option
                        for option in actual_value.keys() & expected_value.keys()
                        if option not in video_control_actions.APPLICATION_CONTROL_KEYS
                        # The interrupted recording already carries its own strategy.
                        and option != "ForceFragmentedRecordingToggle"
                        and actual_value[option] != expected_value[option]
                    )
                    if changed:
                        raise CheckpointError(
                            f"Recovery job settings changed: control ({', '.join(changed)})"
                        )
                    continue
                if key == "target_faces_data":
                    _verify_target_faces(main_window, actual_value, expected_value)
                    continue
                if key == "markers":
                    actual_value = {
                        str(position): marker
                        for position, marker in save_load_actions.sanitize_markers_dictionary(
                            main_window, actual_value
                        ).items()
                    }
                    expected_value = {
                        str(position): marker
                        for position, marker in save_load_actions.sanitize_markers_dictionary(
                            main_window, expected_value
                        ).items()
                    }
                if actual_value != expected_value:
                    raise CheckpointError(f"Recovery job settings changed: {key}")
            _verify_recovery_assets(main_window, restored, expected)
            print(
                f"[INFO] Recovery: saved settings verified for job '{previous['job_name']}' "
                f"in {time.perf_counter() - restore_started:.2f}s, strategy={previous['strategy']}.",
                flush=True,
            )
            return previous
    if existing is not None and existing["status"] == "active" and batch is None:
        raise CheckpointError("A different recoverable recording is already active")

    from app.ui.widgets.actions import job_manager_actions, video_control_actions

    preparation_started = time.perf_counter()
    vp = main_window.video_processor
    fragmented = vp.file_type == "video" and bool(
        main_window.control.get("ForceFragmentedRecordingToggle", False)
    )
    if fragmented and (not shutil.which("ffmpeg") or not shutil.which("ffprobe")):
        raise CheckpointError(
            "Recording recovery for all videos requires FFmpeg and FFprobe"
        )
    print(
        "[INFO] Recovery: saving the workspace and validating source dependencies.",
        flush=True,
    )
    media = _resolve_path(vp.media_path, strict=True)
    media_state = {}
    if batch is not None and media_batch:
        # Keep immutable assets in the batch snapshot. Only the active recording
        # needs the effective settings that may have changed since batch start.
        reference = batch["snapshot"]
        try:
            snapshot = load_snapshot(directory, reference)
        except CheckpointError as exc:
            # The same snapshot is required by every remaining video.
            raise RecoveryDependencyUnavailable(str(exc)) from exc
        live = job_manager_actions._serialize_job_data(main_window, save_kv_maps=False)
        settings = {
            key: _media_setting(key, live.get(key)) for key in RECORDING_SETTINGS
        }
        media_state = {
            "media_source": _source_identity(media),
            "media_settings": {
                key: value
                for key, value in settings.items()
                if value != snapshot.get(key)
            },
        }
    else:
        snapshot = job_manager_actions._serialize_job_data(
            main_window, recovery_kv_dir=directory / "kv", assigned_kv_only=True
        )
        reference = save_snapshot(directory, snapshot)
    snapshot_elapsed = time.perf_counter() - preparation_started
    folder = video_control_actions.resolve_output_folder(main_window, str(media))
    job_name = name if job_context else None
    use_job_name = (
        bool(getattr(main_window, "use_job_name_for_output", False))
        if job_context
        else False
    )
    output_name = (
        getattr(main_window, "output_file_name", None) if job_context else None
    )
    job_name, output_name = vp._apply_job_timestamp_to_output_name(
        job_context, job_name, use_job_name, output_name
    )
    output = _resolve_path(
        misc_helpers.get_output_file_path(
            str(media),
            folder,
            job_name=job_name,
            use_job_name_for_output=use_job_name,
            output_file_name=output_name,
        )
    )
    protected = {
        media,
        *(_resolve_path(item["path"]) for item in reference["dependencies"]),
        *(
            _resolve_path(item["media_path"])
            for item in snapshot.get("target_medias_data", [])
        ),
    }
    if output in protected or output.is_relative_to(directory):
        raise CheckpointError("Recording output would overwrite a recovery dependency")
    state = {
        **media_state,
        "version": 1,
        "status": "active",
        "kind": "recording",
        "strategy": "resume" if fragmented else "restart",
        "snapshot": reference,
        "media": str(media),
        "output": str(output),
        "start_frame": 0
        if batch_processing
        else int(main_window.videoSeekSlider.value()),
        "job_context": bool(job_context),
        "batch_processing": bool(batch_processing),
        "checkpoint_path": str(directory / f"{uuid.uuid4().hex}.json"),
        "job_name": name,
        "use_job_name": bool(getattr(main_window, "use_job_name_for_output", False)),
        "output_name": getattr(main_window, "output_file_name", None),
    }
    if batch is not None:
        state = JobRecoveryQueue(directory, batch).begin(state)
    else:
        save_session(directory, state)
    print(
        f"[INFO] Recovery: preparation complete for '{state['job_name'] or media.name}', "
        f"strategy={state['strategy']}, fragmented MP4={'on' if state['strategy'] == 'resume' else 'off'}, "
        f"requested source frame={state['start_frame']}, "
        f"workspace and dependencies={snapshot_elapsed:.2f}s, "
        f"total={time.perf_counter() - preparation_started:.2f}s.",
        flush=True,
    )
    return state


@synchronized
def end_recording(
    *,
    cancelled: bool = False,
    preserve: bool = False,
    incomplete: bool = False,
    published_frames: int | None = None,
) -> None:
    directory = recovery_directory()
    if directory is None:
        return
    if preserve:
        (directory / KEEP_RECOVERY_FILES).touch(exist_ok=True)
        print(
            "[INFO] Recovery: preserving available checkpoint files for troubleshooting.",
            flush=True,
        )
    state = load_session(directory)
    if state is None or state["status"] != "active":
        return
    if state.get("kind") == "batch":
        current = state.get("current_recording")
        if current is None:
            return
        queue = JobRecoveryQueue(directory, state)
        if incomplete:
            queue.skip_incomplete(current["job_name"])
        elif not cancelled:
            queue.complete(current["job_name"], published_frames=published_frames)
        return
    closed = {**state, "status": "cancelled" if cancelled else "completed"}
    if (
        cancelled
        and preserve
        and state.get("strategy") == "resume"
        and state.get("checkpoint_path")
    ):
        checkpoint = Path(state["checkpoint_path"])
        if checkpoint.is_file():
            _write_json_atomic(directory / f"failed-{checkpoint.stem}.json", closed)
    save_session(directory, closed)


@synchronized
def finish_batch_item(job_name: str) -> bool:
    """Return whether the job committed an output, advancing past a failed item."""
    directory = recovery_directory()
    if directory is None:
        raise CheckpointError("Recovery directory disappeared")
    journal = load_session(directory)
    if journal is None:
        raise CheckpointError("Recording recovery journal is not active")
    completed = journal["completed"]
    if completed and completed[-1]["name"] == job_name:
        return completed[-1].get("incomplete") is not True
    JobRecoveryQueue(directory, journal).skip_incomplete(job_name)
    return False


@synchronized
def update_recording(state: dict) -> None:
    directory = recovery_directory()
    if directory is None:
        raise CheckpointError("Recovery directory disappeared")
    journal = load_session(directory)
    if journal is None or journal["status"] != "active":
        raise CheckpointError("Recording recovery journal is not active")
    current = (
        journal.get("current_recording") if journal.get("kind") == "batch" else journal
    )
    if current is None or current.get("checkpoint_path") != state["checkpoint_path"]:
        raise CheckpointError("Recovery journal contains a different recording")
    if journal.get("kind") == "batch":
        journal["current_recording"] = state
        save_session(directory, journal)
    else:
        save_session(directory, state)


@synchronized
def cancel_recovery(*, preserve: bool = False) -> None:
    directory = recovery_directory()
    if directory is None:
        return
    if preserve:
        (directory / KEEP_RECOVERY_FILES).touch(exist_ok=True)
    state = load_session(directory)
    if state is not None and state["status"] == "active":
        if state.get("kind") == "recording":
            end_recording(cancelled=True, preserve=preserve)
            return
        state["status"] = "cancelled"
        if state.get("kind") == "batch":
            state["current_recording"] = None
        save_session(directory, state)


def snapshot_for_restore() -> tuple[dict, dict]:
    directory = recovery_directory()
    if directory is None:
        raise CheckpointError("Recovery directory is unavailable")
    state = load_session(directory)
    if state is None or state["status"] != "active":
        raise CheckpointError("No active recording is available for recovery")
    recording = (
        state.get("current_recording") if state.get("kind") == "batch" else state
    )
    if (
        recording
        and recording.get("status") == "active"
        and recording.get("strategy") == "resume"
        and "checkpoint_path" not in recording
    ):
        raise CheckpointError("Recording recovery is missing its checkpoint path")
    return state, load_snapshot(directory, state["snapshot"])


def restore_recording(main_window) -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox
    from app.ui.widgets.actions import job_manager_actions

    try:
        state, snapshot = snapshot_for_restore()
        confirm_recovery = snapshot.get("control", {}).get(
            "ConfirmRecordingRecoveryToggle", True
        )
        if os.environ.get(MANUAL_RECOVERY_ENV) == "1" and confirm_recovery:
            if (
                QMessageBox.question(
                    main_window,
                    "Resume Interrupted Task",
                    "An interrupted task is available. Continue processing it now?\n\n"
                    "Choose No to open VisoMaster and keep the task for a later launch.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                != QMessageBox.StandardButton.Yes
            ):
                print(
                    "[INFO] Recovery: user deferred the interrupted task.", flush=True
                )
                QApplication.exit(RECOVERY_DEFERRED_EXIT_CODE)
                return
        print(
            f"[INFO] Recovery: restoring {state['kind']} from the saved workspace.",
            flush=True,
        )
        key = "ForceFragmentedRecordingToggle"
        main_window.control[key] = bool(snapshot.get("control", {}).get(key))
        main_window.control["ConfirmRecordingRecoveryToggle"] = bool(confirm_recovery)
        if state.get("kind") == "batch":
            if state.get("queue_type") == "media":
                _restore_media_batch(main_window, snapshot)
            else:
                restore_batch(main_window, snapshot)
            return
        if state.get("kind") != "recording":
            raise CheckpointError("Unsupported recovery task")
        job_manager_actions._restore_workspace_from_snapshot(
            main_window, snapshot, strict=True
        )
        main_window.current_job_name = state["job_name"]
        main_window.use_job_name_for_output = state["use_job_name"]
        main_window.output_file_name = state["output_name"]
        main_window.videoSeekSlider.setValue(state["start_frame"])
        main_window.job_manager_initiated_record = state["job_context"]
        main_window._standalone_recording_to_restore = state
        try:
            if state["batch_processing"]:
                _start_restored_batch_video(main_window)
            else:
                main_window.buttonMediaRecord.setChecked(True)
        finally:
            main_window._standalone_recording_to_restore = None
            current = load_session(recovery_directory())
            if current == state and not (
                main_window.video_processor.recording
                or main_window.video_processor.processing
                or main_window.video_processor.is_processing_segments
            ):
                end_recording(cancelled=True, preserve=True)
    except RecoveryDependencyUnavailable as exc:
        print(
            f"[WARN] Recovery deferred; the checkpoint is still available for the next launch. {exc}",
            flush=True,
        )
        QApplication.exit(RECOVERY_DEFERRED_EXIT_CODE)
    except Exception as exc:
        import traceback
        from app.processors.video_utils.recovery_session import exit_on_cuda_error

        exit_on_cuda_error(exc)
        traceback.print_exc()
        try:
            cancel_recovery(preserve=True)
        except (OSError, CheckpointError) as journal_error:
            print(
                f"[ERROR] Recovery: could not close the failed session: {journal_error}",
                flush=True,
            )
        QMessageBox.critical(
            main_window,
            "Recording Recovery Failed",
            f"Could not recover the recording. Recovery files have been preserved.\n\n{exc}",
        )


def _start_restored_batch_video(main_window) -> None:
    processor = main_window.video_processor
    stopped = processor.processing_stopped_signal
    previous = main_window.is_batch_processing
    connected = True

    def restore_batch_flag():
        nonlocal connected
        if connected:
            connected = False
            main_window.is_batch_processing = previous
            stopped.disconnect(restore_batch_flag)

    stopped.connect(restore_batch_flag)
    main_window.is_batch_processing = True
    try:
        main_window.buttonMediaRecord.setChecked(True)
    except Exception:
        restore_batch_flag()
        raise
    if not (
        processor.recording or processor.processing or processor.is_processing_segments
    ):
        restore_batch_flag()


@synchronized
def restore_batch(main_window, snapshot: dict) -> None:
    from app.processors.video_utils.job_recovery_queue import archive_completed_job
    from app.ui.widgets.actions import job_manager_actions

    directory = recovery_directory()
    if directory is None:
        raise CheckpointError("Recovery directory is unavailable")
    queue = JobRecoveryQueue.load(directory)

    for job, item in zip(queue.data["jobs"], queue.data["completed"]):
        if item.get("incomplete") is True:
            continue
        source = Path(queue.data["jobs_dir"]) / f"{item['name']}.json"
        target = Path(queue.data["jobs_dir"]) / "completed" / source.name
        try:
            archive_completed_job(source, target, job["sha256"])
        except OSError as exc:
            print(
                f"[WARN] Recovery: could not archive completed job {source.name}: {exc}",
                flush=True,
            )
    remaining = [
        entry["name"] for entry in queue.data["jobs"][len(queue.data["completed"]) :]
    ]
    skipped = sum(item.get("incomplete") is True for item in queue.data["completed"])
    completed = len(queue.data["completed"]) - skipped
    print(
        f"[INFO] Recovery: batch has {completed} completed, {skipped} incomplete "
        f"and {len(remaining)} pending job(s).",
        flush=True,
    )
    if not remaining:
        if queue.data["status"] == "active":
            queue.finish()
        job_manager_actions._restore_workspace_from_snapshot(
            main_window, snapshot, strict=True
        )
        return
    job_manager_actions.start_job_processor(
        main_window,
        jobs_to_process=remaining,
        recovery_state=queue.data,
        recovery_snapshot=snapshot,
    )
