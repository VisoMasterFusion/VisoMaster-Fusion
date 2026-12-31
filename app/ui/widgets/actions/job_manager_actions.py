import copy
import gc
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import traceback  # Import traceback for error logging
import uuid
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import (
    Q_ARG,
    QEventLoop,
    QMetaObject,
    Qt,
    QThread,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtWidgets import QMessageBox
from send2trash import send2trash

import app.helpers.miscellaneous as misc_helpers
from app.helpers.typing_helper import MarkerTypes, ParametersTypes
from app.processors.video_utils.recovery_session import synchronized
from app.ui.widgets import ui_workers, widget_components
from app.ui.widgets.actions import (
    card_actions,
    control_actions,
    face_set_actions,
    layout_actions,
    list_view_actions,
    save_load_actions,
    video_control_actions,
)
from app.ui.widgets.actions import common_actions as common_widget_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


# --- TypedDict for MasterData ---
class MasterData(TypedDict):
    target_medias_data: list[dict[str, Any]]
    embeddings_data: dict[str, dict[str, Any]]


def get_jobs_dir(main_window: "MainWindow") -> Path:
    """Helper function to get the correct 'jobs' directory using pathlib."""
    jobs_dir = main_window.project_root_path / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    return jobs_dir


# --- Parameter Conversion Helpers ---


def convert_parameters_to_job_type(
    main_window: "MainWindow", parameters: dict | ParametersTypes, convert_type: type
) -> Any:
    """
    Converts a parameter object to the specified type (dict or ParametersDict).
    Useful for JSON serialization (to dict) and deserialization (to ParametersDict).
    """
    if convert_type is dict:
        if isinstance(parameters, misc_helpers.ParametersDict):
            # Convert ParametersDict to a plain dict for JSON saving
            return parameters.data.copy()
        elif isinstance(parameters, dict):
            # Already a dict, return a copy
            return parameters.copy()
        else:
            print(
                f"[WARN] Unexpected type {type(parameters)} encountered when converting to dict."
            )
            return parameters
    elif convert_type == misc_helpers.ParametersDict:
        if not isinstance(parameters, misc_helpers.ParametersDict):
            if isinstance(parameters, dict):
                # Convert a plain dict back to ParametersDict after loading
                return misc_helpers.ParametersDict(
                    parameters, main_window.default_parameters.data
                )
            else:
                print(
                    f"[WARN] Unexpected type {type(parameters)} encountered when converting to ParametersDict."
                )
                return parameters
        else:
            # Already a ParametersDict, return it
            return cast(ParametersTypes, parameters)
    else:
        print(
            f"[WARN] Invalid convert_type {convert_type} specified in convert_parameters_to_job_type."
        )
        return parameters


def convert_markers_to_job_type(
    main_window: "MainWindow",
    markers: MarkerTypes,
    convert_type: type,
) -> MarkerTypes:
    """
    Recursively converts parameter dictionaries within a markers object
    to the specified type (dict or ParametersDict).
    """
    # Create a deep copy to avoid modifying the original markers during conversion
    converted_markers = copy.deepcopy(markers)

    for marker_position, marker_data in converted_markers.items():
        # Convert parameters for each face_id within the marker
        if "parameters" in marker_data and isinstance(marker_data["parameters"], dict):
            for target_face_id, target_parameters in marker_data["parameters"].items():
                marker_data["parameters"][target_face_id] = (
                    convert_parameters_to_job_type(
                        main_window, target_parameters, convert_type
                    )
                )

        marker_control: Any = marker_data.get("control")
        if isinstance(marker_control, misc_helpers.ParametersDict):
            marker_data["control"] = cast(Any, marker_control.data.copy())

    if convert_type is dict:
        return converted_markers
    else:
        return cast(MarkerTypes, converted_markers)


# --- Job File Management ---


def save_job(
    main_window: "MainWindow",
    job_name: str,
    use_job_name_for_output: bool = True,
    output_file_name: str | None = None,
):
    """
    Saves the current workspace as a job JSON file in the 'jobs' directory.
    This is a wrapper for save_job_workspace.
    """
    try:
        jobs_dir = get_jobs_dir(main_window)
        data_filename = str(jobs_dir / f"{job_name}")
        save_job_workspace(
            main_window, data_filename, use_job_name_for_output, output_file_name
        )
        print(f"[INFO] Job saved: {data_filename}.json")
        common_widget_actions.create_and_show_toast_message(
            main_window, "Job Saved", f"Job '{job_name}' has been saved."
        )
    except Exception as e:
        print(f"[ERROR] Failed to save job: {e}")
        QMessageBox.critical(
            main_window, "Save Error", f"Failed to save job '{job_name}':\n{e}"
        )


def list_jobs(main_window: "MainWindow") -> list[str]:
    """Lists all saved jobs (JSON files) from the 'jobs' directory."""
    jobs_dir = get_jobs_dir(main_window)
    if not jobs_dir.exists():
        return []
    # Return job names without the .json extension using Pathlib
    return [f.stem for f in jobs_dir.glob("*.json")]


def delete_job(main_window: "MainWindow") -> bool:
    """
    Moves the selected job(s) from the 'jobs' directory to the system trash
    after user confirmation.
    """
    selected_jobs = get_selected_jobs(main_window)
    if not selected_jobs:
        QMessageBox.warning(
            main_window, "No Job Selected", "Please select one or more jobs to delete."
        )
        return False

    # Confirm deletion with the user
    confirm = QMessageBox.question(
        main_window,
        "Confirm Deletion",
        f"Are you sure you want to delete the selected job{'s' if len(selected_jobs) > 1 else ''}?\n\n"
        + ", ".join(selected_jobs)
        + "\n\n(Files will be moved to the Recycle Bin)",
        QMessageBox.Yes | QMessageBox.No,
    )
    if confirm != QMessageBox.Yes:
        return False

    deleted_any = False
    jobs_dir = get_jobs_dir(main_window)
    for job_name in selected_jobs:
        job_file = jobs_dir / f"{job_name}.json"
        if job_file.exists():
            try:
                send2trash(str(job_file))  # Use send2trash for safety
                save_load_actions.unregister_parent_from_kv_registry(
                    main_window, str(job_file)
                )
                print(f"[INFO] Job moved to trash: {job_file}")
                deleted_any = True
            except Exception as e:
                print(f"[ERROR] Failed to move job to trash: {e}")
                QMessageBox.warning(
                    main_window,
                    "Delete Error",
                    f"Could not move job '{job_name}' to trash:\n{e}",
                )
        else:
            print(f"[ERROR] Job file not found for deletion: {job_file}")

    if deleted_any:
        refresh_job_list(main_window)  # Update the UI list
        common_widget_actions.create_and_show_toast_message(
            main_window, "Job(s) Deleted", "Selected jobs moved to Recycle Bin."
        )
        return True
    else:
        QMessageBox.warning(
            main_window, "Job(s) Not Found", "None of the selected jobs exist."
        )
        return False


def load_job(main_window: "MainWindow"):
    """
    Loads the currently selected job from the job list widget.
    Shows a warning if no job or multiple jobs are selected.

    This performs a FULL, HEAVY load of the workspace.
    """
    if video_control_actions.block_if_issue_scan_active(main_window, "load a job"):
        return

    selected_jobs = get_selected_jobs(main_window)
    if not selected_jobs:
        QMessageBox.warning(
            main_window, "No Job Selected", "Please select a job from the list."
        )
        return
    if len(selected_jobs) > 1:
        QMessageBox.warning(
            main_window,
            "Multiple Jobs Selected",
            "You can only load one job at a time. Please select a single job to load.",
        )
        return

    job_name = selected_jobs[0]

    # Use the original, heavy load_job_workspace function
    print(f"[INFO] Performing full workspace load for job: {job_name}")
    load_job_workspace(main_window, job_name)


# --- Workspace (De)serialization ---


def _clear_main_window_state(main_window: "MainWindow"):
    """Resets the main window UI and data to a clean state before loading."""
    main_window.selected_video_button = None
    main_window.control["AutoSwapToggle"] = False

    list_view_actions._dispose_target_media_buttons(main_window)
    list_view_actions.clear_stop_loading_input_media(main_window)
    list_view_actions.clear_stop_loading_target_media(main_window)
    main_window.target_videos = {}
    main_window._loaded_target_folder_paths = []
    main_window._dropped_target_file_paths = []
    main_window._loaded_input_face_folder_paths = []
    main_window._dropped_input_face_paths = []
    card_actions.clear_input_faces(main_window)
    card_actions.clear_target_faces(main_window)  # Also clears parameters
    list_view_actions.reset_embedding_tabs(main_window)
    video_control_actions.remove_all_markers(
        main_window
    )  # Clear markers from slider and data
    main_window.job_marker_pairs.clear()  # Clear job segments

    if hasattr(main_window, "selected_video_button"):
        btn = main_window.selected_video_button
        if btn and (
            not hasattr(btn, "media_id")
            or btn.media_id not in main_window.target_videos
        ):
            main_window.selected_video_button = None


def _load_job_target_media(main_window: "MainWindow", data: dict):
    """Loads target media files from the job data."""
    target_medias_data = data.get("target_medias_data", [])

    # Validate paths before loading
    valid_target_medias_data = []
    for m in target_medias_data:
        media_path = m.get("media_path")
        media_exists, _ = (
            _path_exists_with_timeout(media_path) if media_path else (False, False)
        )
        if media_path and media_exists:
            valid_target_medias_data.append(m)
        else:
            print(f"[WARN] Target media path not found, skipping: {media_path}")

    if valid_target_medias_data:
        target_medias_files_list = [m["media_path"] for m in valid_target_medias_data]
        target_media_ids = [m["media_id"] for m in valid_target_medias_data]
        target_folder_keys = [m.get("folder_key") for m in valid_target_medias_data]
    else:
        target_medias_files_list, target_media_ids, target_folder_keys = [], [], []

    main_window.video_loader_worker = ui_workers.TargetMediaLoaderWorker(
        main_window=main_window,
        folder_name=False,
        files_list=target_medias_files_list,
        media_ids=target_media_ids,
        folder_keys=(
            target_folder_keys
            if any(k is not None for k in target_folder_keys)
            else None
        ),
    )
    if hasattr(main_window.video_loader_worker, "folders_discovered"):
        main_window.video_loader_worker.folders_discovered.connect(
            partial(list_view_actions._on_target_folders_discovered, main_window)
        )
    if hasattr(main_window.video_loader_worker, "file_skipped"):
        main_window.video_loader_worker.file_skipped.connect(
            partial(list_view_actions._on_target_file_skipped, main_window)
        )
    main_window.video_loader_worker.thumbnail_ready.connect(
        partial(
            list_view_actions.add_media_thumbnail_to_target_videos_list, main_window
        )
    )
    # .run() is synchronous, ensuring media is loaded before proceeding.
    main_window.video_loader_worker.run()

    # Target media thumbnails are batch-enqueued; wait briefly until target_videos
    # is populated before trying to re-select saved media.
    wait_start = time.perf_counter()
    while list_view_actions._has_pending_target_media_thumbnail_work(main_window):
        QtWidgets.QApplication.processEvents(QEventLoop.AllEvents, 5)
        if (time.perf_counter() - wait_start) > 2.0:
            break

    QtWidgets.QApplication.processEvents()
    list_view_actions._finalize_target_media_loading(main_window)

    # Select the previously active media
    selected_media_id = data.get("selected_media_id", False)
    if selected_media_id and main_window.target_videos.get(selected_media_id):
        main_window.target_videos[selected_media_id].click()


def _load_job_input_faces(main_window: "MainWindow", data: dict):
    """Loads input face images from the job data."""
    input_faces_data = data.get("input_faces_data", {})

    valid_input_faces_data = {}
    for face_id, f in input_faces_data.items():
        media_path = f.get("media_path")
        media_exists, _ = (
            _path_exists_with_timeout(media_path) if media_path else (False, False)
        )
        if media_path and media_exists:
            valid_input_faces_data[face_id] = f
        else:
            print(f"[WARN] Input face media path not found, skipping: {media_path}")

    if valid_input_faces_data:
        input_media_paths = [
            f["media_path"] for face_id, f in valid_input_faces_data.items()
        ]
        input_face_ids = list(valid_input_faces_data.keys())
        input_folder_keys = [
            f.get("folder_key") for face_id, f in valid_input_faces_data.items()
        ]
    else:
        input_media_paths, input_face_ids, input_folder_keys = [], [], []

    if not input_media_paths:
        main_window.input_faces_loader_worker = None
        return

    # Create the worker and run it to load the faces.
    gen = list_view_actions._next_input_faces_worker_gen(main_window)
    worker = ui_workers.InputFacesLoaderWorker(
        main_window=main_window,
        folder_name=False,
        files_list=input_media_paths,
        face_ids=input_face_ids,
        folder_keys=(
            input_folder_keys if any(k is not None for k in input_folder_keys) else None
        ),
    )
    main_window.input_faces_loader_worker = worker
    if hasattr(worker, "placeholder_update"):
        worker.placeholder_update.connect(
            partial(
                list_view_actions._on_input_faces_placeholder_update,
                main_window,
                generation=gen,
            )
        )
    if hasattr(worker, "folders_discovered"):
        worker.folders_discovered.connect(
            partial(
                list_view_actions._on_input_faces_folders_discovered,
                main_window,
                generation=gen,
            )
        )
    if hasattr(worker, "file_skipped"):
        worker.file_skipped.connect(
            partial(
                list_view_actions._on_input_face_file_skipped,
                main_window,
                generation=gen,
            )
        )
    worker.thumbnail_ready.connect(
        partial(
            list_view_actions.add_media_thumbnail_to_source_faces_list,
            main_window,
            generation=gen,
        )
    )
    done_sig = getattr(worker, "load_finished", worker.finished)
    if done_sig is not None:
        done_sig.connect(
            partial(
                list_view_actions._on_input_faces_worker_finished,
                main_window,
                generation=gen,
            )
        )
        done_sig.connect(
            partial(
                list_view_actions._refresh_frame_if_current_input_faces_gen,
                main_window,
                generation=gen,
            )
        )
    # .start() is asynchronous
    worker.start()


def _recalc_target_face_kv_sync(target_face_button: Any) -> None:
    """Compute target face embeddings and K/V maps synchronously before job execution."""
    try:
        target_face_button.calculate_assigned_input_embedding(allow_async_kv=False)
    except TypeError:
        target_face_button.calculate_assigned_input_embedding()


def _load_embedding_kv_with_meta(path):
    import torch
    from app.processors.face_denoiser import KV_ALIGNMENT_KEY

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        kv_align = payload.get(KV_ALIGNMENT_KEY)
        if "kv_map_list" in payload:
            return "kv_map_list", payload["kv_map_list"], kv_align
        if "kv_map" in payload:
            return "kv_map", payload["kv_map"], kv_align
    return "kv_map", payload, None


def _load_embedding_kv(path):
    field, payload, _kv_align = _load_embedding_kv_with_meta(path)
    return field, payload


def _load_job_embeddings(main_window: "MainWindow", data: dict):
    """Loads saved embeddings from the job data."""
    from app.ui.widgets.actions import list_view_actions

    for embedding_id, embedding_data in data.get("embeddings_data", {}).items():
        # Convert list back to numpy array
        embedding_store = {
            embed_model: np.array(embed)
            for embed_model, embed in embedding_data["embedding_store"].items()
        }

        list_view_actions.create_and_add_embed_button_to_list(
            main_window,
            embedding_data["embedding_name"],
            embedding_store,
            embedding_id=embedding_id,
        )

        # Restore KV map (or unbaked kv_map_list) and optional iris profile if they exist
        all_embeddings = list_view_actions.get_all_merged_embeddings(main_window)
        if embedding_id in all_embeddings:
            embed_button = all_embeddings[embedding_id]
            if "iris_profile" in embedding_data:
                from app.processors import iris_color

                embed_button.iris_profile = iris_color.sanitize_profile(
                    embedding_data.get("iris_profile")
                )
            kv_map_path = embedding_data.get("kv_map")
            if kv_map_path and os.path.exists(kv_map_path):
                try:
                    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION

                    field, payload, kv_align = _load_embedding_kv_with_meta(kv_map_path)
                    setattr(embed_button, field, payload)
                    embed_button.kv_alignment = kv_align
                    if kv_align != KV_ALIGNMENT_VERSION:
                        print(
                            f"[WARN] Loaded legacy K/V map for job embedding '{embedding_data['embedding_name']}' "
                            f"(missing '{KV_ALIGNMENT_VERSION}' alignment tag). "
                            "Re-create this embedding from source photos for optimal FFHQ ReF-LDM alignment."
                        )
                    print(
                        f"[INFO] Restored K/V map for job embedding: {embedding_data['embedding_name']}"
                    )
                except Exception as e:
                    print(
                        f"[ERROR] Error loading K/V map for job embedding from {kv_map_path}: {e}"
                    )

    embedding_tabs_state = data.get("embedding_tabs_state")
    if isinstance(embedding_tabs_state, dict) and embedding_tabs_state:
        list_view_actions.restore_embedding_tabs_state(
            main_window, embedding_tabs_state
        )


def _verify_required_job_kv(main_window: "MainWindow", data: dict) -> None:
    definitions = data.get("embeddings_data", {})
    assigned = {
        asset
        for target in data.get("target_faces_data", {}).values()
        for asset in target.get("assigned_merged_embeddings", [])
    }
    assigned.update(data.get("media_batch", {}).get("assigned_merged_embeddings", ()))
    required = {asset for asset in assigned if definitions.get(asset, {}).get("kv_map")}
    if not required:
        return
    embeddings = list_view_actions.get_all_merged_embeddings(main_window)
    for asset in required:
        embedding = embeddings.get(asset)
        if not (
            getattr(embedding, "kv_map", None)
            or getattr(embedding, "kv_map_list", None)
        ):
            raise RuntimeError(
                f"Could not load required K/V data for embedding {asset}"
            )


def _verify_job_face_assignments(main_window: "MainWindow", data: dict) -> None:
    for face_id, entry in data.get("target_faces_data", {}).items():
        face = main_window.target_faces.get(face_id)
        if face is None:
            raise RuntimeError(f"Could not restore target face {face_id}")
        for key in ("assigned_input_faces", "assigned_merged_embeddings"):
            if set(entry.get(key, ())) != set(getattr(face, key)):
                raise RuntimeError(f"Could not restore {key} for target face {face_id}")
    _verify_required_job_kv(main_window, data)


def _load_job_target_faces_and_params(main_window: "MainWindow", data: dict):
    """Loads detected target faces, their parameters, and assignments."""
    face_set_actions.restore_loaded(main_window, data.get("face_sets"))
    loaded_target_faces_data = data.get("target_faces_data", {})

    # --- Pull the default schema to sanitize against old job files ---
    default_params = main_window.default_parameters.data

    for face_id_str, target_face_data in loaded_target_faces_data.items():
        face_id = face_id_str  # Use string ID directly
        # Convert list back to numpy array
        cropped_face = np.array(target_face_data["cropped_face"]).astype("uint8")
        pixmap = common_widget_actions.get_pixmap_from_frame(main_window, cropped_face)
        embedding_store = {
            embed_model: np.array(embed)
            for embed_model, embed in target_face_data["embedding_store"].items()
        }

        # Create the button and add it to the list/main_window dict
        list_view_actions.add_media_thumbnail_to_target_faces_list(
            main_window, cropped_face, embedding_store, pixmap, face_id
        )

        # --- Sanitize parameters before injecting them into the UI state ---
        raw_params = target_face_data.get("parameters", {})
        sanitized_params = save_load_actions.sanitize_state_dictionary(
            raw_params, default_params
        )

        # Convert the sanitized parameters dict into a ParametersDict object
        cast(dict[str, ParametersTypes], main_window.parameters)[cast(str, face_id)] = (
            cast(
                ParametersTypes,
                convert_parameters_to_job_type(
                    main_window,
                    sanitized_params,
                    misc_helpers.ParametersDict,
                ),
            )
        )

        # Load assigned faces/embeddings into the created target_face object
        if face_id in main_window.target_faces:
            target_face_obj = main_window.target_faces[face_id]
            all_embeddings = list_view_actions.get_all_merged_embeddings(main_window)

            # Load assigned merged embeddings
            target_face_obj.assigned_merged_embeddings.clear()
            for assigned_id in target_face_data.get("assigned_merged_embeddings", []):
                if assigned_id in all_embeddings:
                    target_face_obj.assigned_merged_embeddings[assigned_id] = (
                        all_embeddings[assigned_id].embedding_store
                    )

            # IMPORTANT: do not call load_target_face() during restore.
            # That method can clear assigned_input_faces/assigned_merged_embeddings
            # when KeepInputToggle/AutoSwapToggle are enabled, overwriting saved job data.

            # Load assigned input faces
            target_face_obj.assigned_input_faces.clear()
            for assigned_id in target_face_data.get("assigned_input_faces", []):
                if assigned_id in main_window.input_faces:
                    target_face_obj.assigned_input_faces[assigned_id] = (
                        main_window.input_faces[assigned_id].embedding_store
                    )

            # Load pre-calculated assigned input embedding
            target_face_obj.assigned_input_embedding = {
                embed_model: np.array(embed)
                for embed_model, embed in target_face_data.get(
                    "assigned_input_embedding", {}
                ).items()
            }
        else:
            print(
                f"[WARN] Target face object with id {face_id} not found after creation."
            )


_JOB_INPUT_SETTINGS = (
    "ProvidersPrioritySelection",
    "PyNvVideoCodecDecodeToggle",
    "DetectorModelSelection",
    "DetectorScoreSlider",
    "AutoRotationToggle",
    "RecognitionModelSelection",
)


def _apply_job_input_settings(main_window: "MainWindow", data: dict) -> None:
    """Apply settings that the media and input-face loaders read at construction."""
    saved = data.get("control") or {}
    for key in _JOB_INPUT_SETTINGS:
        if key in saved:
            main_window.control[key] = saved[key]
    provider = main_window.control.get("ProvidersPrioritySelection")
    models = getattr(main_window, "models_processor", None)
    if (
        isinstance(provider, str)
        and models is not None
        and getattr(models, "provider_name", None) != provider
    ):
        control_actions.change_execution_provider(main_window, provider)


def _load_batch_input_faces(main_window: "MainWindow", data: dict) -> None:
    required = {
        face_id
        for target in data.get("target_faces_data", {}).values()
        for face_id in target.get("assigned_input_faces", [])
    }
    if not required:
        return
    source = data.get("input_faces_data", {})
    undefined = required - source.keys()
    if undefined:
        raise RuntimeError(
            f"Could not restore assigned_input_faces: {', '.join(sorted(undefined))}"
        )
    expected = {face_id: source[face_id] for face_id in required}
    processor = main_window.job_processor
    signature = tuple(
        main_window.control.get(key)
        for key in _JOB_INPUT_SETTINGS
        if key != "PyNvVideoCodecDecodeToggle"
    )
    if getattr(processor, "input_face_settings", None) != signature:
        card_actions.clear_input_faces(main_window)
        if processor is not None:
            processor.input_face_settings = signature
    missing = {
        face_id: entry
        for face_id, entry in expected.items()
        if face_id not in main_window.input_faces
    }
    if missing:
        _load_job_input_faces(main_window, {"input_faces_data": missing})
        _wait_for_input_faces_loader(main_window, abort_on_batch_cancel=True)
    unavailable = required - main_window.input_faces.keys()
    if unavailable:
        raise RuntimeError(
            f"Could not load required input faces: {', '.join(sorted(unavailable))}"
        )


def _load_job_controls_and_state(
    main_window: "MainWindow",
    data: dict,
    is_batch_load: bool = False,
    *,
    preserve_auto_swap: bool = False,
):
    """Loads global control settings and misc UI state."""
    raw_control = data.get("control", {})
    sanitized_control = save_load_actions.sanitize_state_dictionary(
        raw_control, main_window.control
    )
    # Loading a saved job keeps the recording policy selected in Settings.
    for key in video_control_actions.APPLICATION_CONTROL_KEYS | {
        "ForceFragmentedRecordingToggle"
    }:
        sanitized_control.pop(key, None)
    # Keep the provider that actually initialized the loaders, including a platform fallback.
    sanitized_control.pop("ProvidersPrioritySelection", None)
    main_window.control.update(sanitized_control)

    # Ensure AutoSwap is off after loading a job
    if not preserve_auto_swap:
        main_window.control["AutoSwapToggle"] = False

    # Restore misc paths and settings
    main_window.last_target_media_folder_path = data.get(
        "last_target_media_folder_path", ""
    )
    main_window.last_input_media_folder_path = data.get(
        "last_input_media_folder_path", ""
    )
    main_window.targetVideosPathLineEdit.setText(
        main_window.last_target_media_folder_path
    )
    main_window.targetVideosPathLineEdit.setToolTip(
        main_window.last_target_media_folder_path
    )
    main_window.inputFacesPathLineEdit.setText(main_window.last_input_media_folder_path)
    main_window.inputFacesPathLineEdit.setToolTip(
        main_window.last_input_media_folder_path
    )
    main_window.loaded_embedding_filename = data.get("loaded_embedding_filename", "")

    # The provider and decoder were already applied before opening media.
    common_widget_actions.set_control_widgets_values(
        main_window,
        skip_keys=video_control_actions.APPLICATION_CONTROL_KEYS
        - {"ConfirmRecordingRecoveryToggle"},
        skip_exec_keys=frozenset(
            {"ProvidersPrioritySelection", "PyNvVideoCodecDecodeToggle"}
        ),
    )

    # Ensure output folder is set correctly
    output_folder = data.get("control", {}).get("OutputMediaFolder", "")
    common_widget_actions.create_control(
        main_window, "OutputMediaFolder", output_folder
    )
    main_window.outputFolderLineEdit.setText(output_folder)

    # Display the selected face's saved settings without writing them back.
    previous_sync = getattr(main_window, "_syncing_marker_widgets", False)
    if is_batch_load:
        main_window._syncing_marker_widgets = True
    try:
        common_widget_actions.set_widgets_values_using_face_id_parameters(
            main_window,
            face_id=main_window.selected_target_face_id if is_batch_load else None,
        )
    finally:
        if is_batch_load:
            main_window._syncing_marker_widgets = previous_sync

    # Restore swap faces button state LAST so it is not overwritten by VRAM clears
    swap_faces_state = data.get("swap_faces_enabled", True)
    main_window.swapfacesButton.setChecked(swap_faces_state)
    edit_faces_state = data.get("edit_faces_enabled", False)
    main_window.editFacesButton.setChecked(edit_faces_state)

    # Keep LivePortrait model lifecycle in sync when restoring button state.
    control_actions.handle_face_editor_button_click(main_window)

    # On a batch load, this is harmful and breaks the logic.
    if swap_faces_state and not is_batch_load:
        # This will trigger a frame refresh via its own logic
        video_control_actions.process_swap_faces(main_window)
    print(f"[INFO] Swap Faces button state restored: {swap_faces_state}")

    if not is_batch_load:
        layout_actions.fit_image_to_view_onchange(main_window)


def _load_job_markers(main_window: "MainWindow", data: dict):
    """Loads standard markers and job segment markers."""
    # Load standard markers
    raw_markers = data.get("markers", {})

    # Sanitize the raw dictionary first to clear out obsolete UI schema keys
    sanitized_markers_dict = save_load_actions.sanitize_markers_dictionary(
        main_window, raw_markers
    )

    # Convert marker parameters from dict to ParametersDict
    loaded_markers_converted = convert_markers_to_job_type(
        main_window,
        cast(MarkerTypes, sanitized_markers_dict),
        misc_helpers.ParametersDict,
    )

    for marker_position, marker_data in loaded_markers_converted.items():
        video_control_actions.add_marker(
            main_window,
            marker_data.get("parameters", {}),
            marker_data.get("control", {}),
            int(marker_position),
        )

    loaded_issue_frames_by_face = data.get("issue_frames_by_face")
    if loaded_issue_frames_by_face is not None:
        video_control_actions.set_issue_frames_by_face(
            main_window, loaded_issue_frames_by_face
        )
    else:
        selected_face_id = getattr(main_window, "selected_target_face_id", None)
        if selected_face_id is None and getattr(main_window, "target_faces", {}):
            selected_face_id = str(next(iter(main_window.target_faces.keys())))
        if selected_face_id is not None:
            video_control_actions.set_issue_frames_for_face(
                main_window, selected_face_id, data.get("issue_frames", [])
            )
        else:
            video_control_actions.set_issue_frames_by_face(main_window, {})
    video_control_actions.set_dropped_frames(
        main_window, data.get("dropped_frames", [])
    )

    # Load job marker pairs (segments)
    main_window.job_marker_pairs = data.get("job_marker_pairs", [])

    # Update slider visuals to show markers
    main_window.videoSeekSlider.update()
    video_control_actions.update_drop_frame_button_label(main_window)


def _begin_batch_refresh_suppression(main_window: "MainWindow") -> bool:
    """Suppress intermediate frame refreshes and return the previous flag value."""
    previous_batch_flag = getattr(main_window, "_batch_update_in_progress", False)
    main_window._batch_update_in_progress = True
    return previous_batch_flag


def _restore_batch_refresh_state(main_window: "MainWindow", previous_batch_flag: bool):
    """Restore the previous frame-refresh suppression state."""
    main_window._batch_update_in_progress = previous_batch_flag


def _restore_state_and_refresh(main_window: "MainWindow", previous_batch_flag: bool):
    """Restore suppression flag and run a single final frame refresh when not in an active batch."""
    _restore_batch_refresh_state(main_window, previous_batch_flag)
    jp = getattr(main_window, "job_processor", None)
    if jp is None or not (hasattr(jp, "isRunning") and jp.isRunning()):
        common_widget_actions.refresh_frame(main_window)


def _path_exists_with_timeout(path: str, timeout_sec: float = 2.0) -> tuple[bool, bool]:
    result: list[bool] = []

    def check_path() -> None:
        result.append(os.path.exists(path))

    checker = threading.Thread(target=check_path, daemon=True)
    checker.start()
    checker.join(timeout_sec)
    if checker.is_alive():
        return False, True
    return bool(result[0]) if result else False, False


def _validate_job_files_exist(data: dict) -> tuple[bool, str | None]:
    """
    (NEW) Performs a pre-flight check on job data *before* loading.
    Validates that all required media files exist on disk.
    This is the single source of truth for job file validation.
    Returns (True, None) on success, or (False, error_message) on failure.
    """
    is_job_valid = True
    skip_reason = ""

    # --- RETRO-COMPATIBILITY ---
    # Convert old single-job format to unified batch format to prevent empty loads
    if "target_medias_data" not in data and "target_media_path" in data:
        data["target_medias_data"] = [
            {
                "media_path": data["target_media_path"],
                "media_id": data.get("target_media_id", "default_id"),
                "file_type": data.get("target_media_type", "video"),
            }
        ]
    if "selected_media_id" not in data and "target_media_id" in data:
        data["selected_media_id"] = data["target_media_id"]

    # --- SMART PATH RESOLUTION ---
    # Automatically rebuilds paths if folders or sub-folders were moved
    def resolve_path(saved_path: str, is_target: bool) -> str:
        if not saved_path:
            return saved_path

        exists, timed_out = _path_exists_with_timeout(saved_path)
        if exists or timed_out:
            return saved_path

        root_folder = data.get(
            "last_target_media_folder_path"
            if is_target
            else "last_input_media_folder_path",
            "",
        )
        root_exists, root_timed_out = (
            _path_exists_with_timeout(root_folder) if root_folder else (False, False)
        )
        if root_exists and not root_timed_out:
            from pathlib import Path

            parts = Path(saved_path).parts
            # Try to match the trailing folder structure against the active root folder
            for i in range(1, len(parts)):
                fallback = os.path.join(root_folder, *parts[-i:])
                fallback_exists, fallback_timed_out = _path_exists_with_timeout(
                    fallback
                )
                if fallback_exists:
                    return fallback
                if fallback_timed_out:
                    break
        return saved_path

    # Apply smart resolution in-place to the data payload
    for m in data.get("target_medias_data", []):
        if "media_path" in m:
            m["media_path"] = resolve_path(m["media_path"], is_target=True)

    for f in data.get("input_faces_data", {}).values():
        if "media_path" in f:
            f["media_path"] = resolve_path(f["media_path"], is_target=False)

    # --- 1. Validate the SINGLE required target media ---
    job_selected_media_id = data.get("selected_media_id")
    media_path_to_check = None

    if not job_selected_media_id:
        is_job_valid = False
        skip_reason = "No target media selected in job."
    else:
        found_media = False
        for media in data.get("target_medias_data", []):
            if media.get("media_id") == job_selected_media_id:
                media_path_to_check = media.get("media_path")
                if not media_path_to_check:
                    is_job_valid = False
                    skip_reason = (
                        f"Selected media ID {job_selected_media_id} has no media path."
                    )
                else:
                    path_exists, path_timed_out = _path_exists_with_timeout(
                        media_path_to_check
                    )
                    if not path_exists:
                        is_job_valid = False
                        if path_timed_out:
                            skip_reason = (
                                "Timed out checking target media file: "
                                f"{media_path_to_check}"
                            )
                        else:
                            skip_reason = (
                                f"Target media file not found: {media_path_to_check}"
                            )
                if not is_job_valid:
                    found_media = True
                    break
                found_media = True
                break
        if not found_media and is_job_valid:
            is_job_valid = False
            skip_reason = f"Selected media ID {job_selected_media_id} not found in job's media list."

    # --- 2. Validate all REQUIRED input faces and embeddings ---
    if is_job_valid:
        required_face_ids = set()
        required_embed_ids = set()

        for target_face in data.get("target_faces_data", {}).values():
            required_face_ids.update(target_face.get("assigned_input_faces", []))
            required_embed_ids.update(target_face.get("assigned_merged_embeddings", []))

        # Check face files
        all_input_faces_in_job = data.get("input_faces_data", {})
        for face_id in required_face_ids:
            if face_id not in all_input_faces_in_job:
                is_job_valid = False
                skip_reason = f"Required input face ID {face_id} not found in job data."
                break

            face_data: dict[str, str] = all_input_faces_in_job[face_id]
            face_path = cast(str | None, face_data.get("media_path"))
            if not face_path:
                is_job_valid = False
                skip_reason = f"Input face ID {face_id} has no media path."
                break
            face_exists, face_timed_out = _path_exists_with_timeout(face_path)
            if not face_exists:
                is_job_valid = False
                if face_timed_out:
                    skip_reason = f"Timed out checking input face file: {face_path}"
                else:
                    skip_reason = f"Input face file not found: {face_path}"
                break

        # Required K/V data is part of the embedding, even when its vector is inline.
        if is_job_valid:
            all_embeddings_in_job = data.get("embeddings_data", {})
            for embed_id in required_embed_ids:
                if embed_id not in all_embeddings_in_job:
                    is_job_valid = False
                    skip_reason = (
                        f"Required embedding ID {embed_id} not found in job data."
                    )
                    break
                kv_path = all_embeddings_in_job[embed_id].get("kv_map")
                if kv_path and not _path_exists_with_timeout(kv_path)[0]:
                    is_job_valid = False
                    skip_reason = (
                        f"Required K/V file for embedding {embed_id} is unavailable."
                    )
                    break

    # --- 3. Final decision ---
    if is_job_valid:
        return (True, None)
    else:
        return (False, skip_reason)


def _validate_job_data_for_loading(data: dict) -> tuple[bool, str | None]:
    """
    Performs a pre-flight check on job data *before* loading.
    This is a wrapper for _validate_job_files_exist, used for single job loads.
    Returns (True, None) on success, or (False, error_message) on failure.
    """
    # This function is now a simple wrapper.
    # The _analyze_job_batch method contains a more complex
    # "validate-and-collect" logic.
    return _validate_job_files_exist(data)


def _wait_for_input_faces_loader(
    main_window: "MainWindow",
    timeout_sec: float = 180.0,
    *,
    abort_on_batch_cancel: bool = False,
) -> None:
    worker = main_window.input_faces_loader_worker
    if not isinstance(worker, ui_workers.InputFacesLoaderWorker):
        return

    wait_start = time.perf_counter()
    while True:
        QtWidgets.QApplication.processEvents()
        if (
            not worker.isRunning()
            and not list_view_actions._has_pending_input_face_thumbnail_work(
                main_window
            )
        ):
            return
        if abort_on_batch_cancel:
            jp = getattr(main_window, "job_processor", None)
            cancel_ev = (
                getattr(jp, "cancel_requested_event", None) if jp is not None else None
            )
            if cancel_ev is not None and cancel_ev.is_set():
                print(
                    "[INFO] Cancel requested while waiting for InputFacesLoaderWorker; stopping loader."
                )
                try:
                    list_view_actions.clear_stop_loading_input_media(main_window)
                except Exception:
                    if hasattr(worker, "stop"):
                        try:
                            worker.stop()
                        except Exception:
                            pass
                break
        if time.perf_counter() - wait_start > timeout_sec:
            list_view_actions.clear_stop_loading_input_media(
                main_window, clear_list=False
            )
            raise TimeoutError(
                f"InputFacesLoaderWorker did not finish within {timeout_sec:.0f}s."
            )
        time.sleep(0.01)


def load_job_workspace(main_window: "MainWindow", job_name: str):
    """
    Main function to load a job workspace. (HEAVY LOAD)
    Orchestrates clearing the UI and loading all components from the job file.
    This is used by the 'Load Job' button.
    """

    jobs_dir = get_jobs_dir(main_window)
    data_filename = jobs_dir / f"{job_name}.json"

    if not data_filename.is_file():
        print(f"[ERROR] No valid file found for job: {job_name}.")
        QMessageBox.critical(
            main_window, "Load Error", f"Job file not found:\n{data_filename}"
        )
        return

    try:
        with open(data_filename, "r") as data_file:
            data = json.load(data_file)
    except Exception as e:
        print(f"[ERROR] Failed to read or parse job file {data_filename}: {e}")
        QMessageBox.critical(
            main_window, "Load Error", f"Failed to load job '{job_name}':\n{e}"
        )
        return

    # --- Validate job data BEFORE clearing workspace ---
    is_valid, error_msg = _validate_job_data_for_loading(data)
    if not is_valid:
        print(f"[ERROR] Cannot load job '{job_name}'. Reason: {error_msg}")
        QMessageBox.critical(
            main_window,
            "Load Error",
            f"Failed to load job '{job_name}':\n\n{error_msg}",
        )
        return  # Abort loading
    common_widget_actions.forget_cancelled_builds(main_window)

    # --- Show Progress Dialog ---
    steps = [
        "Clearing State",
        "Loading Target Media",
        "Loading Input Faces",
        "Loading Embeddings",
        "Loading Target Faces",
        "Loading Settings",
        "Loading Markers",
        "Finalizing",
    ]
    total_steps = len(steps)
    progress_dialog = widget_components.JobLoadingDialog(
        total_steps, parent=main_window
    )
    progress_dialog.show()
    QtWidgets.QApplication.processEvents()
    previous_batch_flag = _begin_batch_refresh_suppression(main_window)

    # --- Execute Loading Steps ---
    try:
        progress_dialog.update_progress(1, total_steps, steps[0])
        _clear_main_window_state(main_window)

        # Store job name context for processing
        main_window.current_job_name = job_name
        main_window.use_job_name_for_output = data.get("use_job_name_for_output", False)
        main_window.output_file_name = data.get("output_file_name", None)

        _apply_job_input_settings(main_window, data)
        progress_dialog.update_progress(2, total_steps, steps[1])
        _load_job_target_media(main_window, data)

        progress_dialog.update_progress(3, total_steps, steps[2])
        _load_job_input_faces(main_window, data)
        _wait_for_input_faces_loader(main_window)

        progress_dialog.update_progress(4, total_steps, steps[3])
        _load_job_embeddings(main_window, data)
        _verify_required_job_kv(main_window, data)

        progress_dialog.update_progress(5, total_steps, steps[4])
        _load_job_target_faces_and_params(main_window, data)

        progress_dialog.update_progress(6, total_steps, steps[5])
        _load_job_controls_and_state(main_window, data, is_batch_load=False)

        progress_dialog.update_progress(7, total_steps, steps[6])
        _load_job_markers(main_window, data)

        # Calculate assigned_input_embedding here for KV injection
        for face_id, target_face_button in main_window.target_faces.items():
            print(
                f"[INFO] Pre-calculating embedding and K/V map for target face {face_id}..."
            )
            _recalc_target_face_kv_sync(target_face_button)

        progress_dialog.update_progress(8, total_steps, steps[7])
        print(f"[INFO] Loaded workspace from: {data_filename}")

        # After loading, check if any target faces were loaded
        if main_window.target_faces:
            # Restore previously selected target face when available.
            saved_face_id = data.get("selected_target_face_id")
            first_face_id = (
                saved_face_id
                if saved_face_id in main_window.target_faces
                else list(main_window.target_faces.keys())[0]
            )

            # Ensure this face is marked as selected internally
            main_window.selected_target_face_id = first_face_id

            # Get the actual button instance
            first_face_button = main_window.target_faces.get(first_face_id)

            if first_face_button:
                first_face_button.setChecked(True)  # Visually select it
                main_window.cur_selected_target_face_button = first_face_button
                print(
                    f"[INFO] Loaded Job target_face {main_window.cur_selected_target_face_button}"
                )
                assigned_embedding_ids = (
                    first_face_button.assigned_merged_embeddings.keys()
                )
                all_embeddings = list_view_actions.get_all_merged_embeddings(
                    main_window
                )
                for embed_id in assigned_embedding_ids:
                    embed_button = all_embeddings.get(embed_id)
                    if embed_button:
                        embed_button.setChecked(True)
                        print(
                            f"[INFO] Checked embedding: {embed_button.embedding_name} (ID: {embed_id})"
                        )

                # *** Visually check assigned input faces for this face ***
                print(
                    f"[INFO] Checking assigned input faces for face_id: {first_face_id}"
                )
                assigned_input_face_ids = first_face_button.assigned_input_faces.keys()
                for input_face_id in assigned_input_face_ids:
                    input_face_button = main_window.input_faces.get(input_face_id)
                    if input_face_button:
                        input_face_button.setChecked(True)
                        print(
                            f"[INFO] Checked input face: {input_face_button.media_path} (ID: {input_face_id})"
                        )

            print(
                f"[INFO] Setting parameter widgets for loaded face_id: {first_face_id}"
            )
            # Now call the update function with the specific face_id
            common_widget_actions.set_widgets_values_using_face_id_parameters(
                main_window, face_id=first_face_id
            )
            # Store these parameters as the 'current' ones used by UI until another face is selected
            main_window.current_widget_parameters = main_window.parameters[
                first_face_id
            ].copy()

        else:
            # If no faces were loaded, ensure selection is cleared
            main_window.selected_target_face_id = None
            main_window.cur_selected_target_face_button = None
            main_window.current_widget_parameters = (
                main_window.default_parameters.copy()
            )
            print(
                "[ERROR] No target faces loaded in job, parameter widgets retain default values."
            )

        face_set_actions.sync_active_face_set(main_window)

        # Update slider visuals after loading everything
        main_window.videoSeekSlider.update()

        # Final refresh ensures graphics view is up-to-date after potential parameter changes
        _restore_state_and_refresh(main_window, previous_batch_flag)

        # --- Re-enable all UI controls after loading ---
        layout_actions.enable_all_parameters_and_control_widget(main_window)
        print("[INFO] All UI controls re-enabled after job load.")

        print(f"[INFO] Successfully loaded workspace from: {data_filename}")

    except Exception as e:
        print(f"[ERROR] Error during job workspace loading: {e}")
        traceback.print_exc()
        QMessageBox.critical(
            main_window,
            "Load Error",
            f"An error occurred while loading job '{job_name}':\n{e}",
        )
    finally:
        _restore_batch_refresh_state(main_window, previous_batch_flag)
        progress_dialog.close()


def _restore_workspace_from_snapshot(
    main_window: "MainWindow",
    data: dict,
    *,
    strict: bool = False,
    refresh_preview: bool = True,
):
    """
    Restores the entire UI workspace from a saved snapshot dictionary.
    This is used after a job batch finishes to return to the pre-batch state.
    """

    print("[INFO] Restoring workspace from snapshot...")
    if not data:
        if strict:
            raise RuntimeError("Recovery workspace snapshot is empty")
        print("[ERROR] Workspace snapshot data is empty. Cannot restore.")
        QMessageBox.critical(
            main_window,
            "Restore Error",
            "Failed to restore workspace: Snapshot data was empty.",
        )
        return

    # --- Show Progress Dialog ---
    steps = [
        "Clearing State",
        "Restoring Target Media",
        "Restoring Input Faces",
        "Restoring Embeddings",
        "Restoring Target Faces",
        "Restoring Settings",
        "Restoring Markers",
        "Finalizing",
    ]
    total_steps = len(steps)
    progress_dialog = widget_components.JobLoadingDialog(
        total_steps, parent=main_window
    )
    progress_dialog.setWindowTitle("Restoring Workspace")
    progress_dialog.update_progress(0, total_steps, "Initializing restore...")
    progress_dialog.show()
    QtWidgets.QApplication.processEvents()
    previous_batch_flag = _begin_batch_refresh_suppression(main_window)

    # --- Execute Loading Steps ---
    try:
        progress_dialog.update_progress(1, total_steps, steps[0])
        _clear_main_window_state(main_window)

        # Clear job name context (we are restoring, not loading a job)
        main_window.current_job_name = None
        main_window.use_job_name_for_output = False
        main_window.output_file_name = None

        _apply_job_input_settings(main_window, data)
        progress_dialog.update_progress(2, total_steps, steps[1])
        _load_job_target_media(main_window, data)

        progress_dialog.update_progress(3, total_steps, steps[2])
        _load_job_input_faces(main_window, data)

        _wait_for_input_faces_loader(main_window)

        progress_dialog.update_progress(4, total_steps, steps[3])
        _load_job_embeddings(main_window, data)

        progress_dialog.update_progress(5, total_steps, steps[4])
        _load_job_target_faces_and_params(main_window, data)

        progress_dialog.update_progress(6, total_steps, steps[5])
        media_restore = strict and "media_batch" in data
        saved_face_id = data.get("selected_target_face_id")
        if media_restore and not refresh_preview:
            # Display the correct face once, before loading markers. Widget signals
            # must not write the current parameters back into a frame-zero marker.
            main_window.selected_target_face_id = saved_face_id
        _load_job_controls_and_state(
            main_window,
            data,
            is_batch_load=not refresh_preview,
            preserve_auto_swap=strict,
        )

        progress_dialog.update_progress(7, total_steps, steps[6])
        _load_job_markers(main_window, data)

        # Rebuild K/V, but preserve the exact merged vectors loaded from the
        # media snapshot. Re-merging JSON arrays can change dtype and rounding.
        for face_id, target_face_button in main_window.target_faces.items():
            saved_vectors = (
                target_face_button.assigned_input_embedding if media_restore else None
            )
            _recalc_target_face_kv_sync(target_face_button)
            if saved_vectors:
                target_face_button.assigned_input_embedding = saved_vectors

        if strict:
            _verify_job_face_assignments(main_window, data)
            selected = data.get("selected_media_id")
            if (
                selected
                and not media_restore
                and getattr(main_window.selected_video_button, "media_id", None)
                != selected
            ):
                raise RuntimeError(f"Could not select recovery media {selected}")
            selected_face = data.get("selected_target_face_id")
            if (
                selected_face is not None
                and selected_face not in main_window.target_faces
            ):
                raise RuntimeError(
                    f"Could not restore selected target face {selected_face}"
                )

        progress_dialog.update_progress(8, total_steps, steps[7])

        # A media batch may have target cards but no active selection.
        if main_window.target_faces and not (media_restore and saved_face_id is None):
            first_face_id = (
                saved_face_id
                if saved_face_id in main_window.target_faces
                else list(main_window.target_faces.keys())[0]
            )

            # Ensure this face is marked as selected internally
            main_window.selected_target_face_id = first_face_id

            # Get the actual button instance
            first_face_button = main_window.target_faces.get(first_face_id)

            if first_face_button:
                first_face_button.setChecked(True)  # Visually select it
                main_window.cur_selected_target_face_button = first_face_button
                assigned_embedding_ids = (
                    first_face_button.assigned_merged_embeddings.keys()
                )
                all_embeddings = list_view_actions.get_all_merged_embeddings(
                    main_window
                )
                for embed_id in assigned_embedding_ids:
                    embed_button = all_embeddings.get(embed_id)
                    if embed_button:
                        embed_button.setChecked(True)
                        print(
                            f"[INFO] Checked embedding: {embed_button.embedding_name} (ID: {embed_id})"
                        )

                # *** Visually check assigned input faces for this face ***
                print(
                    f"[INFO] Checking assigned input faces for restored face_id: {first_face_id}"
                )
                assigned_input_face_ids = first_face_button.assigned_input_faces.keys()
                for input_face_id in assigned_input_face_ids:
                    input_face_button = main_window.input_faces.get(input_face_id)
                    if input_face_button:
                        input_face_button.setChecked(True)
                        print(
                            f"[INFO] Checked input face: {input_face_button.media_path} (ID: {input_face_id})"
                        )

            print(
                f"[INFO] Setting parameter widgets for restored face_id: {first_face_id}"
            )
            if not media_restore or refresh_preview:
                common_widget_actions.set_widgets_values_using_face_id_parameters(
                    main_window, face_id=first_face_id
                )
            # Store these parameters as the 'current' ones used by UI
            main_window.current_widget_parameters = main_window.parameters[
                first_face_id
            ].copy()
        else:
            # If no faces were restored
            main_window.selected_target_face_id = None
            main_window.cur_selected_target_face_button = None
            main_window.current_widget_parameters = (
                main_window.default_parameters.copy()
            )
            print(
                "[INFO] No target face selected in snapshot, using default parameters."
            )

        face_set_actions.sync_active_face_set(main_window)

        # Update slider visuals after restoring everything
        main_window.videoSeekSlider.update()

        # Final refresh ensures graphics view is up-to-date
        if refresh_preview:
            _restore_state_and_refresh(main_window, previous_batch_flag)

        # --- Re-enable all UI controls after restoring ---
        layout_actions.enable_all_parameters_and_control_widget(main_window)
        print("[INFO] All UI controls re-enabled after workspace restore.")

        print("[INFO] Workspace restored successfully from snapshot.")

    except Exception as e:
        print(f"[ERROR] Error during workspace snapshot restoration: {e}")
        traceback.print_exc()
        if strict:
            raise
        QMessageBox.critical(
            main_window,
            "Restore Error",
            f"An error occurred while restoring the workspace:\n{e}",
        )
    finally:
        _restore_batch_refresh_state(main_window, previous_batch_flag)
        progress_dialog.close()


def _serialize_job_data(
    main_window: "MainWindow",
    *,
    recovery_kv_dir: Path | None = None,
    save_kv_maps: bool = True,
    assigned_kv_only: bool = False,
) -> dict:
    """Serializes all necessary workspace data into a dictionary for saving."""

    target_faces_data = {}
    embeddings_data = {}
    input_faces_data = {}

    # Serialize Input Faces
    for face_id, input_face in main_window.input_faces.items():
        entry = {"media_path": input_face.media_path}
        folder_key = getattr(input_face, "folder_key", None)
        if isinstance(folder_key, str):
            entry["folder_key"] = folder_key
        input_faces_data[face_id] = entry

    # Serialize Target Faces and their parameters
    for face_id, target_face in main_window.target_faces.items():
        params_obj = main_window.parameters.get(face_id)
        parameters_to_save = convert_parameters_to_job_type(
            main_window, params_obj if params_obj is not None else {}, dict
        )

        target_faces_data[face_id] = {
            "cropped_face": target_face.cropped_face.tolist(),
            "embedding_store": {
                embed_model: embedding.tolist()
                for embed_model, embedding in target_face.embedding_store.items()
            },
            "parameters": parameters_to_save,
            "assigned_input_faces": list(target_face.assigned_input_faces.keys()),
            "assigned_merged_embeddings": list(
                target_face.assigned_merged_embeddings.keys()
            ),
            "assigned_input_embedding": {
                embed_model: embedding.tolist()
                for embed_model, embedding in target_face.assigned_input_embedding.items()
            },
        }

    assigned_embeddings = (
        {
            key
            for target in target_faces_data.values()
            for key in target["assigned_merged_embeddings"]
        }
        if assigned_kv_only
        else None
    )

    # Serialize Merged Embeddings (across all embedding tabs)
    saved_kv_cache: dict[tuple[str, int, str | None], str] = {}
    for embedding_id, embed_button in list_view_actions.get_all_merged_embeddings(
        main_window
    ).items():
        kv_map_path = None
        kv_map_list = getattr(embed_button, "kv_map_list", None)
        kv_map = getattr(embed_button, "kv_map", None)
        kv_payload_to_save = kv_map_list or kv_map
        if (
            save_kv_maps
            and bool(kv_payload_to_save)
            and (assigned_embeddings is None or embedding_id in assigned_embeddings)
        ):
            from app.processors.face_denoiser import KV_ALIGNMENT_KEY

            kv_align = getattr(embed_button, "kv_alignment", None)
            kind = "embed_list" if kv_map_list else "embed_map"
            cache_key = (kind, id(kv_payload_to_save), kv_align)
            if recovery_kv_dir is None:
                if cache_key in saved_kv_cache:
                    kv_map_path = saved_kv_cache[cache_key]
                else:
                    payload: dict[str, Any] = (
                        {"kv_map_list": kv_payload_to_save}
                        if kv_map_list
                        else {"kv_map": kv_payload_to_save}
                    )
                    if kv_align:
                        payload[KV_ALIGNMENT_KEY] = kv_align
                    kv_map_path = save_load_actions._save_hashed_kv_payload(
                        main_window, payload
                    )
                    if kv_map_path is None:
                        raise RuntimeError(
                            f"Could not save K/V map for Job embedding {embedding_id}"
                        )
                    saved_kv_cache[cache_key] = kv_map_path
            else:
                import torch

                payload = (
                    {"kv_map_list": kv_payload_to_save}
                    if kv_map_list
                    else {"kv_map": kv_payload_to_save}
                )
                if kv_align:
                    payload[KV_ALIGNMENT_KEY] = kv_align
                recovery_kv_dir.mkdir(parents=True, exist_ok=True)
                kv_map_file = recovery_kv_dir / f"embedding_{uuid.uuid4().hex}.pt"
                torch.save(payload, str(kv_map_file))
                kv_map_path = str(kv_map_file)

        job_embed_entry = {
            "embedding_store": {
                embed_model: embedding.tolist()
                for embed_model, embedding in embed_button.embedding_store.items()
            },
            "embedding_name": embed_button.embedding_name,
            "kv_map": kv_map_path,
        }
        iris_prof = getattr(embed_button, "iris_profile", None)
        if iris_prof is not None:
            job_embed_entry["iris_profile"] = iris_prof
        embeddings_data[embedding_id] = job_embed_entry

    # Serialize Target Media (excluding webcams)
    target_medias_data = []
    for media_id, target_media in main_window.target_videos.items():
        if target_media.is_webcam:
            continue
        tm_entry = {"media_id": media_id, "media_path": target_media.media_path}
        folder_key = getattr(target_media, "folder_key", None)
        if isinstance(folder_key, str):
            tm_entry["folder_key"] = folder_key
        target_medias_data.append(tm_entry)

    # Get selected media ID
    selected_media_id = (
        main_window.selected_video_button.media_id
        if main_window.selected_video_button
        else None
    )

    # Convert markers and controls to plain dicts for JSON, strictly sanitizing them
    markers_to_save = save_load_actions.sanitize_markers_dictionary(
        main_window,
        convert_markers_to_job_type(
            main_window, cast(MarkerTypes, copy.deepcopy(main_window.markers)), dict
        ),
    )

    control_to_save = save_load_actions.sanitize_state_dictionary(
        convert_parameters_to_job_type(main_window, main_window.control, dict),
        main_window.control,
    )

    # Assemble the final data dictionary
    workspace_data = {
        "target_medias_data": target_medias_data,
        "input_faces_data": input_faces_data,
        "embeddings_data": embeddings_data,
        "target_faces_data": target_faces_data,
        "control": control_to_save,
        "markers": markers_to_save,
        "issue_frames_by_face": {
            str(face_id): sorted(frames)
            for face_id, frames in main_window.issue_frames_by_face.items()
        },
        "dropped_frames": sorted(main_window.dropped_frames),
        "job_marker_pairs": copy.deepcopy(main_window.job_marker_pairs),
        "selected_media_id": selected_media_id,
        "selected_target_face_id": getattr(
            main_window, "selected_target_face_id", None
        ),
        "swap_faces_enabled": main_window.swapfacesButton.isChecked(),
        "edit_faces_enabled": main_window.editFacesButton.isChecked(),
        "last_target_media_folder_path": main_window.last_target_media_folder_path,
        "last_input_media_folder_path": main_window.last_input_media_folder_path,
        "loaded_embedding_filename": main_window.loaded_embedding_filename,
        "embedding_tabs_state": list_view_actions.get_embedding_tabs_state(main_window),
        "face_sets": face_set_actions.get_state(main_window),
    }
    return workspace_data


def save_job_workspace(
    main_window: "MainWindow",
    job_name_path: str,
    use_job_name_for_output: bool = True,
    output_file_name: str | None = None,
):
    """
    Main function to save the current workspace to a job file.
    Note: 'job_name_path' is the full path *without* the .json extension.
    """
    print("[INFO] Saving job workspace...")
    data_filename = f"{job_name_path}.json"

    # Get all workspace data
    workspace_data = _serialize_job_data(main_window)
    for key in video_control_actions.APPLICATION_CONTROL_KEYS | {
        "ForceFragmentedRecordingToggle"
    }:
        workspace_data["control"].pop(key, None)

    # Add job-specific output settings
    workspace_data["use_job_name_for_output"] = use_job_name_for_output
    workspace_data["output_file_name"] = (
        output_file_name if not use_job_name_for_output else None
    )

    # Write data to JSON file
    with open(data_filename, "w") as data_file:
        json.dump(workspace_data, data_file, indent=4)

    # N-H23: Register all job KV map .pt files in kv_registry.json so purge never
    # treats job-referenced KV tensors as orphaned legacy files.
    for _section in ("embeddings_data", "input_faces_data", "target_faces_data"):
        _sec_data = workspace_data.get(_section)
        if isinstance(_sec_data, dict):
            for _item in _sec_data.values():
                if not isinstance(_item, dict):
                    continue
                _kv_path = _item.get("kv_map")
                if isinstance(_kv_path, str) and _kv_path.strip():
                    save_load_actions._update_registry(
                        main_window, Path(_kv_path).name, data_filename
                    )

    print(f"[INFO] Job successfully saved to: {data_filename}")


# --- UI Setup and Signal Connections ---


def _is_job_processor_running(main_window: "MainWindow") -> bool:
    job_processor = getattr(main_window, "job_processor", None)
    return bool(
        job_processor
        and hasattr(job_processor, "isRunning")
        and job_processor.isRunning()
    )


def _update_process_all_button_state(main_window: "MainWindow", job_count: int) -> None:
    button = getattr(main_window, "buttonProcessAll", None)
    if button is None:
        return

    if _is_job_processor_running(main_window):
        button.setText("Stop Queue")
        button.setToolTip("Stop the active job queue")
        button.setEnabled(True)
    else:
        button.setText("Process All")
        button.setToolTip("Process every saved job in the queue")
        button.setEnabled(job_count > 0)


def update_job_manager_buttons(main_window: "MainWindow"):
    """Enable/disable job manager buttons based on selection and job list state."""
    job_list = main_window.jobQueueList
    selected_count = len(job_list.selectedItems()) if job_list else 0
    job_count = job_list.count() if job_list else 0

    enable_on_multi_selection = selected_count > 0
    enable_on_single_selection = selected_count == 1

    if hasattr(main_window, "buttonProcessSelected"):
        main_window.buttonProcessSelected.setEnabled(enable_on_multi_selection)
    if hasattr(main_window, "loadJobButton"):
        main_window.loadJobButton.setEnabled(
            enable_on_single_selection
        )  # Only allow loading one job
    if hasattr(main_window, "deleteJobButton"):
        main_window.deleteJobButton.setEnabled(enable_on_multi_selection)

    _update_process_all_button_state(main_window, job_count)


def handle_process_all_button(main_window: "MainWindow"):
    """Dynamic Process All button behavior: start queue when idle, stop queue when running."""
    if _is_job_processor_running(main_window):
        try:
            main_window.job_processor.request_cancel(
                "Cancelled by user via Stop Queue button."
            )
        except Exception as e:
            print(f"[WARN] Failed to request queue cancellation: {e}")
        finally:
            update_job_manager_buttons(main_window)
        return

    start_processing_all_jobs(main_window)


def setup_job_manager_ui(main_window: "MainWindow"):
    """Initialize UI widgets, connect signals, and refresh the job list."""
    # Find all child widgets related to the Job Manager dock
    main_window.addJobButton = main_window.findChild(
        QtWidgets.QPushButton, "addJobButton"
    )
    main_window.deleteJobButton = main_window.findChild(
        QtWidgets.QPushButton, "deleteJobButton"
    )
    main_window.jobQueueList = main_window.findChild(
        QtWidgets.QListWidget, "jobQueueList"
    )
    main_window.buttonProcessSelected = main_window.findChild(
        QtWidgets.QPushButton, "buttonProcessSelected"
    )
    main_window.buttonProcessAll = main_window.findChild(
        QtWidgets.QPushButton, "buttonProcessAll"
    )
    main_window.loadJobButton = main_window.findChild(
        QtWidgets.QPushButton, "loadJobButton"
    )
    main_window.refreshJobListButton = main_window.findChild(
        QtWidgets.QPushButton, "refreshJobListButton"
    )

    # Enable multi-selection for the job list
    if main_window.jobQueueList:
        main_window.jobQueueList.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )

    # Connect signals to slots
    connect_job_manager_signals(main_window)

    # Initial population and state update
    main_window.job_processor = None
    refresh_job_list(main_window)
    update_job_manager_buttons(main_window)


def prompt_job_name(main_window: "MainWindow"):
    """
    Prompt user to enter a job name before saving.
    Includes validation checks for workspace readiness.
    """

    # --- Validation Checks ---
    has_target_face = bool(getattr(main_window, "target_faces", {}))
    if not has_target_face:
        reply = QMessageBox.warning(
            main_window,
            "Confirm Save",
            "No target faces found!\nNo face swaps will happen for this job. Proceed anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.No:
            return

    output_folder = str(main_window.control.get("OutputMediaFolder", "")).strip()
    if not output_folder:
        QMessageBox.warning(
            main_window,
            "Workspace Not Ready",
            "An Output Folder must be set in the 'Settings' tab before saving a job.",
        )
        return

    at_least_one_target_has_input = False
    if main_window.target_faces:
        for target_face in main_window.target_faces.values():
            # Check if this target face has any input faces OR merged embeddings assigned
            if (
                len(target_face.assigned_input_faces)
                + len(target_face.assigned_merged_embeddings)
            ) > 0:
                at_least_one_target_has_input = True
                break

    if not at_least_one_target_has_input:
        reply = QMessageBox.warning(
            main_window,
            "Confirm Save",
            "No input faces or embeddings are assigned to ANY target face!\n"
            "No face swaps will happen for this job. Proceed anyway?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.No:
            return
    # --- End Validation ---

    media_path = getattr(main_window.video_processor, "media_path", None)
    if not isinstance(media_path, str) or not media_path.strip():
        QMessageBox.warning(
            main_window,
            "Workspace Not Ready",
            "No target media is currently loaded. Please load a target video or image before saving a job.",
        )
        return

    input_filename = Path(media_path).stem
    dialog = widget_components.SaveJobDialog(main_window, input_filename)
    if dialog.exec() == QtWidgets.QDialog.Accepted:
        job_name = dialog.job_name
        use_job_name_for_output = dialog.use_job_name_for_output
        output_file_name = dialog.output_file_name

        # Validate job name
        if not job_name:
            QMessageBox.warning(
                main_window, "Invalid Job Name", "Job name cannot be empty."
            )
            return

        invalid_chars = '<>:"/\\|?*'
        if any(ch in job_name for ch in invalid_chars) or re.search(
            r"[\x00-\x1f]", job_name
        ):
            QMessageBox.warning(
                main_window,
                "Invalid Job Name",
                "Job name contains invalid characters.\n"
                'Characters not allowed: <> : " / \\ | ? * or control characters.',
            )
            return

        # Validate output file name if provided
        if not use_job_name_for_output and output_file_name:
            # Simple check for characters not allowed in filenames (e.g. Windows)
            if any(ch in output_file_name for ch in invalid_chars) or re.search(
                r"[\x00-\x1f]", output_file_name
            ):
                QMessageBox.warning(
                    main_window,
                    "Invalid Output File Name",
                    "Output file name contains invalid characters.\n"
                    'Characters not allowed: <> : " / \\ | ? * or control characters.',
                )
                return

        # Save the job and refresh the list
        save_job(main_window, job_name, use_job_name_for_output, output_file_name)
        refresh_job_list(main_window)


def connect_job_manager_signals(main_window: "MainWindow"):
    """Connect Job Manager UI buttons to their respective functions."""
    if main_window.addJobButton:
        main_window.addJobButton.clicked.connect(lambda: prompt_job_name(main_window))
    if main_window.deleteJobButton:
        main_window.deleteJobButton.clicked.connect(lambda: delete_job(main_window))
    if main_window.loadJobButton:
        main_window.loadJobButton.clicked.connect(
            lambda: load_job(main_window)  # Uses heavy load
        )
    if main_window.buttonProcessAll:
        main_window.buttonProcessAll.clicked.connect(
            lambda: handle_process_all_button(main_window)
        )
    if main_window.buttonProcessSelected:
        main_window.buttonProcessSelected.clicked.connect(
            lambda: process_selected_job(main_window)
        )
    if main_window.refreshJobListButton:
        main_window.refreshJobListButton.clicked.connect(
            lambda: refresh_job_list(main_window)
        )
    if main_window.jobQueueList:
        main_window.jobQueueList.itemSelectionChanged.connect(
            lambda: update_job_manager_buttons(main_window)
        )


def refresh_job_list(main_window: "MainWindow"):
    """Updates the job queue list widget with the latest job files."""
    if main_window.jobQueueList:
        main_window.jobQueueList.clear()
        job_names = list_jobs(main_window)
        main_window.jobQueueList.addItems(job_names)
        update_job_manager_buttons(main_window)


def get_selected_jobs(main_window: "MainWindow") -> list[str]:
    """Returns a list of selected job names from the job list widget."""
    selected_items = main_window.jobQueueList.selectedItems()
    return [item.text() for item in selected_items] if selected_items else []


# --- Job Processing Slots ---
# These functions are called by signals from the JobProcessor thread
# and run in the MAIN THREAD to safely modify the UI.


@Slot(dict)
def load_master_assets(main_window: "MainWindow", master_data: dict):
    """
    (SLOT) Loads all unique assets for the entire job batch.
    This is a HEAVY load, but only runs ONCE per batch.
    """
    print("[INFO] Load master assets called.")
    processor = main_window.job_processor
    if processor is not None:
        processor.master_assets_load_error = None

    # --- Show Progress Dialog ---
    steps = [
        "Clearing State",
        "Loading All Target Media",
        "Loading All Embeddings",
    ]
    total_steps = len(steps)

    # Create the dialog with only the accepted arguments
    progress_dialog = widget_components.JobLoadingDialog(
        total_steps, parent=main_window
    )

    # Set the title and label text *after* creation
    progress_dialog.setWindowTitle("Preparing Job Batch")
    # Use the dialog's own update method to set the initial text
    progress_dialog.update_progress(0, total_steps, "Initializing batch...")

    progress_dialog.show()
    QtWidgets.QApplication.processEvents()
    previous_batch_flag = _begin_batch_refresh_suppression(main_window)

    main_window._loading_master_assets = True
    try:
        progress_dialog.update_progress(1, total_steps, steps[0])
        _clear_main_window_state(main_window)

        progress_dialog.update_progress(2, total_steps, steps[1])
        _load_job_target_media(main_window, master_data)  # Loads all unique media

        jp = getattr(main_window, "job_processor", None)
        cancel_ev = (
            getattr(jp, "cancel_requested_event", None) if jp is not None else None
        )
        if cancel_ev is not None and cancel_ev.is_set():
            print("[INFO] Master asset loading interrupted by batch cancellation.")
            return

        progress_dialog.update_progress(3, total_steps, steps[2])
        _load_job_embeddings(main_window, master_data)  # Loads all unique embeddings

        print("[INFO] Master assets loaded.")

    except Exception as e:
        print(f"[ERROR] Error during master asset loading: {e}")
        traceback.print_exc()
        if processor is not None:
            processor.master_assets_load_error = str(e)
        else:
            QMessageBox.critical(
                main_window,
                "Load Error",
                f"An error occurred while loading batch assets:\n{e}",
            )
    finally:
        _restore_batch_refresh_state(main_window, previous_batch_flag)
        main_window._loading_master_assets = False
        progress_dialog.close()
        # Use the instance event from the job_processor
        if processor is not None:
            processor.master_assets_loaded_event.set()
        if getattr(main_window, "_pending_batch_completion", False) is True:
            main_window._pending_batch_completion = False
            QTimer.singleShot(0, lambda: handle_batch_completion(main_window))


@Slot(dict)
def load_job_settings(main_window: "MainWindow", job_data: dict):
    """
    (SLOT) Loads the lightweight settings for a single job from the batch.
    Assumes master assets are already loaded.
    """
    print("[INFO] Load job settings called.")
    processor = main_window.job_processor
    restoring = getattr(processor, "recovery_state", None) is not None
    if processor is not None:
        processor.restored_recording_snapshot = None
        processor.job_settings_load_error = None
    previous_batch_flag = _begin_batch_refresh_suppression(main_window)
    try:
        # Store job name context for processing
        main_window.current_job_name = job_data.get("job_name_internal", "Unknown Job")
        active_recording = (getattr(processor, "recovery_state", None) or {}).get(
            "current_recording"
        )
        resuming_current_job = bool(
            active_recording
            and active_recording["status"] == "active"
            and active_recording["job_name"] == main_window.current_job_name
        )
        if resuming_current_job and active_recording is not None:
            from app.processors.video_utils.recovery_session import (
                JOB_RECORDING_SETTINGS,
                load_snapshot,
                recovery_directory,
            )

            recorded = load_snapshot(recovery_directory(), active_recording["snapshot"])
            processor.restored_recording_snapshot = (
                active_recording["snapshot"],
                recorded,
            )
            # Face sets are needed to rebuild the UI, not for recording validation.
            effective_keys = (*JOB_RECORDING_SETTINGS, "face_sets")
            job_data = {
                **job_data,
                **{key: recorded[key] for key in effective_keys if key in recorded},
            }
        main_window.use_job_name_for_output = job_data.get(
            "use_job_name_for_output", False
        )
        main_window.output_file_name = job_data.get("output_file_name", None)

        _apply_job_input_settings(main_window, job_data)

        # During job restore, suppress intermediate refreshes so the first processed
        # frame sees fully restored controls instead of stale pre-load state.

        # 1. Select the media.
        selected_media_id = job_data.get("selected_media_id", False)
        if (
            selected_media_id
            and isinstance(selected_media_id, str)
            and main_window.target_videos.get(selected_media_id)
        ):
            print(f"[INFO] Clicking target media: {selected_media_id}")
            main_window.target_videos[selected_media_id].click()
            selected = getattr(main_window, "selected_video_button", None)
            if restoring and getattr(selected, "media_id", None) != selected_media_id:
                raise RuntimeError(f"Could not load target media {selected_media_id}")
        else:
            raise RuntimeError(f"Could not select target media {selected_media_id}")

        # Build input-face embeddings under this job's provider and recognition settings.
        _load_batch_input_faces(main_window, job_data)

        # 2. Load target faces and parameters.
        _load_job_target_faces_and_params(main_window, job_data)
        _verify_job_face_assignments(main_window, job_data)

        # Restore the selected face used to resolve the output embedding subfolder.
        if main_window.target_faces:
            saved_face_id = job_data.get("selected_target_face_id")
            if (
                restoring
                and saved_face_id is not None
                and saved_face_id not in main_window.target_faces
            ):
                raise RuntimeError(
                    f"Could not restore selected target face {saved_face_id}"
                )
            selected_face_id = (
                saved_face_id
                if saved_face_id in main_window.target_faces
                else next(iter(main_window.target_faces))
            )
            main_window.selected_target_face_id = selected_face_id
            selected_face_button = main_window.target_faces.get(selected_face_id)
            main_window.cur_selected_target_face_button = selected_face_button
            if selected_face_button is not None:
                selected_face_button.setChecked(True)
        else:
            main_window.selected_target_face_id = None
            main_window.cur_selected_target_face_button = None

        # 3. Load controls/state.
        _load_job_controls_and_state(
            main_window,
            job_data,
            is_batch_load=True,
            preserve_auto_swap=resuming_current_job,
        )

        # 4. Load markers.
        _load_job_markers(main_window, job_data)

        # Calculate assigned_input_embedding here for KV injection
        for face_id, target_face_button in main_window.target_faces.items():
            print(
                f"[INFO] Pre-calculating embedding and K/V map for target face {face_id}..."
            )
            _recalc_target_face_kv_sync(target_face_button)

        # Reclaim VRAM from models loaded by a previous batch job that are no longer needed
        try:
            _unload_unused_models_between_jobs(main_window)
        except Exception as e:
            print(f"[WARN] Failed to unload unused models between jobs: {e}")

        # Run exactly one refresh with the final restored state (suppressed while batch runs).
        _restore_state_and_refresh(main_window, previous_batch_flag)

        print(
            f"[INFO] Lightweight settings loaded for job: {main_window.current_job_name}"
        )

    except Exception as e:
        print(f"[ERROR] Error during job settings loading: {e}")
        traceback.print_exc()
        if processor is not None:
            processor.job_settings_load_error = str(e)
        else:
            QMessageBox.critical(
                main_window,
                "Load Error",
                f"An error occurred while loading settings for job:\n{e}",
            )
    finally:
        _restore_batch_refresh_state(main_window, previous_batch_flag)
        # Pump pending UI events BEFORE unblocking JobProcessor so queued recording
        # start/completion signals cannot execute re-entrantly inside load_job_settings.
        QtWidgets.QApplication.processEvents()
        # Use the instance event from the job_processor
        if processor is not None:
            processor.job_settings_loaded_event.set()


def _unload_unused_models_between_jobs(main_window: "MainWindow") -> int:
    """Unloads loaded ONNX/DFM/CLIP models not active in the newly loaded job's UI/markers."""
    mp = getattr(main_window, "models_processor", None)
    control = getattr(main_window, "control", None)
    if (
        mp is None
        or not isinstance(control, Mapping)
        or control.get("KeepModelsAliveToggle", False)
    ):
        return 0

    exec_deferred = getattr(mp, "execute_all_deferred_unloads", None)
    if callable(exec_deferred):
        exec_deferred()

    is_active = getattr(mp, "is_model_active_in_ui", None)
    if not callable(is_active):
        return 0

    unloaded_count = 0

    models_dict = getattr(mp, "models", None)
    if isinstance(models_dict, dict):
        for model_name, session in list(models_dict.items()):
            if session is not None and not is_active(model_name):
                mp.unload_model(model_name, force_immediate=True)
                unloaded_count += 1

    dfm_dict = getattr(mp, "dfm_models", None)
    if isinstance(dfm_dict, dict):
        for dfm_name, inst in list(dfm_dict.items()):
            if inst is not None and not is_active(dfm_name):
                mp.unload_dfm_model(dfm_name, force_immediate=True)
                unloaded_count += 1

    if getattr(mp, "clip_session", None) and not is_active("RD64ClipText"):
        mp.unload_clip_session(force_immediate=True)
        unloaded_count += 1

    if unloaded_count > 0:
        fw = getattr(main_window, "function_worker", None)
        safe_empty = (
            getattr(fw, "safe_empty_cuda_cache", None) if fw is not None else None
        )
        if callable(safe_empty):
            safe_empty(run_gc=True)
        else:
            import torch

            gc.collect()
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        print(
            f"[INFO] Job Manager: Unloaded {unloaded_count} unused model(s) before starting job."
        )

    return unloaded_count


@Slot()
def clear_job_settings(main_window: "MainWindow"):
    """
    (SLOT) Clears only the settings related to a single job,
    leaving the master assets (media, input faces, embeddings) loaded.
    """
    print("[INFO] Clear job settings called.")
    processor = main_window.job_processor
    if processor is not None:
        processor.job_settings_clear_error = None
    try:
        card_actions.clear_target_faces(
            main_window, refresh_frame=False
        )  # Clears target faces and parameters without spawning a preview worker
        video_control_actions.remove_all_markers(
            main_window
        )  # Clear markers from slider and data
        main_window.job_marker_pairs.clear()  # Clear job segments
        mp = getattr(main_window, "models_processor", None)
        exec_deferred = (
            getattr(mp, "execute_all_deferred_unloads", None)
            if mp is not None
            else None
        )
        if callable(exec_deferred):
            exec_deferred()
        print("[INFO] Job-specific settings cleared.")
    except Exception as e:
        print(f"[ERROR] Error clearing job settings: {e}")
        traceback.print_exc()
        if processor is not None:
            processor.job_settings_clear_error = str(e)
    finally:
        # Use the instance event from the job_processor
        if processor is not None:
            processor.job_settings_cleared_event.set()


@Slot()
def handle_batch_completion(main_window: "MainWindow"):
    """
    (SLOT) Called when the JobProcessor finishes its batch.
    Restores the workspace to its pre-batch state using a snapshot.
    Shows confirmation and skipped job reports after restoration.
    """
    if getattr(main_window, "_loading_master_assets", False):
        main_window._pending_batch_completion = True
        return

    if not main_window.job_processor:
        return

    batch_succeeded = main_window.job_processor.batch_succeeded
    batch_cancelled = getattr(main_window.job_processor, "batch_cancelled", False)
    skipped_jobs = main_window.job_processor.skipped_jobs

    print(f"[INFO] Batch finished (Success: {batch_succeeded}).")

    # --- Restore Workspace from Snapshot ---
    snapshot_ref = getattr(main_window, "workspace_snapshot_before_batch", None)
    if snapshot_ref:
        print("[INFO] Found workspace snapshot. Restoring...")
        snapshot_file_path: str | None = None
        try:
            if isinstance(snapshot_ref, (str, os.PathLike)):
                snapshot_file_path = str(snapshot_ref)
                with open(snapshot_file_path, "r", encoding="utf-8") as f:
                    snapshot_data = json.load(f)
            else:
                # Dict fallback for callers/tests setting an in-memory snapshot directly
                snapshot_data = snapshot_ref
            _restore_workspace_from_snapshot(main_window, snapshot_data)
        except Exception as e:
            print(f"[ERROR] Critical error during workspace restore: {e}")
            traceback.print_exc()
            QMessageBox.critical(
                main_window,
                "Restore Error",
                f"Failed to restore workspace: {e}\n"
                "The UI may be in an unstable state. Please restart.",
            )
        finally:
            main_window.workspace_snapshot_before_batch = None  # Clear snapshot
            if snapshot_file_path:
                try:
                    os.unlink(snapshot_file_path)
                except OSError:
                    pass
            print("[INFO] Workspace snapshot cleared.")
    else:
        print("[WARN] No workspace snapshot found. UI will remain in its last state.")
        # (Fallback) Just refresh VRAM, as we can't restore or reset
        common_widget_actions.update_gpu_memory_progressbar(main_window)

    # --- Show Batch Reports (AFTER restoration) ---

    # Report skipped jobs (if any)
    if skipped_jobs:
        skipped_message = "The following jobs were skipped due to errors:\n\n"
        skipped_message += "\n".join(f"- {job_error}" for job_error in skipped_jobs)
        QMessageBox.warning(main_window, "Skipped Jobs", skipped_message)

    # Report final status
    if batch_cancelled:
        QMessageBox.information(
            main_window,
            "Job Processing Stopped",
            "Job queue was cancelled by user. Remaining jobs were not processed.",
        )
    elif batch_succeeded:
        QMessageBox.information(
            main_window,
            "Job Processing Complete",
            "The queue finished with skipped jobs."
            if skipped_jobs
            else "All jobs finished processing.",
        )
    else:
        # Batch failed
        QMessageBox.warning(
            main_window,
            "Job Processing Failed",
            "The job batch finished with errors. Please check the log for details. "
            "Any jobs that failed were not moved to 'completed'.",
        )
    # Clean up the job processor to prevent "zombie listeners" and QThread UAF (H-27)
    job_proc = main_window.job_processor
    if job_proc:
        print("[INFO] Disconnecting JobProcessor signals...")
        for sig_name, slot_name in (
            ("processing_started_signal", "handle_processing_started"),
            ("processing_stopped_signal", "handle_processing_stopped"),
            ("processing_heartbeat_signal", "handle_processing_heartbeat"),
        ):
            sig = getattr(main_window.video_processor, sig_name, None)
            slot = getattr(job_proc, slot_name, None)
            if sig is not None and slot is not None:
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError) as e:
                    print(
                        f"[WARN] Error disconnecting {sig_name} (expected if already disconnected): {e}"
                    )
                except Exception as e:
                    print(f"[ERROR] Unexpected error disconnecting {sig_name}: {e}")

        for own_sig_name in (
            "load_master_assets_signal",
            "load_job_settings_signal",
            "clear_job_settings_signal",
            "stop_processing_signal",
            "job_completed_signal",
            "all_jobs_done_signal",
            "job_failed_signal",
        ):
            own_sig = getattr(job_proc, own_sig_name, None)
            if own_sig is not None and hasattr(own_sig, "disconnect"):
                try:
                    own_sig.disconnect()
                except (RuntimeError, TypeError):
                    pass

        still_running = False
        if hasattr(job_proc, "isRunning") and job_proc.isRunning():
            if hasattr(job_proc, "wait"):
                job_proc.wait(5000)
            still_running = hasattr(job_proc, "isRunning") and job_proc.isRunning()

        if still_running:
            print(
                "[WARN] JobProcessor thread did not finish within 5s; deferring cleanup until finished."
            )
            retiring = getattr(main_window, "_retiring_job_processors", None)
            if retiring is None:
                retiring = []
                main_window._retiring_job_processors = retiring
            retiring.append(job_proc)
            try:
                job_proc.finished.connect(
                    lambda _jp=job_proc: (
                        retiring.remove(_jp) if _jp in retiring else None,
                        _jp.deleteLater() if hasattr(_jp, "deleteLater") else None,
                    )
                )
            except Exception:
                pass
        elif hasattr(job_proc, "deleteLater"):
            try:
                job_proc.deleteLater()
            except Exception:
                pass

        main_window.job_processor = None
        print("[INFO] JobProcessor cleaned up.")

    update_job_manager_buttons(main_window)


# --- Job Processing Thread ---


def process_selected_job(main_window: "MainWindow"):
    """Starts a JobProcessor thread for only the selected jobs."""
    if video_control_actions.block_if_issue_scan_active(
        main_window, "start selected jobs"
    ):
        return

    selected_jobs = get_selected_jobs(main_window)
    if not selected_jobs:
        QMessageBox.warning(
            main_window, "No Job Selected", "Please select one or more jobs to process."
        )
        return

    print(f"[INFO] Processing selected jobs: {selected_jobs}")
    start_job_processor(main_window, jobs_to_process=selected_jobs)


def start_processing_all_jobs(main_window: "MainWindow"):
    """Starts a JobProcessor thread for all jobs in the list."""
    if video_control_actions.block_if_issue_scan_active(
        main_window, "start job processing"
    ):
        return

    print("[INFO] Processing all jobs...")
    start_job_processor(main_window, jobs_to_process=None)  # None means all jobs


def start_job_processor(
    main_window: "MainWindow",
    jobs_to_process: list[str] | None,
    *,
    recovery_state: dict | None = None,
    recovery_snapshot: dict | None = None,
):
    """
    Helper function to create, connect, and start the JobProcessor thread.
    """

    # The Stop Queue button handles cancellation separately.
    if main_window.job_processor and main_window.job_processor.isRunning():
        if jobs_to_process and recovery_state is None:
            try:
                count = main_window.job_processor.append_jobs(jobs_to_process)
            except (OSError, RuntimeError) as exc:
                QMessageBox.warning(main_window, "Could Not Add Jobs", str(exc))
            else:
                if count is None:
                    message = "The queue is preparing or stopping. Try again when it is ready."
                elif count:
                    message = f"Added {count} job(s) to the end of the queue."
                else:
                    message = "The selected jobs are already in this queue."
                QMessageBox.information(main_window, "Job Queue", message)
        return
    from app.processors.video_utils.recovery_session import (
        has_active_recovery,
        recovery_directory,
    )

    directory = recovery_directory()
    if recovery_state is None:
        # Startup recovery can pump GUI events before the recording flags are set.
        try:
            busy = video_control_actions.media_processing_active(main_window) or (
                directory is not None and has_active_recovery(directory)
            )
        except (OSError, RuntimeError) as exc:
            QMessageBox.critical(
                main_window,
                "Job Recovery Error",
                f"Could not check recovery state:\n{exc}",
            )
            return
        if busy:
            QMessageBox.warning(
                main_window,
                "Recovery Task Active",
                "A recording, media batch or recovery task is active. "
                "Wait for it to finish before starting a Job queue.",
            )
            return

    common_widget_actions.forget_cancelled_builds(main_window)
    pending_recovery_snapshot = None
    try:
        # Spill the workspace snapshot to disk for long batches.
        print("[INFO] Saving workspace snapshot before starting job processor...")
        if recovery_state is not None:
            main_window.workspace_snapshot_before_batch = recovery_snapshot
            saved_control = (recovery_snapshot or {}).get("control", {})
            main_window.control["ConfirmRecordingRecoveryToggle"] = bool(
                saved_control.get("ConfirmRecordingRecoveryToggle", True)
            )
            key = "ForceFragmentedRecordingToggle"
            main_window.control[key] = bool(saved_control.get(key))
        else:
            snapshot_dict = (
                _serialize_job_data(main_window, recovery_kv_dir=directory / "kv")
                if directory is not None
                else _serialize_job_data(main_window)
            )
            if directory is not None:
                pending_recovery_snapshot = snapshot_dict
            prev_snapshot = getattr(
                main_window, "workspace_snapshot_before_batch", None
            )
            if isinstance(prev_snapshot, (str, os.PathLike)):
                try:
                    os.unlink(prev_snapshot)
                except OSError:
                    pass
            tmp_snap_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    prefix="vmf_batch_snapshot_",
                    suffix=".json",
                    delete=False,
                    encoding="utf-8",
                ) as tmp_snap:
                    tmp_snap_path = tmp_snap.name
                    json.dump(snapshot_dict, tmp_snap)
                    main_window.workspace_snapshot_before_batch = tmp_snap_path
            except Exception as e:
                if tmp_snap_path:
                    try:
                        os.unlink(tmp_snap_path)
                    except OSError:
                        pass
                print(
                    f"[WARN] Failed to spill workspace snapshot to temp file ({e}); keeping in-memory snapshot."
                )
                main_window.workspace_snapshot_before_batch = snapshot_dict
            else:
                del snapshot_dict
    except Exception as exc:
        traceback.print_exc()
        QMessageBox.critical(
            main_window, "Job Recovery Error", f"Could not save batch workspace:\n{exc}"
        )
        return

    main_window.job_processor = JobProcessor(
        main_window, jobs_to_process=jobs_to_process
    )
    main_window.job_processor.pending_recovery_snapshot = pending_recovery_snapshot
    main_window.job_processor.recovery_state = recovery_state
    main_window.job_processor.recovered_batch = (
        recovery_snapshot["batch"]
        if recovery_state is not None and recovery_snapshot is not None
        else None
    )

    # Connect signals from the worker thread to slots in the main thread
    # Connect signals for new batch-loading process
    main_window.job_processor.load_master_assets_signal.connect(
        lambda assets: load_master_assets(main_window, assets)
    )
    main_window.job_processor.load_job_settings_signal.connect(
        lambda settings: load_job_settings(main_window, settings)
    )
    main_window.job_processor.clear_job_settings_signal.connect(
        lambda: clear_job_settings(main_window)
    )
    main_window.job_processor.stop_processing_signal.connect(
        lambda untoggle: _stop_processing_on_main_thread(main_window, untoggle),
        Qt.QueuedConnection,
    )

    # Connect signals for job completion
    main_window.job_processor.job_completed_signal.connect(
        lambda job_name: refresh_job_list(
            main_window
        )  # The signal sends job_name, refresh_job_list is called
    )
    main_window.job_processor.all_jobs_done_signal.connect(
        lambda: handle_batch_completion(main_window)
    )
    main_window.job_processor.job_failed_signal.connect(
        lambda job_name, error_msg: print(
            f"[ERROR] Job '{job_name}' failed: {error_msg}"
        )
    )

    print("[INFO] Starting job_processor thread...")
    main_window.job_processor.start()
    update_job_manager_buttons(main_window)


def _stop_processing_on_main_thread(
    main_window: "MainWindow", untoggle_record_button: bool = False
):
    """Safely untoggle the record button (if requested) and stop processing on the GUI thread."""
    if untoggle_record_button:
        record_btn = getattr(main_window, "buttonMediaRecord", None)
        if record_btn is not None and record_btn.isChecked():
            print("[WARN] Toggling record button off on main thread due to timeout.")
            main_window.job_manager_initiated_record = True
            try:
                record_btn.setChecked(False)
            finally:
                main_window.job_manager_initiated_record = False
    vp = getattr(main_window, "video_processor", None)
    processor = getattr(main_window, "job_processor", None)
    if vp is not None:
        vp.stop_processing()
        if processor is not None and not getattr(vp, "_finalizing_depth", 0):
            # Startup timeouts can leave nothing active to emit processing_stopped.
            processor.processing_stopped_event.set()


def _appended_job_assets(job: dict) -> MasterData:
    """Load each appended job separately because saved asset IDs may overlap."""
    valid, reason = _validate_job_files_exist(job)
    if not valid:
        raise ValueError(reason)
    required_embeddings = {
        key
        for face in job.get("target_faces_data", {}).values()
        for key in face.get("assigned_merged_embeddings", ())
    }
    return {
        "target_medias_data": [
            media
            for media in job["target_medias_data"]
            if media.get("media_id") == job["selected_media_id"]
        ],
        "embeddings_data": {
            key: value
            for key, value in job.get("embeddings_data", {}).items()
            if key in required_embeddings
        },
    }


class RecordingTeardownTimeout(RuntimeError):
    """A batch cannot advance until the active recording has stopped."""


class JobProcessor(QThread):
    """
    A QThread worker responsible for processing a queue of jobs sequentially.

    Processing Logic:
    1. Analyzes all jobs to find unique assets.
    2. Emits signal to load all assets ONCE.
    3. Loops through jobs, emitting signals to:
       a. Load lightweight settings for a job.
       b. Trigger processing.
       c. Clear lightweight settings.
    """

    # --- Signals for batch processing ---
    # Signal main thread to load all heavy assets for the *entire batch*
    load_master_assets_signal = Signal(dict)
    # Signal main thread to load *only* the settings for the *next job*
    load_job_settings_signal = Signal(dict)
    # Signal main thread to *clear* settings from the *previous job*
    clear_job_settings_signal = Signal()
    # Signal main thread to safely untoggle record button (if bool is True) and stop processing
    stop_processing_signal = Signal(bool)

    # --- Signals for reporting ---
    job_completed_signal = Signal(str)
    all_jobs_done_signal = Signal()
    job_failed_signal = Signal(str, str)

    # --- JobProcessor Timeouts (in seconds) ---
    JOB_START_TIMEOUT = 30  # Max time to wait for the video processor to start
    JOB_HEARTBEAT_WATCHDOG_TIMEOUT = 900  # (15 min - Heartbeat is every 500 frames) Max time between heartbeats before job is considered frozen
    MASTER_ASSETS_LOAD_TIMEOUT = 600  # Max time to load all batch assets (10 minutes)
    JOB_SETTINGS_LOAD_TIMEOUT = (
        360  # Includes up to three minutes for input-face loading.
    )
    JOB_SETTINGS_CLEAR_TIMEOUT = 30  # Max time to clear a single job's settings

    def __init__(
        self,
        main_window: "MainWindow",
        jobs_to_process: list[str] | None = None,
    ):
        """
        Initializes the processor.
        :param main_window: Reference to the main UI.
        :param jobs_to_process: A list of job names to process. If None, processes all jobs.
        """
        super().__init__()
        self.main_window = main_window

        # Use pathlib
        self.jobs_dir = main_window.project_root_path / "jobs"
        self.completed_dir = self.jobs_dir / "completed"

        if jobs_to_process is not None:
            self.jobs = jobs_to_process
        else:
            self.jobs = list_jobs(main_window)

        self.current_job_name = None
        self.batch_succeeded = (
            False  # Flag to track if the batch finished without errors
        )
        self.batch_cancelled = False
        self.skipped_jobs: list[str] = []  # Store jobs that fail pre-flight checks
        self.master_assets_load_error: str | None = None
        self.job_settings_load_error: str | None = None
        self.pending_recovery_snapshot: dict | None = None
        self.job_file_hashes: dict[str, str] = {}
        self._accepting_jobs = False
        self._appended_jobs: list[dict] = []
        self._appended_index = 0

        self.completed_dir.mkdir(parents=True, exist_ok=True)

        # --- Encapsulated Threading Events ---
        self.master_assets_loaded_event = threading.Event()
        self.job_settings_loaded_event = threading.Event()
        self.job_settings_cleared_event = threading.Event()
        self.processing_started_event = threading.Event()
        self.processing_stopped_event = threading.Event()
        self.processing_heartbeat_event = threading.Event()  # For watchdog
        self.cancel_requested_event = threading.Event()
        self.cancel_teardown_complete = threading.Event()
        self.job_settings_clear_error: str | None = None

        # Connect to the video processor's signals.
        # We MUST use DirectConnection:
        # The VideoProcessor lives in the MainThread (A).
        # This JobProcessor lives in the WorkerThread (B).
        # When this thread (B) is blocked waiting on an event (e.g., self.processing_heartbeat_event.wait()),
        # a default QueuedConnection would mean the slot (e.g., self.handle_processing_heartbeat)
        # would wait in Thread B's event queue... which is blocked. Deadlock.
        # DirectConnection forces the slot to run in the *emitter's* thread (MainThread A),
        # which is not blocked and can safely set the event, unblocking this thread (B).

        self.main_window.video_processor.processing_started_signal.connect(
            self.handle_processing_started, Qt.DirectConnection
        )
        self.main_window.video_processor.processing_stopped_signal.connect(
            self.handle_processing_stopped, Qt.DirectConnection
        )
        self.main_window.video_processor.processing_heartbeat_signal.connect(
            self.handle_processing_heartbeat, Qt.DirectConnection
        )

    @Slot()
    def handle_processing_started(self):
        """Slot to receive signal from VideoProcessor when recording starts."""
        print("[INFO] JobProcessor received processing started signal.")
        self.processing_started_event.set()

    @Slot()
    def handle_processing_stopped(self):
        """Slot to receive signal from VideoProcessor when recording/processing stops."""
        print("[INFO] JobProcessor received processing stopped signal.")
        self.processing_stopped_event.set()
        if self.cancel_requested_event.is_set():
            self.cancel_teardown_complete.set()
        if getattr(self.main_window.video_processor, "last_processing_error", None):
            self.processing_started_event.set()  # Also release a failed startup.

    @Slot()
    def handle_processing_heartbeat(self):
        """Slot to receive heartbeat from VideoProcessor. Runs in Main Thread."""
        # This function runs in the Main Thread (due to DirectConnection)
        # and sets the event that the Worker Thread is waiting on.
        self.processing_heartbeat_event.set()

    def request_cancel(self, reason: str = "", *, stop_processing: bool = True):
        """Request batch cancellation and unblock any pending waits."""
        if self.cancel_requested_event.is_set():
            return

        self.batch_cancelled = True
        self.cancel_requested_event.set()
        processor = self.main_window.video_processor
        if not any(
            getattr(processor, attr, False)
            for attr in (
                "processing",
                "recording",
                "is_processing_segments",
                "_finalizing_depth",
            )
        ):
            self.cancel_teardown_complete.set()
            self.processing_stopped_event.set()
        if reason:
            print(f"[INFO] JobProcessor cancellation requested: {reason}")
        else:
            print("[INFO] JobProcessor cancellation requested.")

        # Unblock all wait points so run() can exit quickly.
        self.master_assets_loaded_event.set()
        self.job_settings_loaded_event.set()
        self.job_settings_cleared_event.set()
        self.processing_started_event.set()
        self.processing_heartbeat_event.set()

        # Stop active processing if one is running.
        if stop_processing:
            try:
                processor.stop_processing()
            except Exception as e:
                print(f"[WARN] Error while stopping active processing for cancel: {e}")

    def _read_job_file(
        self, job_name: str, *, expected_sha256: str | None = None
    ) -> dict | None:
        """Reads and parses a job's JSON file."""
        data_filename = self.jobs_dir / f"{job_name}.json"
        if not data_filename.is_file():
            print(f"[ERROR] No valid file found for job: {job_name}.")
            self.job_failed_signal.emit(
                job_name, f"Job file not found: {data_filename}"
            )
            return None
        try:
            payload = data_filename.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError("Job file changed since it was added to the queue.")
            data = json.loads(payload)
            data["job_name_internal"] = job_name  # Add job name for reference
            self.job_file_hashes[job_name] = digest
            return data
        except Exception as e:
            print(f"[ERROR] Failed to read or parse job file {data_filename}: {e}")
            self.job_failed_signal.emit(job_name, f"Failed to load job file: {e}")
            return None

    @synchronized
    def append_jobs(self, names: list[str]) -> int | None:
        from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
        from app.processors.video_utils.recovery_session import recovery_directory

        if not self._accepting_jobs or self.cancel_requested_event.is_set():
            return None
        directory = recovery_directory()
        queue = JobRecoveryQueue.load(directory) if directory is not None else None
        queued = (
            [entry["name"] for entry in queue.data["jobs"]]
            if queue is not None
            else [
                *(job["job_name_internal"] for job in self.job_data_list),
                *(entry["name"] for entry in self._appended_jobs),
            ]
        )
        seen = {os.path.normcase(name) for name in queued}
        additions = []
        for name in names:
            key = os.path.normcase(name)
            if key not in seen:
                seen.add(key)
                additions.append(name)
        if not additions:
            return 0
        entries = JobRecoveryQueue.job_entries(self.jobs_dir, additions)
        if queue is not None:
            queue.append_jobs(entries)
        self._appended_jobs.extend(entries)
        return len(entries)

    @synchronized
    def _set_accepting_jobs(self, accepting: bool) -> None:
        self._accepting_jobs = accepting

    @synchronized
    def _take_appended_job(self) -> dict | None:
        if self.cancel_requested_event.is_set() or self._appended_index == len(
            self._appended_jobs
        ):
            self._accepting_jobs = False
            return None
        entry = self._appended_jobs[self._appended_index]
        self._appended_index += 1
        return entry

    @staticmethod
    def _embedding_signature(embedding_data: dict[str, Any]) -> str:
        """Build a stable signature so equivalent embeddings across jobs are loaded once."""
        embedding_name = embedding_data.get(
            "embedding_name", embedding_data.get("name", "")
        )
        embedding_store = embedding_data.get("embedding_store", {})
        kv_map_ref = embedding_data.get("kv_map")
        kv_path = os.path.normcase(os.path.abspath(kv_map_ref)) if kv_map_ref else None
        payload = {
            "embedding_name": embedding_name,
            "embedding_store": embedding_store,
            "kv_path": kv_path,
        }
        if embedding_data.get("iris_profile"):
            payload["iris_profile"] = embedding_data["iris_profile"]
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _analyze_job_batch(self) -> MasterData:
        """
        (SMART ANALYSIS & VALIDATION) Reads all job JSONs in the batch.
        1. Validates each job's files using the central validation function.
        2. Aggregates a master list of *unique* required assets from *valid* jobs.
        3. Populates self.job_data_list (valid jobs) and self.skipped_jobs (invalid jobs).
        """
        print("[INFO] Performing SMART analysis and VALIDATION of job batch...")
        master_data: MasterData = {
            "target_medias_data": [],
            "embeddings_data": {},
        }
        # Each distinct asset needs its own runtime ID, even if saved IDs overlap.
        media_by_id: dict[str, dict[str, Any]] = {}
        media_versions: dict[tuple[str, str | None], str] = {}
        faces_by_id: dict[str, dict[str, Any]] = {}
        face_versions: dict[tuple[str, str | None], str] = {}
        seen_embed_signature_to_id: dict[str, str] = {}

        def media_signature(entry):
            path = os.path.abspath(entry["media_path"])
            folder = entry.get("folder_key")
            if folder is None:
                folder = os.path.dirname(path)
            if folder and folder != "__drag_and_drop__":
                folder = os.path.normcase(os.path.abspath(folder))
            return os.path.normcase(path), folder

        def reserve_id(original_id, signature, assets):
            if original_id not in assets:
                return original_id
            return uuid.uuid5(
                uuid.NAMESPACE_URL, f"visomaster:asset:{original_id}:{signature}"
            ).hex

        valid_job_data_list = []  # List for jobs that pass validation
        self.skipped_jobs.clear()  # Clear skipped list for this batch

        for job_name in self.jobs:
            data = self._read_job_file(job_name)
            if data is None:
                # _read_job_file already emitted a failure signal, but we also
                # add it to the skipped list for the final report.
                self.skipped_jobs.append(
                    f"{job_name}: Job file could not be read or parsed."
                )
                continue  # Skip to the next job

            # --- 1. Validate the entire job FIRST ---
            # Use the new, centralized validation function
            is_job_valid, skip_reason = _validate_job_files_exist(data)

            if not is_job_valid:
                print(f"[WARN] Skipping job '{job_name}'. Reason: {skip_reason}")
                self.skipped_jobs.append(f"{job_name}: {skip_reason}")
                continue  # Skip this job

            # --- 2. Job is valid, now COLLECT unique assets ---
            # (No need to check os.path.exists here, validation already passed)

            # Collect target media
            job_selected_media_id = data.get("selected_media_id")
            for media in data.get("target_medias_data", []):
                if media.get("media_id") != job_selected_media_id:
                    continue
                signature = media_signature(media)
                media_id = media_versions.get(signature)
                if media_id is None:
                    media_id = reserve_id(job_selected_media_id, signature, media_by_id)
                    media_versions[signature] = media_id
                    media_by_id[media_id] = {**media, "media_id": media_id}
                data["selected_media_id"] = media_id
                data["target_medias_data"] = [media_by_id[media_id]]
                break

            # Get required faces and embeddings for this job
            required_face_ids = set()
            required_embed_ids = set()
            for target_face in data.get("target_faces_data", {}).values():
                required_face_ids.update(target_face.get("assigned_input_faces", []))
                required_embed_ids.update(
                    target_face.get("assigned_merged_embeddings", [])
                )

            # Collect input faces
            all_input_faces_in_job: dict[str, dict[str, str]] = data.get(
                "input_faces_data", {}
            )
            face_aliases = {}
            for face_id in required_face_ids:
                face = all_input_faces_in_job[face_id]
                signature = media_signature(face)
                runtime_id = face_versions.get(signature)
                if runtime_id is None:
                    runtime_id = reserve_id(face_id, signature, faces_by_id)
                    face_versions[signature] = runtime_id
                    faces_by_id[runtime_id] = face
                face_aliases[face_id] = runtime_id
            data["input_faces_data"] = {
                runtime_id: faces_by_id[runtime_id]
                for runtime_id in face_aliases.values()
            }

            # Collect embeddings
            all_embeddings_in_job = data.get("embeddings_data", {})
            embedding_aliases = {}
            for embed_id in required_embed_ids:
                embedding_payload = all_embeddings_in_job.get(embed_id)
                if not embedding_payload:
                    continue

                embed_signature = self._embedding_signature(embedding_payload)
                runtime_id = seen_embed_signature_to_id.get(embed_signature)
                if runtime_id is None:
                    runtime_id = reserve_id(
                        embed_id, embed_signature, master_data["embeddings_data"]
                    )
                    seen_embed_signature_to_id[embed_signature] = runtime_id
                    master_data["embeddings_data"][runtime_id] = embedding_payload
                embedding_aliases[embed_id] = runtime_id
            data["embeddings_data"] = {
                runtime_id: master_data["embeddings_data"][runtime_id]
                for runtime_id in embedding_aliases.values()
            }

            # Point each assignment at its job's version of the asset.
            for target_face in data.get("target_faces_data", {}).values():
                for field, aliases in (
                    ("assigned_input_faces", face_aliases),
                    ("assigned_merged_embeddings", embedding_aliases),
                ):
                    target_face[field] = list(
                        dict.fromkeys(
                            aliases.get(asset_id, asset_id)
                            for asset_id in target_face.get(field, [])
                        )
                    )

            # --- 3. Add valid job to processing list ---
            valid_job_data_list.append(data)

        master_data["target_medias_data"] = list(media_by_id.values())
        print("[INFO] Smart Analysis complete:")
        print(f"  - {len(valid_job_data_list)} jobs are valid and will be processed.")
        print(f"  - {len(self.skipped_jobs)} jobs will be skipped due to errors.")
        print(
            f"  - {len(master_data['target_medias_data'])} unique target media required."
        )
        print(f"  - {len(faces_by_id)} unique input faces required.")
        print(f"  - {len(master_data['embeddings_data'])} unique embeddings required.")

        self.job_data_list = valid_job_data_list  # Store *only* the valid jobs
        return master_data

    def _stop_failed_recording(
        self, job_name: str, error: str, *, untoggle: bool = False
    ) -> None:
        processor = self.main_window.video_processor
        pipeline = getattr(processor, "media_pipeline", None)
        writer = getattr(pipeline, "_recording_writer_thread", None)
        processor.last_processing_error = error
        self.processing_stopped_event.clear()
        self.stop_processing_signal.emit(untoggle)
        self.job_failed_signal.emit(job_name, error)
        if self.cancel_requested_event.is_set():
            return
        stopped = self.processing_stopped_event.wait(timeout=180)
        if self.cancel_requested_event.is_set():
            return
        if stopped and (writer is None or not writer.is_alive()):
            workers = getattr(processor, "worker_pool_manager", None)
            if workers is None or not workers.has_live_workers():
                return
        if os.environ.get("VISOMASTER_WATCHDOG_CHILD") == "1":
            from app.processors.video_utils.recovery_session import (
                RECORDING_TEARDOWN_EXIT_CODE,
            )

            # Teardown did not finish, so leave the journal at its last commit.
            # The watchdog bounds restarts if the same item makes no progress.
            print(
                f"[ERROR] Recording teardown stalled for '{job_name}'; "
                "restarting from the saved batch progress.",
                flush=True,
            )
            os._exit(RECORDING_TEARDOWN_EXIT_CODE)
        raise RecordingTeardownTimeout(
            "Recording threads did not stop; cannot safely start the next job."
        )

    def _trigger_and_wait_for_processing(self, job_name: str) -> bool:
        """
        Triggers the record button and waits for processing to start and stop.
        Uses a heartbeat event to ensure the job has not frozen.
        Returns True on success, False on failure.
        """
        print(f"[INFO] Toggling record button for job '{job_name}'...")
        self.processing_started_event.clear()
        self.processing_stopped_event.clear()

        # Mark that this recording was initiated by the Job Manager
        self.main_window.job_manager_initiated_record = True

        # Check the button safely on the GUI thread (never blindly toggle off an already-checked button)
        QMetaObject.invokeMethod(
            self.main_window.buttonMediaRecord,
            "setChecked",
            Qt.QueuedConnection,
            Q_ARG(bool, True),
        )

        # --- Wait for Processing to Start ---
        if self.cancel_requested_event.is_set():
            print("[INFO] Cancel requested before processing start wait.")
            return False

        # Recovery preparation hashes the workspace and inspects video timestamps
        # before the processing-start signal can be emitted.
        start_timeout = (
            max(self.JOB_START_TIMEOUT, self.JOB_HEARTBEAT_WATCHDOG_TIMEOUT)
            if getattr(self, "recovery_state", None) is not None
            else self.JOB_START_TIMEOUT
        )
        if not self.processing_started_event.wait(timeout=start_timeout):
            if self.cancel_requested_event.is_set():
                print("[INFO] Processing start wait interrupted by cancellation.")
                return False
            error_msg = "Timeout waiting for processing to start signal."
            print(f"[ERROR] {error_msg}")
            self._stop_failed_recording(job_name, error_msg, untoggle=True)
            return False  # Failure

        # --- Wait for Processing to Complete (with Heartbeat Watchdog) ---
        print(
            "[INFO] JobProcessor detected processing started. Waiting for completion with heartbeat..."
        )

        # (NEW) Polling loop logic
        watchdog_timer_start = time.perf_counter()

        while True:
            if self.cancel_requested_event.is_set():
                print("[INFO] Cancellation requested while waiting for job completion.")
                return False

            # Check if the stop signal was set (e.g., job finished)
            # We must check this *before* waiting.
            if self.processing_stopped_event.is_set():
                break  # Exit the while loop (SUCCESS)

            # Wait for a heartbeat, but only for a short time (1 second)
            # This makes the loop responsive to the stop signal.
            try:
                heartbeat_received = self.processing_heartbeat_event.wait(timeout=1.0)
            except Exception as e:
                error_msg = f"Heartbeat wait error: {e}"
                print(f"[ERROR] {error_msg}")
                self._stop_failed_recording(job_name, error_msg)
                return False  # Failure

            # --- Check our 3 conditions ---

            # 1. Did we get a heartbeat?
            if heartbeat_received:
                # Yes. Reset the watchdog and clear the event for the next wait.
                watchdog_timer_start = time.perf_counter()
                self.processing_heartbeat_event.clear()
                continue  # Go to next loop iteration

            # 2. Did the job stop while we were in the 1-second wait?
            if self.processing_stopped_event.is_set():
                break  # Exit the while loop (SUCCESS)

            # 3. No heartbeat AND job not stopped. Check watchdog.
            now = time.perf_counter()
            if (now - watchdog_timer_start) > self.JOB_HEARTBEAT_WATCHDOG_TIMEOUT:
                # Watchdog timed out!
                error_msg = f"Job frozen. No heartbeat received in {self.JOB_HEARTBEAT_WATCHDOG_TIMEOUT} seconds."
                print(f"[ERROR] {error_msg}")
                self._stop_failed_recording(job_name, error_msg)
                return False  # Failure

            # No heartbeat, not stopped, watchdog OK. Loop again.

        # If the while loop exits, it means self.processing_stopped_event was set.
        if self.cancel_requested_event.is_set():
            print("[INFO] Job stop signal received after cancellation request.")
            return False

        if getattr(
            self.main_window.video_processor, "last_recording_incomplete", False
        ):
            return False
        processing_error = getattr(
            self.main_window.video_processor, "last_processing_error", None
        )
        if processing_error:
            self.job_failed_signal.emit(job_name, processing_error)
            return False

        print("[INFO] JobProcessor received stop signal.")
        return True  # Success

    @synchronized
    def _prepare_recovery_queue(self) -> None:
        from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
        from app.processors.video_utils.recovery_session import (
            recovery_directory,
            save_snapshot,
        )

        workspace = getattr(self, "pending_recovery_snapshot", None)
        if workspace is None or self.cancel_requested_event.is_set():
            return
        directory = recovery_directory()
        if directory is None:
            raise RuntimeError("Recovery directory disappeared")
        reference = save_snapshot(
            directory, {**workspace, "batch": {"jobs": self.job_data_list}}
        )
        queue = JobRecoveryQueue.create(
            directory,
            self.jobs_dir,
            [job["job_name_internal"] for job in self.job_data_list],
            reference,
            job_hashes=self.job_file_hashes,
        )
        print(
            "[INFO] Batch recovery queue prepared; "
            "target media integrity is verified when each job starts."
        )
        self.pending_recovery_snapshot = None
        self.recovery_state = queue.data

    @synchronized
    def _finish_recovery_batch(self, *, succeeded: bool) -> None:
        from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
        from app.processors.video_utils.recovery_session import (
            load_session,
            recovery_directory,
        )

        if getattr(self, "recovery_state", None) is None:
            return
        directory = recovery_directory()
        if directory is None:
            raise RuntimeError("Recovery directory disappeared")
        state = load_session(directory)
        if state is None or state.get("kind") != "batch" or state["status"] != "active":
            return
        current = state.get("current_recording") or {}
        if (
            not succeeded
            and (
                current.get("status") == "active"
                or state["completed"]
                or any(job.get("appended") for job in state["jobs"])
            )
            and not self.cancel_requested_event.is_set()
        ):
            print("[INFO] Recovery: interrupted job can be retried on the next launch.")
            return
        JobRecoveryQueue(directory, state).finish(cancelled=not succeeded)

    def run(self):
        try:
            self._run_batch()
        except Exception as exc:
            self.batch_succeeded = False
            print(f"[ERROR] Job batch failed: {exc}")
            traceback.print_exc()
            self.job_failed_signal.emit("Batch", str(exc))
        finally:
            try:
                JobProcessor._set_accepting_jobs(self, False)
                cancelled = self.cancel_requested_event.is_set()
                if cancelled and not self.cancel_teardown_complete.wait(timeout=180):
                    print(
                        "[WARN] Batch cancellation timed out waiting for recording teardown; "
                        "recovery was kept."
                    )
                else:
                    self._finish_recovery_batch(
                        succeeded=self.batch_succeeded and not cancelled
                    )
            except Exception as exc:
                self.batch_succeeded = False
                print(f"[ERROR] Could not finalize batch recovery journal: {exc}")
                traceback.print_exc()
                self.job_failed_signal.emit("Batch Recovery", str(exc))
            self.all_jobs_done_signal.emit()

    def _wait_for_master_assets(self, assets: MasterData) -> bool | None:
        """Return False on a completed load error, None on timeout or cancellation."""
        self.master_assets_load_error = None
        self.master_assets_loaded_event.clear()
        self.load_master_assets_signal.emit(assets)
        loaded = self.master_assets_loaded_event.wait(
            timeout=self.MASTER_ASSETS_LOAD_TIMEOUT
        )
        if self.cancel_requested_event.is_set():
            return None
        error = (
            self.master_assets_load_error
            if loaded
            else "Timeout waiting for master assets to load."
        )
        if error:
            print(f"[ERROR] {error}")
            self.job_failed_signal.emit("Batch Load", error)
            return False if loaded else None
        return True

    def _iter_batch_jobs(self):
        from app.processors.video_utils.recovery_bridge import finish_batch_item

        yield from self.job_data_list

        while (entry := JobProcessor._take_appended_job(self)) is not None:
            name = entry["name"]
            job = self._read_job_file(name, expected_sha256=entry["sha256"])
            try:
                if job is None:
                    raise ValueError("Job file is missing, invalid, or changed.")
                assets = _appended_job_assets(job)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                reason = str(exc)
            else:
                if self.cancel_requested_event.is_set():
                    return
                loaded = JobProcessor._wait_for_master_assets(self, assets)
                if loaded:
                    yield job
                    continue
                if self.cancel_requested_event.is_set():
                    return
                if loaded is None:
                    # The GUI can still be loading this job. Do not start another one.
                    raise RuntimeError(f"Timed out loading appended job '{name}'.")
                reason = self.master_assets_load_error or "Could not load job assets."

            if self.cancel_requested_event.is_set():
                return
            state = getattr(self, "recovery_state", None)
            current = (state or {}).get("current_recording") or {}
            if current.get("job_name") == name:
                raise RuntimeError(f"Could not resume appended job '{name}': {reason}")
            print(f"[WARN] Skipping appended job '{name}': {reason}")
            self.skipped_jobs.append(f"{name}: {reason}")
            if state is not None:
                finish_batch_item(name)

    def _run_batch(self):
        """
        Main thread loop: Performs batch analysis, loads assets, and processes jobs.
        """
        from app.processors.video_utils.job_recovery_queue import archive_completed_job

        print("[INFO] Entering JobProcessor.run()...")
        self.batch_succeeded = False  # Default to False
        self._appended_jobs = []
        self._appended_index = 0

        if not self.jobs:
            print("[INFO] No jobs to process. Exiting run().")
            return

        # --- 1. Analyze all jobs in the batch ---
        if getattr(self, "recovery_state", None) is not None:
            saved = self.recovered_batch
            self.job_file_hashes = {
                job["name"]: job["sha256"] for job in self.recovery_state["jobs"]
            }
            selected = set(self.jobs)
            self._appended_jobs = [
                entry
                for entry in self.recovery_state["jobs"]
                if entry.get("appended") and entry["name"] in selected
            ]
            appended_names = {entry["name"] for entry in self._appended_jobs}
            original_jobs = [name for name in self.jobs if name not in appended_names]
            self.job_data_list = [
                job for job in saved["jobs"] if job["job_name_internal"] in selected
            ]
            if [
                job["job_name_internal"] for job in self.job_data_list
            ] != original_jobs:
                raise RuntimeError("Recovered jobs do not match the saved batch order")
            # Older snapshots kept the canonical assets only in the master list.
            assets = saved.get("master_data")
            if assets is None:
                assets = {
                    "target_medias_data": [
                        entry
                        for job in self.job_data_list
                        for entry in job.get("target_medias_data", ())
                    ],
                    "embeddings_data": {
                        key: value
                        for job in self.job_data_list
                        for key, value in job.get("embeddings_data", {}).items()
                    },
                }
            selected_media = {job["selected_media_id"] for job in self.job_data_list}
            assigned_embeddings = {
                key
                for job in self.job_data_list
                for face in job.get("target_faces_data", {}).values()
                for key in face.get("assigned_merged_embeddings", ())
            }
            media = {
                entry["media_id"]: entry
                for entry in assets["target_medias_data"]
                if entry["media_id"] in selected_media
            }
            master_data = {
                "target_medias_data": list(media.values()),
                "embeddings_data": {
                    key: value
                    for key, value in assets["embeddings_data"].items()
                    if key in assigned_embeddings
                },
            }
        else:
            master_data = self._analyze_job_batch()

        # Check if any valid jobs remain after analysis
        if not self.job_data_list and not self._appended_jobs:
            print(
                "[WARN] No valid jobs found in batch after analysis. Skipping processing."
            )
            self.batch_succeeded = True  # No processing failed
            return

        if getattr(self, "pending_recovery_snapshot", None) is not None:
            self._prepare_recovery_queue()
        if self.cancel_requested_event.is_set():
            return

        if self.job_data_list and not JobProcessor._wait_for_master_assets(
            self, master_data
        ):
            return
        JobProcessor._set_accepting_jobs(self, True)

        # --- 3. Process each job with lightweight loading ---
        for job_data in JobProcessor._iter_batch_jobs(self):
            if self.cancel_requested_event.is_set():
                print("[INFO] Batch cancellation detected before starting next job.")
                break

            job_name = job_data.get("job_name_internal", "Unknown")
            self.current_job_name = job_name
            print(f"[INFO] Beginning processing on job: {job_name}")

            # --- 3a. Load lightweight settings for this job ---
            print(f"[INFO] Emitting load job settings signal for '{job_name}'")
            self.job_settings_load_error = None
            self.job_settings_loaded_event.clear()  # Use instance event
            self.load_job_settings_signal.emit(job_data)

            if not self.job_settings_loaded_event.wait(
                timeout=self.JOB_SETTINGS_LOAD_TIMEOUT
            ):  # Use instance event
                if self.cancel_requested_event.is_set():
                    print(
                        f"[INFO] Batch cancelled while waiting settings load for '{job_name}'."
                    )
                    break
                self.job_settings_load_error = "Timed out loading job settings."

            if self.cancel_requested_event.is_set():
                break
            # --- 3b. Trigger video processing and wait ---
            succeeded = incomplete = False
            item_error = self.job_settings_load_error
            if not item_error:
                processor = self.main_window.video_processor
                processor.last_recording_incomplete = False
                processor.last_processing_error = None
                try:
                    succeeded = self._trigger_and_wait_for_processing(job_name)
                except RecordingTeardownTimeout:
                    raise
                except Exception as exc:
                    processor.last_processing_error = str(exc)
                    self._stop_failed_recording(
                        job_name, processor.last_processing_error
                    )
                incomplete = processor.last_recording_incomplete
                item_error = processor.last_processing_error
            if self.cancel_requested_event.is_set():
                print(f"[INFO] Batch cancelled during processing of job '{job_name}'.")
                break
            if getattr(self, "recovery_state", None) is not None:
                from app.processors.video_utils.recovery_bridge import finish_batch_item

                succeeded = finish_batch_item(job_name)
            if incomplete:
                print(
                    f"[WARN] Job '{job_name}' stopped after a video input error. Continuing the batch."
                )
                self.skipped_jobs.append(f"{job_name}: incomplete video")
            elif not succeeded:
                error = item_error or "Video processing failed."
                print(f"[ERROR] Job '{job_name}': {error} Continuing the batch.")
                self.skipped_jobs.append(f"{job_name}: {error}")
            else:
                print(f"[INFO] Processing finished for job: {self.current_job_name}")

                # --- 3c. Move job file to 'completed' ---
                job_path = self.jobs_dir / f"{job_name}.json"
                try:
                    if archive_completed_job(
                        job_path,
                        self.completed_dir / job_path.name,
                        self.job_file_hashes[job_name],
                    ):
                        print(f"[INFO] Moved job '{job_name}' to completed folder.")
                        self.job_completed_signal.emit(job_name)
                except OSError as e:
                    error_msg = f"Failed to move job {job_name} to completed: {e}"
                    print(f"[ERROR] {error_msg}")
                    self.skipped_jobs.append(f"{job_name}: {error_msg}")

            # --- 3d. Clear lightweight settings ---
            print(f"[INFO] Emitting clear job settings signal for '{job_name}'")
            self.job_settings_clear_error = None
            self.job_settings_cleared_event.clear()  # Use instance event
            self.clear_job_settings_signal.emit()
            if not self.job_settings_cleared_event.wait(
                timeout=self.JOB_SETTINGS_CLEAR_TIMEOUT
            ):  # Use instance event
                if self.cancel_requested_event.is_set():
                    print(
                        f"[INFO] Batch cancelled while waiting settings clear for '{job_name}'."
                    )
                    break
                error_msg = f"Timeout waiting for job settings '{job_name}' to clear."
                print(f"[ERROR] {error_msg}")
                self.skipped_jobs.append(f"{job_name}: {error_msg}")
                continue

            if self.cancel_requested_event.is_set():
                break
            if self.job_settings_clear_error:
                self.skipped_jobs.append(f"{job_name}: {self.job_settings_clear_error}")

            print(f"[INFO] Job '{job_name}' fully completed. Moving to next.")
            self.msleep(1000)  # Small delay between jobs
        else:
            # This 'else' block executes ONLY if the 'for' loop
            # completes without a 'break' statement.
            if not self.cancel_requested_event.is_set():
                print("[INFO] JobProcessor loop completed without errors.")
                self.batch_succeeded = True

        # --- 4. Finished ---
        print("[INFO] Finished processing all jobs loop.")
