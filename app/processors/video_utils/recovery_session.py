"""Durable state shared by a supervised application and its watchdog."""

import json
import os
from pathlib import Path
import threading
import uuid
from functools import wraps
import sys
import traceback

from app.processors.video_utils.recording_checkpoint import (
    CheckpointError,
    RecoveryDependencyUnavailable,
    _file_hash,
    _file_stamp,
    _resolve_path,
    _source_identity,
    _verify_source_identity,
    _write_json_atomic,
)


MANIFEST = "session.json"
BATCH_VERSION = 2
KEEP_RECOVERY_FILES = ".keep-recovery-files"
_lock = threading.RLock()
CUDA_FATAL_EXIT_CODE = 86
RECOVERY_DEFERRED_EXIT_CODE = 87
RECORDING_TEARDOWN_EXIT_CODE = 88
MEDIA_RETRY_EXIT_CODE = 89
MANUAL_RECOVERY_ENV = "VISOMASTER_MANUAL_RECOVERY"


# Media batches select the source from the queue. Jobs also pin the UI selection.
RECORDING_SETTINGS = (
    "selected_target_face_id",
    "target_faces_data",
    "control",
    "markers",
    "job_marker_pairs",
    "dropped_frames",
    "swap_faces_enabled",
    "edit_faces_enabled",
)
JOB_RECORDING_SETTINGS = ("selected_media_id", *RECORDING_SETTINGS)


def synchronized(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        with _lock:
            return function(*args, **kwargs)

    return wrapper


def recovery_directory() -> Path | None:
    value = os.environ.get("VISOMASTER_RECOVERY_DIR")
    return Path(value).resolve() if value else None


@synchronized
def load_session(directory: Path) -> dict | None:
    path = Path(directory) / MANIFEST
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"Cannot read recovery session {path}: {exc}") from exc
    if (
        not isinstance(data, dict)
        or data.get("version") != (BATCH_VERSION if data.get("kind") == "batch" else 1)
        or data.get("status") not in ("active", "completed", "cancelled")
    ):
        raise CheckpointError(f"Invalid recovery session: {path}")
    return data


@synchronized
def save_session(directory: Path, data: dict) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(directory / MANIFEST, data)


def has_active_recovery(directory: Path) -> bool:
    data = load_session(directory)
    return data is not None and data["status"] == "active"


def exit_on_cuda_error(error: Exception) -> None:
    message = str(error).lower()
    # Configuration, allocation and provider setup failures can affect just one
    # job. Restart only for errors that indicate a poisoned CUDA context.
    fatal = any(
        signature in message
        for signature in (
            "illegal memory access",
            "illegal address",
            "illegal instruction",
            "device-side assert",
            "unspecified launch failure",
            "launch timed out",
            "context is destroyed",
            "context has been destroyed",
            "cuda failure 700",
            "cuda failure 710",
            "cuda failure 715",
            "cuda failure 719",
        )
    )
    if not fatal or os.environ.get("VISOMASTER_WATCHDOG_CHILD") != "1":
        return
    directory = recovery_directory()
    try:
        session = load_session(directory) if directory is not None else None
    except CheckpointError as exc:
        print(f"[WARN] Recording recovery state is unavailable: {exc}", flush=True)
        return
    if (
        session
        and session["status"] == "active"
        and (
            session.get("kind") != "batch"
            or session.get("current_recording")
            or session.get("queue_type") == "media"
        )
    ):
        print(f"[FATAL] Recoverable task hit a CUDA error: {error}", flush=True)
        traceback.print_exception(type(error), error, error.__traceback__)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(CUDA_FATAL_EXIT_CODE)


def _snapshot_dependencies(snapshot: dict, *, media_batch_source: str | None = None):
    dependencies: set[str] = set()
    selected_media = None
    if "batch" in snapshot:
        return dependencies, selected_media

    selected_media_id = snapshot.get("selected_media_id")
    # Media batches open queue entries directly. The UI selection is optional.
    if selected_media_id is not None and "media_batch" not in snapshot:
        for media in snapshot.get("target_medias_data", []):
            if media.get("media_id") == selected_media_id:
                path = media["media_path"]
                if media_batch_source is None or _resolve_path(path) == Path(
                    media_batch_source
                ):
                    selected_media = path
                    dependencies.add(selected_media)
                break
    media_batch = snapshot.get("media_batch", {})
    dependencies.update(
        path
        for face in media_batch.get("aged_faces", {}).values()
        if (path := face.get("kv_map"))
    )
    faces = snapshot.get("target_faces_data", {}).values()
    for section, assignment, path_key in (
        ("input_faces_data", "assigned_input_faces", "media_path"),
        ("embeddings_data", "assigned_merged_embeddings", "kv_map"),
    ):
        assets = snapshot.get(section, {})
        selected = media_batch.get(assignment, ())
        assigned = {asset for face in faces for asset in face.get(assignment, ())}
        assigned.update(selected)
        dependencies.update(
            path for asset in assigned if (path := assets.get(asset, {}).get(path_key))
        )
    return dependencies, selected_media


def save_snapshot(directory: Path, snapshot: dict) -> dict:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    try:
        dependencies, selected_media = _snapshot_dependencies(snapshot)
        for value in sorted(dependencies):
            path = _resolve_path(value, strict=True)
            if not path.is_file():
                raise CheckpointError(f"Recovery dependency is not a file: {path}")
            if value == selected_media:
                files.append({"saved_path": value, **_source_identity(path)})
                continue
            stamp = _file_stamp(path)
            digest = _file_hash(path)
            if stamp != _file_stamp(path):
                raise CheckpointError(
                    f"Recovery dependency changed during validation: {path}"
                )
            files.append({"saved_path": value, "path": str(path), "sha256": digest})
        path = directory / f"snapshot-{uuid.uuid4().hex}.json"
        _write_json_atomic(path, snapshot)
        return {
            "path": str(path),
            "sha256": _file_hash(path),
            "dependencies": files,
        }
    except (OSError, KeyError, TypeError) as exc:
        raise CheckpointError(f"Cannot save recovery snapshot: {exc}") from exc


def load_snapshot(
    directory: Path | None, reference: dict, *, media_batch_source: str | None = None
) -> dict:
    if directory is None:
        raise CheckpointError("Recovery directory is not configured")
    directory = Path(directory).resolve(strict=True)
    try:
        path = Path(reference["path"]).resolve(strict=True)
        if (
            not path.is_relative_to(directory)
            or _file_hash(path) != reference["sha256"]
        ):
            raise CheckpointError(
                "Recovery snapshot changed or is outside its directory"
            )
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise CheckpointError("Recovery snapshot is invalid")
        if "batch" in data:
            return data
        dependencies, _ = _snapshot_dependencies(
            data, media_batch_source=media_batch_source
        )
        saved_paths = {
            item["saved_path"]: item
            for item in reference["dependencies"]
            if "saved_path" in item
        }
        legacy_paths = {
            Path(item["path"]): item
            for item in reference["dependencies"]
            if "saved_path" not in item
        }
        for saved_path in sorted(dependencies):
            try:
                dependency = _resolve_path(saved_path, strict=True)
                item = saved_paths.get(saved_path) or legacy_paths.get(dependency)
                if item is None or dependency != Path(item["path"]):
                    raise CheckpointError(f"Recovery dependency changed: {saved_path}")
                if "sample_sha256" in item:
                    _verify_source_identity(item)
                elif _file_hash(dependency) != item["sha256"]:
                    raise CheckpointError(f"Recovery dependency changed: {dependency}")
            except OSError as exc:
                raise RecoveryDependencyUnavailable(
                    f"Cannot read recovery dependency {saved_path}: {exc}"
                ) from exc
        return data
    except CheckpointError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CheckpointError(f"Cannot load recovery snapshot: {exc}") from exc
