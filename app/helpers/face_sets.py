"""Face Sets: a named, portable group of input face photos.

A Face Set is one self-contained folder:

    <store>/<set folder>/
        faceset.json      small manifest, see ``_manifest``
        photo_001.jpg     untouched copies of the photos

The manifest only holds plain file names, so the folder can be moved, renamed or
copied to another installation. There is no index file: a store is simply the list
of its subfolders that contain a manifest.

This module is free of Qt. The last section answers, for a target face, which loaded
Face Set it currently uses; it only reads attributes and is safe on worker threads.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from app.helpers.miscellaneous import is_image_file

FORMAT_VERSION = 1
MANIFEST_NAME = "faceset.json"
MERGE_METHODS = ("Mean", "Median")
MAX_NAME_LENGTH = 100
# Leaves room for the store path and the photo names under Windows' 260 characters.
MAX_FOLDER_NAME_LENGTH = 60

_WINDOWS_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"{device}{n}" for device in ("COM", "LPT") for n in range(1, 10)]
)


class FaceSetError(Exception):
    """A Face Set problem whose message can be shown to the user as is."""


@dataclass(frozen=True)
class FaceSet:
    path: Path
    name: str
    merge_method: str
    files: tuple[str, ...]  # Photo file names, in order

    @property
    def photo_paths(self) -> tuple[str, ...]:
        return tuple(str(self.path / file) for file in self.files)

    @property
    def cover_path(self) -> str:
        """The photo that represents the set in the tab."""
        return str(self.path / self.files[0])


@dataclass(frozen=True)
class BrokenFaceSet:
    """A subfolder with a manifest that cannot be used, kept visible with its reason."""

    path: Path
    error: str


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
def clean_name(name: str) -> str:
    """Return the display name, or raise FaceSetError when nothing usable is left."""
    text = unicodedata.normalize("NFC", str(name))
    text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)
    text = " ".join(text.split())
    if not text:
        raise FaceSetError("The Face Set name cannot be empty.")
    if len(text) > MAX_NAME_LENGTH:
        raise FaceSetError(
            f"The Face Set name is too long ({len(text)} characters, "
            f"{MAX_NAME_LENGTH} at most)."
        )
    return text


def folder_name_for(name: str) -> str:
    """Turn a display name into a folder name that is valid on every system."""
    folder = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean_name(name))
    folder = folder[:MAX_FOLDER_NAME_LENGTH].strip(" .")
    if not folder.strip("_"):
        folder = "face_set"
    if folder.split(".")[0].strip().upper() in _WINDOWS_RESERVED_NAMES:
        folder = f"_{folder}"
    return folder


def _name_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def is_name_in(
    entries: Iterable[FaceSet | BrokenFaceSet], name: str, *, ignore: Path | None = None
) -> bool:
    """Look for a name in sets that are already listed, without reading the disk."""
    wanted = _name_key(clean_name(name))
    return any(
        isinstance(entry, FaceSet)
        and _name_key(entry.name) == wanted
        and (ignore is None or path_key(entry.path) != path_key(ignore))
        for entry in entries
    )


def is_name_used(store: Path, name: str, *, ignore: Path | None = None) -> bool:
    return is_name_in(list_face_sets(store), name, ignore=ignore)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def path_key(path: Any) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _is_plain_file_name(value: Any) -> bool:
    """Refuse anything that could point outside the set folder."""
    return (
        isinstance(value, str)
        and value not in ("", ".", "..")
        and not re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
    )


def read_face_set(folder: Path | str) -> FaceSet:
    """Read and check a manifest. Photos may be missing; see ``missing_photos``."""
    folder = Path(folder)
    manifest = folder / MANIFEST_NAME
    try:
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise FaceSetError(f"{MANIFEST_NAME} is missing in {folder}") from None
    except (OSError, ValueError) as exc:
        raise FaceSetError(f"{MANIFEST_NAME} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise FaceSetError(f"{MANIFEST_NAME} does not describe a Face Set.")

    version = data.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise FaceSetError(f"{MANIFEST_NAME} has no valid format version.")
    if version > FORMAT_VERSION:
        raise FaceSetError(
            f"This Face Set was saved by a newer version (format {version})."
        )
    method = data.get("merge_method")
    if method not in MERGE_METHODS:
        raise FaceSetError(f"Unknown merge method: {method!r}")

    entries = data.get("photos")
    files: dict[str, str] = {}
    for file in entries if isinstance(entries, list) else ():
        if not _is_plain_file_name(file) or not is_image_file(file):
            raise FaceSetError(f"Invalid photo entry: {file!r}")
        files.setdefault(file.casefold(), file)
    if not files:
        raise FaceSetError("This Face Set contains no photo.")

    try:
        name = clean_name(data.get("name") or folder.name)
    except FaceSetError:
        name = folder.name
    return FaceSet(
        path=folder,
        name=name,
        merge_method=method,
        files=tuple(files.values()),
    )


def missing_photos(face_set: FaceSet) -> list[str]:
    return [file for file in face_set.files if not (face_set.path / file).is_file()]


def list_face_sets(store: Path | str) -> list[FaceSet | BrokenFaceSet]:
    """List a store by name. A folder without a manifest is not a Face Set."""
    result: list[FaceSet | BrokenFaceSet] = []
    try:
        with os.scandir(store) as entries:
            folders = [
                Path(entry.path)
                for entry in entries
                if not entry.name.startswith(".") and entry.is_dir()
            ]
    except OSError:
        return result
    for folder in folders:
        if not (folder / MANIFEST_NAME).is_file():
            continue
        try:
            result.append(read_face_set(folder))
        except FaceSetError as exc:
            result.append(BrokenFaceSet(folder, str(exc)))
    return sorted(
        result,
        key=lambda s: (
            _name_key(s.name if isinstance(s, FaceSet) else s.path.name),
            s.path.name,
        ),
    )


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def file_sha256(path: Path | str) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


_sha256 = file_sha256


def _manifest(face_set: FaceSet) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "name": face_set.name,
        "merge_method": face_set.merge_method,
        "photos": list(face_set.files),
    }


def _replace_file(target: Path, write) -> None:
    """Write next to the target, then swap: a crash never leaves half a file."""
    handle, temporary = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            write(file)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_manifest(face_set: FaceSet) -> None:
    text = json.dumps(_manifest(face_set), indent=2, ensure_ascii=False)
    _replace_file(
        face_set.path / MANIFEST_NAME, lambda file: file.write(text.encode("utf-8"))
    )


def _copy_photos(
    folder: Path,
    sources: Sequence[str],
    *,
    known: Sequence[str] = (),
    first_number: int = 1,
    created: list[Path],
) -> tuple[list[str], int]:
    """Copy photos; return the file name of each source and the duplicate count.

    A photo already in the set, byte for byte, is not copied twice: it would only
    count twice in the merge.
    """
    by_digest = {
        file_sha256(folder / file): file for file in known if (folder / file).is_file()
    }
    result: list[str] = []
    duplicates = 0
    number = first_number
    for source in sources:
        path = Path(source)
        if not path.is_file():
            raise FaceSetError(f"Photo not found: {path}")
        if not is_image_file(path.name):
            raise FaceSetError(f"Not a supported image: {path}")
        digest = file_sha256(path)
        if digest in by_digest:
            duplicates += 1
        else:
            suffix = path.suffix.lower()
            while (target := folder / f"photo_{number:03d}{suffix}").exists():
                number += 1  # Never write over a file that is already there
            number += 1
            created.append(target)
            shutil.copyfile(path, target)
            by_digest[digest] = target.name
        result.append(by_digest[digest])
    return result, duplicates


def _check_method(merge_method: str) -> None:
    if merge_method not in MERGE_METHODS:
        raise FaceSetError(f"Unknown merge method: {merge_method!r}")


def _free_folder(store: Path, name: str) -> Path:
    base = folder_name_for(name)
    candidate = store / base
    number = 2
    while candidate.exists():
        candidate = store / f"{base} ({number})"
        number += 1
    return candidate


def create_face_set(
    store: Path | str,
    name: str,
    merge_method: str,
    sources: Sequence[str],
) -> tuple[FaceSet, int]:
    """Copy the photos ``sources`` to a new set.

    Return it with the number of duplicate photos skipped.
    """
    store = Path(store)
    name = clean_name(name)
    _check_method(merge_method)
    if not sources:
        raise FaceSetError("Select at least one input face.")
    if is_name_used(store, name):
        raise FaceSetError(f'A Face Set named "{name}" already exists.')

    temporary = store / f".faceset-{uuid.uuid4().hex}"
    try:
        store.mkdir(parents=True, exist_ok=True)
        temporary.mkdir()
        copied, duplicates = _copy_photos(temporary, sources, created=[])
        face_set = FaceSet(
            path=temporary,
            name=name,
            merge_method=merge_method,
            files=tuple(dict.fromkeys(copied)),
        )
        _write_manifest(face_set)
        folder = _free_folder(store, name)
        os.rename(temporary, folder)
    except OSError as exc:
        shutil.rmtree(temporary, ignore_errors=True)
        raise FaceSetError(f"The Face Set could not be saved: {exc}") from exc
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return replace(face_set, path=folder), duplicates


def update_face_set(
    face_set: FaceSet,
    *,
    name: str,
    merge_method: str,
    files: Sequence[str],
    added: Sequence[str] = (),
) -> tuple[FaceSet, list[Path], int]:
    """Change a set in place; its folder keeps its name so that saved paths stay valid.

    ``files`` lists the photos to keep, in order, and ``added`` the paths of photos to
    copy. Files that left the set are not deleted here: they are returned so that the
    caller sends them to the recycle bin.
    """
    name = clean_name(name)
    _check_method(merge_method)
    kept = [file for file in dict.fromkeys(files) if file in face_set.files]
    if not kept and not added:
        raise FaceSetError("A Face Set needs at least one photo.")
    if is_name_used(face_set.path.parent, name, ignore=face_set.path):
        raise FaceSetError(f'A Face Set named "{name}" already exists.')

    created: list[Path] = []
    try:
        copied, duplicates = _copy_photos(
            face_set.path,
            added,
            known=kept,
            first_number=_next_photo_number(face_set.path),
            created=created,
        )
        updated = FaceSet(
            path=face_set.path,
            name=name,
            merge_method=merge_method,
            files=tuple(dict.fromkeys([*kept, *copied])),
        )
        _write_manifest(updated)
    except BaseException as exc:
        for path in created:
            path.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise FaceSetError(f"The Face Set could not be saved: {exc}") from exc
        raise
    removed = [
        face_set.path / file
        for file in face_set.files
        if file not in updated.files and (face_set.path / file).is_file()
    ]
    return updated, removed, duplicates


def _next_photo_number(folder: Path) -> int:
    numbers = [
        int(match.group(1))
        for entry in os.listdir(folder)
        # Windows ignores the case: PHOTO_001.jpg is photo_001.jpg.
        if (match := re.match(r"photo_(\d+)\.", entry, re.IGNORECASE))
    ]
    return max(numbers, default=0) + 1


# ---------------------------------------------------------------------------
# Face Sets in use
# ---------------------------------------------------------------------------
# ``main_window.loaded_face_sets`` maps the folder of each loaded set to its FaceSet.
# Which set a target face uses is never stored: it is deduced from the photos selected
# for that face. Any way of changing the selection therefore stays correct.
def active_face_set(
    main_window: Any, target_face: Any, with_embeddings: bool = False
) -> FaceSet | None:
    """Return the set whose loaded photos are exactly the ones selected for the face.

    With embeddings added to the set, it is only returned if ``with_embeddings``.
    """
    loaded = getattr(main_window, "loaded_face_sets", None)
    if not isinstance(loaded, dict) or not loaded:
        return None
    assigned = getattr(target_face, "assigned_input_faces", None)
    if not assigned:
        return None
    if not with_embeddings and getattr(target_face, "assigned_merged_embeddings", None):
        return None
    input_faces = getattr(main_window, "input_faces", None) or {}
    selected: set[str] = set()
    for face_id in list(assigned):
        media_path = getattr(input_faces.get(face_id), "media_path", None)
        if not media_path:
            return None
        selected.add(path_key(media_path))
    if len(selected) != len(assigned):
        return None  # The same photo twice weighs more than in the set
    folders = {os.path.dirname(path) for path in selected}
    if len(folders) != 1:
        return None
    face_set = loaded.get(folders.pop())
    if face_set is None:
        return None
    if selected != set(_loaded_photos(main_window, face_set)):
        return None
    return face_set


def _loaded_photos(main_window: Any, face_set: FaceSet) -> dict[str, Any]:
    """Return {path key: input face} for the photos of the set that are loaded."""
    members = {path_key(path) for path in face_set.photo_paths}
    names = {file.casefold() for file in face_set.files}
    result: dict[str, Any] = {}
    for face in list((getattr(main_window, "input_faces", None) or {}).values()):
        media_path = str(getattr(face, "media_path", None) or "")
        if os.path.basename(media_path).casefold() not in names:
            continue
        key = path_key(media_path)
        if key in members:
            result.setdefault(key, face)
    return result


def loaded_photos(main_window: Any, face_set: FaceSet) -> dict[str, Any]:
    """Return {photo file: input face} in the order of the set."""
    found = _loaded_photos(main_window, face_set)
    return {
        file: found[key]
        for file, path in zip(face_set.files, face_set.photo_paths)
        if (key := path_key(path)) in found
    }


def serialize_loaded(main_window: Any) -> list[dict[str, Any]]:
    """Describe the sets with loaded photos, for a workspace or a job."""
    loaded = getattr(main_window, "loaded_face_sets", None)
    return [
        {
            "path": str(face_set.path),
            "name": face_set.name,
            "merge_method": face_set.merge_method,
            "photos": list(face_set.files),
        }
        for face_set in (loaded.values() if isinstance(loaded, dict) else ())
        if _loaded_photos(main_window, face_set)
    ]


def deserialize_loaded(entries: Any) -> dict[str, FaceSet]:
    """Rebuild ``loaded_face_sets``; unusable entries are ignored with a message.

    The saved description is used, not the manifest: a job renders as it was saved
    even if the set was edited since.
    """
    result: dict[str, FaceSet] = {}
    for entry in entries if isinstance(entries, list) else ():
        try:
            path, photos = entry["path"], entry["photos"]
            if not (isinstance(path, str) and path and isinstance(photos, list)):
                raise ValueError("invalid path or photos")
            files = [file for file in photos if _is_plain_file_name(file)]
            if not files or entry["merge_method"] not in MERGE_METHODS:
                raise ValueError("incomplete entry")
            face_set = FaceSet(
                path=Path(path),
                name=str(entry.get("name") or Path(path).name),
                merge_method=entry["merge_method"],
                files=tuple(files),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            print(f"[WARN] Ignoring an invalid saved Face Set: {exc}")
            continue
        result[path_key(face_set.path)] = face_set
    return result
