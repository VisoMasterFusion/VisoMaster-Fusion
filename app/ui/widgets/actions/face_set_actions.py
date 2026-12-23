"""Face Set commands: save, load, edit and delete groups of input face photos.

Loading a set puts its photos in the Input Faces list and selects them, exactly as if
they had been picked by hand: swapping, workspaces and jobs need no special case.
Files are read and written on background threads. See ``app.helpers.face_sets``.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6 import QtCore, QtWidgets
from send2trash import send2trash
from shiboken6 import isValid

from app.helpers import face_sets
from app.ui.widgets.actions import common_actions as common_widget_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow
    from app.ui.widgets.face_set_widgets import FaceSetDialog

DEFAULT_FOLDER_NAME = "face_sets"


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------
class _BackgroundTask(QtCore.QObject):
    """Run a function on a plain thread and deliver its result on the GUI thread."""

    _finished = QtCore.Signal(object, object)

    def __init__(self, main_window, work, on_done, on_error, *, writes: bool):
        super().__init__()
        self._main_window = main_window
        self._work = work
        self._on_done = on_done
        self._on_error = on_error
        self._finished.connect(
            self._deliver, QtCore.Qt.ConnectionType.QueuedConnection
        )
        # Quitting the application waits for a write, not for a read.
        self._thread = threading.Thread(
            target=self._run, name="face-set-task", daemon=not writes
        )

    def start(self) -> None:
        _running_tasks.add(self)
        self._thread.start()

    def _run(self) -> None:
        result, error = None, None
        try:
            result = self._work()
        except Exception as exc:
            error = exc
        try:
            self._finished.emit(result, error)
        except RuntimeError:  # The application is already gone
            pass

    @QtCore.Slot(object, object)
    def _deliver(self, result: Any, error: Exception | None) -> None:
        _running_tasks.discard(self)
        if getattr(self._main_window, "_closing", False):
            return
        if error is None:
            self._on_done(result)
        elif self._on_error is not None:
            self._on_error(error)
        else:
            _show_error(self._main_window, "Face Set", error)


_running_tasks: set[_BackgroundTask] = set()


def run_in_background(
    main_window: "MainWindow",
    work: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[Exception], None] | None = None,
    *,
    writes: bool = False,
) -> None:
    _BackgroundTask(main_window, work, on_done, on_error, writes=writes).start()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _toast(main_window, title: str, message: str, style_type="information") -> None:
    common_widget_actions.create_and_show_toast_message(
        main_window, title, message, style_type=style_type
    )


def _show_error(main_window, title: str, error: Exception | str) -> None:
    if not isinstance(error, (str, face_sets.FaceSetError)):
        error = f"Unexpected error: {error}"
    print(f"[ERROR] {title}: {error}")
    common_widget_actions.create_and_show_messagebox(
        main_window, title, str(error), main_window
    )


def _confirm(main_window, title: str, message: str) -> bool:
    answer = QtWidgets.QMessageBox.question(
        main_window,
        title,
        message,
        QtWidgets.QMessageBox.StandardButton.Yes
        | QtWidgets.QMessageBox.StandardButton.No,
        QtWidgets.QMessageBox.StandardButton.No,
    )
    return answer == QtWidgets.QMessageBox.StandardButton.Yes


def _is_blocked(main_window, action_name: str) -> bool:
    from app.ui.widgets.actions import video_control_actions

    return video_control_actions.block_if_issue_scan_active(main_window, action_name)


def _panel(main_window):
    from app.ui.widgets.face_set_widgets import FaceSetPanel

    panel = getattr(main_window, "faceSetPanel", None)
    return panel if isinstance(panel, FaceSetPanel) and isValid(panel) else None


def _current_target(main_window):
    target = getattr(main_window, "cur_selected_target_face_button", None)
    if isinstance(target, QtCore.QObject) and not isValid(target):
        return None
    return target


# ---------------------------------------------------------------------------
# Tab
# ---------------------------------------------------------------------------
def setup_face_set_tab(main_window: "MainWindow") -> None:
    """Add the FaceSet tab after the embedding tabs. It cannot be closed."""
    from app.ui.widgets.face_set_widgets import FaceSetPanel

    tabs: QtWidgets.QTabWidget = main_window.embeddingTabs
    panel = FaceSetPanel(main_window, tabs)
    main_window.faceSetPanel = panel
    index = tabs.addTab(panel, "FaceSet")
    tabs.setTabToolTip(index, "Saved groups of input face photos")
    for side in (
        QtWidgets.QTabBar.ButtonPosition.LeftSide,
        QtWidgets.QTabBar.ButtonPosition.RightSide,
    ):
        button = tabs.tabBar().tabButton(index, side)
        tabs.tabBar().setTabButton(index, side, None)
        if button is not None:
            button.deleteLater()


def is_face_set_tab_active(main_window: "MainWindow") -> bool:
    panel = _panel(main_window)
    return panel is not None and main_window.embeddingTabs.currentWidget() is panel


def on_embeddings_area_tab_changed(main_window: "MainWindow") -> None:
    """The search box above the tabs searches the displayed tab."""
    panel = _panel(main_window)
    if panel is None:
        return
    active = is_face_set_tab_active(main_window)
    search_box = getattr(main_window, "inputEmbeddingsSearchBox", None)
    if search_box is not None:
        search_box.setPlaceholderText(
            "Search Face Sets" if active else "Search Embeddings"
        )
        if active:
            with QtCore.QSignalBlocker(search_box):
                search_box.clear()
    if active:
        panel.filter("")


def filter_if_active(main_window: "MainWindow") -> bool:
    """Apply the search text to the Face Sets when their tab is displayed."""
    if not is_face_set_tab_active(main_window):
        return False
    panel = _panel(main_window)
    if panel is not None:
        panel.filter(main_window.inputEmbeddingsSearchBox.text())
    return True


def sync_active_face_set(main_window: "MainWindow") -> None:
    """Highlight the set used by the selected target face."""
    panel = _panel(main_window)
    if panel is not None:
        target = _current_target(main_window)
        panel.set_active(
            face_sets.active_face_set(main_window, target) if target else None
        )


# ---------------------------------------------------------------------------
# Store folder
# ---------------------------------------------------------------------------
def get_store(main_window: "MainWindow") -> Path:
    folder = getattr(main_window, "face_sets_folder", "")
    if isinstance(folder, str) and folder:
        return Path(folder)
    return Path(main_window.project_root_path) / DEFAULT_FOLDER_NAME


def set_store(main_window: "MainWindow", folder: str) -> None:
    main_window.face_sets_folder = folder
    if (panel := _panel(main_window)) is not None:
        panel.refresh()


def is_default_store(main_window: "MainWindow") -> bool:
    """The default folder is created with the first set: its absence is normal."""
    return not getattr(main_window, "face_sets_folder", "")


def _unavailable_message(store: Path) -> str:
    return (
        f"The Face Sets folder is not available:\n{store}\n\n"
        "It is remembered. Reconnect it, then press Refresh, or choose another folder."
    )


def choose_store(main_window: "MainWindow") -> None:
    store = get_store(main_window)
    panel = _panel(main_window)
    # Asking the disk here could freeze the window for a network share that is off.
    known = panel is not None and panel.store_available
    folder = QtWidgets.QFileDialog.getExistingDirectory(
        main_window,
        "Choose the folder that contains the Face Sets",
        str(store if known else main_window.project_root_path),
    )
    if not folder:
        return
    path = Path(folder)
    if (path / face_sets.MANIFEST_NAME).is_file():
        # The user opened a set instead of the folder that contains it.
        path = path.parent
    set_store(main_window, str(path))


def open_folder(main_window: "MainWindow", folder: Path) -> None:
    from app.ui.widgets.actions import list_view_actions

    def checked(exists: bool) -> None:
        if exists:
            list_view_actions._open_folder_in_file_manager(main_window, str(folder))
        elif is_default_store(main_window):
            _toast(
                main_window,
                "Face Sets",
                "This folder does not exist yet. It is created with the first Face Set.",
            )
        else:
            _toast(main_window, "Face Sets", f"Folder not available:\n{folder}")

    run_in_background(main_window, folder.is_dir, checked)


# ---------------------------------------------------------------------------
# Workspaces and jobs
# ---------------------------------------------------------------------------
def get_state(main_window: "MainWindow") -> dict[str, Any]:
    return {
        "folder": str(getattr(main_window, "face_sets_folder", "") or ""),
        "loaded": face_sets.serialize_loaded(main_window),
    }


def restore_loaded(main_window: "MainWindow", state: Any) -> None:
    """Restore which photos form a set. Call it before the embeddings are merged."""
    _next_request(main_window)  # Drops a load still in progress
    entries = state.get("loaded") if isinstance(state, dict) else None
    main_window.loaded_face_sets = face_sets.deserialize_loaded(entries)


def restore_folder(main_window: "MainWindow", state: Any) -> None:
    """Restore the store folder, even when it is not available right now.

    It can be on a network share or a removable disk: it must stay remembered, and
    looking for it here could freeze the window. The tab reads it in the background
    and says when it is missing.
    """
    folder = state.get("folder") if isinstance(state, dict) else None
    if not isinstance(folder, str):
        return
    if folder != getattr(main_window, "face_sets_folder", ""):
        set_store(main_window, folder)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def toggle_face_set(main_window: "MainWindow", folder: Path | str) -> None:
    """Click on a set: load it, or release it when the target face already uses it."""
    if _is_blocked(main_window, "change input-face assignments"):
        sync_active_face_set(main_window)
        return
    target = _current_target(main_window)
    active = face_sets.active_face_set(main_window, target) if target else None
    if active is not None and face_sets.path_key(active.path) == face_sets.path_key(
        folder
    ):
        _next_request(main_window)
        _select_photos(main_window, target, {})
        return
    load_face_set(main_window, folder)


def _next_request(main_window) -> int:
    request = int(getattr(main_window, "_face_set_request", 0)) + 1
    main_window._face_set_request = request
    return request


def load_face_set(
    main_window: "MainWindow", folder: Path | str, targets: Sequence[Any] | None = None
) -> None:
    """Load a set, then select its photos for the current (or given) target faces."""
    if _is_blocked(main_window, "load a Face Set"):
        return
    if targets is None:
        target = _current_target(main_window)
        targets = [target] if target else []
    # A later choice for the same face wins over a load still in progress.
    before = [(target, list(target.assigned_input_faces)) for target in targets]
    request = _next_request(main_window)

    def read():
        face_set = face_sets.read_face_set(folder)
        return face_set, face_sets.missing_photos(face_set)

    def failed(error: Exception) -> None:
        sync_active_face_set(main_window)
        _show_error(main_window, "Face Set Not Loaded", error)

    run_in_background(
        main_window,
        read,
        lambda found: _load_photos(main_window, request, *found, before),
        failed,
    )


def _load_photos(main_window, request, face_set, missing, before) -> None:
    from app.ui.widgets.actions import list_view_actions

    if request != main_window._face_set_request:
        return
    if len(missing) == len(face_set.files):
        sync_active_face_set(main_window)
        _show_error(
            main_window,
            "Face Set Not Loaded",
            f'All the photos of "{face_set.name}" are missing in:\n{face_set.path}',
        )
        return

    finish = partial(_finish_loading, main_window, request, face_set, before)
    loaded = face_sets.loaded_photos(main_window, face_set)
    to_load = [
        str(face_set.path / file)
        for file in face_set.files
        if file not in loaded and file not in missing
    ]
    if not to_load:
        finish()
        return

    worker = getattr(main_window, "input_faces_loader_worker", None)
    if (
        worker is not None
        and worker.isRunning()
        and worker is not getattr(main_window, "_face_set_loader_worker", None)
    ):
        sync_active_face_set(main_window)
        _toast(
            main_window,
            "Input Faces Loading",
            "Other input faces are still loading. Click the Face Set again after that.",
            "warning",
        )
        return

    folder_key = os.path.normpath(str(face_set.path))
    folders = list(getattr(main_window, "_loaded_input_face_folder_paths", None) or [])
    list_view_actions._add_unique_folder(folders, folder_key)
    main_window._loaded_input_face_folder_paths = folders
    list_view_actions._drain_input_face_thumbnails(main_window)
    list_view_actions.clear_stop_loading_input_media(main_window, clear_list=False)
    list_view_actions._start_input_faces_worker(
        main_window,
        files_list=to_load,
        folder_keys=[folder_key] * len(to_load),
        on_loaded=finish,
    )
    main_window._face_set_loader_worker = main_window.input_faces_loader_worker


def _finish_loading(main_window, request, face_set, before) -> None:
    if request != main_window._face_set_request:
        return
    photos = face_sets.loaded_photos(main_window, face_set)
    if not photos:
        sync_active_face_set(main_window)
        _show_error(
            main_window,
            "Face Set Not Loaded",
            f'No face was found in the photos of "{face_set.name}".',
        )
        return
    main_window.loaded_face_sets = {
        **(getattr(main_window, "loaded_face_sets", None) or {}),
        face_sets.path_key(face_set.path): face_set,
    }

    selected = {face.face_id: face for face in photos.values()}
    if not before:
        # Without a target face, only prepare the selection, like clicking photos.
        _check_cards(main_window, selected)
        common_widget_actions.refresh_frame(main_window)
        _toast(
            main_window,
            "Face Set Loaded",
            f'"{face_set.name}" is ready. Select a target face, then click it again.',
        )
    for target, assigned in before:
        if (
            main_window.target_faces.get(target.face_id) is target
            and list(target.assigned_input_faces) == assigned
        ):
            _select_photos(main_window, target, selected)
    sync_active_face_set(main_window)

    skipped = [file for file in face_set.files if file not in photos]
    if skipped:
        _toast(
            main_window,
            "Face Set Incomplete",
            f'"{face_set.name}" is used without: {", ".join(skipped)}\n'
            "(photo missing, unreadable or without a face)",
            "warning",
        )


def _select_photos(main_window, target, faces: dict[str, Any]) -> None:
    """Make these input faces the whole selection of a target face."""
    if target is _current_target(main_window):
        _check_cards(main_window, faces)
    target.assigned_merged_embeddings = {}
    target.assigned_input_faces = {
        face_id: face.embedding_store for face_id, face in faces.items()
    }
    target.calculate_assigned_input_embedding()
    common_widget_actions.refresh_frame(main_window)


def _check_cards(main_window, faces: dict[str, Any]) -> None:
    from app.ui.widgets.actions import list_view_actions

    for face_id, card in main_window.input_faces.items():
        card.setChecked(face_id in faces)
    for card in list_view_actions.get_all_merged_embeddings(main_window).values():
        card.setChecked(False)


# ---------------------------------------------------------------------------
# Saving and editing
# ---------------------------------------------------------------------------
def selected_input_faces(main_window: "MainWindow") -> list[Any]:
    """Selected input faces, in the order they were selected when it is known."""
    checked = {
        face_id: face
        for face_id, face in main_window.input_faces.items()
        if face.isChecked()
    }
    target = _current_target(main_window)
    order = list(getattr(target, "assigned_input_faces", None) or ())
    ordered = [checked.pop(face_id) for face_id in order if face_id in checked]
    return ordered + list(checked.values())


def _photo_sources(faces: Sequence[Any]) -> list[str]:
    unavailable = [
        str(face.media_path)
        for face in faces
        if not (face.media_path and os.path.isfile(face.media_path))
    ]
    if unavailable:
        raise face_sets.FaceSetError(
            "These photos no longer exist on the disk:\n" + "\n".join(unavailable)
        )
    return [str(face.media_path) for face in faces]


def _duplicates_note(count: int) -> str:
    return f"\n{count} identical photo(s) kept only once." if count else ""


def save_selected_faces(
    main_window: "MainWindow", faces: Sequence[Any] | None = None
) -> None:
    if _is_blocked(main_window, "save a Face Set"):
        return
    faces = list(faces) if faces is not None else selected_input_faces(main_window)
    if not faces:
        _show_error(
            main_window,
            "No Faces Selected",
            "Select the input faces to group first (Ctrl+click to select several).",
        )
        return
    try:
        sources = _photo_sources(faces)
    except face_sets.FaceSetError as exc:
        _show_error(main_window, "Face Set Not Saved", exc)
        return

    store = get_store(main_window)
    if is_default_store(main_window):
        _ask_and_save(main_window, store, faces, sources)
        return

    def checked(available: bool) -> None:
        if available:
            _ask_and_save(main_window, store, faces, sources)
        else:
            _show_error(main_window, "Face Set Not Saved", _unavailable_message(store))

    run_in_background(main_window, store.is_dir, checked)


class _FaceSetPreview:
    """Show on the picture what the dialog describes, until the dialog is closed.

    Only for the selected target face, and only when it already uses the photos of the
    dialog: any other face would change without being asked. The global merge method
    and the selected cards are never touched.
    """

    def __init__(self, main_window: "MainWindow", dialog: "FaceSetDialog"):
        self._main_window = main_window
        self._dialog = dialog
        self._target = target = _current_target(main_window)
        self._faces: dict[str, Any] = {}  # Photos of the edited set, by file name
        self._assigned: dict[str, Any] | None = None
        if target is None or target.assigned_merged_embeddings:
            return
        active = face_sets.active_face_set(main_window, target)
        if dialog.face_set is not None:
            if active is None or active.path != dialog.face_set.path:
                return
            self._faces = face_sets.loaded_photos(main_window, active)
        elif {face.face_id for face in dialog.faces} != set(
            target.assigned_input_faces
        ):
            return
        self._assigned = target.assigned_input_faces
        self._shown = (
            set(self._assigned),
            active.merge_method
            if active is not None
            else main_window.control.get("EmbMergeMethodSelection", "Mean"),
        )
        self._initial = self._shown
        dialog.changed.connect(self._show)
        self._show()

    def _show(self) -> None:
        faces = [
            self._faces.get(photo) if isinstance(photo, str) else photo
            for photo in self._dialog.photos
        ]
        selected = {
            face.face_id: face.embedding_store for face in faces if face is not None
        }
        wanted = (set(selected), self._dialog.merge_method)
        if selected and wanted != self._shown:
            self._shown = wanted
            self._apply(selected, self._dialog.merge_method)

    def close(self) -> None:
        """Give the target face its own selection and merge method back."""
        if self._assigned is None:
            return
        self._dialog.changed.disconnect(self._show)
        if self._shown != self._initial:
            self._apply(self._assigned, None)
        self._assigned = None

    def _apply(self, assigned: dict[str, Any], method: str | None) -> None:
        target = self._target
        if self._main_window.target_faces.get(target.face_id) is not target:
            return
        target.preview_merge_method = method
        target.assigned_input_faces = assigned
        target.calculate_assigned_input_embedding()
        common_widget_actions.refresh_frame(self._main_window)


def _ask_and_save(
    main_window: "MainWindow", store: Path, faces: list[Any], sources: list[str]
) -> None:
    from app.ui.widgets.face_set_widgets import FaceSetDialog

    dialog = FaceSetDialog(main_window, store, faces=faces)
    preview = _FaceSetPreview(main_window, dialog)
    try:
        accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
    finally:
        preview.close()
    if not accepted:
        return
    kept = [index for index, face in enumerate(faces) if face in dialog.faces]

    def done(result) -> None:
        face_set, duplicates = result
        _refresh_panel(main_window)
        _toast(
            main_window,
            "Face Set Saved",
            f'"{face_set.name}": {len(face_set.files)} photo(s), '
            f"{face_set.merge_method}.{_duplicates_note(duplicates)}",
            "success",
        )

    run_in_background(
        main_window,
        partial(
            face_sets.create_face_set,
            store,
            dialog.name,
            dialog.merge_method,
            [sources[index] for index in kept],
        ),
        done,
        partial(_show_error, main_window, "Face Set Not Saved"),
        writes=True,
    )


def edit_face_set(
    main_window: "MainWindow", folder: Path | str, *, add_selected: bool = False
) -> None:
    """Rename a set, change its method, add or remove photos."""
    from app.ui.widgets.face_set_widgets import FaceSetDialog

    if _is_blocked(main_window, "edit a Face Set"):
        return
    try:
        face_set = face_sets.read_face_set(folder)
        members = {face_sets.path_key(path) for path in face_set.photo_paths}
        added = [
            face
            for face in (selected_input_faces(main_window) if add_selected else [])
            if face_sets.path_key(face.media_path) not in members
        ]
        sources = _photo_sources(added)
    except face_sets.FaceSetError as exc:
        _show_error(main_window, "Face Set", exc)
        return
    if add_selected and not added:
        _show_error(
            main_window,
            "No Faces Selected",
            "Select the input faces to add first. They must not be in this set yet.",
        )
        return

    dialog = FaceSetDialog(
        main_window, get_store(main_window), face_set=face_set, faces=added
    )
    preview = _FaceSetPreview(main_window, dialog)
    try:
        accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
    finally:
        preview.close()
    if not accepted:
        return
    kept_added = [index for index, face in enumerate(added) if face in dialog.faces]
    removed_count = len(face_set.files) - len(dialog.files)
    if removed_count and not _confirm(
        main_window,
        "Remove Photos",
        f'Send {removed_count} photo(s) of "{face_set.name}" to the recycle bin?\n\n'
        "Only the copies stored in the Face Set are concerned.",
    ):
        return
    def work():
        updated, orphans, duplicates = face_sets.update_face_set(
            face_set,
            name=dialog.name,
            merge_method=dialog.merge_method,
            files=dialog.files,
            added=[sources[index] for index in kept_added],
        )
        return updated, orphans, duplicates, _trash(orphans)

    def done(result) -> None:
        updated, orphans, duplicates, errors = result
        users = _target_faces_using(main_window, updated.path)
        key = face_sets.path_key(updated.path)
        if key in (getattr(main_window, "loaded_face_sets", None) or {}):
            main_window.loaded_face_sets = {
                **main_window.loaded_face_sets,
                key: updated,
            }
        _forget_photos(main_window, orphans)
        _refresh_panel(main_window)
        if users:
            load_face_set(main_window, updated.path, users)
        if errors:
            _show_error(main_window, "Photos Not Removed", "\n".join(errors))
        elif duplicates:
            _toast(main_window, "Face Set Saved", _duplicates_note(duplicates).strip())

    run_in_background(
        main_window,
        work,
        done,
        partial(_show_error, main_window, "Face Set Not Saved"),
        writes=True,
    )


# ---------------------------------------------------------------------------
# Deleting
# ---------------------------------------------------------------------------
def delete_face_set(main_window: "MainWindow", folder: Path | str, name: str) -> None:
    """Send a set to the recycle bin after a confirmation."""
    folder = Path(folder)
    if _is_blocked(main_window, "delete a Face Set"):
        return
    if not (folder / face_sets.MANIFEST_NAME).is_file():
        _show_error(
            main_window, "Face Set", f"This Face Set no longer exists:\n{folder}"
        )
        _refresh_panel(main_window)
        return
    users = _target_faces_using(main_window, folder)
    warning = (
        f"\n\nIt is in use on {len(users)} target face(s), which will lose it."
        if users
        else ""
    )
    if not _confirm(
        main_window,
        "Delete Face Set",
        f'Send the Face Set "{name}" and its photos to the recycle bin?\n\n{folder}'
        f"{warning}",
    ):
        return

    def done(errors: list[str]) -> None:
        if errors:
            _show_error(main_window, "Face Set Not Deleted", "\n".join(errors))
        else:
            prefix = face_sets.path_key(folder) + os.sep
            _forget_photos(
                main_window,
                [
                    Path(face.media_path)
                    for face in main_window.input_faces.values()
                    if face_sets.path_key(face.media_path).startswith(prefix)
                ],
            )
            main_window.loaded_face_sets = {
                key: value
                for key, value in (
                    getattr(main_window, "loaded_face_sets", None) or {}
                ).items()
                if key != face_sets.path_key(folder)
            }
        _refresh_panel(main_window)

    run_in_background(main_window, partial(_trash, [folder]), done, writes=True)


def _trash(paths: Sequence[Path]) -> list[str]:
    errors = []
    for path in paths:
        try:
            send2trash(str(path))
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    return errors


def _forget_photos(main_window, paths: Sequence[Path]) -> None:
    """Remove the cards of deleted photos from the Input Faces list."""
    from app.ui.widgets.actions import input_faces_list_actions

    keys = {face_sets.path_key(path) for path in paths}
    cards = [
        face
        for face in main_window.input_faces.values()
        if face_sets.path_key(face.media_path) in keys
    ]
    if cards:
        input_faces_list_actions._remove_input_face_buttons(main_window, cards)


def _target_faces_using(main_window, folder: Path | str) -> list[Any]:
    key = face_sets.path_key(folder)
    return [
        target
        for target in main_window.target_faces.values()
        if (active := face_sets.active_face_set(main_window, target)) is not None
        and face_sets.path_key(active.path) == key
    ]


def _refresh_panel(main_window) -> None:
    if (panel := _panel(main_window)) is not None:
        panel.refresh()
