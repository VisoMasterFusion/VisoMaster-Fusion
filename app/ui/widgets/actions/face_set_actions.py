"""Face Set commands: save, load, edit and delete groups of input face photos.

Loading a set puts its photos in the Input Faces list and selects them, exactly as if
they had been picked by hand: swapping, workspaces and jobs need no special case.
Files are read and written on background threads. See ``app.helpers.face_sets``.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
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
# Longest wait for a write when the application closes.
CLOSE_TIMEOUT = 15.0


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
        self._writes = writes
        self._finished.connect(
            self._deliver, QtCore.Qt.ConnectionType.QueuedConnection
        )
        # Python waits without limit for the other threads when it exits, and a network
        # share that is off can block one: finish_writes waits for the writes instead.
        self._thread = threading.Thread(
            target=self._run, name="face-set-task", daemon=True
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
        if getattr(self._main_window, "_closing", False):
            return
        try:
            self._finished.emit(result, error)
        except RuntimeError:  # The application is already gone
            pass

    @QtCore.Slot(object, object)
    def _deliver(self, result: Any, error: Exception | None) -> None:
        # Already at its end: joined so that it never drops the last reference to this
        # object, which would delete it outside the GUI thread.
        self._thread.join()
        _running_tasks.discard(self)
        self.deleteLater()
        if getattr(self._main_window, "_closing", False):
            return
        if error is None:
            self._on_done(result)
        elif self._on_error is not None:
            self._on_error(error)
        else:
            _show_error(self._main_window, "Face Set", error)

    def close(self, deadline: float) -> None:
        """Wait for a write, then drop the task. A blocked one is left to its thread."""
        if self._writes:
            self._thread.join(max(0.0, deadline - time.monotonic()))
        if not self._thread.is_alive():
            _running_tasks.discard(self)
            self.deleteLater()


_running_tasks: set[_BackgroundTask] = set()


def finish_writes(main_window: "MainWindow", timeout: float = CLOSE_TIMEOUT) -> None:
    """Let the writes in progress finish before the application closes.

    One that lasts longer is cut off. The sets stay readable: a new set only appears
    when it is complete, and a manifest is replaced in one step after its photos.
    """
    deadline = time.monotonic() + timeout
    for task in list(_running_tasks):
        if task._main_window is main_window:
            task.close(deadline)


def run_in_background(
    main_window: "MainWindow",
    work: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[Exception], None] | None = None,
    *,
    writes: bool = False,
) -> None:
    _BackgroundTask(main_window, work, on_done, on_error, writes=writes).start()


def _run_step(
    main_window, work, on_done, on_error=None, *, writes: bool = False
) -> None:
    """Run one step of a save, an edit or a deletion.

    The next step starts from the callback, so that the operation counts as running
    from the first step to the last one.
    """

    def step(callback):
        def run(value) -> None:
            try:
                callback(value)
            finally:
                main_window._face_set_steps -= 1

        return run

    main_window._face_set_steps = getattr(main_window, "_face_set_steps", 0) + 1
    run_in_background(
        main_window,
        work,
        step(on_done),
        step(on_error or partial(_show_error, main_window, "Face Set")),
        writes=writes,
    )


def _is_busy(main_window) -> bool:
    """Refuse a second save, edit or deletion while a slow folder answers."""
    if not getattr(main_window, "_face_set_steps", 0):
        return False
    _toast(
        main_window,
        "Face Sets Busy",
        "The previous Face Set operation is not finished yet.",
        "warning",
    )
    return True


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
            face_sets.active_face_set(main_window, target, with_embeddings=True)
            if target
            else None
        )


def release_face_set(main_window: "MainWindow") -> None:
    """An embedding is chosen instead of the set: release the photos of the set."""
    _next_request(main_window)  # Drops a load still in progress
    target = _current_target(main_window)
    checked = [i for i, face in main_window.input_faces.items() if face.isChecked()]
    user = target or SimpleNamespace(assigned_input_faces=checked)
    if face_sets.active_face_set(main_window, user, with_embeddings=True) is None:
        return
    for face_id in list(user.assigned_input_faces):
        main_window.input_faces[face_id].setChecked(False)
    if target:
        target.assigned_input_faces = {}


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
        panel.on_store_changed()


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
        elif is_default_store(main_window) and face_sets.path_key(
            folder
        ) == face_sets.path_key(get_store(main_window)):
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


def forget_loaded(main_window: "MainWindow") -> None:
    """The input faces are cleared: no set is loaded, or being loaded, any more."""
    _next_request(main_window)
    main_window.loaded_face_sets = {}
    sync_active_face_set(main_window)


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
    active = (
        face_sets.active_face_set(main_window, target, with_embeddings=True)
        if target
        else None
    )
    if active is not None and face_sets.path_key(active.path) == face_sets.path_key(
        folder
    ):
        _next_request(main_window)
        # An embedding added to the set with Ctrl+click stays in use.
        _select_photos(main_window, target, {}, target.assigned_merged_embeddings)
        sync_active_face_set(main_window)
        return
    load_face_set(main_window, folder)


def _assigned_ids(target) -> tuple[list[str], list[str]]:
    return list(target.assigned_input_faces), list(target.assigned_merged_embeddings)


def _next_request(main_window) -> int:
    request = int(getattr(main_window, "_face_set_request", 0)) + 1
    main_window._face_set_request = request
    return request


def load_face_set(
    main_window: "MainWindow", folder: Path | str, targets: Sequence[Any] | None = None
) -> None:
    """Load a set, then select its photos for the current (or given) target faces.

    The given target faces use the set already: they keep the embeddings added to it.
    """
    if _is_blocked(main_window, "load a Face Set"):
        return
    keep_embeddings = targets is not None
    if targets is None:
        target = _current_target(main_window)
        targets = [target] if target else []
    # A later choice for the same face wins over a load still in progress.
    before = [(target, _assigned_ids(target)) for target in targets]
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
        lambda found: _load_photos(
            main_window, request, *found, before, keep_embeddings
        ),
        failed,
    )


def _load_photos(
    main_window, request, face_set, missing, before, keep_embeddings
) -> None:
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

    finish = partial(
        _finish_loading, main_window, request, face_set, before, keep_embeddings
    )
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


def _finish_loading(main_window, request, face_set, before, keep_embeddings) -> None:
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
            and _assigned_ids(target) == assigned
        ):
            kept = target.assigned_merged_embeddings if keep_embeddings else {}
            _select_photos(main_window, target, selected, kept)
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


def _select_photos(
    main_window, target, faces: dict[str, Any], embeddings: dict[str, Any]
) -> None:
    """Make these input faces and embeddings the whole selection of a target face."""
    if target is _current_target(main_window):
        _check_cards(main_window, faces, embeddings)
    target.assigned_merged_embeddings = dict(embeddings)
    target.assigned_input_faces = {
        face_id: face.embedding_store for face_id, face in faces.items()
    }
    target.calculate_assigned_input_embedding()
    common_widget_actions.refresh_frame(main_window)


def _check_cards(
    main_window, faces: dict[str, Any], embeddings: dict[str, Any] | None = None
) -> None:
    from app.ui.widgets.actions import list_view_actions

    for face_id, card in main_window.input_faces.items():
        card.setChecked(face_id in faces)
    cards = list_view_actions.get_all_merged_embeddings(main_window)
    for embedding_id, card in cards.items():
        card.setChecked(embedding_id in (embeddings or {}))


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


def _photo_paths(faces: Sequence[Any]) -> list[str]:
    return [str(face.media_path or "") for face in faces]


def _check_photos(paths: Sequence[str]) -> None:
    unavailable = [path for path in paths if not os.path.isfile(path)]
    if unavailable:
        raise face_sets.FaceSetError(
            "These photos no longer exist on the disk:\n" + "\n".join(unavailable)
        )


def _duplicates_note(count: int) -> str:
    return f"\n{count} identical photo(s) kept only once." if count else ""


def save_selected_faces(
    main_window: "MainWindow", faces: Sequence[Any] | None = None
) -> None:
    if _is_blocked(main_window, "save a Face Set") or _is_busy(main_window):
        return
    faces = list(faces) if faces is not None else selected_input_faces(main_window)
    if not faces:
        _show_error(
            main_window,
            "No Faces Selected",
            "Select the input faces to group first (Ctrl+click to select several).",
        )
        return
    store = get_store(main_window)
    default = is_default_store(main_window)
    paths = _photo_paths(faces)

    def check() -> None:
        _check_photos(paths)
        if not (default or store.is_dir()):
            raise face_sets.FaceSetError(_unavailable_message(store))

    _run_step(
        main_window,
        check,
        lambda _checked: _ask_and_save(main_window, store, faces),
        partial(_show_error, main_window, "Face Set Not Saved"),
    )


def _set_used_with(
    main_window, target, folder: Path | str, added: Sequence[Any]
) -> face_sets.FaceSet | None:
    """Return the set in ``folder`` if the face uses it, alone or with ``added``.

    Selecting the photos to add to a set also assigns them to the target face, which
    then uses more than the set.
    """
    key = face_sets.path_key(folder)
    active = face_sets.active_face_set(main_window, target)
    if active is not None:
        return active if face_sets.path_key(active.path) == key else None
    loaded = (getattr(main_window, "loaded_face_sets", None) or {}).get(key)
    if loaded is None or not added or target.assigned_merged_embeddings:
        return None
    photos = face_sets.loaded_photos(main_window, loaded).values()
    wanted = {face.face_id for face in (*photos, *added)}
    return loaded if photos and set(target.assigned_input_faces) == wanted else None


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
        if dialog.face_set is not None:
            used = _set_used_with(
                main_window, target, dialog.face_set.path, dialog.initial_faces
            )
            if used is None:
                return
            self._faces = face_sets.loaded_photos(main_window, used)
        elif {face.face_id for face in dialog.initial_faces} != set(
            target.assigned_input_faces
        ):
            return
        active = face_sets.active_face_set(main_window, target)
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
        # The method can be back to the initial one by itself: never leave it forced.
        self._target.preview_merge_method = None
        self._assigned = None

    def _apply(self, assigned: dict[str, Any], method: str | None) -> None:
        target = self._target
        if self._main_window.target_faces.get(target.face_id) is not target:
            return
        target.preview_merge_method = method
        target.assigned_input_faces = assigned
        target.calculate_assigned_input_embedding()
        common_widget_actions.refresh_frame(self._main_window)


def _ask_and_write(
    main_window: "MainWindow",
    dialog: "FaceSetDialog",
    prepare: Callable[[], Callable[[], Any] | None],
    done: Callable[[Any], None],
) -> None:
    """Show the dialog, then write what it describes in the background.

    ``prepare`` reads the dialog, on the GUI thread, and returns the work to do. When
    the write is refused, the dialog comes back as the user left it.
    """
    preview = _FaceSetPreview(main_window, dialog)
    try:
        accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
    finally:
        preview.close()
    work = prepare() if accepted else None
    if work is None:
        dialog.deleteLater()
        return

    def written(result) -> None:
        dialog.deleteLater()
        done(result)

    def refused(error: Exception) -> None:
        _show_error(main_window, "Face Set Not Saved", error)
        _refresh_panel(main_window)
        _ask_and_write(main_window, dialog, prepare, done)

    _run_step(main_window, work, written, refused, writes=True)


def _ask_and_save(main_window: "MainWindow", store: Path, faces: list[Any]) -> None:
    from app.ui.widgets.face_set_widgets import FaceSetDialog

    # A slow folder leaves time to remove input faces from the list.
    faces = [face for face in faces if isValid(face)]
    if not faces:
        return
    dialog = FaceSetDialog(main_window, faces=faces)

    def prepare():
        return partial(
            face_sets.create_face_set,
            store,
            dialog.name,
            dialog.merge_method,
            _photo_paths(dialog.faces),
        )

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

    _ask_and_write(main_window, dialog, prepare, done)


def edit_face_set(
    main_window: "MainWindow", folder: Path | str, *, add_selected: bool = False
) -> None:
    """Rename a set, change its method, add or remove photos."""
    if _is_blocked(main_window, "edit a Face Set") or _is_busy(main_window):
        return
    selected = selected_input_faces(main_window) if add_selected else []
    paths = _photo_paths(selected)

    def read():
        face_set = face_sets.read_face_set(folder)
        members = {face_sets.path_key(path) for path in face_set.photo_paths}
        added = [
            index
            for index, path in enumerate(paths)
            if face_sets.path_key(path) not in members
        ]
        _check_photos([paths[index] for index in added])
        return face_set, added

    def ask(found) -> None:
        face_set, indexes = found
        added = [selected[index] for index in indexes if isValid(selected[index])]
        if add_selected and not added:
            _show_error(
                main_window,
                "No Faces Selected",
                "Select the input faces to add first. They must not be in this set yet.",
            )
            return
        _ask_and_update(main_window, face_set, added)

    _run_step(main_window, read, ask)


def _ask_and_update(
    main_window: "MainWindow", face_set: face_sets.FaceSet, added: list[Any]
) -> None:
    from app.ui.widgets.face_set_widgets import FaceSetDialog

    dialog = FaceSetDialog(main_window, face_set=face_set, faces=added)
    current = _current_target(main_window)

    def prepare():
        files = dialog.files
        removed_count = len(face_set.files) - len(files)
        if removed_count and not _confirm(
            main_window,
            "Remove Photos",
            f'Send {removed_count} photo(s) of "{face_set.name}" to the recycle bin?'
            "\n\nOnly the copies stored in the Face Set are concerned.",
        ):
            return None
        update = partial(
            face_sets.update_face_set,
            face_set,
            name=dialog.name,
            merge_method=dialog.merge_method,
            files=files,
            added=_photo_paths(dialog.faces),
        )

        def work():
            updated, orphans, duplicates = update()
            return updated, orphans, duplicates, _trash(orphans)

        return work

    def done(result) -> None:
        updated, orphans, duplicates, errors = result
        users = _target_faces_using(main_window, updated.path)
        if (
            current is not None
            and current not in users
            and main_window.target_faces.get(current.face_id) is current
            and _set_used_with(main_window, current, updated.path, added)
        ):
            users.append(current)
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

    _ask_and_write(main_window, dialog, prepare, done)


# ---------------------------------------------------------------------------
# Deleting
# ---------------------------------------------------------------------------
def delete_face_set(main_window: "MainWindow", folder: Path | str, name: str) -> None:
    """Send a set to the recycle bin after a confirmation."""
    folder = Path(folder)
    if _is_blocked(main_window, "delete a Face Set") or _is_busy(main_window):
        return

    def ask(exists: bool) -> None:
        if exists:
            _confirm_and_delete(main_window, folder, name)
            return
        _show_error(
            main_window, "Face Set", f"This Face Set no longer exists:\n{folder}"
        )
        _refresh_panel(main_window)

    _run_step(main_window, (folder / face_sets.MANIFEST_NAME).is_file, ask)


def _confirm_and_delete(main_window: "MainWindow", folder: Path, name: str) -> None:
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

    _run_step(main_window, partial(_trash, [folder]), done, writes=True)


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
        if (
            active := face_sets.active_face_set(
                main_window, target, with_embeddings=True
            )
        )
        is not None
        and face_sets.path_key(active.path) == key
    ]


def _refresh_panel(main_window) -> None:
    if (panel := _panel(main_window)) is not None:
        panel.refresh()


# ---------------------------------------------------------------------------
# Stored photos in the Input Faces list
# ---------------------------------------------------------------------------
def known_face_sets(main_window) -> list[face_sets.FaceSet | face_sets.BrokenFaceSet]:
    """The sets of the store as the tab last read them, without asking the disk."""
    panel = _panel(main_window)
    return panel.entries if panel is not None else []


def stored_photos(main_window: "MainWindow", faces: Sequence[Any]) -> dict[str, str]:
    """Return {photo path: set name} for the input faces stored in a Face Set.

    The delete actions of the Input Faces list must not send these photos to the
    recycle bin: the set would be damaged. Only what is already known is used, as a
    network share that is off would freeze the window. In doubt, the photo is kept.
    """
    names = {
        face_sets.path_key(entry.path): (
            entry.name if isinstance(entry, face_sets.FaceSet) else entry.path.name
        )
        for entry in [
            *known_face_sets(main_window),
            *(getattr(main_window, "loaded_face_sets", None) or {}).values(),
        ]
    }
    # Until the tab has read the store, any of its subfolders can be a set. The default
    # one holds nothing else.
    panel = _panel(main_window)
    store = None
    if panel is not None and (
        is_default_store(main_window) or not panel.store_available
    ):
        store = face_sets.path_key(get_store(main_window))
    result: dict[str, str] = {}
    for face in faces:
        path = getattr(face, "media_path", None)
        if not path:
            continue
        folder = os.path.dirname(os.path.abspath(str(path)))
        key = face_sets.path_key(folder)
        if key in names:
            result[path] = names[key]
        elif store is not None and os.path.dirname(key) == store:
            result[path] = os.path.basename(folder)
    return result


def stored_photos_note(stored: dict[str, str]) -> str:
    """Say which photos the delete actions leave in their Face Set."""
    if not stored:
        return ""
    sets = ", ".join(
        f'"{name}" ({count})' for name, count in Counter(stored.values()).items()
    )
    return (
        f"{len(stored)} photo(s) stored in a Face Set are not deleted, only removed "
        f"from this list: {sets}.\n"
        "To delete them, use Edit or Delete in the FaceSet tab."
    )


def tell_photos_kept(main_window: "MainWindow", stored: dict[str, str]) -> None:
    if stored:
        note = stored_photos_note(stored)
        print(f"[INFO] {note}")
        _toast(main_window, "Face Set Photos Kept", note)
