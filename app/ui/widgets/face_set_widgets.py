"""The FaceSet tab and the dialog that names and edits a Face Set."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from shiboken6 import isValid

from app.helpers import face_sets, miscellaneous as misc_helpers
from app.ui.widgets.actions import common_actions as common_widget_actions
from app.ui.widgets.actions import face_set_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

_SET_ICON_SIZE = 40
_SET_ITEM_SIZE = QtCore.QSize(190, 48)
_PHOTO_ICON_SIZE = 96
_FOLDER_ROLE = QtCore.Qt.ItemDataRole.UserRole
_PHOTO_ROLE = QtCore.Qt.ItemDataRole.UserRole


def _to_square(image: QtGui.QImage, size: int) -> QtGui.QImage:
    side = min(image.width(), image.height())
    square = image.copy(
        (image.width() - side) // 2, (image.height() - side) // 2, side, side
    )
    return square.scaled(
        size,
        size,
        QtCore.Qt.AspectRatioMode.KeepAspectRatio,
        QtCore.Qt.TransformationMode.SmoothTransformation,
    )


def _bgr_to_image(frame: Any) -> QtGui.QImage:
    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    height, width = frame.shape[:2]
    return QtGui.QImage(
        frame.data, width, height, 3 * width, QtGui.QImage.Format.Format_BGR888
    ).copy()


def read_thumbnail(path: str, size: int) -> QtGui.QImage | None:
    """Decode a photo to a square thumbnail. Safe on a background thread."""
    reader = QtGui.QImageReader(path)
    reader.setAutoTransform(True)
    source = reader.size()
    if source.isValid() and min(source.width(), source.height()) > 2 * size:
        reader.setScaledSize(
            source.scaled(
                2 * size, 2 * size, QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding
            )
        )
    image = reader.read()
    if image.isNull():
        frame = misc_helpers.read_image_file(path)
        if frame is None:
            return None
        image = _bgr_to_image(frame)
    return _to_square(image, size)


_EMPTY_HINT = (
    "No Face Set here yet.\n"
    "Select several input faces (Ctrl+click), then Save Selected Faces."
)


class _SetListWidget(QtWidgets.QListWidget):
    """The selection shows the set in use: only a click on a set may change it."""

    not_clicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)  # No selection by keyboard
        self._pressed_row = -1

    def _row_at(self, event) -> int:
        return self.indexAt(event.position().toPoint()).row()

    def mousePressEvent(self, event) -> None:
        self._pressed_row = self._row_at(event)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        row = self._row_at(event)
        super().mouseReleaseEvent(event)
        if row < 0 or row != self._pressed_row:
            self.not_clicked.emit()


class FaceSetPanel(QtWidgets.QWidget):
    """Content of the FaceSet tab: the saved sets and the store folder."""

    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self._listed = False
        self.store_available: bool | None = None  # None until the folder is read
        self._generation = 0
        self._search = ""
        self._entries: dict[str, face_sets.FaceSet | face_sets.BrokenFaceSet] = {}
        self._store: Path | None = None

        self.save_button = QtWidgets.QPushButton("Save Selected Faces", self)
        self.save_button.setToolTip(
            "Save the selected input faces together, photos included.\n"
            "No embedding is created."
        )
        self.save_button.clicked.connect(
            lambda: face_set_actions.save_selected_faces(main_window)
        )
        self.folder_button = QtWidgets.QPushButton("Folder...", self)
        self.folder_button.clicked.connect(
            lambda: face_set_actions.choose_store(main_window)
        )
        self.open_button = QtWidgets.QPushButton("Open Folder", self)
        self.open_button.clicked.connect(
            lambda: face_set_actions.open_folder(
                main_window, face_set_actions.get_store(main_window)
            )
        )
        self.refresh_button = QtWidgets.QPushButton("Refresh", self)
        self.refresh_button.setToolTip("Read the folder again")
        self.refresh_button.clicked.connect(self.refresh)
        for button in (
            self.save_button,
            self.folder_button,
            self.open_button,
            self.refresh_button,
        ):
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            # No wider than its text: this tab is narrow in the default layout.
            width = button.fontMetrics().horizontalAdvance(button.text()) + 20
            button.setMaximumWidth(min(width, button.sizeHint().width()))
            # It gets narrower rather than keeping the whole window from shrinking.
            button.setMinimumWidth(30)
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Preferred,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            button.setFixedHeight(22)

        self.list_widget = _SetListWidget(self)
        self.list_widget.setFlow(QtWidgets.QListView.Flow.LeftToRight)
        self.list_widget.setWrapping(True)
        self.list_widget.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.list_widget.setUniformItemSizes(True)
        self.list_widget.setSpacing(2)
        # The set in use stands out like a selected face card.
        self.list_widget.setStyleSheet(
            "QListWidget::item:selected {"
            " background-color: rgba(64, 160, 220, 110);"
            " border: 1px solid #4fbcff; border-radius: 4px; }"
        )
        self.list_widget.setIconSize(QtCore.QSize(_SET_ICON_SIZE, _SET_ICON_SIZE))
        self.list_widget.setTextElideMode(QtCore.Qt.TextElideMode.ElideRight)
        self.list_widget.setVerticalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.list_widget.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.list_widget.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        self.list_widget.not_clicked.connect(
            lambda: face_set_actions.sync_active_face_set(main_window)
        )

        self.hint_label = QtWidgets.QLabel(_EMPTY_HINT, self.list_widget)
        self.hint_label.setWordWrap(True)
        self.hint_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.hint_label.setStyleSheet("color: gray;")
        self.hint_label.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self.hint_label.hide()
        hint_layout = QtWidgets.QVBoxLayout(self.list_widget)
        hint_layout.addWidget(self.hint_label)

        toolbar = QtWidgets.QHBoxLayout()
        toolbar.setSpacing(4)
        toolbar.addWidget(self.save_button)
        toolbar.addWidget(self.folder_button)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.refresh_button)
        toolbar.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 2)
        layout.setSpacing(3)
        layout.addLayout(toolbar)
        layout.addWidget(self.list_widget, 1)

    # -- Content ---------------------------------------------------------------
    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Nothing is read for people who never open this tab. A folder that was missing
        # may be back.
        if not self._listed or self.store_available is False:
            self.refresh()

    @property
    def entries(self) -> list[face_sets.FaceSet | face_sets.BrokenFaceSet]:
        return list(self._entries.values())

    def on_store_changed(self) -> None:
        """Read the new folder, or wait until the tab is opened."""
        if self.isVisible():
            self.refresh()
            return
        self._generation += 1  # Drops a reading of the previous folder
        self._listed = False
        self.store_available = None
        self._store = None
        self._entries = {}
        self.list_widget.clear()

    def refresh(self, *_args) -> None:
        self._listed = True
        self._generation += 1
        generation = self._generation
        store = face_set_actions.get_store(self.main_window)
        self.folder_button.setToolTip(f"Folder of the Face Sets:\n{store}")
        self.open_button.setToolTip(f"Show the Face Sets folder:\n{store}")
        default = face_set_actions.is_default_store(self.main_window)
        self.store_available = None
        if store != self._store:  # Never show the sets of another folder meanwhile
            self._store = store
            self._entries = {}
            self.list_widget.clear()
        if not self._entries:
            self.hint_label.setText("Reading the folder...")
            self.hint_label.show()

        def read():
            # Slow, up to a minute, for a network share that is off.
            available = default or store.is_dir()
            return available, face_sets.list_face_sets(store) if available else []

        def show(found) -> None:
            if not isValid(self) or generation != self._generation:
                return
            self.store_available, entries = found
            self.hint_label.setText(
                _EMPTY_HINT
                if self.store_available
                else f"Folder not available:\n{store}\n"
                "It is remembered. Reconnect it, then press Refresh."
            )
            self._show_entries(entries, generation)

        face_set_actions.run_in_background(self.main_window, read, show)

    def _show_entries(self, entries, generation: int) -> None:
        self.list_widget.clear()
        self._entries = {str(entry.path): entry for entry in entries}
        for entry in entries:
            item = QtWidgets.QListWidgetItem()
            item.setSizeHint(_SET_ITEM_SIZE)
            item.setData(_FOLDER_ROLE, str(entry.path))
            if isinstance(entry, face_sets.FaceSet):
                count = len(entry.files)
                item.setText(
                    f"{entry.name}\n{count} photo{'s' if count > 1 else ''}"
                    f" · {entry.merge_method}"
                )
                item.setToolTip(
                    f"{entry.name}\n{count} photo(s), merge method: "
                    f"{entry.merge_method}\n"
                    f"{entry.path}"
                )
            else:
                item.setText(f"⚠ {entry.path.name}\nUnreadable")
                item.setToolTip(f"{entry.error}\n{entry.path}")
            self.list_widget.addItem(item)
        self.hint_label.setVisible(not entries)
        self.filter(self._search)
        face_set_actions.sync_active_face_set(self.main_window)

        photos = {
            str(entry.path): entry.cover_path
            for entry in entries
            if isinstance(entry, face_sets.FaceSet)
        }

        def read_icons():
            return {
                folder: read_thumbnail(path, _SET_ICON_SIZE)
                for folder, path in photos.items()
            }

        def show_icons(icons) -> None:
            if not isValid(self) or generation != self._generation:
                return
            for item in self._items():
                image = icons.get(item.data(_FOLDER_ROLE))
                if image is not None:
                    item.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))

        if photos:
            face_set_actions.run_in_background(self.main_window, read_icons, show_icons)

    def _items(self) -> list[QtWidgets.QListWidgetItem]:
        return [self.list_widget.item(i) for i in range(self.list_widget.count())]

    def filter(self, text: str) -> None:
        self._search = text
        wanted = text.casefold().strip()
        for item in self._items():
            name = item.text().split("\n")[0].casefold()
            item.setHidden(wanted not in name)

    def set_active(self, face_set: face_sets.FaceSet | None) -> None:
        """Select the set used by the current target face, or none."""
        active_key = face_sets.path_key(face_set.path) if face_set else None
        self.list_widget.clearSelection()
        self.list_widget.setCurrentItem(None)
        for item in self._items():
            if face_sets.path_key(item.data(_FOLDER_ROLE)) == active_key:
                item.setSelected(True)
                self.list_widget.scrollToItem(item)

    # -- Actions ---------------------------------------------------------------
    def _on_item_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        entry = self._entries[item.data(_FOLDER_ROLE)]
        if isinstance(entry, face_sets.BrokenFaceSet):
            face_set_actions.sync_active_face_set(self.main_window)
            common_widget_actions.create_and_show_messagebox(
                self.main_window,
                "Face Set Not Loaded",
                f"{entry.error}\n\n{entry.path}",
                self,
            )
            return
        face_set_actions.toggle_face_set(self.main_window, entry.path)

    def build_context_menu(self, item: QtWidgets.QListWidgetItem | None):
        main_window = self.main_window
        menu = QtWidgets.QMenu(self)
        if item is None:
            menu.addAction(
                "Open folder",
                lambda: face_set_actions.open_folder(
                    main_window, face_set_actions.get_store(main_window)
                ),
            )
            return menu
        entry = self._entries[item.data(_FOLDER_ROLE)]
        if isinstance(entry, face_sets.FaceSet):
            menu.addAction(
                "Edit...",
                lambda: face_set_actions.edit_face_set(main_window, entry.path),
            )
            menu.addAction(
                "Add selected input faces...",
                lambda: face_set_actions.edit_face_set(
                    main_window, entry.path, add_selected=True
                ),
            )
            menu.addSeparator()
        name = entry.name if isinstance(entry, face_sets.FaceSet) else entry.path.name
        menu.addAction(
            "Open folder",
            lambda: face_set_actions.open_folder(main_window, entry.path),
        )
        menu.addAction(
            "Delete to recycle bin...",
            lambda: face_set_actions.delete_face_set(main_window, entry.path, name),
        )
        return menu

    def _show_context_menu(self, position: QtCore.QPoint) -> None:
        menu = self.build_context_menu(self.list_widget.itemAt(position))
        menu.exec(self.list_widget.viewport().mapToGlobal(position))
        if isValid(menu):
            menu.deleteLater()
        face_set_actions.sync_active_face_set(self.main_window)


class FaceSetDialog(QtWidgets.QDialog):
    """Name, merge method and content of a new or existing set.

    After it is accepted: ``name``, ``merge_method``, ``files`` (photos of the existing
    set that are kept) and ``faces`` (input faces to copy). ``changed`` is emitted when
    the merge method or the photos change.
    """

    changed = QtCore.Signal()

    def __init__(
        self,
        main_window: "MainWindow",
        *,
        face_set: face_sets.FaceSet | None = None,
        faces: Sequence[Any] = (),
    ):
        super().__init__(main_window)
        self.main_window = main_window
        self.face_set = face_set
        self.initial_faces = list(faces)
        self.setWindowTitle("Edit Face Set" if face_set else "Save Face Set")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))

        self.name_edit = QtWidgets.QLineEdit(face_set.name if face_set else "", self)
        self.name_edit.setPlaceholderText("Enter Face Set name")
        self.name_edit.setMaxLength(face_sets.MAX_NAME_LENGTH)
        self.method_selection = QtWidgets.QComboBox(self)
        self.method_selection.addItems(face_sets.MERGE_METHODS)
        self.method_selection.setCurrentText(
            face_set.merge_method
            if face_set
            else main_window.control.get("EmbMergeMethodSelection", "Mean")
        )

        self.photo_list = QtWidgets.QListWidget(self)
        self.photo_list.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.photo_list.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.photo_list.setMovement(QtWidgets.QListView.Movement.Static)
        self.photo_list.setIconSize(QtCore.QSize(_PHOTO_ICON_SIZE, _PHOTO_ICON_SIZE))
        self.photo_list.setGridSize(
            QtCore.QSize(_PHOTO_ICON_SIZE + 24, _PHOTO_ICON_SIZE + 30)
        )
        self.photo_list.setMinimumSize(420, 2 * (_PHOTO_ICON_SIZE + 34))
        self.photo_list.currentItemChanged.connect(self._update_buttons)
        # A photo is a file name of the existing set, or an input face to copy.
        self._all_photos: list[Any] = []

        for file in face_set.files if face_set else ():
            self._add_photo(file)
        for face in faces:
            crop = getattr(face, "cropped_face", None)
            self._add_photo(face, _bgr_to_image(crop) if crop is not None else None)
        self._label_photos()

        self.remove_button = QtWidgets.QPushButton("Remove Photo", self)
        self.remove_button.clicked.connect(self._remove_current)
        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.button_box.accepted.connect(self._save)
        self.button_box.rejected.connect(self.reject)

        form = QtWidgets.QFormLayout()
        form.addRow("Name:", self.name_edit)
        form.addRow("Merge method:", self.method_selection)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.photo_list, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.button_box)
        self._update_buttons()
        self._load_thumbnails()
        self.method_selection.currentTextChanged.connect(
            lambda _text: self.changed.emit()
        )

    # -- Photos ----------------------------------------------------------------
    def _add_photo(self, photo: Any, image: QtGui.QImage | None = None):
        placeholder = QtGui.QPixmap(_PHOTO_ICON_SIZE, _PHOTO_ICON_SIZE)
        placeholder.fill(QtGui.QColor(128, 128, 128, 60))
        item = QtWidgets.QListWidgetItem()
        item.setData(_PHOTO_ROLE, len(self._all_photos))
        self._all_photos.append(photo)
        item.setIcon(
            QtGui.QIcon(
                QtGui.QPixmap.fromImage(_to_square(image, _PHOTO_ICON_SIZE))
                if image is not None
                else placeholder
            )
        )
        self.photo_list.addItem(item)
        return item

    def _photo(self, item: QtWidgets.QListWidgetItem) -> Any:
        return self._all_photos[item.data(_PHOTO_ROLE)]

    def _photo_items(self) -> list[QtWidgets.QListWidgetItem]:
        return [self.photo_list.item(i) for i in range(self.photo_list.count())]

    def _load_thumbnails(self) -> None:
        face_set = self.face_set
        if face_set is None:
            return

        def read():
            return {
                file: read_thumbnail(str(face_set.path / file), _PHOTO_ICON_SIZE)
                for file in face_set.files
            }

        def show(images) -> None:
            if not isValid(self):
                return
            for item in self._photo_items():
                photo = self._photo(item)
                image = images.get(photo) if isinstance(photo, str) else None
                if image is not None:
                    item.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))

        face_set_actions.run_in_background(self.main_window, read, show)

    def _label_photos(self) -> None:
        for number, item in enumerate(self._photo_items(), start=1):
            item.setText(str(number))

    def _remove_current(self) -> None:
        row = self.photo_list.currentRow()
        if row < 0 or self.photo_list.count() <= 1:
            return
        self.photo_list.takeItem(row)
        self._label_photos()
        self._update_buttons()
        self.changed.emit()

    def _update_buttons(self, *_args) -> None:
        item = self.photo_list.currentItem()
        self.remove_button.setEnabled(item is not None and self.photo_list.count() > 1)

    # -- Result ----------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.name_edit.text()

    @property
    def merge_method(self) -> str:
        return self.method_selection.currentText()

    @property
    def photos(self) -> list[Any]:
        """Every photo in order: a file name of the set, or an input face."""
        return [self._photo(item) for item in self._photo_items()]

    @property
    def files(self) -> list[str]:
        return [p for p in self.photos if isinstance(p, str)]

    @property
    def faces(self) -> list[Any]:
        return [p for p in self.photos if not isinstance(p, str)]

    def _save(self) -> None:
        try:
            name = face_sets.clean_name(self.name)
            # Only the names already read: the folder can be slow. Writing checks again.
            if face_sets.is_name_in(
                face_set_actions.known_face_sets(self.main_window),
                name,
                ignore=self.face_set.path if self.face_set else None,
            ):
                raise face_sets.FaceSetError(
                    f'A Face Set named "{name}" already exists. Choose another name.'
                )
        except face_sets.FaceSetError as exc:
            common_widget_actions.create_and_show_messagebox(
                self.main_window, "Face Set Name", str(exc), self
            )
            return
        self.accept()
