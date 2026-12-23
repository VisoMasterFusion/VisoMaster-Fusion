from __future__ import annotations

import os
from functools import partial
from typing import TYPE_CHECKING, Any

from PySide6 import QtCore, QtGui, QtWidgets
from send2trash import send2trash

from app.helpers import miscellaneous as misc_helpers
from app.ui.widgets import sortable_widgets
from app.ui.widgets.actions import common_actions as common_widget_actions
from app.ui.widgets.actions import filter_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


def update_input_faces_search_reset(main_window: "MainWindow", text: str) -> None:
    """Only offer the reset button while there is something to reset."""
    reset_btn = getattr(main_window, "inputFacesSearchResetButton", None)
    if reset_btn is not None:
        reset_btn.setEnabled(bool(text and text.strip()))


def toggle_input_faces_filters_sorting(main_window: "MainWindow") -> None:
    filter_btn = getattr(main_window, "inputFacesFilterMenuButton", None)
    checked = bool(filter_btn.isChecked()) if filter_btn is not None else False
    container = getattr(main_window, "inputFacesFilterContainer", None)
    if container is not None:
        container.setVisible(checked)
    filter_actions.filter_input_faces(main_window)

    dock = getattr(main_window, "input_Faces_DockWidget", None)
    if dock is not None:
        dock.setMinimumWidth(0)
        content = dock.widget()
        if content:
            content.setMinimumWidth(0)


def sort_input_faces(main_window: "MainWindow", *args, **kwargs) -> None:
    """Re-apply the current filters and sort order to the input faces list."""
    list_widget = getattr(main_window, "inputFacesList", None)
    if list_widget is None:
        return

    width_slider = getattr(main_window, "inputFacesWidthSlider", None)
    height_slider = getattr(main_window, "inputFacesHeightSlider", None)
    width = (width_slider.value() or 0) if width_slider is not None else 0
    height = (height_slider.value() or 0) if height_slider is not None else 0
    min_dimension = (
        sortable_widgets.SortableImageDimension(width, height)
        if (width or height)
        else None
    )
    if hasattr(list_widget, "setMinImageDimension"):
        list_widget.setMinImageDimension(min_dimension)

    dir_btn = getattr(main_window, "sortInputFacesDirectionButton", None)
    sort_order = (
        QtCore.Qt.SortOrder.DescendingOrder
        if (dir_btn is not None and dir_btn.isChecked())
        else QtCore.Qt.SortOrder.AscendingOrder
    )
    sort_combo = getattr(main_window, "inputFacesSortComboBox", None)
    sort_mode = (
        sort_combo.currentData()
        if sort_combo is not None
        else sortable_widgets.SortingMode.Alphabetical
    )
    if sort_mode is None:
        sort_mode = sortable_widgets.SortingMode.Alphabetical

    if hasattr(list_widget, "apply_sort"):
        list_widget.apply_sort(sort_mode, sort_order)
    else:
        if hasattr(list_widget, "setSortingMode"):
            list_widget.setSortingMode(sort_mode)
        list_widget.sortItems(sort_order)

    filter_actions.filter_input_faces(main_window)


def refresh_input_faces_dimension_slider_bounds(main_window: "MainWindow") -> None:
    """Dynamically fit min-width / min-height sliders to the loaded input face bounds."""
    list_widget = getattr(main_window, "inputFacesList", None)
    w_slider = getattr(main_window, "inputFacesWidthSlider", None)
    w_spin = getattr(main_window, "inputFacesWidthSpinBox", None)
    h_slider = getattr(main_window, "inputFacesHeightSlider", None)
    h_spin = getattr(main_window, "inputFacesHeightSpinBox", None)
    if (
        list_widget is None
        or w_slider is None
        or w_spin is None
        or h_slider is None
        or h_spin is None
    ):
        return

    max_w = 0
    max_h = 0
    if isinstance(list_widget, sortable_widgets.SortableListWidget):
        for item in list_widget.sortable_items():
            dim = item.imageDimension()
            if dim is not None:
                max_w = max(max_w, int(dim.width))
                max_h = max(max_h, int(dim.height))

    cur_w = int(w_slider.value())
    cur_h = int(h_slider.value())
    bound_w = max(max_w, cur_w, 1) if max_w > 0 else max(7680, cur_w)
    bound_h = max(max_h, cur_h, 1) if max_h > 0 else max(4320, cur_h)

    with (
        QtCore.QSignalBlocker(w_slider),
        QtCore.QSignalBlocker(w_spin),
        QtCore.QSignalBlocker(h_slider),
        QtCore.QSignalBlocker(h_spin),
    ):
        w_slider.setRange(0, bound_w)
        w_slider.setSingleStep(max(1, bound_w // 100))
        w_spin.setRange(0, bound_w)
        h_slider.setRange(0, bound_h)
        h_slider.setSingleStep(max(1, bound_h // 100))
        h_spin.setRange(0, bound_h)


def update_input_faces_folder_button_tooltip(main_window: "MainWindow") -> None:
    btn = getattr(main_window, "buttonInputFacesPath", None)
    if btn is None:
        return
    folders = list(getattr(main_window, "_loaded_input_face_folder_paths", None) or [])
    drops = list(getattr(main_window, "_dropped_input_face_paths", None) or [])
    lines: list[str] = []
    if folders:
        lines.append("Loaded Input Face Folders:")
        lines.extend(f"  • {f}" for f in folders)
    if drops:
        lines.append(f"Drag & Drop: {len(drops)} file(s)")
    btn.setToolTip("\n".join(lines) if lines else "Choose Input Faces Folder")


def on_input_faces_subfolders_toggled(main_window: "MainWindow", checked: bool) -> None:
    """Apply the Input Faces panel's recursion choice and reload its folders."""
    from app.ui.widgets.actions import list_view_actions, video_control_actions

    main_window.control["InputFacesFolderRecursiveToggle"] = bool(checked)
    if getattr(
        main_window, "_loaded_input_face_folder_paths", None
    ) and not video_control_actions.is_issue_scan_active(main_window):
        list_view_actions.reload_loaded_input_face_folders(main_window)


def handle_dropped_input_face_paths(
    main_window: "MainWindow", paths: list[str]
) -> None:
    from app.ui.widgets.actions import list_view_actions, video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "load input faces"
    ):
        return

    dropped_folders: list[str] = []
    dropped_files: list[str] = []
    for raw in paths:
        if not raw:
            continue
        p = os.path.normpath(raw)
        if os.path.isdir(p):
            dropped_folders.append(p)
        elif misc_helpers.is_image_file(p):
            dropped_files.append(p)
        else:
            print(f"[ERROR] Drop: {p} is not an Image or Folder")

    if dropped_folders or dropped_files:
        list_view_actions.load_dropped_input_faces(
            main_window, dropped_folders, dropped_files
        )


def on_input_face_item_clicked(
    main_window: "MainWindow", item: QtWidgets.QListWidgetItem
) -> None:
    """Forward left-click to the underlying InputFaceCardButton so Click/Ctrl/Shift work."""
    if isinstance(item, sortable_widgets.FolderHeaderListWidgetItem):
        return
    if not isinstance(item, sortable_widgets.SortableListWidgetItem):
        return
    card_btn = item.cardButton()
    if card_btn is not None:
        card_btn.click()


def _btn_has_file(btn: Any) -> bool:
    media_path = getattr(btn, "media_path", None)
    return bool(media_path and os.path.exists(str(media_path)))


def _remove_input_face_buttons(
    main_window: "MainWindow",
    buttons: list[Any],
    *,
    to_trash: bool = False,
) -> None:
    from app.ui.widgets.actions import (
        face_set_actions,
        list_view_actions,
        video_control_actions,
    )

    if video_control_actions.block_if_issue_scan_active(
        main_window, "delete input faces" if to_trash else "remove input faces"
    ):
        return
    if not buttons:
        return

    # The photos of the Face Sets stay on the disk; only their cards are removed.
    stored = face_set_actions.stored_photos(main_window, buttons) if to_trash else {}
    if to_trash and not main_window.control.get("SkipClearConfirmationToggle", False):
        file_count = sum(
            1
            for b in buttons
            if getattr(b, "media_path", None) not in stored and _btn_has_file(b)
        )
        if file_count > 0 or stored:
            note = face_set_actions.stored_photos_note(stored)
            if not list_view_actions._confirm_panel_clear(
                main_window,
                "Delete Face Files to Recycle Bin",
                f"Send {file_count} face image file(s) to the recycle bin?\n\n"
                "Files will be moved to the system trash."
                + (f"\n\n{note}" if note else ""),
            ):
                return
    else:
        face_set_actions.tell_photos_kept(main_window, stored)

    faces_list = getattr(main_window, "inputFacesList", None)
    was_removed = False
    failed_trash_count = 0
    if isinstance(faces_list, sortable_widgets.SortableListWidget):
        items_to_remove: list[sortable_widgets.SortableListWidgetItem] = []
        removed_face_ids: list[str] = []
        dropped_norms_to_remove: set[str] = set()
        touched_folder_keys: set[str] = set()
        for btn in list(buttons):
            media_path = getattr(btn, "media_path", None)
            if (
                to_trash
                and media_path
                and media_path not in stored
                and os.path.exists(media_path)
            ):
                try:
                    send2trash(media_path)
                    print(f"[INFO] {media_path} has been sent to the trash.")
                except Exception as exc:
                    print(f"[ERROR] Failed to trash {media_path}: {exc}")
                    failed_trash_count += 1
                    continue
            btn.remove_kv_data_file()
            if hasattr(btn, "kv_map"):
                btn.kv_map = None
            if hasattr(btn, "kv_alignment"):
                btn.kv_alignment = None
            if hasattr(btn, "cropped_face"):
                btn.cropped_face = None
            if hasattr(btn, "embedding_store") and isinstance(
                btn.embedding_store, dict
            ):
                btn.embedding_store.clear()
            list_item = getattr(btn, "list_item", None)
            if (
                isinstance(list_item, sortable_widgets.SortableListWidgetItem)
                and faces_list.row(list_item) >= 0
            ):
                items_to_remove.append(list_item)
                removed_face_ids.append(btn.face_id)
                main_window.input_faces.pop(btn.face_id, None)
                if (
                    getattr(btn, "folder_key", "")
                    == sortable_widgets.DRAG_DROP_FOLDER_KEY
                    and media_path
                ):
                    dropped_norms_to_remove.add(
                        os.path.normcase(os.path.normpath(media_path))
                    )
                elif getattr(btn, "folder_key", ""):
                    touched_folder_keys.add(btn.folder_key)
                was_removed = True

        if items_to_remove:
            faces_list.remove_media_items(items_to_remove)
        if dropped_norms_to_remove:
            dropped_paths = getattr(main_window, "_dropped_input_face_paths", None)
            if isinstance(dropped_paths, list):
                main_window._dropped_input_face_paths = [
                    p
                    for p in dropped_paths
                    if os.path.normcase(os.path.normpath(p))
                    not in dropped_norms_to_remove
                ]
        if touched_folder_keys:
            loaded = list(
                getattr(main_window, "_loaded_input_face_folder_paths", None) or []
            )
            remaining_folders = [
                f for f in loaded if faces_list.has_any_items_under_folder(f)
            ]
            if len(remaining_folders) != len(loaded):
                main_window._loaded_input_face_folder_paths = remaining_folders
                main_window.last_input_media_folder_path = (
                    remaining_folders[-1] if remaining_folders else ""
                )
                list_view_actions._sync_input_faces_path_line_edit(main_window)
        if removed_face_ids:
            for target_face in (
                getattr(main_window, "target_faces", None) or {}
            ).values():
                changed = False
                for fid in removed_face_ids:
                    if target_face.assigned_input_faces.pop(fid, None) is not None:
                        changed = True
                if changed:
                    target_face.calculate_assigned_input_embedding()
    else:
        for btn in list(buttons):
            media_path = getattr(btn, "media_path", None)
            if (
                to_trash
                and media_path
                and media_path not in stored
                and os.path.exists(media_path)
            ):
                try:
                    send2trash(media_path)
                    print(f"[INFO] {media_path} has been sent to the trash.")
                except Exception as exc:
                    print(f"[ERROR] Failed to trash {media_path}: {exc}")
                    failed_trash_count += 1
                    continue
            btn.remove_kv_data_file()
            if hasattr(btn, "kv_map"):
                btn.kv_map = None
            if hasattr(btn, "kv_alignment"):
                btn.kv_alignment = None
            if hasattr(btn, "cropped_face"):
                btn.cropped_face = None
            if hasattr(btn, "embedding_store") and isinstance(
                btn.embedding_store, dict
            ):
                btn.embedding_store.clear()
            if btn._remove_face_from_lists():
                was_removed = True

    if failed_trash_count > 0:
        try:
            common_widget_actions.create_and_show_toast_message(
                main_window,
                "Delete Incomplete",
                f"Could not move {failed_trash_count} file(s) to recycle bin; remaining cards were kept.",
                style_type="warning",
            )
        except Exception:
            pass

    if was_removed:
        common_widget_actions.refresh_frame(main_window)
        refresh_input_faces_dimension_slider_bounds(main_window)
        update_input_faces_folder_button_tooltip(main_window)
        if not main_window.input_faces:
            main_window.placeholder_update_signal.emit(
                main_window.inputFacesList, False
            )


def _remove_input_face_folder_group(
    main_window: "MainWindow", folder_key: str, *, to_trash: bool = False
) -> None:
    from app.ui.widgets.actions import list_view_actions

    list_widget = main_window.inputFacesList
    if not isinstance(list_widget, sortable_widgets.SortableListWidget):
        return
    group_items = list_widget.media_items_in_folder(folder_key)
    group_buttons = [btn for it in group_items if (btn := it.cardButton()) is not None]
    _remove_input_face_buttons(main_window, group_buttons, to_trash=to_trash)

    remaining = list_widget.media_items_in_folder(folder_key)
    if not remaining:
        list_widget.remove_folder_group(folder_key)
        if folder_key == sortable_widgets.DRAG_DROP_FOLDER_KEY:
            main_window._dropped_input_face_paths = []
        else:
            loaded = list(
                getattr(main_window, "_loaded_input_face_folder_paths", None) or []
            )
            remaining_folders = [
                f for f in loaded if list_widget.has_any_items_under_folder(f)
            ]
            main_window._loaded_input_face_folder_paths = remaining_folders
            main_window.last_input_media_folder_path = (
                remaining_folders[-1] if remaining_folders else ""
            )
        list_view_actions._sync_input_faces_path_line_edit(main_window)
        update_input_faces_folder_button_tooltip(main_window)


def show_input_faces_context_menu(
    main_window: "MainWindow", position: QtCore.QPoint
) -> None:
    from app.ui.widgets.actions import (
        face_set_actions,
        list_view_actions,
        video_control_actions,
    )

    list_widget = main_window.inputFacesList
    scan_active = video_control_actions.is_issue_scan_active(main_window)
    clicked_item = list_widget.itemAt(position)
    menu = QtWidgets.QMenu(list_widget)

    if isinstance(clicked_item, sortable_widgets.FolderHeaderListWidgetItem):
        folder_key = clicked_item.folderKey()
        group_items = (
            list_widget.media_items_in_folder(folder_key)
            if isinstance(list_widget, sortable_widgets.SortableListWidget)
            else []
        )
        group_buttons = [
            btn for it in group_items if (btn := it.cardButton()) is not None
        ]

        if group_buttons:
            embed_group_action = QtGui.QAction(
                f"Create embedding from folder faces ({len(group_buttons)})", menu
            )
            embed_group_action.setEnabled(not scan_active)
            embed_group_action.triggered.connect(
                partial(
                    group_buttons[0].create_embedding_from_selected_faces,
                    faces_override=group_buttons,
                )
            )
            menu.addAction(embed_group_action)

        if folder_key != sortable_widgets.DRAG_DROP_FOLDER_KEY and os.path.isdir(
            folder_key
        ):
            open_folder_action = QtGui.QAction("Open folder in file explorer", menu)
            open_folder_action.triggered.connect(
                partial(
                    list_view_actions._open_folder_in_file_manager,
                    main_window,
                    folder_key,
                )
            )
            menu.addAction(open_folder_action)

        remove_group_action = QtGui.QAction(
            f"Remove folder from list ({len(group_buttons)})", menu
        )
        remove_group_action.setEnabled(not scan_active and bool(group_buttons))
        remove_group_action.triggered.connect(
            partial(
                _remove_input_face_folder_group,
                main_window,
                folder_key,
                to_trash=False,
            )
        )
        menu.addAction(remove_group_action)

        has_group_files = any(_btn_has_file(b) for b in group_buttons)
        delete_group_action = QtGui.QAction("Delete folder files to recycle bin", menu)
        delete_group_action.setEnabled(not scan_active and has_group_files)
        delete_group_action.triggered.connect(
            partial(
                _remove_input_face_folder_group,
                main_window,
                folder_key,
                to_trash=True,
            )
        )
        menu.addAction(delete_group_action)
        menu.addSeparator()

    elif isinstance(clicked_item, sortable_widgets.SortableListWidgetItem):
        clicked_btn = clicked_item.cardButton()
        if clicked_btn is not None:
            checked_buttons = [
                b for b in (main_window.input_faces or {}).values() if b.isChecked()
            ]
            if clicked_btn.isChecked() and len(checked_buttons) > 1:
                target_buttons = checked_buttons
            else:
                target_buttons = [clicked_btn]

            embed_action = QtGui.QAction("Create embedding from selected faces", menu)
            embed_action.setEnabled(not scan_active)
            embed_action.triggered.connect(
                clicked_btn.create_embedding_from_selected_faces
            )
            menu.addAction(embed_action)

            face_set_action = QtGui.QAction("Save selected faces as a Face Set", menu)
            face_set_action.setEnabled(not scan_active)
            face_set_action.triggered.connect(
                lambda: face_set_actions.save_selected_faces(
                    main_window, None if clicked_btn.isChecked() else [clicked_btn]
                )
            )
            menu.addAction(face_set_action)

            count = len(target_buttons)
            remove_label = (
                "Remove from list"
                if count == 1
                else f"Remove {count} selected faces from list"
            )
            remove_action = QtGui.QAction(remove_label, menu)
            remove_action.setEnabled(not scan_active)
            remove_action.triggered.connect(
                partial(
                    _remove_input_face_buttons,
                    main_window,
                    target_buttons,
                    to_trash=False,
                )
            )
            menu.addAction(remove_action)

            has_real_files = any(_btn_has_file(b) for b in target_buttons)
            delete_label = (
                "Delete file to recycle bin"
                if count == 1
                else f"Delete {count} selected files to recycle bin"
            )
            delete_action = QtGui.QAction(delete_label, menu)
            delete_action.setEnabled(not scan_active and has_real_files)
            delete_action.triggered.connect(
                partial(
                    _remove_input_face_buttons,
                    main_window,
                    target_buttons,
                    to_trash=True,
                )
            )
            menu.addAction(delete_action)

            if count == 1 and _btn_has_file(clicked_btn):
                open_loc_action = QtGui.QAction("Open file location", menu)
                open_loc_action.triggered.connect(
                    clicked_btn.open_target_path_by_explorer
                )
                menu.addAction(open_loc_action)

            menu.addSeparator()

    # Global panel actions
    clear_action = QtGui.QAction("Clear All Faces", menu)
    clear_action.setEnabled(bool(main_window.input_faces) and not scan_active)
    clear_action.triggered.connect(
        partial(list_view_actions.clear_all_input_faces, main_window)
    )
    menu.addAction(clear_action)

    has_any_files = any(
        _btn_has_file(b) for b in (main_window.input_faces or {}).values()
    )
    delete_all_action = QtGui.QAction("⚠ Delete all face files to recycle bin", menu)
    delete_all_action.setEnabled(has_any_files and not scan_active)
    delete_all_action.triggered.connect(
        partial(list_view_actions.delete_all_input_faces_to_trash, main_window)
    )
    menu.addAction(delete_all_action)

    menu.exec(list_widget.viewport().mapToGlobal(position))
