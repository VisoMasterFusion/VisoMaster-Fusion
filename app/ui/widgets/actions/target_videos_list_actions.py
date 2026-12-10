from __future__ import annotations

import os
from functools import partial
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui, QtWidgets
from send2trash import send2trash
from shiboken6 import isValid

from app.helpers import miscellaneous as misc_helpers
from app.ui.widgets import sortable_widgets
from app.ui.widgets.actions import filter_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


def _item_has_real_file(item: sortable_widgets.SortableListWidgetItem) -> bool:
    btn = item.cardButton()
    if btn is None or getattr(btn, "is_webcam", False):
        return False
    media_path = getattr(btn, "media_path", None)
    return bool(media_path and os.path.exists(media_path))


def _set_value_blocking_signals(
    source_widget: QtWidgets.QSlider | QtWidgets.QSpinBox,
    dest_widget: QtWidgets.QSlider | QtWidgets.QSpinBox,
    value: int,
) -> None:
    """Mirror a value between a slider and its spin box without ping-ponging."""
    with QtCore.QSignalBlocker(source_widget):
        with QtCore.QSignalBlocker(dest_widget):
            dest_widget.setValue(value)


def _set_layout_widgets_visible(layout: QtWidgets.QLayout, checked: bool) -> None:
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item is None:
            continue
        if widget := item.widget():
            widget.setVisible(checked)
        elif child_layout := item.layout():
            _set_layout_widgets_visible(child_layout, checked)


def update_target_videos_search_reset(main_window: "MainWindow", text: str) -> None:
    """Only offer the reset button while there is something to reset."""
    reset_btn = getattr(main_window, "targetVideosSearchResetButton", None)
    if reset_btn is not None:
        reset_btn.setEnabled(bool(text and text.strip()))


def toggle_target_video_filters_sorting(
    main_window: "MainWindow", *, apply_filter: bool = True
) -> None:
    filter_btn = getattr(main_window, "targetVideosFilterMenuButton", None)
    checked = bool(filter_btn.isChecked()) if filter_btn is not None else False
    container = getattr(main_window, "targetVideosFilterContainer", None)
    if container is not None:
        container.setVisible(checked)
    else:
        layout_a = getattr(main_window, "horizontalLayout_9a", None)
        if layout_a is not None:
            _set_layout_widgets_visible(layout_a, checked)
        layout_b = getattr(main_window, "horizontalLayout_9b_gridLayout_3", None)
        if layout_b is not None:
            _set_layout_widgets_visible(layout_b, checked)
    if apply_filter:
        filter_actions.filter_target_videos(main_window)

    dock = getattr(main_window, "input_Target_DockWidget", None)
    if dock is not None:
        dock.setMinimumWidth(0)
        content = dock.widget()
        if content:
            content.setMinimumWidth(0)


def current_sort_needs_metadata(main_window: "MainWindow") -> bool:
    combo = getattr(main_window, "targetVideosSortComboBox", None)
    if combo is None:
        return False
    sort_mode = combo.currentData()
    return sort_mode in {
        sortable_widgets.SortingMode.ImageDimension,
        sortable_widgets.SortingMode.ImagePixels,
        sortable_widgets.SortingMode.VideoLength,
    }


def sort_target_videos(
    main_window: "MainWindow", *args, apply_filter: bool = True, **kwargs
) -> None:
    """Re-apply the current filters and sort order to the target media list."""
    list_widget = getattr(main_window, "targetVideosList", None)
    if list_widget is None:
        return

    # Minimum image dimensions to keep an item visible.
    width_slider = getattr(main_window, "targetVideosWidthSlider", None)
    height_slider = getattr(main_window, "targetVideosHeightSlider", None)
    width = (width_slider.value() or 0) if width_slider is not None else 0
    height = (height_slider.value() or 0) if height_slider is not None else 0
    min_dimension = (
        sortable_widgets.SortableImageDimension(width, height)
        if (width or height)
        else None
    )
    if hasattr(list_widget, "setMinImageDimension"):
        list_widget.setMinImageDimension(min_dimension)

    dir_btn = getattr(main_window, "sortTargetVideosDirectionButton", None)
    sort_order = (
        QtCore.Qt.SortOrder.DescendingOrder
        if (dir_btn is not None and dir_btn.isChecked())
        else QtCore.Qt.SortOrder.AscendingOrder
    )
    sort_combo = getattr(main_window, "targetVideosSortComboBox", None)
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

    if apply_filter:
        filter_actions.filter_target_videos(main_window)

    selected = getattr(main_window, "selected_video_button", None)
    selected_item = getattr(selected, "list_item", None) if selected else None
    if (
        selected_item is not None
        and (
            not isinstance(selected_item, QtWidgets.QListWidgetItem)
            or isValid(selected_item)
        )
        and list_widget.row(selected_item) >= 0
        and not selected_item.isHidden()
    ):
        list_widget.scrollToItem(
            selected_item,
            QtWidgets.QAbstractItemView.ScrollHint.EnsureVisible,
        )


def refresh_target_dimension_slider_bounds(main_window: "MainWindow") -> None:
    """Dynamically fit min-width / min-height sliders to the loaded media bounds."""
    list_widget = getattr(main_window, "targetVideosList", None)
    w_slider = getattr(main_window, "targetVideosWidthSlider", None)
    w_spin = getattr(main_window, "targetVideosWidthSpinBox", None)
    h_slider = getattr(main_window, "targetVideosHeightSlider", None)
    h_spin = getattr(main_window, "targetVideosHeightSpinBox", None)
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


def update_target_folder_button_tooltip(main_window: "MainWindow") -> None:
    btn = getattr(main_window, "buttonTargetVideosPath", None)
    if btn is None:
        return
    folders = list(getattr(main_window, "_loaded_target_folder_paths", None) or [])
    drops = list(getattr(main_window, "_dropped_target_file_paths", None) or [])
    lines: list[str] = []
    if folders:
        lines.append("Loaded Target Media Folders:")
        lines.extend(f"  • {f}" for f in folders)
    if drops:
        lines.append(f"Drag & Drop: {len(drops)} file(s)")
    btn.setToolTip("\n".join(lines) if lines else "Choose Target Media Folder")


def on_target_subfolders_toggled(
    main_window: "MainWindow",
    checked: bool,
    *,
    from_settings: bool = False,
) -> None:
    """Bidirectionally sync the inline Subfolders checkbox with Settings -> Misc."""
    from app.ui.widgets.actions import list_view_actions, video_control_actions

    checked = bool(checked)
    if getattr(main_window, "_syncing_target_subfolders", False):
        return
    main_window._syncing_target_subfolders = True
    try:
        if hasattr(main_window, "control") and isinstance(main_window.control, dict):
            main_window.control["TargetMediaFolderRecursiveToggle"] = checked

        inline_cb = getattr(main_window, "targetVideosSubfoldersCheckBox", None)
        if inline_cb is not None and inline_cb.isChecked() != checked:
            with QtCore.QSignalBlocker(inline_cb):
                inline_cb.setChecked(checked)

        if not from_settings:
            param_widgets = getattr(main_window, "parameter_widgets", None) or {}
            settings_toggle = param_widgets.get("TargetMediaFolderRecursiveToggle")
            if settings_toggle is not None and hasattr(settings_toggle, "isChecked"):
                if settings_toggle.isChecked() != checked:
                    with QtCore.QSignalBlocker(settings_toggle):
                        settings_toggle.setChecked(checked)
    finally:
        main_window._syncing_target_subfolders = False

    # Rescan loaded folders if any are loaded and no issue scan is blocking
    loaded_folders = list(
        getattr(main_window, "_loaded_target_folder_paths", None) or []
    )
    if loaded_folders and not video_control_actions.is_issue_scan_active(main_window):
        list_view_actions.reload_loaded_target_folders(main_window)


def handle_dropped_target_paths(main_window: "MainWindow", paths: list[str]) -> None:
    from app.ui.widgets.actions import list_view_actions, video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "change target media"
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
        elif misc_helpers.is_image_file(p) or misc_helpers.is_video_file(p):
            dropped_files.append(p)
        else:
            print(f"[ERROR] Drop: {p} is not a Video, Image, or Folder")

    if dropped_folders or dropped_files:
        list_view_actions.load_dropped_target_media(
            main_window, dropped_folders, dropped_files
        )


def on_target_item_clicked(
    main_window: "MainWindow", item: QtWidgets.QListWidgetItem
) -> None:
    """Plain left-click activates the media; Ctrl/Shift preserves multi-selection."""
    if isinstance(item, sortable_widgets.FolderHeaderListWidgetItem):
        return
    if not isinstance(item, sortable_widgets.SortableListWidgetItem):
        return
    modifiers = QtWidgets.QApplication.keyboardModifiers()
    if modifiers & (
        QtCore.Qt.KeyboardModifier.ControlModifier
        | QtCore.Qt.KeyboardModifier.ShiftModifier
    ):
        return
    card_btn = item.cardButton()
    if card_btn is not None:
        card_btn.click()


def _remove_target_items(
    main_window: "MainWindow",
    items: list[sortable_widgets.SortableListWidgetItem],
    *,
    to_trash: bool = False,
) -> None:
    from app.ui.widgets.actions import list_view_actions, video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "delete target media" if to_trash else "remove target media"
    ):
        return
    if not items:
        return

    if to_trash and not main_window.control.get("SkipClearConfirmationToggle", False):
        file_count = sum(1 for it in items if _item_has_real_file(it))
        if file_count > 0:
            if not list_view_actions._confirm_panel_clear(
                main_window,
                "Delete Files to Recycle Bin",
                f"Send {file_count} file(s) to the recycle bin?\n\n"
                "Files will be moved to the system trash.",
            ):
                return

    if to_trash:
        tl = getattr(main_window, "timelineContainer", None)
        thumb_track = getattr(tl, "thumbnail_track", None) if tl is not None else None
        if thumb_track is not None and hasattr(thumb_track, "stop_workers"):
            try:
                thumb_track.stop_workers()
            except Exception:
                pass
        vp = getattr(main_window, "video_processor", None)
        media_pipeline = getattr(vp, "media_pipeline", None) if vp is not None else None
        if media_pipeline is not None and hasattr(
            media_pipeline, "release_live_sound_source"
        ):
            try:
                media_pipeline.release_live_sound_source()
            except Exception:
                pass

    list_widget = getattr(main_window, "targetVideosList", None)
    use_batch = isinstance(list_widget, sortable_widgets.SortableListWidget)
    items_to_remove: list[sortable_widgets.SortableListWidgetItem] = []
    dropped_norms_to_remove: set[str] = set()
    touched_folder_keys: set[str] = set()
    failed_trash_count = 0

    for item in list(items):
        btn = item.cardButton()
        if btn is None:
            continue
        is_selected_btn = main_window.selected_video_button is btn
        # Release any open video capture handles BEFORE send2trash on Windows so
        # open file handles do not cause sharing violations, while keeping the card
        # selected/intact if send2trash fails.
        if to_trash:
            if is_selected_btn:
                vp = getattr(main_window, "video_processor", None)
                if vp is not None:
                    try:
                        if hasattr(vp, "stop_processing"):
                            vp.stop_processing(refresh_current_frame=False)
                    except Exception:
                        pass
                    vp_cap = getattr(vp, "media_capture", None)
                    if vp_cap is not None and vp_cap is not False:
                        try:
                            misc_helpers.release_capture(vp_cap)
                        except Exception:
                            pass
                        vp.media_capture = False
            cap = getattr(btn, "media_capture", None)
            if cap is not None and cap is not False:
                try:
                    misc_helpers.release_capture(cap)
                except Exception:
                    pass
                btn.media_capture = False
            if (
                not getattr(btn, "is_webcam", False)
                and btn.media_path
                and os.path.exists(btn.media_path)
            ):
                try:
                    send2trash(btn.media_path)
                    print(f"[INFO] {btn.media_path} has been sent to the trash.")
                except Exception as exc:
                    print(f"[ERROR] Failed to trash {btn.media_path}: {exc}")
                    failed_trash_count += 1
                    continue
        else:
            if not is_selected_btn:
                cap = getattr(btn, "media_capture", None)
                if cap is not None and cap is not False:
                    try:
                        misc_helpers.release_capture(cap)
                    except Exception:
                        pass
                    btn.media_capture = False

        if is_selected_btn and main_window.selected_video_button is btn:
            btn.deselect_currently_selected_video(main_window)

        if use_batch:
            main_window.target_videos.pop(btn.media_id, None)
            if (
                btn.folder_key == sortable_widgets.DRAG_DROP_FOLDER_KEY
                and btn.media_path
            ):
                dropped_norms_to_remove.add(
                    os.path.normcase(os.path.normpath(btn.media_path))
                )
            elif btn.folder_key:
                touched_folder_keys.add(btn.folder_key)
            items_to_remove.append(item)
        else:
            if hasattr(btn, "remove_target_media_from_list"):
                btn.remove_target_media_from_list()
            else:
                media_id = getattr(btn, "media_id", None)
                if media_id is not None:
                    main_window.target_videos.pop(media_id, None)
                btn.deleteLater()

    if isinstance(list_widget, sortable_widgets.SortableListWidget) and items_to_remove:
        list_widget.remove_media_items(items_to_remove)
        if dropped_norms_to_remove:
            dropped_paths = getattr(main_window, "_dropped_target_file_paths", None)
            if isinstance(dropped_paths, list):
                main_window._dropped_target_file_paths = [
                    p
                    for p in dropped_paths
                    if os.path.normcase(os.path.normpath(p))
                    not in dropped_norms_to_remove
                ]
        if touched_folder_keys:
            loaded = list(
                getattr(main_window, "_loaded_target_folder_paths", None) or []
            )
            remaining_folders = [
                f for f in loaded if list_widget.has_any_items_under_folder(f)
            ]
            if len(remaining_folders) != len(loaded):
                main_window._loaded_target_folder_paths = remaining_folders
                main_window.last_target_media_folder_path = (
                    remaining_folders[-1] if remaining_folders else ""
                )
                list_view_actions._sync_target_path_line_edit(main_window)
        if not main_window.target_videos:
            main_window.placeholder_update_signal.emit(list_widget, False)

    if failed_trash_count > 0:
        try:
            from app.ui.widgets.actions import common_actions as common_widget_actions

            common_widget_actions.create_and_show_toast_message(
                main_window,
                "Delete Incomplete",
                f"Could not move {failed_trash_count} file(s) to recycle bin; remaining cards were kept.",
                style_type="warning",
            )
        except Exception:
            pass

    refresh_target_dimension_slider_bounds(main_window)
    update_target_folder_button_tooltip(main_window)


def _remove_target_folder_group(
    main_window: "MainWindow", folder_key: str, *, to_trash: bool = False
) -> None:
    from app.ui.widgets.actions import list_view_actions

    list_widget = main_window.targetVideosList
    if not isinstance(list_widget, sortable_widgets.SortableListWidget):
        return
    group_items = list_widget.media_items_in_folder(folder_key)
    _remove_target_items(main_window, group_items, to_trash=to_trash)

    # Prune folder tracking if no remaining items belong to this folder
    remaining = list_widget.media_items_in_folder(folder_key)
    if not remaining:
        list_widget.remove_folder_group(folder_key)
        if folder_key == sortable_widgets.DRAG_DROP_FOLDER_KEY:
            main_window._dropped_target_file_paths = []
        else:
            loaded = list(
                getattr(main_window, "_loaded_target_folder_paths", None) or []
            )
            remaining_folders = [
                f for f in loaded if list_widget.has_any_items_under_folder(f)
            ]
            main_window._loaded_target_folder_paths = remaining_folders
            main_window.last_target_media_folder_path = (
                remaining_folders[-1] if remaining_folders else ""
            )
        list_view_actions._sync_target_path_line_edit(main_window)
        update_target_folder_button_tooltip(main_window)


def show_target_context_menu(
    main_window: "MainWindow", position: QtCore.QPoint
) -> None:
    from app.ui.widgets.actions import list_view_actions, video_control_actions

    list_widget = main_window.targetVideosList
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
            f"Remove folder from list ({len(group_items)})", menu
        )
        remove_group_action.setEnabled(not scan_active and bool(group_items))
        remove_group_action.triggered.connect(
            partial(
                _remove_target_folder_group,
                main_window,
                folder_key,
                to_trash=False,
            )
        )
        menu.addAction(remove_group_action)

        has_group_files = any(_item_has_real_file(it) for it in group_items)
        delete_group_action = QtGui.QAction("Delete folder files to recycle bin", menu)
        delete_group_action.setEnabled(not scan_active and has_group_files)
        delete_group_action.triggered.connect(
            partial(
                _remove_target_folder_group,
                main_window,
                folder_key,
                to_trash=True,
            )
        )
        menu.addAction(delete_group_action)
        menu.addSeparator()

    elif isinstance(clicked_item, sortable_widgets.SortableListWidgetItem):
        selected_items = [
            it
            for it in list_widget.selectedItems()
            if isinstance(it, sortable_widgets.SortableListWidgetItem)
        ]
        if clicked_item not in selected_items:
            target_items = [clicked_item]
        else:
            target_items = selected_items

        count = len(target_items)
        remove_label = (
            "Remove from list" if count == 1 else f"Remove {count} items from list"
        )
        remove_action = QtGui.QAction(remove_label, menu)
        remove_action.setEnabled(not scan_active)
        remove_action.triggered.connect(
            partial(_remove_target_items, main_window, target_items, to_trash=False)
        )
        menu.addAction(remove_action)

        has_real_files = any(_item_has_real_file(it) for it in target_items)
        delete_label = (
            "Delete file to recycle bin"
            if count == 1
            else f"Delete {count} files to recycle bin"
        )
        delete_action = QtGui.QAction(delete_label, menu)
        delete_action.setEnabled(not scan_active and has_real_files)
        delete_action.triggered.connect(
            partial(_remove_target_items, main_window, target_items, to_trash=True)
        )
        menu.addAction(delete_action)

        if count == 1:
            btn = target_items[0].cardButton()
            media_path = getattr(btn, "media_path", None) if btn is not None else None
            if (
                btn is not None
                and not getattr(btn, "is_webcam", False)
                and media_path
                and os.path.exists(media_path)
            ):
                open_loc_action = QtGui.QAction("Open file location", menu)
                open_loc_action.triggered.connect(btn.open_target_path_by_explorer)
                menu.addAction(open_loc_action)

        menu.addSeparator()

    # Global panel actions
    clear_action = QtGui.QAction("Clear All Media", menu)
    clear_action.setEnabled(bool(main_window.target_videos) and not scan_active)
    clear_action.triggered.connect(
        partial(list_view_actions.clear_all_target_media, main_window)
    )
    menu.addAction(clear_action)

    has_any_files = any(
        not getattr(b, "is_webcam", False)
        and bool(getattr(b, "media_path", None))
        and os.path.exists(str(b.media_path))
        for b in (main_window.target_videos or {}).values()
    )
    delete_all_action = QtGui.QAction("⚠ Delete all files to recycle bin", menu)
    delete_all_action.setEnabled(has_any_files and not scan_active)
    delete_all_action.triggered.connect(
        partial(list_view_actions.delete_all_target_media_to_trash, main_window)
    )
    menu.addAction(delete_all_action)

    menu.exec(list_widget.viewport().mapToGlobal(position))


# --- Ctrl + mouse wheel compatibility shim ----------------------------------
# CardManager now natively handles Ctrl+Wheel smooth zoom for both panels.
def install_target_thumbnail_zoom(main_window: "MainWindow") -> None:
    """Kept as a compatibility entry point; CardManager owns Ctrl+Wheel zoom."""
    main_window._target_thumb_zoom_installed = True
