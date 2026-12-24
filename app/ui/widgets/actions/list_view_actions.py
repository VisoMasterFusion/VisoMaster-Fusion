import gc
import os
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from PySide6 import QtCore, QtGui, QtWidgets

import app.helpers.miscellaneous as misc_helpers
from app.helpers.app_metadata import AppDisplayMetadata, get_app_display_metadata
from app.processors.utils import platform_support
from app.ui.widgets import sortable_widgets, ui_workers, widget_components
from app.ui.widgets.actions import card_actions, filter_actions
from app.ui.widgets.actions import common_actions as common_widget_actions

if TYPE_CHECKING:
    from app.helpers.typing_helper import FacesParametersTypes
    from app.ui.main_ui import MainWindow

_WORKER_STOP_TIMEOUT_MS = 1000
_TARGET_BUTTON_SIZE = (85, 85)
_TARGET_BUTTON_MIN = 48
_TARGET_BUTTON_MAX = 256
_SMALL_FACE_BUTTON_SIZE = (70, 70)
_LARGE_FACE_BUTTON_SIZE = (96, 96)
_FACE_BUTTON_SIZE = _SMALL_FACE_BUTTON_SIZE
_EMBED_LIST_HEIGHT = 140
_TARGET_MEDIA_BATCH_SIZE = 24
_TARGET_MEDIA_BATCH_INTERVAL_MS = 1


def _get_target_media_batch_size(pending_count: int) -> int:
    # Adaptive batch sizing: small queue keeps UI very responsive, large queue
    # increases throughput to reduce total drain time.
    if pending_count >= 1500:
        return 64
    if pending_count >= 900:
        return 48
    if pending_count >= 400:
        return 36
    return _TARGET_MEDIA_BATCH_SIZE


def _ensure_target_media_batch_timer(main_window: "MainWindow") -> QtCore.QTimer:
    timer = getattr(main_window, "_target_media_batch_timer", None)
    if timer is None:
        timer = QtCore.QTimer(main_window)
        timer.setSingleShot(True)
        timer.timeout.connect(partial(_flush_target_media_thumbnail_batch, main_window))
        main_window._target_media_batch_timer = timer
    return timer


def _build_target_media_card_and_item(
    main_window: "MainWindow",
    list_widget: QtWidgets.QListWidget,
    q_image,
    *,
    media_path: str,
    file_type: str,
    media_id: str,
    metadata=None,
    is_webcam: bool = False,
    webcam_index: int = -1,
    webcam_backend: int = -1,
    folder_key: str | None = None,
    buttons_list: dict | None = None,
) -> "sortable_widgets.SortableListWidgetItem | None":
    if folder_key is None and isinstance(q_image, QtGui.QImage):
        tagged_key = q_image.text("viso_folder_key")
        if tagged_key:
            folder_key = tagged_key

    if file_type == "error":
        if (
            isinstance(list_widget, sortable_widgets.SortableListWidget)
            and folder_key is not None
        ):
            list_widget.record_skipped_in_folder(folder_key)
        return None

    if folder_key is None:
        if is_webcam:
            folder_key = ""
        elif media_path:
            folder_key = os.path.normpath(os.path.dirname(os.path.abspath(media_path)))
        else:
            folder_key = ""

    if (
        isinstance(list_widget, sortable_widgets.SortableListWidget)
        and not is_webcam
        and media_path
        and list_widget.has_media_item(folder_key, media_path)
    ):
        list_widget.record_skipped_in_folder(folder_key)
        return None

    parent_widget = list_widget if isinstance(list_widget, QtWidgets.QWidget) else None
    if is_webcam:
        button = widget_components.TargetMediaCardButton(
            media_path,
            file_type,
            media_id,
            is_webcam,
            webcam_index,
            webcam_backend,
            use_item_widget=False,
            main_window=main_window,
            parent=parent_widget,
        )
    else:
        button = widget_components.TargetMediaCardButton(
            media_path,
            file_type,
            media_id,
            use_item_widget=False,
            main_window=main_window,
            parent=parent_widget,
        )
    button.hide()
    button.setCheckable(True)

    pixmap = (
        QtGui.QPixmap.fromImage(q_image)
        if isinstance(q_image, QtGui.QImage)
        else q_image
    )
    if pixmap is None:
        pixmap = QtGui.QPixmap()
    target_dict = (
        buttons_list if buttons_list is not None else main_window.target_videos
    )
    target_dict[button.media_id] = button

    list_item = sortable_widgets.SortableListWidgetItem()
    list_item.setFolderPath(folder_key)
    button.folder_key = list_item.folderPath()
    _apply_target_media_item_data(list_item, button, metadata)
    button.list_item = list_item
    button.list_widget = list_widget
    list_item.setCardButton(button)

    display_text = (
        str(media_path) if is_webcam else os.path.basename(str(media_path or ""))
    )
    card_mgr = getattr(main_window, "target_media_card_manager", None)
    if card_mgr is not None:
        card_mgr.prepare_list_item(
            list_item,
            pixmap,
            display_text,
            layout_mode=card_mgr.layout_mode,
        )
    else:
        button_size = QtCore.QSize(*_get_target_button_size(main_window))
        list_item.setSizeHint(button_size)
        list_item.setText(display_text)
        list_item.setIcon(QtGui.QIcon(pixmap))

    return list_item


def _build_input_face_card_and_item(
    main_window: "MainWindow",
    list_widget: QtWidgets.QListWidget,
    q_image,
    *,
    media_path: str,
    cropped_face,
    embedding_store,
    face_id: str,
    folder_key: str | None = None,
    buttons_list: dict | None = None,
) -> "sortable_widgets.SortableListWidgetItem | None":
    src_w = 0
    src_h = 0
    if isinstance(q_image, QtGui.QImage):
        if folder_key is None:
            tagged_key = q_image.text("viso_folder_key")
            if tagged_key:
                folder_key = tagged_key
        try:
            src_w = int(q_image.text("viso_src_w") or 0)
            src_h = int(q_image.text("viso_src_h") or 0)
        except ValueError:
            src_w, src_h = 0, 0

    if folder_key is None:
        folder_key = (
            os.path.normpath(os.path.dirname(os.path.abspath(media_path)))
            if media_path
            else ""
        )

    if (
        isinstance(list_widget, sortable_widgets.SortableListWidget)
        and media_path
        and list_widget.has_media_item(folder_key, media_path)
    ):
        list_widget.record_skipped_in_folder(folder_key)
        return None

    parent_widget = list_widget if isinstance(list_widget, QtWidgets.QWidget) else None
    button = widget_components.InputFaceCardButton(
        media_path,
        cropped_face,
        embedding_store,
        face_id,
        main_window=main_window,
        parent=parent_widget,
    )
    button.hide()
    button.setCheckable(True)

    pixmap = (
        QtGui.QPixmap.fromImage(q_image)
        if isinstance(q_image, QtGui.QImage)
        else q_image
    )
    if pixmap is None:
        pixmap = QtGui.QPixmap()
    faces_dict = buttons_list if buttons_list is not None else main_window.input_faces
    faces_dict[button.face_id] = button

    list_item = sortable_widgets.SortableListWidgetItem()
    list_item.setFileType("image")
    list_item.setFolderPath(folder_key)
    button.folder_key = list_item.folderPath()
    if media_path:
        list_item.setFileInfo(QtCore.QFileInfo(str(media_path)))
    if src_w > 0 and src_h > 0:
        meta = misc_helpers.MediaMetadata(width=src_w, height=src_h)
        list_item.setMediaMetadata(meta)
        list_item.setImageDimension(
            sortable_widgets.SortableImageDimension(src_w, src_h)
        )
    list_item.refresh_tooltip()
    tooltip = list_item.to_tooltip()
    if tooltip:
        button.setToolTip(tooltip)

    button.list_item = list_item
    button.list_widget = list_widget
    list_item.setCardButton(button)

    card_mgr = getattr(main_window, "input_faces_card_manager", None)
    if card_mgr is not None:
        # Input faces keep no 2-line label underneath; hover tooltip suffices
        card_mgr.prepare_list_item(
            list_item,
            pixmap,
            "",
            layout_mode=card_mgr.layout_mode,
        )
    else:
        button_size = QtCore.QSize(*_get_face_button_size(main_window))
        list_item.setSizeHint(button_size)
        list_item.setIcon(QtGui.QIcon(pixmap))

    return list_item


def _finalize_target_media_loading(main_window: "MainWindow") -> None:
    from app.ui.widgets.actions import target_videos_list_actions

    list_widget = getattr(main_window, "targetVideosList", None)
    if isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget.finalize_folder_loading()
        target_videos_list_actions.refresh_target_dimension_slider_bounds(main_window)
        target_videos_list_actions.sort_target_videos(main_window)
        target_videos_list_actions.update_target_folder_button_tooltip(main_window)
    sig = getattr(main_window, "placeholder_update_signal", None)
    if list_widget is not None and sig is not None:
        sig.emit(list_widget, False)
    worker = getattr(main_window, "video_loader_worker", None)
    started = getattr(worker, "media_timing_started_at", None)
    if worker is not None and isinstance(started, float):
        worker.media_timing_started_at = None
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"[TIMING] media_list.ui_done ms={elapsed_ms:.1f}")


def _finalize_input_faces_loading(main_window: "MainWindow") -> None:
    from app.ui.widgets.actions import input_faces_list_actions

    list_widget = getattr(main_window, "inputFacesList", None)
    if isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget.finalize_folder_loading()
        input_faces_list_actions.refresh_input_faces_dimension_slider_bounds(
            main_window
        )
        input_faces_list_actions.sort_input_faces(main_window)
        input_faces_list_actions.update_input_faces_folder_button_tooltip(main_window)
    sig = getattr(main_window, "placeholder_update_signal", None)
    if list_widget is not None and sig is not None:
        sig.emit(list_widget, False)


def _flush_target_media_thumbnail_batch(main_window: "MainWindow") -> None:
    timer = getattr(main_window, "_target_media_batch_timer", None)
    if timer is not None and timer.isActive():
        timer.stop()
    pending_items = getattr(main_window, "_pending_target_media_thumbnails", None)
    if not pending_items:
        return

    list_widget = main_window.targetVideosList
    pending_before = len(pending_items)
    worker = getattr(main_window, "video_loader_worker", None)
    started = getattr(worker, "media_timing_started_at", None)
    first_batch = (
        worker is not None
        and isinstance(started, float)
        and not worker.media_timing_first_batch_logged
    )
    cards_before = len(main_window.target_videos) if first_batch else 0
    adaptive_batch_size = _get_target_media_batch_size(pending_before)
    batch_size = min(adaptive_batch_size, pending_before)
    use_virtualized = (
        isinstance(list_widget, sortable_widgets.SortableListWidget)
        and getattr(main_window, "target_media_card_manager", None) is not None
    )

    if use_virtualized:
        batch_list_items: list[sortable_widgets.SortableListWidgetItem] = []
        for _ in range(batch_size):
            media_path, q_image, file_type, media_id, metadata = pending_items.popleft()
            item = _build_target_media_card_and_item(
                main_window,
                list_widget,
                q_image,
                media_path=media_path,
                file_type=file_type,
                media_id=media_id,
                metadata=metadata,
            )
            if item is not None:
                batch_list_items.append(item)
        if batch_list_items:
            list_widget.add_streamed_items_batch(batch_list_items)
        _advance_target_media_progress(main_window, batch_size)
    else:
        list_widget.setUpdatesEnabled(False)
        try:
            for _ in range(batch_size):
                media_path, q_image, file_type, media_id, metadata = (
                    pending_items.popleft()
                )
                add_media_thumbnail_button(
                    main_window,
                    widget_components.TargetMediaCardButton,
                    list_widget,
                    main_window.target_videos,
                    q_image,
                    media_path=media_path,
                    file_type=file_type,
                    media_id=media_id,
                    metadata=metadata,
                )
        finally:
            list_widget.setUpdatesEnabled(True)
            list_widget.viewport().update()
            _advance_target_media_progress(main_window, batch_size)

    if (
        first_batch
        and worker is not None
        and isinstance(started, float)
        and len(main_window.target_videos) > cards_before
    ):
        worker.media_timing_first_batch_logged = True
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"[TIMING] media_list.first_cards ms={elapsed_ms:.1f}")

    if pending_items:
        _ensure_target_media_batch_timer(main_window).start(
            _TARGET_MEDIA_BATCH_INTERVAL_MS
        )


def _queue_target_media_thumbnail(
    main_window: "MainWindow", media_path, q_image, file_type, media_id, metadata=None
) -> None:
    pending_items = getattr(main_window, "_pending_target_media_thumbnails", None)
    if pending_items is None:
        pending_items = deque()
        main_window._pending_target_media_thumbnails = pending_items

    pending_items.append((media_path, q_image, file_type, media_id, metadata))
    _add_target_media_progress_total(main_window, 1)
    timer = _ensure_target_media_batch_timer(main_window)
    if not timer.isActive():
        timer.start(_TARGET_MEDIA_BATCH_INTERVAL_MS)


def _add_target_media_progress_total(main_window: "MainWindow", n: int) -> None:
    """Grow the loading progress bar's total.  GUI thread only."""
    if getattr(main_window, "target_media_card_manager", None) is not None:
        return
    bar = getattr(main_window, "targetVideosListProgressBar", None)
    if bar is None or n <= 0:
        return
    bar.setMaximum(bar.maximum() + n)
    bar.setVisible(True)


def _advance_target_media_progress(main_window: "MainWindow", n: int) -> None:
    """Advance the loading progress bar, hiding it once the queue has drained."""
    if getattr(main_window, "target_media_card_manager", None) is not None:
        return
    bar = getattr(main_window, "targetVideosListProgressBar", None)
    if bar is None:
        return

    # Qt's QProgressBar.value() returns -1 when in an indeterminate state
    # (which happens right after bar.reset() is called).
    # We must clamp current_value to 0, otherwise the first advancement eats +1,
    # causing the permanent off-by-one hang (e.g., 1/2 or 20/21).
    current_value = max(0, bar.value())
    bar.setValue(min(current_value + n, bar.maximum()))

    if bar.value() >= bar.maximum():
        _reset_target_media_progress(main_window)


def _reset_target_media_progress(main_window: "MainWindow") -> None:
    """Hide and zero the loading progress bar (also used when loading is cancelled)."""
    bar = getattr(main_window, "targetVideosListProgressBar", None)
    if bar is None:
        return
    bar.setVisible(False)
    bar.setMaximum(0)
    bar.reset()


def _drain_target_media_thumbnails(main_window: "MainWindow") -> None:
    timer = getattr(main_window, "_target_media_batch_timer", None)
    if timer is not None and timer.isActive():
        timer.stop()
    while _has_pending_target_media_thumbnail_work(main_window):
        _flush_target_media_thumbnail_batch(main_window)
        timer = getattr(main_window, "_target_media_batch_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()


def _drain_input_face_thumbnails(main_window: "MainWindow") -> None:
    timer = getattr(main_window, "_input_face_batch_timer", None)
    if timer is not None and timer.isActive():
        timer.stop()
    while _has_pending_input_face_thumbnail_work(main_window):
        _flush_input_face_thumbnail_batch(main_window)
        timer = getattr(main_window, "_input_face_batch_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()


def _has_pending_target_media_thumbnail_work(main_window: "MainWindow") -> bool:
    timer = getattr(main_window, "_target_media_batch_timer", None)
    pending_items = getattr(main_window, "_pending_target_media_thumbnails", None)
    return bool(pending_items) or bool(timer and timer.isActive())


def _has_pending_input_face_thumbnail_work(main_window: "MainWindow") -> bool:
    timer = getattr(main_window, "_input_face_batch_timer", None)
    pending_items = getattr(main_window, "_pending_input_face_thumbnails", None)
    return bool(pending_items) or bool(timer and timer.isActive())


# INPUT FACES BATCHING SYSTEM
def _ensure_input_face_batch_timer(main_window: "MainWindow") -> QtCore.QTimer:
    """
    Ensures a QTimer exists for batching input face thumbnails.
    This timer regulates the flow of UI updates to prevent freezing.
    """
    timer = getattr(main_window, "_input_face_batch_timer", None)
    if timer is None:
        timer = QtCore.QTimer(main_window)
        timer.setSingleShot(True)
        timer.timeout.connect(partial(_flush_input_face_thumbnail_batch, main_window))
        main_window._input_face_batch_timer = timer
    return timer


def _flush_input_face_thumbnail_batch(main_window: "MainWindow") -> None:
    """
    Processes a batch of pending input face thumbnails.
    Disables UI updates during processing to eliminate flickering and reduce main thread load.
    """
    timer = getattr(main_window, "_input_face_batch_timer", None)
    if timer is not None and timer.isActive():
        timer.stop()
    pending_items = getattr(main_window, "_pending_input_face_thumbnails", None)
    if not pending_items:
        return

    list_widget = main_window.inputFacesList
    pending_before = len(pending_items)
    batch_size = min(24, pending_before)
    use_virtualized = (
        isinstance(list_widget, sortable_widgets.SortableListWidget)
        and getattr(main_window, "input_faces_card_manager", None) is not None
    )

    if use_virtualized:
        batch_list_items: list[sortable_widgets.SortableListWidgetItem] = []
        for _ in range(batch_size):
            media_path, cropped_face, embedding_store, q_image, face_id = (
                pending_items.popleft()
            )
            item = _build_input_face_card_and_item(
                main_window,
                list_widget,
                q_image,
                media_path=media_path,
                cropped_face=cropped_face,
                embedding_store=embedding_store,
                face_id=face_id,
            )
            if item is not None:
                batch_list_items.append(item)
        if batch_list_items:
            list_widget.add_streamed_items_batch(batch_list_items)
    else:
        list_widget.setUpdatesEnabled(False)
        try:
            for _ in range(batch_size):
                media_path, cropped_face, embedding_store, q_image, face_id = (
                    pending_items.popleft()
                )
                add_media_thumbnail_button(
                    main_window,
                    widget_components.InputFaceCardButton,
                    list_widget,
                    main_window.input_faces,
                    q_image,
                    media_path=media_path,
                    cropped_face=cropped_face,
                    embedding_store=embedding_store,
                    face_id=face_id,
                )
        finally:
            list_widget.setUpdatesEnabled(True)
            list_widget.viewport().update()

    # If items remain in the queue, restart the timer for the next batch
    if pending_items:
        _ensure_input_face_batch_timer(main_window).start(
            _TARGET_MEDIA_BATCH_INTERVAL_MS
        )


def _queue_input_face_thumbnail(
    main_window: "MainWindow",
    media_path,
    cropped_face,
    embedding_store,
    q_image,
    face_id,
) -> None:
    """
    Appends a loaded input face to the queue and starts the batching timer if not already running.
    """
    pending_items = getattr(main_window, "_pending_input_face_thumbnails", None)
    if pending_items is None:
        pending_items = deque()
        main_window._pending_input_face_thumbnails = pending_items

    pending_items.append((media_path, cropped_face, embedding_store, q_image, face_id))
    timer = _ensure_input_face_batch_timer(main_window)
    if not timer.isActive():
        timer.start(_TARGET_MEDIA_BATCH_INTERVAL_MS)


# Functions to add Buttons with thumbnail for selecting videos/images and faces
@QtCore.Slot(str, QtGui.QImage, str, str, object)
def add_media_thumbnail_to_target_videos_list(
    main_window: "MainWindow",
    media_path,
    q_image,
    file_type,
    media_id,
    metadata=None,
    *,
    generation: int | None = None,
):
    if not _is_current_target_worker_gen(main_window, generation):
        return
    _queue_target_media_thumbnail(
        main_window, media_path, q_image, file_type, media_id, metadata
    )


# Functions to add Buttons with thumbnail for selecting videos/images and faces
@QtCore.Slot(str, QtGui.QImage, str, str, int, int)
def add_webcam_thumbnail_to_target_videos_list(
    main_window: "MainWindow",
    media_path,
    q_image,
    file_type,
    media_id,
    webcam_index,
    webcam_backend,
    *,
    generation: int | None = None,
):
    if not _is_current_webcam_worker_gen(main_window, generation):
        return
    add_media_thumbnail_button(
        main_window,
        widget_components.TargetMediaCardButton,
        main_window.targetVideosList,
        main_window.target_videos,
        q_image,
        media_path=media_path,
        file_type=file_type,
        media_id=media_id,
        is_webcam=True,
        webcam_index=webcam_index,
        webcam_backend=webcam_backend,
    )


@QtCore.Slot()
def add_media_thumbnail_to_target_faces_list(
    main_window: "MainWindow",
    cropped_face,
    embedding_store,
    image_data,
    face_id,
    source_roi=None,
    source_kps_5=None,
):
    add_media_thumbnail_button(
        main_window,
        widget_components.TargetFaceCardButton,
        main_window.targetFacesList,
        main_window.target_faces,
        image_data,
        cropped_face=cropped_face,
        embedding_store=embedding_store,
        face_id=face_id,
        source_roi=source_roi,
        source_kps_5=source_kps_5,
    )


@QtCore.Slot(str, object, object, QtGui.QImage, str)
def add_media_thumbnail_to_source_faces_list(
    main_window: "MainWindow",
    media_path,
    cropped_face,
    embedding_store,
    q_image,
    face_id,
    *,
    generation: int | None = None,
):
    if not _is_current_input_faces_worker_gen(main_window, generation):
        return
    # Route the incoming data to the queue instead of instantiating the UI widget immediately.
    # This delegates the heavy lifting to the batching system, preventing UI freezing and flickering.
    _queue_input_face_thumbnail(
        main_window, media_path, cropped_face, embedding_store, q_image, face_id
    )


def add_media_thumbnail_button(
    main_window: "MainWindow",
    buttonClass: "type[widget_components.CardButton]",
    listWidget: QtWidgets.QListWidget,
    buttons_list: dict,
    image_data,  # Accepts QImage (from workers) or QPixmap (from main thread)
    **kwargs,
):
    # Virtualized delegate path for Target Media and Input Faces (no setItemWidget!)
    if (
        buttonClass == widget_components.TargetMediaCardButton
        and isinstance(listWidget, sortable_widgets.SortableListWidget)
        and getattr(main_window, "target_media_card_manager", None) is not None
    ):
        item = _build_target_media_card_and_item(
            main_window,
            listWidget,
            image_data,
            media_path=kwargs.get("media_path", ""),
            file_type=kwargs.get("file_type", ""),
            media_id=kwargs.get("media_id", ""),
            metadata=kwargs.get("metadata"),
            is_webcam=bool(kwargs.get("is_webcam", False)),
            webcam_index=int(kwargs.get("webcam_index", -1)),
            webcam_backend=int(kwargs.get("webcam_backend", -1)),
            folder_key=kwargs.get("folder_key"),
            buttons_list=buttons_list,
        )
        if item is not None:
            listWidget.add_streamed_items_batch([item])
        return

    if (
        buttonClass == widget_components.InputFaceCardButton
        and isinstance(listWidget, sortable_widgets.SortableListWidget)
        and getattr(main_window, "input_faces_card_manager", None) is not None
    ):
        item = _build_input_face_card_and_item(
            main_window,
            listWidget,
            image_data,
            media_path=kwargs.get("media_path", ""),
            cropped_face=kwargs.get("cropped_face"),
            embedding_store=kwargs.get("embedding_store"),
            face_id=kwargs.get("face_id", ""),
            folder_key=kwargs.get("folder_key"),
            buttons_list=buttons_list,
        )
        if item is not None:
            listWidget.add_streamed_items_batch([item])
        return

    if kwargs.get("file_type") == "error":
        return

    # Standard setItemWidget path (TargetFaceCardButton + legacy test mocks)
    extra_kwargs: dict[str, Any] = {}
    if buttonClass == widget_components.TargetMediaCardButton:
        extra_kwargs["use_item_widget"] = True
        constructor_args = [
            kwargs.get("media_path"),
            kwargs.get("file_type"),
            kwargs.get("media_id"),
        ]
        if kwargs.get("is_webcam"):
            constructor_args.extend(
                [
                    kwargs.get("is_webcam"),
                    kwargs.get("webcam_index"),
                    kwargs.get("webcam_backend"),
                ]
            )
    elif buttonClass in (
        widget_components.TargetFaceCardButton,
        widget_components.InputFaceCardButton,
    ):
        constructor_args = [
            kwargs.get("media_path", ""),
            kwargs.get("cropped_face"),
            kwargs.get("embedding_store"),
            kwargs.get("face_id"),
        ]
        if buttonClass == widget_components.TargetFaceCardButton:
            if kwargs.get("source_roi") is not None:
                extra_kwargs["source_roi"] = kwargs.get("source_roi")
            if kwargs.get("source_kps_5") is not None:
                extra_kwargs["source_kps_5"] = kwargs.get("source_kps_5")

    if buttonClass == widget_components.TargetMediaCardButton:
        button_size = QtCore.QSize(*_get_target_button_size(main_window))
    else:
        button_size = QtCore.QSize(*_get_face_button_size(main_window))

    button: widget_components.CardButton = buttonClass(
        *constructor_args, main_window=main_window, **extra_kwargs
    )

    # --- Main thread conversion ---
    if isinstance(image_data, QtGui.QImage):
        pixmap = QtGui.QPixmap.fromImage(image_data)
    else:
        pixmap = image_data

    button.setFixedSize(button_size)
    button.setCheckable(True)

    if buttonClass == widget_components.TargetMediaCardButton:
        button.set_thumbnail_pixmap(pixmap)
    else:
        button.setIcon(QtGui.QIcon(pixmap))
        button.setIconSize(
            button_size - QtCore.QSize(8, 8)
        )  # Slightly smaller than the button size to add some margin

    if buttonClass in [
        widget_components.TargetFaceCardButton,
        widget_components.InputFaceCardButton,
    ]:
        buttons_list[button.face_id] = button
    elif buttonClass == widget_components.TargetMediaCardButton:
        buttons_list[button.media_id] = button
    elif buttonClass == widget_components.EmbeddingCardButton:
        buttons_list[button.embedding_id] = button

    # Create a QListWidgetItem and set the button as its widget
    list_item = sortable_widgets.SortableListWidgetItem()
    list_item.setSizeHint(button_size)
    # Align the item to center
    list_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

    if buttonClass == widget_components.TargetMediaCardButton:
        # Populate the sort/filter keys before inserting: the target media list has
        # sorting enabled, so the item is placed using this data on addItem().
        _apply_target_media_item_data(list_item, button, kwargs.get("metadata"))

    listWidget.addItem(list_item)
    button.list_item = list_item
    button.list_widget = listWidget
    list_item.setCardButton(button)
    listWidget.setItemWidget(list_item, button)

    if buttonClass == widget_components.TargetFaceCardButton:
        refresh_target_face_display_labels(main_window)


def _apply_target_media_item_data(
    list_item: "sortable_widgets.SortableListWidgetItem",
    button: "widget_components.TargetMediaCardButton",
    metadata,
) -> None:
    """Attach the sort/filter keys for a target media item.

    Everything here comes from data the loader thread already gathered, so no
    media file is opened on the GUI thread.
    """
    list_item.setFileType(button.file_type or "")

    media_path = button.media_path
    # Webcams have no file on disk, so they only carry their file type.
    if media_path and not button.is_webcam:
        list_item.setFileInfo(QtCore.QFileInfo(str(media_path)))

    if metadata is not None:
        list_item.setMediaMetadata(metadata)
        imgdim = sortable_widgets.SortableImageDimension.from_metadata(metadata)
        if imgdim is not None:
            list_item.setImageDimension(imgdim)

    list_item.refresh_tooltip()
    tooltip = list_item.to_tooltip()
    if tooltip:
        button.setToolTip(tooltip)


def refresh_target_face_display_labels(main_window: "MainWindow"):
    target_faces_list = getattr(main_window, "targetFacesList", None)
    if target_faces_list is None:
        return

    for i in range(target_faces_list.count()):
        list_item = target_faces_list.item(i)
        target_face_button = target_faces_list.itemWidget(list_item)
        if isinstance(target_face_button, widget_components.TargetFaceCardButton):
            target_face_button.refresh_display_label()


def _get_target_button_size(main_window: "MainWindow") -> tuple[int, int]:
    return getattr(main_window, "target_thumbnail_button_size", _TARGET_BUTTON_SIZE)


def _get_face_button_size(main_window: "MainWindow") -> tuple[int, int]:
    return getattr(main_window, "face_thumbnail_button_size", _FACE_BUTTON_SIZE)


def apply_face_thumbnail_size(
    main_window: "MainWindow", button_size_tuple: tuple[int, int]
) -> None:
    main_window.face_thumbnail_button_size = button_size_tuple
    button_size = QtCore.QSize(*button_size_tuple)
    grid_size_with_padding = button_size + QtCore.QSize(4, 4)

    # Target Faces strip uses setItemWidget; Input Faces uses input_faces_card_manager when present.
    lists_to_resize = [main_window.targetFacesList]
    if getattr(main_window, "input_faces_card_manager", None) is None:
        lists_to_resize.append(main_window.inputFacesList)

    for listWidget in lists_to_resize:
        listWidget.setGridSize(grid_size_with_padding)
        for i in range(listWidget.count()):
            list_item = listWidget.item(i)
            button = listWidget.itemWidget(list_item)
            if button is None:
                continue
            button.setFixedSize(button_size)
            button.setIconSize(
                button_size - QtCore.QSize(8, 8)
            )  # Slightly smaller than the button size to add some margin
            list_item.setSizeHint(button_size)
        listWidget.doItemsLayout()
        listWidget.viewport().update()


def initialize_media_list_widgets(main_window: "MainWindow"):
    """One-time configuration for target/input media and face list widgets."""
    if not hasattr(main_window, "face_thumbnail_button_size"):
        main_window.face_thumbnail_button_size = _FACE_BUTTON_SIZE
    if not hasattr(main_window, "target_thumbnail_button_size"):
        main_window.target_thumbnail_button_size = _TARGET_BUTTON_SIZE

    has_target_mgr = getattr(main_window, "target_media_card_manager", None) is not None
    has_faces_mgr = getattr(main_window, "input_faces_card_manager", None) is not None

    legacy_lists = [(main_window.targetFacesList, _get_face_button_size(main_window))]
    if not has_target_mgr:
        legacy_lists.append(
            (main_window.targetVideosList, _get_target_button_size(main_window))
        )
    if not has_faces_mgr:
        legacy_lists.append(
            (main_window.inputFacesList, _get_face_button_size(main_window))
        )

    for listWidget, button_size_tuple in legacy_lists:
        button_size = QtCore.QSize(*button_size_tuple)
        grid_size_with_padding = button_size + QtCore.QSize(4, 4)
        listWidget.setGridSize(grid_size_with_padding)
        listWidget.setWrapping(True)
        listWidget.setFlow(QtWidgets.QListView.LeftToRight)
        listWidget.setViewMode(QtWidgets.QListView.IconMode)
        listWidget.setMovement(QtWidgets.QListView.Static)
        listWidget.setResizeMode(QtWidgets.QListView.Adjust)
        listWidget.setUniformItemSizes(True)
        if listWidget in (main_window.targetVideosList, main_window.inputFacesList):
            listWidget.setLayoutMode(QtWidgets.QListView.SinglePass)
        else:
            listWidget.setLayoutMode(QtWidgets.QListView.Batched)
            listWidget.setBatchSize(_TARGET_MEDIA_BATCH_SIZE)
        listWidget.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        listWidget.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)

    if not has_target_mgr:
        _set_up_panel_context_menu(
            main_window, main_window.targetVideosList, "target_media"
        )
    if not has_faces_mgr:
        _set_up_panel_context_menu(
            main_window, main_window.inputFacesList, "input_faces"
        )


def initialize_embeddings_list_widget(main_window: "MainWindow"):
    """One-time configuration for the inputEmbeddingsList widget."""
    inputEmbeddingsList = main_window.inputEmbeddingsList

    inputEmbeddingsList.setWrapping(True)
    inputEmbeddingsList.setFlow(QtWidgets.QListView.TopToBottom)

    # Dynamic resizing, more spacing, and disabling uniform sizes
    inputEmbeddingsList.setResizeMode(QtWidgets.QListView.Adjust)
    inputEmbeddingsList.setSpacing(4)
    inputEmbeddingsList.setUniformItemSizes(False)

    inputEmbeddingsList.setViewMode(QtWidgets.QListView.IconMode)
    inputEmbeddingsList.setMovement(QtWidgets.QListView.Static)

    inputEmbeddingsList.setFixedHeight(_EMBED_LIST_HEIGHT)

    inputEmbeddingsList.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    inputEmbeddingsList.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    inputEmbeddingsList.setVerticalScrollMode(
        QtWidgets.QAbstractItemView.ScrollPerPixel
    )

    _install_smooth_wheel_filter(inputEmbeddingsList)
    inputEmbeddingsList.setHorizontalScrollMode(
        QtWidgets.QAbstractItemView.ScrollPerPixel
    )
    inputEmbeddingsList.setLayoutDirection(QtCore.Qt.LeftToRight)

    # SinglePass layout mode for better dynamic item sizing
    inputEmbeddingsList.setLayoutMode(QtWidgets.QListView.SinglePass)
    _set_up_panel_context_menu(main_window, inputEmbeddingsList, "embeddings")


def sort_embeddings_list_az(main_window: "MainWindow") -> None:
    """Reorder embeddings A-Z via Qt sort (safe with item widgets)."""
    if not main_window.control.get("SortEmbeddingsAZToggle", False):
        return

    list_widget = getattr(main_window, "inputEmbeddingsList", None)
    if list_widget is None or list_widget.count() <= 1:
        return

    for i in range(list_widget.count()):
        item = list_widget.item(i)
        button = list_widget.itemWidget(item)
        name = getattr(button, "embedding_name", "") if button else ""
        item.setText(name or "")

    list_widget.sortItems(QtCore.Qt.AscendingOrder)

    for i in range(list_widget.count()):
        item = list_widget.item(i)
        item.setText("")
        button = list_widget.itemWidget(item)
        if button is not None:
            button.list_item = item


def create_and_add_embed_button_to_list(
    main_window: "MainWindow",
    embedding_name: str,
    embedding_store: dict,
    embedding_id: str,
) -> None:
    inputEmbeddingsList = main_window.inputEmbeddingsList
    embed_button = widget_components.EmbeddingCardButton(
        main_window=main_window,
        embedding_name=embedding_name,
        embedding_store=embedding_store,
        embedding_id=embedding_id,
    )
    embed_button.setStyleSheet("QPushButton { padding: 2px 8px; }")

    size = embed_button.sizeHint()
    size.setHeight(24)
    size.setWidth(max(size.width(), 60))
    embed_button.setFixedSize(size)

    list_item = QtWidgets.QListWidgetItem(inputEmbeddingsList)
    list_item.setSizeHint(size)
    list_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    embed_button.list_item = list_item
    inputEmbeddingsList.setItemWidget(list_item, embed_button)
    main_window.merged_embeddings[embed_button.embedding_id] = embed_button
    sort_embeddings_list_az(main_window)


def _next_target_worker_gen(main_window: "MainWindow") -> int:
    gen = int(getattr(main_window, "_target_loader_generation", 0)) + 1
    main_window._target_loader_generation = gen
    return gen


def _is_current_target_worker_gen(
    main_window: "MainWindow", generation: int | None
) -> bool:
    if generation is None:
        return True
    return int(getattr(main_window, "_target_loader_generation", 0)) == generation


def _next_input_faces_worker_gen(main_window: "MainWindow") -> int:
    gen = int(getattr(main_window, "_input_faces_loader_generation", 0)) + 1
    main_window._input_faces_loader_generation = gen
    return gen


def _is_current_input_faces_worker_gen(
    main_window: "MainWindow", generation: int | None
) -> bool:
    if generation is None:
        return True
    return int(getattr(main_window, "_input_faces_loader_generation", 0)) == generation


def _next_webcam_worker_gen(main_window: "MainWindow") -> int:
    gen = int(getattr(main_window, "_webcam_loader_generation", 0)) + 1
    main_window._webcam_loader_generation = gen
    return gen


def _is_current_webcam_worker_gen(
    main_window: "MainWindow", generation: int | None
) -> bool:
    if generation is None:
        return True
    return int(getattr(main_window, "_webcam_loader_generation", 0)) == generation


def _on_target_placeholder_update(
    main_window: "MainWindow",
    list_widget,
    active: bool,
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_target_worker_gen(main_window, generation):
        return
    if not active and _has_pending_target_media_thumbnail_work(main_window):
        return
    sig = getattr(main_window, "placeholder_update_signal", None)
    if sig is not None:
        sig.emit(list_widget, active)


def _on_webcam_placeholder_update(
    main_window: "MainWindow",
    list_widget,
    active: bool,
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_webcam_worker_gen(main_window, generation):
        return
    sig = getattr(main_window, "placeholder_update_signal", None)
    if sig is not None:
        sig.emit(list_widget, active)


def _on_webcam_worker_finished(
    main_window: "MainWindow", *, generation: int | None = None
) -> None:
    if not _is_current_webcam_worker_gen(main_window, generation):
        return
    _finalize_target_media_loading(main_window)


def _on_input_faces_placeholder_update(
    main_window: "MainWindow",
    list_widget,
    active: bool,
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_input_faces_worker_gen(main_window, generation):
        return
    sig = getattr(main_window, "placeholder_update_signal", None)
    if sig is not None:
        sig.emit(list_widget, active)


def _refresh_frame_if_current_input_faces_gen(
    main_window: "MainWindow", *, generation: int | None = None
) -> None:
    if not _is_current_input_faces_worker_gen(main_window, generation):
        return
    common_widget_actions.refresh_frame(main_window)


def _retire_loader_worker(main_window: "MainWindow", worker) -> None:
    """Stops a loader QThread cooperatively without ever calling QThread.terminate()."""
    if worker is None:
        return
    # Disconnect worker signals rather than leaving blockSignals(True), because
    # QObject.blockSignals(True) suppresses QThread.finished and would prevent
    # _cleanup_retired from ever running.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for sig_name in (
            "placeholder_update",
            "folders_discovered",
            "file_skipped",
            "thumbnail_ready",
            "webcam_thumbnail_ready",
            "load_finished",
            "finished",
        ):
            sig = getattr(worker, sig_name, None)
            if sig is not None and hasattr(sig, "disconnect"):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
    worker._running = False
    try:
        worker.quit()
        finished_cleanly = bool(worker.wait(_WORKER_STOP_TIMEOUT_MS))
    except RuntimeError:
        return
    if finished_cleanly:
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
        return

    # Worker is still finishing a blocking I/O or GPU step; keep a Python reference
    # until its `finished` signal fires so Qt never destroys a running QThread.
    retiring = getattr(main_window, "_retiring_loader_workers", None)
    if retiring is None:
        retiring = set()
        main_window._retiring_loader_workers = retiring
    retiring.add(worker)

    def _cleanup_retired(w=worker, pool=retiring) -> None:
        pool.discard(w)
        try:
            w.deleteLater()
        except RuntimeError:
            pass

    try:
        worker.finished.connect(_cleanup_retired)
    except (RuntimeError, TypeError, AttributeError):
        pass
    try:
        if not worker.isRunning():
            _cleanup_retired()
    except RuntimeError:
        retiring.discard(worker)


def wait_for_retiring_loader_workers(
    main_window: "MainWindow", timeout_ms: int = 5000
) -> None:
    """Waits for any retired loader QThreads during application shutdown."""
    retiring = getattr(main_window, "_retiring_loader_workers", None)
    if not retiring:
        return
    for worker in list(retiring):
        try:
            worker._running = False
            if worker.isRunning():
                worker.wait(timeout_ms)
        except RuntimeError:
            pass
        retiring.discard(worker)
        try:
            worker.deleteLater()
        except RuntimeError:
            pass


def _release_button_capture(btn) -> None:
    """Safely releases any media_capture attached to a target media card button."""
    if btn is None:
        return
    cap = getattr(btn, "media_capture", None)
    if cap is not None and cap is not False:
        try:
            misc_helpers.release_capture(cap)
        except Exception:
            pass
        try:
            btn.media_capture = None
        except Exception:
            pass


def _dispose_target_media_buttons(main_window: "MainWindow") -> None:
    for btn in list((getattr(main_window, "target_videos", None) or {}).values()):
        _release_button_capture(btn)
        try:
            btn.deleteLater()
        except Exception:
            pass


def clear_stop_loading_target_media(main_window: "MainWindow", clear_list: bool = True):
    _next_target_worker_gen(main_window)
    _next_webcam_worker_gen(main_window)
    batch_timer = getattr(main_window, "_target_media_batch_timer", None)
    if batch_timer is not None:
        batch_timer.stop()
    main_window._pending_target_media_thumbnails = deque()
    _reset_target_media_progress(main_window)

    if main_window.video_loader_worker is not None:
        worker = main_window.video_loader_worker
        main_window.video_loader_worker = None
        _retire_loader_worker(main_window, worker)

    webcam_worker = getattr(main_window, "_webcam_loader_worker", None)
    if webcam_worker is not None:
        main_window._webcam_loader_worker = None
        _retire_loader_worker(main_window, webcam_worker)

    if clear_list:
        t_list = getattr(main_window, "targetVideosList", None)
        if t_list is not None and hasattr(t_list, "clear"):
            t_list.clear()


def _sync_target_path_line_edit(main_window: "MainWindow") -> None:
    line = getattr(main_window, "targetVideosPathLineEdit", None)
    folders = list(getattr(main_window, "_loaded_target_folder_paths", None) or [])
    text = folders[-1] if folders else ""
    if line is not None:
        line.setText(text)
        line.setToolTip(text)


def _sync_input_faces_path_line_edit(main_window: "MainWindow") -> None:
    line = getattr(main_window, "inputFacesPathLineEdit", None)
    folders = list(getattr(main_window, "_loaded_input_face_folder_paths", None) or [])
    text = folders[-1] if folders else ""
    if line is not None:
        line.setText(text)
        line.setToolTip(text)


def _on_target_folders_discovered(
    main_window: "MainWindow",
    folder_totals: list[tuple[str, int]],
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_target_worker_gen(main_window, generation):
        return
    list_widget = getattr(main_window, "targetVideosList", None)
    if isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget.initialize_folder_totals(folder_totals, additive=True)


def _on_target_file_skipped(
    main_window: "MainWindow",
    folder_key: str,
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_target_worker_gen(main_window, generation):
        return
    list_widget = getattr(main_window, "targetVideosList", None)
    if (
        isinstance(list_widget, sortable_widgets.SortableListWidget)
        and folder_key is not None
    ):
        list_widget.record_skipped_in_folder(folder_key)


def _on_input_faces_folders_discovered(
    main_window: "MainWindow",
    folder_totals: list[tuple[str, int]],
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_input_faces_worker_gen(main_window, generation):
        return
    list_widget = getattr(main_window, "inputFacesList", None)
    if isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget.initialize_folder_totals(folder_totals, additive=True)


def _on_input_face_file_skipped(
    main_window: "MainWindow",
    folder_key: str,
    *,
    generation: int | None = None,
) -> None:
    if not _is_current_input_faces_worker_gen(main_window, generation):
        return
    list_widget = getattr(main_window, "inputFacesList", None)
    if (
        isinstance(list_widget, sortable_widgets.SortableListWidget)
        and folder_key is not None
    ):
        list_widget.record_skipped_in_folder(folder_key)


def _on_input_faces_worker_finished(
    main_window: "MainWindow",
    *,
    generation: int | None = None,
    on_loaded: Callable[[], None] | None = None,
) -> None:
    if not _is_current_input_faces_worker_gen(main_window, generation):
        return
    if _has_pending_input_face_thumbnail_work(main_window):
        QtCore.QTimer.singleShot(
            10,
            partial(
                _on_input_faces_worker_finished,
                main_window,
                generation=generation,
                on_loaded=on_loaded,
            ),
        )
        return
    _finalize_input_faces_loading(main_window)
    if on_loaded is not None:
        on_loaded()


def _add_unique_folder(folder_list: list[str], folder_path: str) -> None:
    norm_new = os.path.normcase(os.path.normpath(folder_path))
    for existing in folder_list:
        if os.path.normcase(os.path.normpath(existing)) == norm_new:
            return
    folder_list.append(os.path.normpath(folder_path))


def _start_target_media_worker(
    main_window: "MainWindow",
    *,
    folder_name=False,
    folders_list=None,
    files_list=None,
    folder_keys=None,
    virtual_folder_key=None,
    sort_files_list_by_name=True,
) -> None:
    gen = _next_target_worker_gen(main_window)
    t_list = getattr(main_window, "targetVideosList", None)
    existing_keys = (
        t_list.known_item_keys()
        if isinstance(t_list, sortable_widgets.SortableListWidget)
        and hasattr(t_list, "known_item_keys")
        else None
    )
    worker = ui_workers.TargetMediaLoaderWorker(
        main_window=main_window,
        folder_name=folder_name,
        folders_list=folders_list,
        files_list=files_list,
        folder_keys=folder_keys,
        virtual_folder_key=virtual_folder_key,
        sort_files_list_by_name=sort_files_list_by_name,
        existing_keys=existing_keys,
    )
    main_window.video_loader_worker = worker
    if hasattr(worker, "placeholder_update"):
        worker.placeholder_update.connect(
            partial(_on_target_placeholder_update, main_window, generation=gen)
        )
    if hasattr(worker, "folders_discovered"):
        worker.folders_discovered.connect(
            partial(_on_target_folders_discovered, main_window, generation=gen)
        )
    if hasattr(worker, "file_skipped"):
        worker.file_skipped.connect(
            partial(_on_target_file_skipped, main_window, generation=gen)
        )
    worker.thumbnail_ready.connect(
        partial(add_media_thumbnail_to_target_videos_list, main_window, generation=gen)
    )
    done_sig = getattr(worker, "load_finished", None) or getattr(
        worker, "finished", None
    )
    if done_sig is not None:
        done_sig.connect(partial(filter_target_videos, main_window, generation=gen))
    worker.start()


def _start_input_faces_worker(
    main_window: "MainWindow",
    *,
    folder_name=False,
    folders_list=None,
    files_list=None,
    folder_keys=None,
    virtual_folder_key=None,
    on_loaded: Callable[[], None] | None = None,
) -> None:
    """Load input faces; ``on_loaded`` runs once their cards exist, unless cancelled."""
    gen = _next_input_faces_worker_gen(main_window)
    f_list = getattr(main_window, "inputFacesList", None)
    existing_keys = (
        f_list.known_item_keys()
        if isinstance(f_list, sortable_widgets.SortableListWidget)
        and hasattr(f_list, "known_item_keys")
        else None
    )
    worker = ui_workers.InputFacesLoaderWorker(
        main_window=main_window,
        folder_name=folder_name,
        folders_list=folders_list,
        files_list=files_list,
        folder_keys=folder_keys,
        virtual_folder_key=virtual_folder_key,
        existing_keys=existing_keys,
    )
    main_window.input_faces_loader_worker = worker
    if hasattr(worker, "placeholder_update"):
        worker.placeholder_update.connect(
            partial(_on_input_faces_placeholder_update, main_window, generation=gen)
        )
    if hasattr(worker, "folders_discovered"):
        worker.folders_discovered.connect(
            partial(_on_input_faces_folders_discovered, main_window, generation=gen)
        )
    if hasattr(worker, "file_skipped"):
        worker.file_skipped.connect(
            partial(_on_input_face_file_skipped, main_window, generation=gen)
        )
    worker.thumbnail_ready.connect(
        partial(add_media_thumbnail_to_source_faces_list, main_window, generation=gen)
    )
    done_sig = getattr(worker, "load_finished", None) or getattr(
        worker, "finished", None
    )
    if done_sig is not None:
        done_sig.connect(
            partial(
                _on_input_faces_worker_finished,
                main_window,
                generation=gen,
                on_loaded=on_loaded,
            )
        )
    worker.start()


@QtCore.Slot()
def select_target_medias(
    main_window: "MainWindow", source_type="folder", folder_name=False, files_list=None
):
    from app.ui.widgets.actions import target_videos_list_actions, video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "change target media"
    ):
        return

    files_list = list(files_list) if files_list else []
    if source_type == "folder":
        folder_name = QtWidgets.QFileDialog.getExistingDirectory(
            dir=main_window.last_target_media_folder_path
        )
        if not folder_name:
            return
        main_window.targetVideosPathLineEdit.setText(folder_name)
        main_window.targetVideosPathLineEdit.setToolTip(folder_name)
        main_window.last_target_media_folder_path = folder_name

    elif source_type == "files":
        files_list = QtWidgets.QFileDialog.getOpenFileNames()[0]
        if not files_list:
            return
        # Get Folder name from the first file
        file_dir = misc_helpers.get_dir_of_file(files_list[0])
        main_window.targetVideosPathLineEdit.setText(file_dir)
        main_window.targetVideosPathLineEdit.setToolTip(file_dir)
        main_window.last_target_media_folder_path = file_dir

    keep_cb = getattr(main_window, "targetVideosKeepFoldersCheckBox", None)
    keep_folders = bool(keep_cb is not None and keep_cb.isChecked())

    loaded_folders = list(
        getattr(main_window, "_loaded_target_folder_paths", None) or []
    )
    dropped_files = list(getattr(main_window, "_dropped_target_file_paths", None) or [])

    if not keep_folders:
        main_window._target_folder_seen_paths = set()
        main_window._target_folder_loading_paths = set()
        main_window._target_folder_ignored_paths = set()

        _dispose_target_media_buttons(main_window)
        clear_stop_loading_target_media(main_window)
        if not main_window.control.get("KeepFoundFacesToggle", False):
            card_actions.clear_target_faces(main_window)

        main_window.selected_video_button = None
        main_window.target_videos = {}
        loaded_folders = []
        dropped_files = []
    else:
        # Finish draining any pending UI items before stopping the previous worker
        _drain_target_media_thumbnails(main_window)
        clear_stop_loading_target_media(main_window, clear_list=False)

    if folder_name and isinstance(folder_name, str):
        _add_unique_folder(loaded_folders, folder_name)
    if files_list:
        existing_drop_norms = {
            os.path.normcase(os.path.normpath(p)) for p in dropped_files
        }
        for fpath in files_list:
            norm = os.path.normcase(os.path.normpath(fpath))
            if norm not in existing_drop_norms:
                dropped_files.append(os.path.normpath(fpath))
                existing_drop_norms.add(norm)

    main_window._loaded_target_folder_paths = loaded_folders
    main_window._dropped_target_file_paths = dropped_files
    target_videos_list_actions.update_target_folder_button_tooltip(main_window)

    folder_keys = (
        [sortable_widgets.DRAG_DROP_FOLDER_KEY] * len(files_list)
        if files_list
        else None
    )
    watch_enabled = bool(main_window.control.get("AutoLoadTargetFolderToggle", False))
    if folder_name and source_type == "folder":
        # Bind before the loader enumerates the folder so changes are observed
        # without a second initial scan on the GUI thread.
        set_target_folder_auto_watch(main_window, watch_enabled, scan_on_bind=False)
    _start_target_media_worker(
        main_window,
        folder_name=folder_name,
        files_list=files_list,
        folder_keys=folder_keys,
    )

    if not folder_name or source_type != "folder":
        set_target_folder_auto_watch(main_window, watch_enabled)


def load_dropped_target_media(
    main_window: "MainWindow",
    dropped_folders: list[str],
    dropped_files: list[str],
) -> None:
    from app.ui.widgets.actions import target_videos_list_actions

    if not dropped_folders and not dropped_files:
        return

    loaded_folders = list(
        getattr(main_window, "_loaded_target_folder_paths", None) or []
    )
    tracked_drops = list(getattr(main_window, "_dropped_target_file_paths", None) or [])
    for folder in dropped_folders:
        _add_unique_folder(loaded_folders, folder)

    t_list = getattr(main_window, "targetVideosList", None)
    new_dropped_files: list[str] = []
    existing_drop_norms = {os.path.normcase(os.path.normpath(p)) for p in tracked_drops}
    seen_batch_files: set[str] = set()
    for fpath in dropped_files:
        norm = os.path.normcase(os.path.normpath(fpath))
        if norm in seen_batch_files:
            continue
        seen_batch_files.add(norm)
        if norm not in existing_drop_norms:
            tracked_drops.append(os.path.normpath(fpath))
            existing_drop_norms.add(norm)
        if isinstance(
            t_list, sortable_widgets.SortableListWidget
        ) and t_list.has_media_item(sortable_widgets.DRAG_DROP_FOLDER_KEY, fpath):
            continue
        new_dropped_files.append(fpath)

    main_window._loaded_target_folder_paths = loaded_folders
    main_window._dropped_target_file_paths = tracked_drops
    if loaded_folders:
        main_window.last_target_media_folder_path = loaded_folders[-1]
        _sync_target_path_line_edit(main_window)
    target_videos_list_actions.update_target_folder_button_tooltip(main_window)

    if not dropped_folders and not new_dropped_files:
        return

    _drain_target_media_thumbnails(main_window)
    clear_stop_loading_target_media(main_window, clear_list=False)
    drop_keys = [sortable_widgets.DRAG_DROP_FOLDER_KEY] * len(new_dropped_files)
    _start_target_media_worker(
        main_window,
        folders_list=dropped_folders or None,
        files_list=new_dropped_files or None,
        folder_keys=drop_keys or None,
        sort_files_list_by_name=True,
    )

    if dropped_folders:
        set_target_folder_auto_watch(
            main_window,
            bool(main_window.control.get("AutoLoadTargetFolderToggle", False)),
        )


def reload_loaded_target_folders(main_window: "MainWindow") -> None:
    from app.ui.widgets.actions import target_videos_list_actions

    loaded_folders = list(
        getattr(main_window, "_loaded_target_folder_paths", None) or []
    )
    dropped_files = [
        p
        for p in (getattr(main_window, "_dropped_target_file_paths", None) or [])
        if os.path.exists(p)
    ]
    if not loaded_folders and not dropped_files:
        return

    _dispose_target_media_buttons(main_window)
    clear_stop_loading_target_media(main_window)
    if not main_window.control.get("KeepFoundFacesToggle", False):
        card_actions.clear_target_faces(main_window)
    main_window.selected_video_button = None
    main_window.target_videos = {}
    main_window._dropped_target_file_paths = dropped_files
    target_videos_list_actions.update_target_folder_button_tooltip(main_window)

    drop_keys = [sortable_widgets.DRAG_DROP_FOLDER_KEY] * len(dropped_files)
    _start_target_media_worker(
        main_window,
        folders_list=loaded_folders or None,
        files_list=dropped_files or None,
        folder_keys=drop_keys or None,
    )


@QtCore.Slot()
def filter_target_videos(main_window, *, generation: int | None = None):
    from app.ui.widgets.actions import video_control_actions

    if not _is_current_target_worker_gen(main_window, generation):
        return

    if _has_pending_target_media_thumbnail_work(main_window):
        QtCore.QTimer.singleShot(
            10, partial(filter_target_videos, main_window, generation=generation)
        )
        return

    if video_control_actions.is_issue_scan_active(main_window):
        video_control_actions._mark_pending_target_media_refresh(main_window)
        return
    _finalize_target_media_loading(main_window)
    if not isinstance(
        getattr(main_window, "targetVideosList", None),
        sortable_widgets.SortableListWidget,
    ):
        filter_actions.filter_target_videos(main_window)
    load_target_webcams(main_window)


@QtCore.Slot()
def load_target_webcams(main_window: "MainWindow", *args, **kwargs):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.is_issue_scan_active(main_window):
        video_control_actions._mark_pending_target_media_refresh(main_window)
        return
    if main_window.targetVideosFilterWebcamsCheckBox.isChecked():
        # Avoid duplicating webcams if they are already present in the list
        has_existing_webcams = any(
            getattr(b, "is_webcam", False) or getattr(b, "file_type", "") == "webcam"
            for b in (getattr(main_window, "target_videos", None) or {}).values()
        )
        if has_existing_webcams:
            return
        prev_cam_worker = getattr(main_window, "_webcam_loader_worker", None)
        if prev_cam_worker is not None:
            if prev_cam_worker.isRunning():
                return
            prev_cam_worker.blockSignals(True)
            main_window._webcam_loader_worker = None
        cam_gen = _next_webcam_worker_gen(main_window)
        cam_worker = ui_workers.TargetMediaLoaderWorker(
            main_window=main_window, webcam_mode=True
        )
        main_window._webcam_loader_worker = cam_worker
        if hasattr(cam_worker, "placeholder_update"):
            cam_worker.placeholder_update.connect(
                partial(_on_webcam_placeholder_update, main_window, generation=cam_gen)
            )
        cam_worker.webcam_thumbnail_ready.connect(
            partial(
                add_webcam_thumbnail_to_target_videos_list,
                main_window,
                generation=cam_gen,
            )
        )
        done_sig = getattr(cam_worker, "load_finished", None) or getattr(
            cam_worker, "finished", None
        )
        if done_sig is not None:
            done_sig.connect(
                partial(_on_webcam_worker_finished, main_window, generation=cam_gen)
            )
        cam_worker.start()
    else:
        _next_webcam_worker_gen(main_window)
        prev_cam_worker = getattr(main_window, "_webcam_loader_worker", None)
        if prev_cam_worker is not None:
            main_window._webcam_loader_worker = None
            _retire_loader_worker(main_window, prev_cam_worker)
        main_window.placeholder_update_signal.emit(main_window.targetVideosList, True)
        for (
            _,
            target_video,
        ) in main_window.target_videos.copy().items():  # Use a copy of the dict to prevent Dictionary changed during iteration exceptions
            if target_video.file_type == "webcam":
                target_video.remove_target_media_from_list()
                if target_video == main_window.selected_video_button:
                    main_window.selected_video_button = None
        main_window.placeholder_update_signal.emit(main_window.targetVideosList, False)


def clear_stop_loading_input_media(main_window: "MainWindow", clear_list: bool = True):
    _next_input_faces_worker_gen(main_window)
    # ADDED: Safely stop the batching timer and clear the queue.
    batch_timer = getattr(main_window, "_input_face_batch_timer", None)
    if batch_timer is not None:
        batch_timer.stop()
    main_window._pending_input_face_thumbnails = deque()
    if main_window.input_faces_loader_worker is not None:
        worker = main_window.input_faces_loader_worker
        main_window.input_faces_loader_worker = None
        _retire_loader_worker(main_window, worker)
    if clear_list:
        f_list = getattr(main_window, "inputFacesList", None)
        if f_list is not None and hasattr(f_list, "clear"):
            f_list.clear()


def _set_path_line_edit_value(line_edit: QtWidgets.QLineEdit, path: str) -> None:
    line_edit.setText(path)
    line_edit.setToolTip(path)


def _confirm_panel_clear(main_window: "MainWindow", title: str, message: str) -> bool:
    reply = QtWidgets.QMessageBox.question(
        main_window,
        title,
        message,
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        QtWidgets.QMessageBox.No,
    )
    return reply == QtWidgets.QMessageBox.Yes


def clear_all_target_media(main_window: "MainWindow") -> bool:
    import gc

    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(main_window, "clear all media"):
        return False

    t_list = getattr(main_window, "targetVideosList", None)
    has_list_items = bool(
        t_list is not None and hasattr(t_list, "count") and t_list.count() > 0
    )
    if not main_window.target_videos and not has_list_items:
        return False

    if not main_window.control.get("SkipClearConfirmationToggle", False):
        confirmed = _confirm_panel_clear(
            main_window,
            "Clear All Media",
            "This will remove all target media, including webcams, and reset the "
            "Target Media panel.\n\nFiles on disk will not be deleted.",
        )
        if not confirmed:
            return False

    clear_stop_loading_target_media(main_window, clear_list=False)

    # Stop processor first so nothing tries to read a cleared path
    vp = main_window.video_processor
    vp.stop_processing(refresh_current_frame=False)
    vp.media_path = None
    vp.file_type = None
    vp.current_frame = None
    if vp.media_capture:
        try:
            misc_helpers.release_capture(vp.media_capture)
        except Exception:
            pass
        vp.media_capture = None
    vp._clear_single_frame_preview_caches()

    # Don't auto-readd these while they still exist on disk
    seen = getattr(main_window, "_target_folder_seen_paths", None)
    if seen is None:
        seen = set()
        main_window._target_folder_seen_paths = seen
    ignored = getattr(main_window, "_target_folder_ignored_paths", None)
    if ignored is None:
        ignored = set()
        main_window._target_folder_ignored_paths = ignored
    for p in _existing_target_media_paths(main_window):
        np = _normalize_media_path(p)
        seen.add(np)
        ignored.add(np)

    # Clear SortableListWidget once up-front to avoid O(N^2) per-item relayouts,
    # then call remove_target_media_from_list() on each button for cleanup/deselect.
    t_list = getattr(main_window, "targetVideosList", None)
    if isinstance(t_list, sortable_widgets.SortableListWidget):
        t_list.clear()

    for target_media_button in list(main_window.target_videos.values()):
        target_media_button.remove_target_media_from_list()

    if main_window.target_faces:
        card_actions.clear_target_faces(main_window, refresh_frame=False)

    main_window.target_videos.clear()
    main_window.selected_video_button = None
    main_window._loaded_target_folder_paths = []
    main_window._dropped_target_file_paths = []
    if t_list is not None and hasattr(t_list, "clear"):
        if not hasattr(t_list, "count") or t_list.count() > 0:
            t_list.clear()
    from app.ui.widgets.actions import target_videos_list_actions

    target_videos_list_actions.update_target_folder_button_tooltip(main_window)
    target_videos_list_actions.refresh_target_dimension_slider_bounds(main_window)

    # Ensure preview is cleared even if nothing was selected
    main_window.scene.clear()
    main_window.graphicsViewFrame.update()
    if hasattr(main_window, "timelineContainer"):
        main_window.timelineContainer.thumbnail_track.request_thumbnails()
    main_window.videoSeekSlider.blockSignals(True)
    main_window.videoSeekSlider.setMaximum(1)
    main_window.videoSeekSlider.setValue(0)
    main_window.videoSeekSlider.blockSignals(False)

    main_window.placeholder_update_signal.emit(main_window.targetVideosList, False)

    set_target_folder_auto_watch(
        main_window,
        bool(main_window.control.get("AutoLoadTargetFolderToggle", False)),
    )

    # Free media-related GPU memory only (keep models loaded)
    if not getattr(main_window, "is_batch_processing", False):
        from app.processors.utils import platform_support

        gc.collect()
        platform_support.clear_all_vram_caches(
            getattr(getattr(main_window, "models_processor", None), "device_type", "")
        )

    return True


def clear_all_input_faces(main_window: "MainWindow") -> bool:
    from app.ui.widgets.actions import (
        face_set_actions,
        input_faces_list_actions,
        video_control_actions,
    )

    if video_control_actions.block_if_issue_scan_active(main_window, "clear all faces"):
        return False

    f_list = getattr(main_window, "inputFacesList", None)
    has_list_items = bool(
        f_list is not None and hasattr(f_list, "count") and f_list.count() > 0
    )
    if not main_window.input_faces and not has_list_items:
        return False

    if not main_window.control.get("SkipClearConfirmationToggle", False):
        confirmed = _confirm_panel_clear(
            main_window,
            "Clear All Faces",
            "This will remove all input faces and reset the Input Faces panel.\n\n"
            "Files on disk will not be deleted.",
        )
        if not confirmed:
            return False

    clear_stop_loading_input_media(main_window, clear_list=False)

    if isinstance(f_list, sortable_widgets.SortableListWidget):
        f_list.clear()
        target_faces = getattr(main_window, "target_faces", None) or {}
        for input_face_button in list(main_window.input_faces.values()):
            input_face_button.remove_kv_data_file()
            face_id = getattr(input_face_button, "face_id", None)
            if face_id is not None:
                for target_face in target_faces.values():
                    if hasattr(target_face, "remove_assigned_input_face"):
                        target_face.remove_assigned_input_face(face_id)
            if hasattr(input_face_button, "kv_map"):
                input_face_button.kv_map = None
            if hasattr(input_face_button, "kv_alignment"):
                input_face_button.kv_alignment = None
            if hasattr(input_face_button, "cropped_face"):
                input_face_button.cropped_face = None
            if hasattr(input_face_button, "embedding_store") and isinstance(
                input_face_button.embedding_store, dict
            ):
                input_face_button.embedding_store.clear()
            input_face_button.deleteLater()
    else:
        for input_face_button in list(main_window.input_faces.values()):
            input_face_button.remove_kv_data_file()
            input_face_button._remove_face_from_lists()
            if hasattr(input_face_button, "kv_map"):
                input_face_button.kv_map = None
            if hasattr(input_face_button, "kv_alignment"):
                input_face_button.kv_alignment = None
            if hasattr(input_face_button, "cropped_face"):
                input_face_button.cropped_face = None
            if hasattr(input_face_button, "embedding_store") and isinstance(
                input_face_button.embedding_store, dict
            ):
                input_face_button.embedding_store.clear()
            input_face_button.deleteLater()

    main_window.input_faces.clear()
    face_set_actions.forget_loaded(main_window)
    from app.processors import iris_color

    iris_color.clear_sample_cache()
    gc.collect()
    platform_support.empty_cache()
    main_window._loaded_input_face_folder_paths = []
    main_window._dropped_input_face_paths = []
    if f_list is not None and hasattr(f_list, "clear"):
        if not hasattr(f_list, "count") or f_list.count() > 0:
            f_list.clear()

    common_widget_actions.refresh_frame(main_window)
    _set_path_line_edit_value(main_window.inputFacesPathLineEdit, "")
    main_window.last_input_media_folder_path = ""
    input_faces_list_actions.update_input_faces_folder_button_tooltip(main_window)
    input_faces_list_actions.refresh_input_faces_dimension_slider_bounds(main_window)
    main_window.placeholder_update_signal.emit(main_window.inputFacesList, False)
    return True


def delete_all_input_faces_to_trash(main_window: "MainWindow") -> bool:
    from send2trash import send2trash

    from app.ui.widgets.actions import (
        face_set_actions,
        input_faces_list_actions,
        video_control_actions,
    )

    if video_control_actions.block_if_issue_scan_active(
        main_window, "delete all input faces"
    ):
        return False

    buttons = [
        b
        for b in (main_window.input_faces or {}).values()
        if getattr(b, "media_path", None) and os.path.exists(b.media_path)
    ]
    if not buttons:
        return False

    # The photos of the Face Sets stay on the disk; only their cards are removed.
    stored = face_set_actions.stored_photos(main_window, buttons)
    if not main_window.control.get("SkipClearConfirmationToggle", False):
        file_count = sum(b.media_path not in stored for b in buttons)
        note = face_set_actions.stored_photos_note(stored)
        confirmed = _confirm_panel_clear(
            main_window,
            "Delete All Face Files",
            f"Send {file_count} file(s) from the Input Faces pane to the recycle bin?\n\n"
            "This cannot be undone from the app (files go to the system trash)."
            + (f"\n\n{note}" if note else ""),
        )
        if not confirmed:
            return False
    else:
        face_set_actions.tell_photos_kept(main_window, stored)

    clear_stop_loading_input_media(main_window, clear_list=False)

    f_list = getattr(main_window, "inputFacesList", None)
    use_fast_clear = isinstance(f_list, sortable_widgets.SortableListWidget)
    target_faces = getattr(main_window, "target_faces", None) or {}
    items_to_remove: list[sortable_widgets.SortableListWidgetItem] = []
    failed_trash_count = 0
    removed_any = False

    for face_key, button in list(main_window.input_faces.items()):
        path = getattr(button, "media_path", None)
        if path and path not in stored and os.path.exists(path):
            try:
                send2trash(path)
                print(f"[INFO] {path} has been sent to the trash.")
            except Exception as exc:
                print(f"[ERROR] Failed to trash {path}: {exc}")
                failed_trash_count += 1
                continue

        button.remove_kv_data_file()
        face_id = getattr(button, "face_id", face_key)
        if use_fast_clear:
            list_item = getattr(button, "list_item", None)
            if (
                isinstance(list_item, sortable_widgets.SortableListWidgetItem)
                and f_list is not None
                and f_list.row(list_item) >= 0
            ):
                items_to_remove.append(list_item)
            if face_id is not None:
                for target_face in target_faces.values():
                    if hasattr(target_face, "remove_assigned_input_face"):
                        target_face.remove_assigned_input_face(face_id)
        else:
            button._remove_face_from_lists()

        main_window.input_faces.pop(face_key, None)
        if hasattr(button, "kv_map"):
            button.kv_map = None
        if hasattr(button, "kv_alignment"):
            button.kv_alignment = None
        if hasattr(button, "cropped_face"):
            button.cropped_face = None
        if hasattr(button, "embedding_store") and isinstance(
            button.embedding_store, dict
        ):
            button.embedding_store.clear()
        if not use_fast_clear:
            button.deleteLater()
        removed_any = True

    if use_fast_clear and f_list is not None:
        if not main_window.input_faces:
            f_list.clear()
        elif items_to_remove:
            f_list.remove_media_items(items_to_remove)

    gc.collect()
    platform_support.empty_cache()

    if not main_window.input_faces:
        from app.processors import iris_color

        iris_color.clear_sample_cache()
        face_set_actions.forget_loaded(main_window)
        main_window._loaded_input_face_folder_paths = []
        main_window._dropped_input_face_paths = []
        if f_list is not None and hasattr(f_list, "clear"):
            if not hasattr(f_list, "count") or f_list.count() > 0:
                f_list.clear()
        _set_path_line_edit_value(main_window.inputFacesPathLineEdit, "")
        main_window.last_input_media_folder_path = ""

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

    if removed_any:
        common_widget_actions.refresh_frame(main_window)
    input_faces_list_actions.update_input_faces_folder_button_tooltip(main_window)
    input_faces_list_actions.refresh_input_faces_dimension_slider_bounds(main_window)
    if not main_window.input_faces:
        main_window.placeholder_update_signal.emit(main_window.inputFacesList, False)
    return removed_any


def clear_all_embeddings(main_window: "MainWindow") -> bool:
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear all embeddings"
    ):
        return False

    if not main_window.merged_embeddings:
        return False

    if not main_window.control.get("SkipClearConfirmationToggle", False):
        confirmed = _confirm_panel_clear(
            main_window,
            "Clear All Embeddings",
            "This will remove all embeddings and reset the Embeddings panel.\n\n"
            "Files on disk will not be deleted.",
        )
        if not confirmed:
            return False

    card_actions.clear_merged_embeddings(main_window)
    return True


def delete_all_target_media_to_trash(main_window: "MainWindow") -> bool:
    import gc

    from send2trash import send2trash

    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "delete all target media"
    ):
        return False

    # Only real files currently in the target pane (skip webcams / missing paths)
    buttons = [
        b
        for b in (main_window.target_videos or {}).values()
        if not getattr(b, "is_webcam", False)
        and getattr(b, "media_path", None)
        and os.path.exists(b.media_path)
    ]
    if not buttons:
        return False

    if not main_window.control.get("SkipClearConfirmationToggle", False):
        confirmed = _confirm_panel_clear(
            main_window,
            "Delete All Target Files",
            f"Send {len(buttons)} file(s) from the Target Media pane to the recycle bin?\n\n"
            "This cannot be undone from the app (files go to the system trash).",
        )
        if not confirmed:
            return False

    clear_stop_loading_target_media(main_window, clear_list=False)

    tl = getattr(main_window, "timelineContainer", None)
    thumb_track = getattr(tl, "thumbnail_track", None) if tl is not None else None
    if thumb_track is not None and hasattr(thumb_track, "stop_workers"):
        try:
            thumb_track.stop_workers()
        except Exception:
            pass

    vp = main_window.video_processor
    vp.stop_processing(refresh_current_frame=False)
    media_pipeline = getattr(vp, "media_pipeline", None)
    if media_pipeline is not None and hasattr(
        media_pipeline, "release_live_sound_source"
    ):
        try:
            media_pipeline.release_live_sound_source()
        except Exception:
            pass
    vp.media_path = None
    vp.file_type = None
    vp.current_frame = None
    if vp.media_capture:
        try:
            misc_helpers.release_capture(vp.media_capture)
        except Exception:
            pass
        vp.media_capture = None
    vp._clear_single_frame_preview_caches()

    t_list = getattr(main_window, "targetVideosList", None)
    failed_trash_count = 0
    for button in list(main_window.target_videos.values()):
        cap = getattr(button, "media_capture", None)
        if cap is not None:
            try:
                misc_helpers.release_capture(cap)
            except Exception:
                pass
            button.media_capture = None
        path = getattr(button, "media_path", None)
        is_webcam = getattr(button, "is_webcam", False)
        if path and not is_webcam and os.path.exists(path):
            try:
                send2trash(path)
                print(f"[INFO] {path} has been sent to the trash.")
            except Exception as e:
                print(f"[ERROR] Failed to trash {path}: {e}")
                failed_trash_count += 1
                continue
        button.remove_target_media_from_list()

    if main_window.target_faces:
        card_actions.clear_target_faces(main_window, refresh_frame=False)

    main_window.selected_video_button = None
    if failed_trash_count == 0:
        main_window.target_videos.clear()
        main_window._loaded_target_folder_paths = []
        main_window._dropped_target_file_paths = []
        if t_list is not None and hasattr(t_list, "clear"):
            if not hasattr(t_list, "count") or t_list.count() > 0:
                t_list.clear()
    else:
        try:
            common_widget_actions.create_and_show_toast_message(
                main_window,
                "Delete Incomplete",
                f"Could not move {failed_trash_count} file(s) to recycle bin; remaining cards were kept.",
                style_type="warning",
            )
        except Exception:
            pass
    from app.ui.widgets.actions import target_videos_list_actions

    target_videos_list_actions.update_target_folder_button_tooltip(main_window)
    target_videos_list_actions.refresh_target_dimension_slider_bounds(main_window)
    main_window.scene.clear()
    main_window.graphicsViewFrame.update()
    if hasattr(main_window, "timelineContainer"):
        main_window.timelineContainer.thumbnail_track.request_thumbnails()
    if hasattr(main_window, "videoSeekSlider"):
        main_window.videoSeekSlider.blockSignals(True)
        main_window.videoSeekSlider.setMaximum(1)
        main_window.videoSeekSlider.setValue(0)
        main_window.videoSeekSlider.blockSignals(False)
    main_window.placeholder_update_signal.emit(main_window.targetVideosList, False)

    if not getattr(main_window, "is_batch_processing", False):
        from app.processors.utils import platform_support

        gc.collect()
        platform_support.clear_all_vram_caches(
            getattr(getattr(main_window, "models_processor", None), "device_type", "")
        )
        set_target_folder_auto_watch(
            main_window,
            bool(main_window.control.get("AutoLoadTargetFolderToggle", False)),
        )

    return True


def _build_panel_context_menu(
    main_window: "MainWindow",
    list_widget: QtWidgets.QListWidget,
    panel_type: str,
) -> QtWidgets.QMenu:
    from app.ui.widgets.actions import video_control_actions

    scan_active = video_control_actions.is_issue_scan_active(main_window)
    menu = QtWidgets.QMenu(list_widget)

    if panel_type == "target_media":
        clear_action = QtGui.QAction("Clear All Media", menu)
        clear_action.setEnabled(bool(main_window.target_videos) and not scan_active)
        clear_action.triggered.connect(partial(clear_all_target_media, main_window))
        menu.addAction(clear_action)

        delete_action = QtGui.QAction("⚠ Delete all files to recycle bin", menu)
        has_files = any(
            not getattr(b, "is_webcam", False)
            and getattr(b, "media_path", None)
            and os.path.exists(b.media_path)
            for b in (main_window.target_videos or {}).values()
        )
        delete_action.setEnabled(has_files and not scan_active)
        delete_action.triggered.connect(
            partial(delete_all_target_media_to_trash, main_window)
        )
        menu.addAction(delete_action)
    elif panel_type == "input_faces":
        clear_action = QtGui.QAction("Clear All Faces", menu)
        clear_action.setEnabled(bool(main_window.input_faces) and not scan_active)
        clear_action.triggered.connect(partial(clear_all_input_faces, main_window))
        menu.addAction(clear_action)

        delete_faces_action = QtGui.QAction(
            "⚠ Delete all face files to recycle bin", menu
        )
        has_face_files = any(
            getattr(b, "media_path", None) and os.path.exists(b.media_path)
            for b in (main_window.input_faces or {}).values()
        )
        delete_faces_action.setEnabled(has_face_files and not scan_active)
        delete_faces_action.triggered.connect(
            partial(delete_all_input_faces_to_trash, main_window)
        )
        menu.addAction(delete_faces_action)
    else:
        clear_action = QtGui.QAction("Clear All Embeddings", menu)
        clear_action.setEnabled(bool(main_window.merged_embeddings) and not scan_active)
        clear_action.triggered.connect(partial(clear_all_embeddings, main_window))
        menu.addAction(clear_action)

    return menu


def _show_panel_context_menu(
    main_window: "MainWindow",
    list_widget: QtWidgets.QListWidget,
    panel_type: str,
    position: QtCore.QPoint,
) -> None:
    if list_widget.itemAt(position) is not None:
        return

    menu = _build_panel_context_menu(main_window, list_widget, panel_type)
    menu.exec(list_widget.viewport().mapToGlobal(position))


def _set_up_panel_context_menu(
    main_window: "MainWindow",
    list_widget: QtWidgets.QListWidget,
    panel_type: str,
) -> None:
    list_widget.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
    list_widget.customContextMenuRequested.connect(
        partial(_show_panel_context_menu, main_window, list_widget, panel_type)
    )


@QtCore.Slot()
def select_input_face_images(
    main_window: "MainWindow", source_type="folder", folder_name=False, files_list=None
):
    from app.ui.widgets.actions import input_faces_list_actions, video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "load input faces"
    ):
        return

    files_list = list(files_list) if files_list else []
    if source_type == "folder":
        folder_name = QtWidgets.QFileDialog.getExistingDirectory(
            dir=main_window.last_input_media_folder_path
        )
        if not folder_name:
            return
        main_window.inputFacesPathLineEdit.setText(folder_name)
        main_window.inputFacesPathLineEdit.setToolTip(folder_name)
        main_window.last_input_media_folder_path = folder_name

    elif source_type == "files":
        files_list = QtWidgets.QFileDialog.getOpenFileNames()[0]
        if not files_list:
            return
        file_dir = misc_helpers.get_dir_of_file(files_list[0])
        main_window.inputFacesPathLineEdit.setText(file_dir)
        main_window.inputFacesPathLineEdit.setToolTip(file_dir)
        main_window.last_input_media_folder_path = file_dir

    keep_cb = getattr(main_window, "inputFacesKeepFoldersCheckBox", None)
    keep_folders = bool(keep_cb is not None and keep_cb.isChecked())

    loaded_folders = list(
        getattr(main_window, "_loaded_input_face_folder_paths", None) or []
    )
    dropped_files = list(getattr(main_window, "_dropped_input_face_paths", None) or [])

    if not keep_folders:
        clear_stop_loading_input_media(main_window)
        card_actions.clear_input_faces(main_window)
        f_list = getattr(main_window, "inputFacesList", None)
        if f_list is not None and hasattr(f_list, "clear"):
            f_list.clear()
        loaded_folders = []
        dropped_files = []
    else:
        _drain_input_face_thumbnails(main_window)
        clear_stop_loading_input_media(main_window, clear_list=False)

    if folder_name and isinstance(folder_name, str):
        _add_unique_folder(loaded_folders, folder_name)
    if files_list:
        existing_drop_norms = {
            os.path.normcase(os.path.normpath(p)) for p in dropped_files
        }
        for fpath in files_list:
            norm = os.path.normcase(os.path.normpath(fpath))
            if norm not in existing_drop_norms:
                dropped_files.append(os.path.normpath(fpath))
                existing_drop_norms.add(norm)

    main_window._loaded_input_face_folder_paths = loaded_folders
    main_window._dropped_input_face_paths = dropped_files
    input_faces_list_actions.update_input_faces_folder_button_tooltip(main_window)

    folder_keys = (
        [sortable_widgets.DRAG_DROP_FOLDER_KEY] * len(files_list)
        if files_list
        else None
    )
    _start_input_faces_worker(
        main_window,
        folder_name=folder_name,
        files_list=files_list,
        folder_keys=folder_keys,
    )


def load_dropped_input_faces(
    main_window: "MainWindow",
    dropped_folders: list[str],
    dropped_files: list[str],
) -> None:
    from app.ui.widgets.actions import input_faces_list_actions

    if not dropped_folders and not dropped_files:
        return

    loaded_folders = list(
        getattr(main_window, "_loaded_input_face_folder_paths", None) or []
    )
    tracked_drops = list(getattr(main_window, "_dropped_input_face_paths", None) or [])
    for folder in dropped_folders:
        _add_unique_folder(loaded_folders, folder)

    f_list = getattr(main_window, "inputFacesList", None)
    new_dropped_files: list[str] = []
    existing_drop_norms = {os.path.normcase(os.path.normpath(p)) for p in tracked_drops}
    seen_batch_files: set[str] = set()
    for fpath in dropped_files:
        norm = os.path.normcase(os.path.normpath(fpath))
        if norm in seen_batch_files:
            continue
        seen_batch_files.add(norm)
        if norm not in existing_drop_norms:
            tracked_drops.append(os.path.normpath(fpath))
            existing_drop_norms.add(norm)
        if isinstance(
            f_list, sortable_widgets.SortableListWidget
        ) and f_list.has_media_item(sortable_widgets.DRAG_DROP_FOLDER_KEY, fpath):
            continue
        new_dropped_files.append(fpath)

    main_window._loaded_input_face_folder_paths = loaded_folders
    main_window._dropped_input_face_paths = tracked_drops
    if loaded_folders:
        main_window.last_input_media_folder_path = loaded_folders[-1]
        _sync_input_faces_path_line_edit(main_window)
    input_faces_list_actions.update_input_faces_folder_button_tooltip(main_window)

    if not dropped_folders and not new_dropped_files:
        return

    _drain_input_face_thumbnails(main_window)
    clear_stop_loading_input_media(main_window, clear_list=False)
    drop_keys = [sortable_widgets.DRAG_DROP_FOLDER_KEY] * len(new_dropped_files)
    _start_input_faces_worker(
        main_window,
        folders_list=dropped_folders or None,
        files_list=new_dropped_files or None,
        folder_keys=drop_keys or None,
    )


def reload_loaded_input_face_folders(main_window: "MainWindow") -> None:
    from app.ui.widgets.actions import input_faces_list_actions

    loaded_folders = list(
        getattr(main_window, "_loaded_input_face_folder_paths", None) or []
    )
    dropped_files = [
        p
        for p in (getattr(main_window, "_dropped_input_face_paths", None) or [])
        if os.path.exists(p)
    ]
    if not loaded_folders and not dropped_files:
        return

    clear_stop_loading_input_media(main_window)
    card_actions.clear_input_faces(main_window)
    f_list = getattr(main_window, "inputFacesList", None)
    if f_list is not None and hasattr(f_list, "clear"):
        if not hasattr(f_list, "count") or f_list.count() > 0:
            f_list.clear()
    main_window._dropped_input_face_paths = dropped_files
    input_faces_list_actions.update_input_faces_folder_button_tooltip(main_window)

    drop_keys = [sortable_widgets.DRAG_DROP_FOLDER_KEY] * len(dropped_files)
    _start_input_faces_worker(
        main_window,
        folders_list=loaded_folders or None,
        files_list=dropped_files or None,
        folder_keys=drop_keys or None,
    )


def set_up_list_widget_placeholder(
    main_window: "MainWindow", list_widget: QtWidgets.QListWidget
):
    # Placeholder label
    placeholder_label = QtWidgets.QLabel(list_widget)
    placeholder_label.setText(
        "<html><body style='text-align:center;'>"
        "<p>Drop Files</p>"
        "<p><b>or</b></p>"
        "<p>Click here to Select a Folder</p>"
        "</body></html>"
    )
    # placeholder_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    placeholder_label.setStyleSheet("color: gray; font-size: 15px; font-weight: bold;")

    # Center the label inside the QListWidget
    # placeholder_label.setGeometry(list_widget.rect())  # Match QListWidget's size
    placeholder_label.setAttribute(
        QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents
    )  # Allow interactions to pass through
    placeholder_label.setVisible(not list_widget.count())  # Show if the list is empty

    # Use a QVBoxLayout to center the placeholder label
    layout = QtWidgets.QVBoxLayout(list_widget)
    layout.addWidget(placeholder_label)
    layout.setAlignment(
        QtCore.Qt.AlignmentFlag.AlignCenter
    )  # Center the label vertically and horizontally
    layout.setContentsMargins(0, 0, 0, 0)  # Remove margins to ensure full coverage

    # Keep a reference for toggling visibility later
    list_widget.placeholder_label = placeholder_label
    # Set default cursor as PointingHand
    list_widget.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)


def select_output_media_folder(main_window: "MainWindow"):
    folder_name = QtWidgets.QFileDialog.getExistingDirectory(main_window)
    if folder_name:
        main_window.outputFolderLineEdit.setText(folder_name)
        common_widget_actions.create_control(
            main_window, "OutputMediaFolder", folder_name
        )


def _show_missing_folder_message(
    main_window: "MainWindow", folder_label: str, folder_name: str | None = None
) -> None:
    if folder_name:
        message = f"Could not find:\n{folder_name}"
    else:
        message = f"No {folder_label.lower()} is currently set."
    common_widget_actions.create_and_show_messagebox(
        main_window,
        f"{folder_label} Unavailable",
        message,
        parent_widget=main_window,
    )


def _open_folder_in_file_manager(main_window: "MainWindow", folder_name: str) -> None:
    normalized_path = os.path.normpath(os.path.abspath(folder_name))

    if sys.platform == "win32":
        try:
            subprocess.Popen(["explorer", normalized_path])
        except FileNotFoundError:
            subprocess.Popen([r"C:\Windows\explorer.exe", normalized_path])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", normalized_path])
    else:
        subprocess.Popen(["xdg-open", normalized_path])


def open_output_media_folder(main_window: "MainWindow", folder_name: str | None = None):
    if not folder_name:
        configured_folder = main_window.control.get("OutputMediaFolder")
        folder_name = configured_folder if isinstance(configured_folder, str) else None
    if not isinstance(folder_name, str) or not folder_name.strip():
        _show_missing_folder_message(main_window, "Output Folder")
        return
    if not os.path.isdir(folder_name):
        _show_missing_folder_message(main_window, "Output Folder", folder_name)
        return
    _open_folder_in_file_manager(main_window, folder_name)


def open_target_media_folder(main_window: "MainWindow"):
    folder_name = main_window.targetVideosPathLineEdit.text().strip()
    if not folder_name:
        folder_name = getattr(main_window, "last_target_media_folder_path", "").strip()
    if not folder_name:
        _show_missing_folder_message(main_window, "Target Media Folder")
        return
    if not os.path.isdir(folder_name):
        _show_missing_folder_message(main_window, "Target Media Folder", folder_name)
        return
    _open_folder_in_file_manager(main_window, folder_name)


def open_input_faces_folder(main_window: "MainWindow"):
    folder_name = main_window.inputFacesPathLineEdit.text().strip()
    if not folder_name:
        folder_name = getattr(main_window, "last_input_media_folder_path", "").strip()
    if not folder_name:
        _show_missing_folder_message(main_window, "Input Faces Folder")
        return
    if not os.path.isdir(folder_name):
        _show_missing_folder_message(main_window, "Input Faces Folder", folder_name)
        return
    _open_folder_in_file_manager(main_window, folder_name)


def show_shortcuts(main_window: "MainWindow"):
    # HTML formating
    shortcuts_text = (
        "<b><u>Actions:</u></b><br>"
        "<b>F11</b> : Fullscreen<br>"
        "<b>T</b> : Theatre Mode<br>"
        "<b>Space</b> : Play/Stop<br>"
        "<b>R</b> : Record start/stop<br>"
        "<b>S</b> : Swap face<br>"
        "<br>"
        "<b><u>Seeking:</u></b><br>"
        "<b>V</b> : Advance 1 frame<br>"
        "<b>C</b> : Rewind 1 frame<br>"
        "<b>D</b> : Advance frames by slider value<br>"
        "<b>A</b> : Rewind frames by slider value<br>"
        "<b>Z</b> : Seek to start<br>"
        "<br>"
        "<b><u>Markers:</u></b><br>"
        "<b>F</b> : Add video marker<br>"
        "<b>ALT+F</b> : Remove video marker<br>"
        "<b>W</b> : Move to next marker<br>"
        "<b>Q</b> : Move to previous marker<br>"
        "<br>"
        "<b><u>Viewport:</u></b><br>"
        "<b>Ctrl+0</b> : Fit to View<br>"
        "<b>Ctrl+1</b> : 100% Zoom<br>"
        "<b>Middle Mouse Drag</b> : Pan view<br>"
        "<b>X</b> : Face Compare<br>"
        "<b>Right Click</b> : Viewport menu (Fit to View, 100% Zoom, Save Image)<br>"
        "<br>"
    )

    main_window.display_messagebox_signal.emit(
        "Shortcuts",
        shortcuts_text,
        main_window,
    )


def show_presets(main_window: "MainWindow"):
    # HTML formating
    presets_text = (
        "<b><u>What are Presets?</u></b><br>"
        "Presets are a functionality that allows saving and applying parameters on swapped faces.<br>"
        "Saved options come from the: 'Face Swap', 'Face Editor', 'Restorers', 'Denoiser', and 'Settings' tabs."
        "<br><br>"
        "<b><u>Option Categories</u></b><br>"
        "There are two distinct categories:"
        "<br><br>"
        "<b>1. Parameters (Applied <u>per face</u>)</b><br>"
        "Includes all options from:<br>"
        "&nbsp;&nbsp;&bull; 'Face Swap'<br>"
        "&nbsp;&nbsp;&bull; 'Face Editor'<br>"
        "&nbsp;&nbsp;&bull; 'Restorers'"
        "<br><br>"
        "<b>2. Controls (Applied <u>globally</u>)</b><br>"
        "Includes all options from:<br>"
        "&nbsp;&nbsp;&bull; 'Denoiser'<br>"
        "&nbsp;&nbsp;&bull; 'Settings'"
        "<br><br>"
        # Une couleur (ex: #FFCC00 pour jaune/orange) aide à attirer l'œil
        "<b><u><font color='#FFCC00'>IMPORTANT</font></u></b><br>"
        "To apply the <b>Controls</b> options (Denoiser/Settings), the "
        "<b>'Apply Settings'</b> button <u>must be checked</u> (it is OFF by default)."
    )

    main_window.display_messagebox_signal.emit(
        "Presets",
        presets_text,
        main_window,
    )


def _get_app_display_metadata(main_window: "MainWindow") -> AppDisplayMetadata:
    metadata = getattr(main_window, "app_display_metadata", None)
    if metadata is not None:
        return metadata

    base_title = getattr(main_window, "_base_window_title", main_window.windowTitle())
    return get_app_display_metadata(main_window.project_root_path, base_title)


def _open_about_link(main_window: "MainWindow", link_type: str):
    project_root = Path(main_window.project_root_path)
    local_links = {
        "quickstart": project_root / "docs" / "quickstart.md",
        "manual": project_root / "docs" / "user_manual.md",
    }
    remote_links = {
        "github": "https://github.com/VisoMasterFusion/VisoMaster-Fusion",
        "discord": "https://discord.gg/5rx4SQuDbp",
    }

    if link_type in local_links:
        target_path = local_links[link_type]
        if target_path.is_file():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(target_path.resolve()))
            )
        else:
            common_widget_actions.create_and_show_messagebox(
                main_window,
                "Document Not Found",
                f"Could not find:\n{target_path}",
                parent_widget=main_window,
            )
        return

    target_url = remote_links.get(link_type)
    if target_url:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(target_url))


def show_about(main_window: "MainWindow"):
    dialog = QtWidgets.QDialog(main_window)
    dialog.setWindowTitle("About")
    dialog.setModal(True)
    dialog.setMinimumWidth(420)

    layout = QtWidgets.QVBoxLayout(dialog)
    layout.setContentsMargins(18, 18, 18, 18)
    layout.setSpacing(12)

    title_label = QtWidgets.QLabel("VisoMaster Fusion", dialog)
    title_font = title_label.font()
    title_font.setPointSize(title_font.pointSize() + 2)
    title_font.setBold(True)
    title_label.setFont(title_font)

    version_label = QtWidgets.QLabel(
        _get_app_display_metadata(main_window).about_version_text, dialog
    )
    description_label = QtWidgets.QLabel(
        "Advanced image and video editing toolkit.\n"
        "See the User Manual for setup and usage guidance.",
        dialog,
    )
    description_label.setWordWrap(True)

    links_group = QtWidgets.QGroupBox("Quick Links", dialog)
    links_layout = QtWidgets.QVBoxLayout(links_group)
    links_layout.setContentsMargins(12, 12, 12, 12)
    links_layout.setSpacing(6)

    links_label = QtWidgets.QLabel(links_group)
    links_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
    links_label.setTextInteractionFlags(
        QtCore.Qt.TextInteractionFlag.TextBrowserInteraction
    )
    links_label.setOpenExternalLinks(False)
    links_label.setWordWrap(True)
    links_label.setText(
        '<a href="quickstart">Quick Start Guide</a><br>'
        '<a href="manual">User Manual</a><br>'
        '<a href="discord">Discord</a><br>'
        '<a href="github">GitHub</a>'
    )
    links_label.linkActivated.connect(
        lambda link_type: _open_about_link(main_window, link_type)
    )
    links_layout.addWidget(links_label)

    close_button = QtWidgets.QPushButton("Close", dialog)
    close_button.clicked.connect(dialog.accept)

    layout.addWidget(title_label)
    layout.addWidget(version_label)
    layout.addWidget(description_label)
    layout.addWidget(links_group)
    layout.addWidget(close_button, alignment=QtCore.Qt.AlignmentFlag.AlignRight)

    dialog.exec()


def _get_target_folder_path(main_window: "MainWindow") -> str:
    path = ""
    line = getattr(main_window, "targetVideosPathLineEdit", None)
    if line is not None:
        path = (line.text() or "").strip()
    if not path:
        path = (getattr(main_window, "last_target_media_folder_path", "") or "").strip()
    return path if path and os.path.isdir(path) else ""


def _existing_target_media_paths(main_window: "MainWindow") -> set[str]:
    paths = set()
    for button in (main_window.target_videos or {}).values():
        media_path = getattr(button, "media_path", None)
        if media_path:
            paths.add(_normalize_media_path(media_path))
    return paths


def _is_target_media_file_stable(main_window: "MainWindow", path: str) -> bool:
    """True once ``path`` has been observed at the same non-zero size across
    two consecutive scans.

    Files inside a watched folder (e.g. the destination of an in-progress
    browser download) can appear in a ``directoryChanged`` event before all
    their bytes are written to disk. Reading such a file yields a
    truncated/empty buffer, which surfaces downstream as
    ``cv2.imdecode`` raising "(-215:Assertion failed) !buf.empty()".
    Requiring the size to be stable across two scan passes (roughly one
    debounce interval apart) avoids handing a still-writing file to the
    loader.
    """
    size_cache = getattr(main_window, "_target_folder_pending_sizes", None)
    if size_cache is None:
        size_cache = {}
        main_window._target_folder_pending_sizes = size_cache

    try:
        size = os.path.getsize(path)
    except OSError:
        # File briefly inaccessible (still being created/locked) — not stable yet.
        return False

    if size == 0:
        size_cache[path] = (size, size_cache.get(path, (0, time.monotonic()))[1])
        return False

    prev = size_cache.get(path)
    if prev is not None and prev[0] == size:
        size_cache.pop(path, None)
        return True

    # First time seeing this file, or its size changed since last scan —
    # remember the size (and first-seen time) and check again next cycle.
    first_seen = prev[1] if prev is not None else time.monotonic()
    size_cache[path] = (size, first_seen)
    return False


# Files pending longer than this are loaded anyway on the next scan rather
# than polled forever (e.g. a stalled/failed download that will never
# finish) — the existing read_image_file error handling covers a genuine
# failure at that point, same as before this stability check existed.
_TARGET_MEDIA_STABILITY_TIMEOUT_SECONDS = 30.0


def _normalize_media_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _path_is_under_folder(path: str, folder: str) -> bool:
    """True if ``path`` is ``folder`` or a descendant (no file open / no lock)."""
    try:
        common = os.path.commonpath(
            [_normalize_media_path(folder), _normalize_media_path(path)]
        )
        return _normalize_media_path(common) == _normalize_media_path(folder)
    except ValueError:
        return False


def _reset_selected_target_video_if_removed(main_window: "MainWindow") -> None:
    """Stop playback, release capture, and clear face/scene state when the active media is unloaded."""
    if hasattr(main_window, "targetFacesList"):
        try:
            card_actions.clear_target_faces(main_window, refresh_frame=False)
        except Exception:
            pass
    video_processor = getattr(main_window, "video_processor", None)
    if video_processor is not None:
        try:
            video_processor.stop_processing(refresh_current_frame=False)
        except Exception:
            pass
        media_capture = getattr(video_processor, "media_capture", None)
        if media_capture is not None:
            try:
                misc_helpers.release_capture(media_capture)
            except Exception:
                pass
            try:
                video_processor.media_capture = None
            except Exception:
                pass
    try:
        main_window.selected_video_button = None
    except Exception:
        pass
    if hasattr(main_window, "selected_target_face_id"):
        main_window.selected_target_face_id = None
    if hasattr(main_window, "cur_selected_target_face_button"):
        main_window.cur_selected_target_face_button = None
    if hasattr(main_window, "parameters"):
        main_window.parameters = cast("FacesParametersTypes", {})
    scene = getattr(main_window, "scene", None)
    if scene is not None:
        try:
            scene.clear()
        except Exception:
            pass


def _resolve_list_item_button(list_widget, item):
    if item is None:
        return None
    if hasattr(item, "cardButton"):
        btn = item.cardButton()
        if btn is not None:
            return btn
    item_widget_fn = getattr(list_widget, "itemWidget", None)
    if callable(item_widget_fn):
        return item_widget_fn(item)
    return None


def _prune_missing_auto_loaded_target_media(
    main_window: "MainWindow", folder: str, on_disk: set[str]
) -> None:
    """Unload list items under ``folder`` whose files are no longer on disk.

    Uses only path membership checks (no open/read) so files are never locked.
    """
    list_widget = getattr(main_window, "targetVideosList", None)
    if list_widget is None:
        return
    count_fn = getattr(list_widget, "count", None)
    item_fn = getattr(list_widget, "item", None)
    take_fn = getattr(list_widget, "takeItem", None)
    if not (callable(count_fn) and callable(item_fn) and callable(take_fn)):
        return

    removed_any = False
    updates_fn = getattr(list_widget, "setUpdatesEnabled", None)
    if callable(updates_fn):
        updates_fn(False)
    try:
        for i in range(count_fn() - 1, -1, -1):
            item = item_fn(i)
            button = _resolve_list_item_button(list_widget, item)
            if button is None or getattr(button, "is_webcam", False):
                continue
            media_path = getattr(button, "media_path", None)
            if not media_path:
                continue
            norm = _normalize_media_path(media_path)
            if not _path_is_under_folder(norm, folder):
                continue
            if norm in on_disk:
                continue

            media_id = getattr(button, "media_id", None)
            if getattr(main_window, "selected_video_button", None) is button:
                _reset_selected_target_video_if_removed(main_window)

            if isinstance(
                list_widget, sortable_widgets.SortableListWidget
            ) and isinstance(item, sortable_widgets.SortableListWidgetItem):
                list_widget._unregister_item_key(item)
            take_fn(i)
            removed_any = True
            target_videos = getattr(main_window, "target_videos", None)
            if media_id is not None and isinstance(target_videos, dict):
                target_videos.pop(media_id, None)
            _release_button_capture(button)
            try:
                button.deleteLater()
            except Exception:
                pass

            seen = getattr(main_window, "_target_folder_seen_paths", None)
            if seen is not None:
                seen.discard(norm)
            loading = getattr(main_window, "_target_folder_loading_paths", None)
            if loading is not None:
                loading.discard(norm)
    finally:
        if callable(updates_fn):
            updates_fn(True)

    if removed_any and isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget._cleanup_empty_folder_headers()
        list_widget._recalculate_visibility_and_counts()
        list_widget.scheduleDelayedItemsLayout()
        list_widget.viewport().update()

    if removed_any and (
        count_fn() == 0
        or (
            isinstance(list_widget, sortable_widgets.SortableListWidget)
            and len(list_widget.sortable_items()) == 0
        )
    ):
        signal = getattr(main_window, "placeholder_update_signal", None)
        if signal is not None:
            try:
                signal.emit(list_widget, False)
            except Exception:
                pass


def scan_and_append_new_target_media(main_window: "MainWindow"):
    """Append only new media files from the configured target folder."""
    import app.helpers.miscellaneous as misc_helpers
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "auto-load target media"
    ):
        return

    worker = getattr(main_window, "video_loader_worker", None)
    if worker is not None and worker.isRunning():
        timer = getattr(main_window, "_target_folder_watch_timer", None)
        if timer is not None:
            timer.start()
        return

    folder = _get_target_folder_path(main_window)
    if not folder:
        return

    recursive = bool(main_window.control.get("TargetMediaFolderRecursiveToggle", False))

    norm_to_orig: dict[str, str] = {}
    if recursive:
        media_files = []
        for dirpath, _, filenames in os.walk(folder):
            for filename in filenames:
                abs_path = os.path.abspath(os.path.join(dirpath, filename))
                if misc_helpers.get_file_type(abs_path):
                    norm = _normalize_media_path(abs_path)
                    norm_to_orig[norm] = abs_path
                    media_files.append(norm)
    else:
        media_files = []
        for p in misc_helpers.get_video_files(
            folder, False
        ) + misc_helpers.get_image_files(folder, False):
            abs_path = os.path.abspath(
                p if os.path.isabs(p) else os.path.join(folder, p)
            )
            norm = _normalize_media_path(abs_path)
            norm_to_orig[norm] = abs_path
            media_files.append(norm)

    on_disk = set(media_files)
    # Drop list items whose files were deleted from disk (no open -> no lock).
    _prune_missing_auto_loaded_target_media(main_window, folder, on_disk)

    seen = getattr(main_window, "_target_folder_seen_paths", None)
    if seen is None:
        seen = set()
        main_window._target_folder_seen_paths = seen

    ignored = getattr(main_window, "_target_folder_ignored_paths", None)
    if ignored is None:
        ignored = set()
        main_window._target_folder_ignored_paths = ignored
    else:
        ignored.intersection_update(
            _normalize_media_path(p) for p in list(ignored) if os.path.exists(p)
        )

    existing = {
        _normalize_media_path(p) for p in _existing_target_media_paths(main_window)
    }

    loading = getattr(main_window, "_target_folder_loading_paths", None)
    if loading is None:
        loading = set()
        main_window._target_folder_loading_paths = loading

    pending_queue = getattr(main_window, "_pending_target_media_thumbnails", None)
    if pending_queue:
        for item in pending_queue:
            media_path = item[0]
            if media_path:
                loading.add(_normalize_media_path(media_path))

    new_files = [
        p
        for p in media_files
        if p not in existing and p not in seen and p not in ignored and p not in loading
    ]
    if not new_files:
        return

    ready_files = []
    pending = False
    for p in new_files:
        if _is_target_media_file_stable(main_window, p):
            ready_files.append(p)
            continue

        size_cache = getattr(main_window, "_target_folder_pending_sizes", {})
        first_seen = size_cache.get(p, (None, time.monotonic()))[1]
        if time.monotonic() - first_seen >= _TARGET_MEDIA_STABILITY_TIMEOUT_SECONDS:
            print(
                f"[WARN] '{p}' has not finished writing after "
                f"{_TARGET_MEDIA_STABILITY_TIMEOUT_SECONDS:.0f}s — loading it anyway."
            )
            ready_files.append(p)
            size_cache.pop(p, None)
        else:
            pending = True

    if pending:
        timer = getattr(main_window, "_target_folder_watch_timer", None)
        if timer is not None:
            timer.start()

    if not ready_files:
        return

    for p in ready_files:
        seen.add(p)
        loading.add(p)

    original_ready_files = [norm_to_orig.get(p, p) for p in ready_files]
    _start_target_media_worker(
        main_window,
        files_list=original_ready_files,
        sort_files_list_by_name=True,
    )


def _remove_subfolder_target_media(main_window: "MainWindow", folder: str) -> None:
    """Remove target media under ``folder`` whose file is not a direct child of ``folder``."""
    root = _normalize_media_path(folder)
    list_widget = getattr(main_window, "targetVideosList", None)
    if list_widget is None:
        return
    count_fn = getattr(list_widget, "count", None)
    item_fn = getattr(list_widget, "item", None)
    take_fn = getattr(list_widget, "takeItem", None)
    if not (callable(count_fn) and callable(item_fn) and callable(take_fn)):
        return

    removed_any = False
    updates_fn = getattr(list_widget, "setUpdatesEnabled", None)
    if callable(updates_fn):
        updates_fn(False)
    try:
        for i in range(count_fn() - 1, -1, -1):
            item = item_fn(i)
            button = _resolve_list_item_button(list_widget, item)
            if button is None or getattr(button, "is_webcam", False):
                continue
            media_path = getattr(button, "media_path", None)
            if not media_path:
                continue
            norm = _normalize_media_path(media_path)
            if not _path_is_under_folder(norm, folder):
                continue
            parent = _normalize_media_path(os.path.dirname(media_path))
            if parent == root:
                continue
            media_id = getattr(button, "media_id", None)
            if getattr(main_window, "selected_video_button", None) is button:
                _reset_selected_target_video_if_removed(main_window)
            if isinstance(
                list_widget, sortable_widgets.SortableListWidget
            ) and isinstance(item, sortable_widgets.SortableListWidgetItem):
                list_widget._unregister_item_key(item)
            take_fn(i)
            removed_any = True
            target_videos = getattr(main_window, "target_videos", None)
            if media_id is not None and isinstance(target_videos, dict):
                target_videos.pop(media_id, None)
            _release_button_capture(button)
            try:
                button.deleteLater()
            except Exception:
                pass
            loading = getattr(main_window, "_target_folder_loading_paths", None)
            if loading is not None:
                loading.discard(norm)
    finally:
        if callable(updates_fn):
            updates_fn(True)

    if removed_any and isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget._cleanup_empty_folder_headers()
        list_widget._recalculate_visibility_and_counts()
        list_widget.scheduleDelayedItemsLayout()
        list_widget.viewport().update()

    seen = getattr(main_window, "_target_folder_seen_paths", None)
    if seen is not None:
        kept = {
            p for p in list(seen) if _normalize_media_path(os.path.dirname(p)) == root
        }
        main_window._target_folder_seen_paths = kept

    if removed_any and (
        count_fn() == 0
        or (
            isinstance(list_widget, sortable_widgets.SortableListWidget)
            and len(list_widget.sortable_items()) == 0
        )
    ):
        signal = getattr(main_window, "placeholder_update_signal", None)
        if signal is not None:
            try:
                signal.emit(list_widget, False)
            except Exception:
                pass


def _clear_auto_loaded_target_media(main_window: "MainWindow") -> None:
    """Stop loaders and clear all non-webcam target media from the list."""
    clear_stop_loading_target_media(main_window, clear_list=False)

    if hasattr(main_window, "targetFacesList"):
        try:
            card_actions.clear_target_faces(main_window, refresh_frame=False)
        except Exception:
            pass

    selected = getattr(main_window, "selected_video_button", None)
    if selected is not None and not getattr(selected, "is_webcam", False):
        _reset_selected_target_video_if_removed(main_window)

    list_widget = getattr(main_window, "targetVideosList", None)
    if list_widget is None:
        return

    updates_fn = getattr(list_widget, "setUpdatesEnabled", None)
    if callable(updates_fn):
        updates_fn(False)
    try:
        count_fn = getattr(list_widget, "count", None)
        item_fn = getattr(list_widget, "item", None)
        take_fn = getattr(list_widget, "takeItem", None)
        if not (callable(count_fn) and callable(item_fn) and callable(take_fn)):
            return

        for i in range(count_fn() - 1, -1, -1):
            item = item_fn(i)
            if isinstance(item, sortable_widgets.FolderHeaderListWidgetItem):
                continue
            button = _resolve_list_item_button(list_widget, item)
            if button is not None and getattr(button, "is_webcam", False):
                continue
            media_id = getattr(button, "media_id", None) if button else None
            if isinstance(
                list_widget, sortable_widgets.SortableListWidget
            ) and isinstance(item, sortable_widgets.SortableListWidgetItem):
                list_widget._unregister_item_key(item)
            take_fn(i)
            target_videos = getattr(main_window, "target_videos", None)
            if media_id is not None and isinstance(target_videos, dict):
                target_videos.pop(media_id, None)
            if button is not None:
                _release_button_capture(button)
                try:
                    button.deleteLater()
                except Exception:
                    pass
    finally:
        if callable(updates_fn):
            updates_fn(True)

    if isinstance(list_widget, sortable_widgets.SortableListWidget):
        list_widget._cleanup_empty_folder_headers()
        list_widget._recalculate_visibility_and_counts()
        list_widget.scheduleDelayedItemsLayout()
        list_widget.viewport().update()

    signal = getattr(main_window, "placeholder_update_signal", None)
    if signal is not None:
        try:
            signal.emit(list_widget, False)
        except Exception:
            pass


def set_target_folder_auto_watch(
    main_window: "MainWindow", enabled: bool, *, scan_on_bind: bool = True
):
    watcher = getattr(main_window, "_target_folder_watcher", None)
    timer = getattr(main_window, "_target_folder_watch_timer", None)

    if watcher is None:
        try:
            watcher = QtCore.QFileSystemWatcher(main_window)
        except TypeError:
            watcher = QtCore.QFileSystemWatcher()
        main_window._target_folder_watcher = watcher

        def _on_dir_changed(path: str):
            t = getattr(main_window, "_target_folder_watch_timer", None)
            if t is not None:
                t.start()

        watcher.directoryChanged.connect(_on_dir_changed)

    if timer is None:
        try:
            timer = QtCore.QTimer(main_window)
        except TypeError:
            timer = QtCore.QTimer()
        timer.setSingleShot(True)
        timer.setInterval(800)
        timer.timeout.connect(partial(scan_and_append_new_target_media, main_window))
        main_window._target_folder_watch_timer = timer

    # Always drop every watched path first (releases Windows directory handles)
    for d in list(watcher.directories()):
        watcher.removePath(d)

    poll = getattr(main_window, "_target_folder_poll_timer", None)
    if poll is None:
        try:
            poll = QtCore.QTimer(main_window)
        except TypeError:
            poll = QtCore.QTimer()
        poll.setInterval(3000)
        poll.timeout.connect(partial(scan_and_append_new_target_media, main_window))
        main_window._target_folder_poll_timer = poll

    was_watching = bool(getattr(main_window, "_target_folder_watch_active", False))

    if not enabled:
        main_window._target_folder_watch_active = False
        main_window._target_folder_watch_signature = None
        timer.stop()
        poll.stop()
        main_window._target_folder_seen_paths = set()
        main_window._target_folder_loading_paths = set()
        main_window._target_folder_ignored_paths = set()
        if was_watching:
            _clear_auto_loaded_target_media(main_window)
        return

    folder = _get_target_folder_path(main_window)
    recursive = bool(main_window.control.get("TargetMediaFolderRecursiveToggle", False))
    watch_sig = (True, os.path.abspath(folder) if folder else "", recursive)
    if (
        was_watching
        and getattr(main_window, "_target_folder_watch_signature", None) == watch_sig
        and folder
    ):
        # Already watching this exact folder/recursion state; re-attach the
        # single watched root without resetting seen paths or rescanning twice.
        watcher.addPath(os.path.abspath(folder))
        return

    main_window._target_folder_watch_active = True
    main_window._target_folder_watch_signature = watch_sig

    if not folder:
        return

    # Watch ONLY the root folder. Recursive discovery uses os.walk + poll.
    # Watching every subdir on Windows locks those folders (Access is denied).
    watcher.addPath(os.path.abspath(folder))

    if recursive:
        poll.start()
        existing = _existing_target_media_paths(main_window)
        main_window._target_folder_seen_paths = set(existing)
        loading = getattr(main_window, "_target_folder_loading_paths", None)
        if loading is not None:
            loading.clear()
    else:
        poll.stop()
        _remove_subfolder_target_media(main_window, folder)

    if scan_on_bind:
        scan_and_append_new_target_media(main_window)


class _SmoothWheelFilter(QtCore.QObject):
    def __init__(self, list_widget: QtWidgets.QListWidget):
        super().__init__(list_widget)
        self._list = list_widget
        self._step_px = 24

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            delta = event.angleDelta().y()
            if delta == 0:
                delta = event.angleDelta().x()
            hbar = self._list.horizontalScrollBar()
            vbar = self._list.verticalScrollBar()
            steps = -1 if delta > 0 else 1
            if hbar.maximum() > 0:
                hbar.setValue(hbar.value() + steps * self._step_px)
            elif vbar.maximum() > 0:
                vbar.setValue(vbar.value() + steps * self._step_px)
            return True
        return super().eventFilter(obj, event)


def _install_smooth_wheel_filter(list_widget: QtWidgets.QListWidget) -> None:
    if getattr(list_widget, "_smooth_wheel_filter", None):
        return
    filt = _SmoothWheelFilter(list_widget)
    list_widget.viewport().installEventFilter(filt)
    list_widget._smooth_wheel_filter = filt


def _make_embeddings_list_widget(main_window: "MainWindow") -> QtWidgets.QListWidget:
    """Create a list widget configured like the original inputEmbeddingsList."""
    lw = QtWidgets.QListWidget()
    lw.setWrapping(True)
    lw.setFlow(QtWidgets.QListView.TopToBottom)
    lw.setResizeMode(QtWidgets.QListView.Adjust)
    lw.setSpacing(4)
    lw.setUniformItemSizes(False)
    lw.setViewMode(QtWidgets.QListView.IconMode)
    lw.setMovement(QtWidgets.QListView.Static)
    lw.setMinimumHeight(0)
    lw.setMaximumHeight(16777215)
    lw.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding,
        QtWidgets.QSizePolicy.Policy.Expanding,
    )
    lw.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    lw.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    lw.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
    lw.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
    lw.setLayoutDirection(QtCore.Qt.LeftToRight)
    lw.setLayoutMode(QtWidgets.QListView.SinglePass)
    _install_smooth_wheel_filter(lw)
    _set_up_panel_context_menu(main_window, lw, "embeddings")
    return lw


def setup_embedding_tabs(main_window: "MainWindow") -> None:
    """Wrap the existing embeddings list in a tab widget with a + button."""
    old_list = main_window.inputEmbeddingsList
    parent = old_list.parent()
    layout = parent.layout() if parent is not None else None

    tabs_container = QtWidgets.QWidget(parent)
    tabs_container_layout = QtWidgets.QHBoxLayout(tabs_container)
    tabs_container_layout.setContentsMargins(0, 0, 0, 0)
    tabs_container_layout.setSpacing(6)

    tabs = QtWidgets.QTabWidget(tabs_container)
    tabs.setTabsClosable(True)
    tabs.setMovable(True)
    tabs.setDocumentMode(True)
    tabs.setElideMode(QtCore.Qt.TextElideMode.ElideRight)
    tabs.setUsesScrollButtons(True)
    tabs.tabBar().setExpanding(False)
    tabs.setStyleSheet(
        """
        QTabWidget::pane {
            border: 1px solid #3a3a3a;
            top: -1px;
        }
        QTabBar::tab {
            padding: 4px 3px 4px 6px;
            margin-right: 2px;
        }
        QTabBar::close-button {
            subcontrol-position: right;
            subcontrol-origin: padding;
            margin: 2px;
        }
        """
    )

    list_h = _EMBED_LIST_HEIGHT
    tab_bar_h = 26
    pane_extra = 10
    total_h = list_h + tab_bar_h + pane_extra

    tabs.setFixedHeight(total_h)
    tabs.setMinimumHeight(total_h)
    tabs.setMaximumHeight(total_h)
    tabs.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding,
        QtWidgets.QSizePolicy.Policy.Fixed,
    )

    add_btn = QtWidgets.QToolButton(tabs_container)
    add_btn.setText("+")
    add_btn.setToolTip("New embeddings tab")
    add_btn.setAutoRaise(False)
    add_btn.setFixedSize(20, 20)
    add_btn.setStyleSheet(
        "QToolButton {"
        "  border: 1px solid #3a3a3a;"
        "  border-radius: 3px;"
        "  padding: 0px 0px 2px 0px;"  # lift text up ~2px
        "}"
        "QToolButton:hover { border-color: #5a5a5a; }"
    )
    add_btn.clicked.connect(partial(add_embedding_tab, main_window))

    tabs_container_layout.addWidget(tabs, 1)
    tabs_container_layout.addWidget(add_btn, 0, QtCore.Qt.AlignmentFlag.AlignTop)

    if layout is not None:
        idx = layout.indexOf(old_list)
        if idx >= 0:
            row, col, rowspan, colspan = layout.getItemPosition(idx)
            layout.removeWidget(old_list)
            layout.addWidget(tabs_container, row, col, rowspan, colspan)
            if hasattr(layout, "setRowStretch"):
                layout.setRowStretch(row, 0)
        else:
            old_list.hide()
            tabs_container.setGeometry(old_list.geometry())
            tabs_container.show()
    else:
        old_list.hide()

    main_window.embeddingTabs = tabs
    main_window.embedding_tab_states = []

    old_list.setParent(tabs)
    old_list.setMinimumHeight(0)
    old_list.setMaximumHeight(16777215)
    old_list.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding,
        QtWidgets.QSizePolicy.Policy.Expanding,
    )

    add_embedding_tab(
        main_window,
        list_widget=old_list,
        embeddings=main_window.merged_embeddings,
        filename=getattr(main_window, "loaded_embedding_filename", "") or "",
        title="Embeddings",
    )

    tabs.currentChanged.connect(partial(_on_embedding_tab_changed, main_window))
    tabs.tabBar().tabMoved.connect(
        lambda *_: _activate_embedding_tab(main_window, tabs.currentIndex())
    )
    tabs.tabCloseRequested.connect(partial(_on_embedding_tab_close, main_window))


def add_embedding_tab(
    main_window: "MainWindow",
    list_widget: QtWidgets.QListWidget | None = None,
    embeddings: dict | None = None,
    filename: str = "",
    title: str | None = None,
) -> int:
    """Create an embeddings tab (empty by default, or with given list/state)."""
    tabs: QtWidgets.QTabWidget = main_window.embeddingTabs
    if list_widget is None:
        list_widget = _make_embeddings_list_widget(main_window)
    if embeddings is None:
        embeddings = {}
    if title is None:
        n = len(getattr(main_window, "embedding_tab_states", [])) + 1
        title = f"Embeddings {n}"

    state = {
        "list_widget": list_widget,
        "embeddings": embeddings,
        "filename": filename or "",
    }
    main_window.embedding_tab_states.append(state)
    # Next to the other embedding tabs, before a Face Set tab that follows them.
    position = 1 + max(
        (tabs.indexOf(s["list_widget"]) for s in main_window.embedding_tab_states[:-1]),
        default=-1,
    )
    index = tabs.insertTab(position, list_widget, title)
    tabs.setCurrentIndex(index)
    _activate_embedding_tab(main_window, index)
    return index


def stop_embedding_filter_worker(main_window):
    """Cancel scheduled filters, then join before replacing/deleting their list."""
    main_window._embedding_filter_sequence = (
        getattr(main_window, "_embedding_filter_sequence", 0) + 1
    )
    worker = getattr(main_window, "merged_embeddings_filter_worker", None)
    if worker is not None:
        worker.retire()
        main_window.merged_embeddings_filter_worker = None


def stop_filter_workers(main_window):
    """Prevent queued searches from restarting filters during window shutdown."""
    main_window._closing = True
    stop_embedding_filter_worker(main_window)
    for name in ("target_videos_filter_worker", "input_faces_filter_worker"):
        worker = getattr(main_window, name, None)
        if worker is not None:
            worker.retire()
            setattr(main_window, name, None)


def _activate_embedding_tab(
    main_window: "MainWindow", index: int, *, filter_after=True
) -> None:
    states = getattr(main_window, "embedding_tab_states", [])
    # Qt can emit currentChanged before tabMoved; resolve by widget identity.
    # The Face Set tab has no state: it leaves the last embedding tab active.
    by_widget = {state["list_widget"]: state for state in states}
    widgets = [
        main_window.embeddingTabs.widget(i)
        for i in range(main_window.embeddingTabs.count())
    ]
    states[:] = [by_widget[widget] for widget in widgets if widget in by_widget]
    if not 0 <= index < len(widgets) or widgets[index] not in by_widget:
        return
    state = by_widget[widgets[index]]
    worker = getattr(main_window, "merged_embeddings_filter_worker", None)
    if worker is not None and worker.filter_list_widget is not state["list_widget"]:
        stop_embedding_filter_worker(main_window)
    main_window.inputEmbeddingsList = state["list_widget"]
    main_window.merged_embeddings = state["embeddings"]
    main_window.loaded_embedding_filename = state["filename"]

    if getattr(main_window, "_closing", False) or getattr(
        main_window, "_embedding_tabs_rebuilding", False
    ):
        return
    filter_actions.ensure_embedding_filter_worker(main_window)

    search_box = getattr(main_window, "inputEmbeddingsSearchBox", None)
    if search_box is not None:
        search_box.blockSignals(True)
        search_box.clear()
        search_box.blockSignals(False)
        if filter_after:
            sequence = getattr(main_window, "_embedding_filter_sequence", 0) + 1
            main_window._embedding_filter_sequence = sequence

            def filter_active_tab():
                if getattr(
                    main_window, "_embedding_filter_sequence", None
                ) == sequence and not getattr(main_window, "_closing", False):
                    filter_actions.filter_merged_embeddings(main_window)

            QtCore.QTimer.singleShot(0, filter_active_tab)


def active_embedding_state_index(main_window: "MainWindow") -> int:
    """Index of the active embedding tab in ``embedding_tab_states``, or -1.

    Still the last one used while the Face Set tab is displayed.
    """
    states = getattr(main_window, "embedding_tab_states", None) or []
    active_list = getattr(main_window, "inputEmbeddingsList", None)
    for i, state in enumerate(states):
        if state["list_widget"] is active_list:
            return i
    return -1


def _on_embedding_tab_changed(main_window: "MainWindow", index: int) -> None:
    from app.ui.widgets.actions import face_set_actions

    face_set_actions.on_embeddings_area_tab_changed(main_window)
    _activate_embedding_tab(main_window, index)


def _on_embedding_tab_close(main_window: "MainWindow", index: int) -> None:
    tabs: QtWidgets.QTabWidget = main_window.embeddingTabs
    states = main_window.embedding_tab_states
    tab_index = index
    index = next(
        (i for i, s in enumerate(states) if s["list_widget"] is tabs.widget(tab_index)),
        -1,
    )
    if len(states) <= 1 or index < 0:
        return

    stop_embedding_filter_worker(main_window)

    for btn in list(states[index]["embeddings"].values()):
        try:
            btn.setChecked(False)
        except RuntimeError:
            pass

    state = states[index]
    removed_ids = set(state["embeddings"])
    for btn in list(state["embeddings"].values()):
        if hasattr(btn, "_kv_map"):
            btn._kv_map = None
        elif hasattr(btn, "kv_map"):
            btn.kv_map = None
        if hasattr(btn, "_kv_map_list"):
            btn._kv_map_list = None
        elif hasattr(btn, "kv_map_list"):
            btn.kv_map_list = None
        if hasattr(btn, "kv_alignment"):
            btn.kv_alignment = None
        if hasattr(btn, "embedding_store") and isinstance(btn.embedding_store, dict):
            btn.embedding_store.clear()
    state["embeddings"].clear()
    for face in main_window.target_faces.values():
        if removed_ids.intersection(face.assigned_merged_embeddings):
            for eid in removed_ids:
                face.assigned_merged_embeddings.pop(eid, None)
            face.calculate_assigned_input_embedding()
    tabs.blockSignals(True)
    states.pop(index)
    tabs.removeTab(tab_index)
    tabs.blockSignals(False)
    try:
        state["list_widget"].deleteLater()
    except RuntimeError:
        pass

    new_index = tabs.indexOf(states[min(index, len(states) - 1)]["list_widget"])
    tabs.setCurrentIndex(new_index)
    _activate_embedding_tab(main_window, new_index)


def update_active_embedding_tab_title(main_window: "MainWindow") -> None:
    """Set the current tab title from the loaded filename."""
    tabs = getattr(main_window, "embeddingTabs", None)
    if tabs is None:
        return
    index = active_embedding_state_index(main_window)
    if index < 0:
        return
    state = main_window.embedding_tab_states[index]
    filename = state.get("filename") or ""
    if filename:
        title = Path(filename).stem
    else:
        title = f"Embeddings {index + 1}"
    tab_index = tabs.indexOf(state["list_widget"])
    tabs.setTabText(tab_index, title)
    tabs.setTabToolTip(tab_index, filename or title)


def get_embedding_tabs_state(main_window: "MainWindow") -> dict:
    """Snapshot of open embedding tabs for workspace save."""
    states = getattr(main_window, "embedding_tab_states", None) or []
    tabs = getattr(main_window, "embeddingTabs", None)
    active = active_embedding_state_index(main_window) if tabs is not None else 0
    titles = []
    if tabs is not None:
        # The states follow the order of the tabs, without the Face Set tab.
        panel = getattr(main_window, "faceSetPanel", None)
        face_set_tab = tabs.indexOf(panel) if panel is not None else -1
        titles = [tabs.tabText(i) for i in range(tabs.count()) if i != face_set_tab]
    out = []
    for i, state in enumerate(states):
        filename = state.get("filename") or ""
        title = titles[i] if i < len(titles) else ""
        out.append(
            {
                "filename": filename,
                "title": title,
                "embedding_ids": list(state["embeddings"]),
            }
        )
    return {"tabs": out, "active_index": max(0, active)}


def get_all_merged_embeddings(main_window):
    """Registry across tabs; display/file operations still use the active dict."""
    result = {}
    for state in getattr(main_window, "embedding_tab_states", []) or []:
        result.update(state["embeddings"])
    result.update(main_window.merged_embeddings)
    return result


def reset_embedding_tabs(main_window):
    """Reset all tabs before loading a new workspace, after clearing faces."""
    from app.ui.widgets.actions import face_set_actions

    stop_embedding_filter_worker(main_window)
    tabs = getattr(main_window, "embeddingTabs", None)
    if tabs is None:
        card_actions.clear_merged_embeddings(main_window)
        return
    tabs.blockSignals(True)
    for state in main_window.embedding_tab_states[1:]:
        for btn in list((state.get("embeddings") or {}).values()):
            if hasattr(btn, "_kv_map"):
                btn._kv_map = None
            elif hasattr(btn, "kv_map"):
                btn.kv_map = None
            if hasattr(btn, "_kv_map_list"):
                btn._kv_map_list = None
            elif hasattr(btn, "kv_map_list"):
                btn.kv_map_list = None
            if hasattr(btn, "embedding_store") and isinstance(
                btn.embedding_store, dict
            ):
                btn.embedding_store.clear()
        if isinstance(state.get("embeddings"), dict):
            state["embeddings"].clear()
        state["list_widget"].deleteLater()
        tabs.removeTab(tabs.indexOf(state["list_widget"]))
    main_window.embedding_tab_states[:] = main_window.embedding_tab_states[:1]
    first_index = tabs.indexOf(main_window.embedding_tab_states[0]["list_widget"])
    tabs.setCurrentIndex(first_index)
    tabs.blockSignals(False)
    _activate_embedding_tab(main_window, first_index, filter_after=False)
    # The signals were blocked: the search box can still be the one of the Face Sets.
    face_set_actions.on_embeddings_area_tab_changed(main_window)
    card_actions.clear_merged_embeddings(main_window)


def restore_embedding_tabs_state(main_window, data):
    """Rebuild without intermediate filter threads or stale widget updates."""
    stop_embedding_filter_worker(main_window)
    was_rebuilding = getattr(main_window, "_embedding_tabs_rebuilding", False)
    main_window._embedding_tabs_rebuilding = True
    try:
        _restore_embedding_tabs_contents(main_window, data)
    finally:
        main_window._embedding_tabs_rebuilding = was_rebuilding
        tabs = getattr(main_window, "embeddingTabs", None)
        if tabs is not None and not was_rebuilding:
            _activate_embedding_tab(main_window, tabs.currentIndex())


def _restore_embedding_tabs_contents(main_window, data):
    """Distribute already restored stable-ID buttons; never reload source files.

    Legacy filename-only snapshots retain their inline data in the active tab.
    Empty/missing external files cannot replace workspace-owned embeddings.
    """
    tabs = getattr(main_window, "embeddingTabs", None)
    infos = (data or {}).get("tabs") or []
    if tabs is None or not infos:
        return
    registry = get_all_merged_embeddings(main_window)
    active = min(max(0, int(data.get("active_index", 0))), len(infos) - 1)
    for i, info in enumerate(infos):
        if i:
            add_embedding_tab(
                main_window, title=info.get("title") or f"Embeddings {i + 1}"
            )
        state = main_window.embedding_tab_states[i]
        state["embeddings"] = {}
        state["filename"] = info.get("filename") or ""
        tab_index = tabs.indexOf(state["list_widget"])
        tabs.setTabText(tab_index, info.get("title") or f"Embeddings {i + 1}")
        tabs.setTabToolTip(tab_index, state["filename"])
    owned = set()
    for i, info in enumerate(infos):
        ids = info.get("embedding_ids", list(registry) if i == active else [])
        state = main_window.embedding_tab_states[i]
        for eid in ids:
            if eid not in registry or eid in owned:
                continue
            _place_restored_embedding(main_window, state, eid, registry[eid])
            owned.add(eid)
    # Preserve inline entries absent from legacy/incomplete tab metadata.
    state = main_window.embedding_tab_states[active]
    for eid in registry.keys() - owned:
        _place_restored_embedding(main_window, state, eid, registry[eid])
    active_tab = tabs.indexOf(state["list_widget"])
    tabs.setCurrentIndex(active_tab)
    _activate_embedding_tab(main_window, active_tab)


def _place_restored_embedding(main_window, state, embedding_id, button):
    """Keep same-list cards; recreate moved cards with their stable ID and data.

    QListWidget.removeItemWidget schedules deletion of its owned widget, even
    if that widget is immediately installed into another list.
    """
    old_list = button.list_item.listWidget()
    if old_list is state["list_widget"]:
        state["embeddings"][embedding_id] = button
        return
    main_window.inputEmbeddingsList = state["list_widget"]
    main_window.merged_embeddings = state["embeddings"]
    create_and_add_embed_button_to_list(
        main_window, button.embedding_name, button.embedding_store, embedding_id
    )
    restored = state["embeddings"][embedding_id]
    restored.kv_map = getattr(button, "kv_map", None)
    restored.kv_map_list = getattr(button, "kv_map_list", None)
    restored.kv_alignment = getattr(button, "kv_alignment", None)
    restored.iris_profile = getattr(button, "iris_profile", None)
    restored.setChecked(button.isChecked())
    if old_list is not None:
        old_list.removeItemWidget(button.list_item)
        old_list.takeItem(old_list.row(button.list_item))
    button.deleteLater()
