from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets
from shiboken6 import isValid

from app.ui.widgets.sortable_widgets import (
    FilterCriteria,
    SortableListWidget,
    SortableListWidgetItem,
)

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


def filter_target_videos(main_window: "MainWindow", *args):
    if getattr(main_window, "_closing", False):
        return

    list_widget = getattr(main_window, "targetVideosList", None)
    if list_widget is None or (
        isinstance(list_widget, QtCore.QObject) and not isValid(list_widget)
    ):
        return

    # Synchronous, folder-aware filtering for SortableListWidget
    if isinstance(list_widget, SortableListWidget):
        worker = getattr(main_window, "target_videos_filter_worker", None)
        if worker is not None:
            try:
                worker.stop_thread()
            except Exception:
                pass
        # Invalidate any stale deferred update_filtered_list callback
        list_widget._pending_filter_sequence = (
            getattr(list_widget, "_pending_filter_sequence", 0) + 1
        )

        search_box = getattr(main_window, "targetVideosSearchBox", None)
        search_text = search_box.text().strip() if search_box is not None else ""

        img_cb = getattr(main_window, "targetVideosFilterImagesCheckBox", None)
        vid_cb = getattr(main_window, "targetVideosFilterVideosCheckBox", None)
        cam_cb = getattr(main_window, "targetVideosFilterWebcamsCheckBox", None)
        show_images = bool(img_cb.isChecked()) if img_cb is not None else True
        show_videos = bool(vid_cb.isChecked()) if vid_cb is not None else True
        show_webcams = bool(cam_cb.isChecked()) if cam_cb is not None else False

        width_slider = getattr(main_window, "targetVideosWidthSlider", None)
        height_slider = getattr(main_window, "targetVideosHeightSlider", None)
        if width_slider is not None or height_slider is not None:
            min_width = int(width_slider.value()) if width_slider is not None else 0
            min_height = int(height_slider.value()) if height_slider is not None else 0
        else:
            min_dim = list_widget.minImageDimension()
            min_width = min_dim.width if min_dim else 0
            min_height = min_dim.height if min_dim else 0

        criteria = FilterCriteria(
            search_text=search_text,
            show_images=show_images,
            show_videos=show_videos,
            show_webcams=show_webcams,
            min_width=min_width,
            min_height=min_height,
        )
        list_widget.apply_filters(criteria)
        return

    # Legacy fallback for plain QListWidget mocks in unit tests
    worker = getattr(main_window, "target_videos_filter_worker", None)
    if worker is None:
        return
    worker.stop_thread()

    # Capture search text immediately
    search_text = main_window.targetVideosSearchBox.text().lower().strip()

    include_file_types = []
    if main_window.targetVideosFilterImagesCheckBox.isChecked():
        include_file_types.append("image")
    if main_window.targetVideosFilterVideosCheckBox.isChecked():
        include_file_types.append("video")
    if main_window.targetVideosFilterWebcamsCheckBox.isChecked():
        include_file_types.append("webcam")

    width_slider = getattr(main_window, "targetVideosWidthSlider", None)
    height_slider = getattr(main_window, "targetVideosHeightSlider", None)
    if width_slider is not None or height_slider is not None:
        min_width = int(width_slider.value()) if width_slider is not None else 0
        min_height = int(height_slider.value()) if height_slider is not None else 0
    else:
        min_dimension = (
            list_widget.minImageDimension()
            if hasattr(list_widget, "minImageDimension")
            else None
        )
        min_width = min_dimension.width if min_dimension else 0
        min_height = min_dimension.height if min_dimension else 0

    # Capture all Qt widget data in the main thread before starting the worker
    items_snapshot = []
    for i in range(list_widget.count()):
        item = list_widget.item(i)
        if item is None:
            continue
        item_widget = list_widget.itemWidget(item)
        if item_widget is None and hasattr(item, "cardButton"):
            item_widget = item.cardButton()
        if item_widget is None:
            continue
        imgdim = (
            item.imageDimension() if isinstance(item, SortableListWidgetItem) else None
        )
        items_snapshot.append(
            (
                i,
                str(item_widget.media_path),
                item_widget.file_type,
                imgdim.width if imgdim else 0,
                imgdim.height if imgdim else 0,
            )
        )

    worker.search_text = search_text
    worker.include_file_types = include_file_types
    worker.min_image_size = (min_width, min_height)
    worker.items_snapshot = items_snapshot
    worker.start()


def filter_input_faces(main_window: "MainWindow", *args):
    if getattr(main_window, "_closing", False):
        return

    list_widget = getattr(main_window, "inputFacesList", None)
    if list_widget is None or (
        isinstance(list_widget, QtCore.QObject) and not isValid(list_widget)
    ):
        return

    # Synchronous, folder-aware filtering for SortableListWidget
    if isinstance(list_widget, SortableListWidget):
        worker = getattr(main_window, "input_faces_filter_worker", None)
        if worker is not None:
            try:
                worker.stop_thread()
            except Exception:
                pass
        list_widget._pending_filter_sequence = (
            getattr(list_widget, "_pending_filter_sequence", 0) + 1
        )

        search_box = getattr(main_window, "inputFacesSearchBox", None)
        search_text = search_box.text().strip() if search_box is not None else ""

        width_slider = getattr(main_window, "inputFacesWidthSlider", None)
        height_slider = getattr(main_window, "inputFacesHeightSlider", None)
        if width_slider is not None or height_slider is not None:
            min_width = int(width_slider.value()) if width_slider is not None else 0
            min_height = int(height_slider.value()) if height_slider is not None else 0
        else:
            min_dim = list_widget.minImageDimension()
            min_width = min_dim.width if min_dim else 0
            min_height = min_dim.height if min_dim else 0

        criteria = FilterCriteria(
            search_text=search_text,
            allowed_file_types=None,
            min_width=min_width,
            min_height=min_height,
        )
        list_widget.apply_filters(criteria)
        return

    # Legacy fallback for plain QListWidget mocks
    worker = getattr(main_window, "input_faces_filter_worker", None)
    if worker is None:
        return
    worker.stop_thread()
    # Capture all Qt widget data in the main thread before starting the worker
    search_text = main_window.inputFacesSearchBox.text().lower().strip()

    items_snapshot = []
    for i in range(list_widget.count()):
        item = list_widget.item(i)
        if item is None:
            continue
        item_widget = list_widget.itemWidget(item)
        if item_widget is None and hasattr(item, "cardButton"):
            item_widget = item.cardButton()
        if item_widget is not None:
            items_snapshot.append((i, item_widget.media_path))

    worker.search_text = search_text
    worker.items_snapshot = items_snapshot
    worker.start()


def ensure_embedding_filter_worker(main_window):
    """Create a filter lazily after clear/reset, or reuse its unchanged list."""
    worker = getattr(main_window, "merged_embeddings_filter_worker", None)
    if worker is None:
        from app.ui.widgets import ui_workers

        worker = ui_workers.FilterWorker(main_window, filter_list="merged_embeddings")
        main_window.merged_embeddings_filter_worker = worker
    return worker


def filter_merged_embeddings(main_window: "MainWindow", *args):
    from app.ui.widgets.actions import face_set_actions

    if face_set_actions.filter_if_active(main_window):
        return
    if getattr(main_window, "_closing", False) or getattr(
        main_window, "_embedding_tabs_rebuilding", False
    ):
        return
    embed_list = getattr(main_window, "inputEmbeddingsList", None)
    if embed_list is None or (
        isinstance(embed_list, QtCore.QObject) and not isValid(embed_list)
    ):
        return
    worker = ensure_embedding_filter_worker(main_window)
    worker.stop_thread()

    # Capture all Qt widget data in the main thread before starting the worker
    search_text = main_window.inputEmbeddingsSearchBox.text().lower().strip()

    items_snapshot = []
    for i in range(embed_list.count()):
        item = embed_list.item(i)
        if item is None:
            continue
        item_widget = embed_list.itemWidget(item)
        if item_widget is not None:
            items_snapshot.append((i, item_widget.embedding_name))

    worker.search_text = search_text
    worker.items_snapshot = items_snapshot
    worker.start()


def update_filtered_list(
    main_window: "MainWindow",
    filter_list_widget: QtWidgets.QListWidget,
    visible_indices: list,
    snapshot_size: int = 0,
    *,
    is_current=None,
):
    if not isValid(filter_list_widget) or (is_current is not None and not is_current()):
        return
    # Defer hide/show work to the next event loop tick so pending paint events can
    # complete naturally without pumping the queue inside this function.
    sequence = getattr(filter_list_widget, "_pending_filter_sequence", 0) + 1
    filter_list_widget._pending_filter_sequence = sequence

    def apply_update():
        if not isValid(filter_list_widget) or (
            is_current is not None and not is_current()
        ):
            return
        if getattr(filter_list_widget, "_pending_filter_sequence", None) != sequence:
            return

        filter_list_widget.setUpdatesEnabled(False)
        try:
            # Only manage items that existed at snapshot time; items added after the
            # snapshot was captured (index >= snapshot_size) are left visible so they
            # are not accidentally hidden by a stale filter result.
            limit = snapshot_size if snapshot_size > 0 else filter_list_widget.count()
            for i in range(min(limit, filter_list_widget.count())):
                it = filter_list_widget.item(i)
                if it is not None:
                    it.setHidden(True)

            # Show only the items in the visible_indices list
            for i in visible_indices:
                if i < filter_list_widget.count():
                    it = filter_list_widget.item(i)
                    if it is not None:
                        it.setHidden(False)
        finally:
            filter_list_widget.setUpdatesEnabled(True)
            filter_list_widget.viewport().update()

    QtCore.QTimer.singleShot(0, apply_update)
