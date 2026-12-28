# pylint: disable=keyword-arg-before-vararg
import gc
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import QPushButton
from send2trash import send2trash
from shiboken6 import isValid

import app.helpers.miscellaneous as misc_helpers
import app.ui.widgets.actions.common_actions as common_widget_actions
from app.helpers import face_sets
from app.helpers.miscellaneous import get_video_rotation
from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
from app.ui.widgets.actions import (
    card_actions,
    face_set_actions,
    graphics_view_actions,
    list_view_actions,
    save_load_actions,
    video_control_actions,
)

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


class ElidedPushButton(QPushButton):
    """Keep the full label for accessibility and elide it only when painting."""

    def minimumSizeHint(self):
        return QtCore.QSize(28, self.sizeHint().height())

    def paintEvent(self, event):
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        contents = self.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_PushButtonContents, option, self
        )
        option.text = option.fontMetrics.elidedText(
            option.text, QtCore.Qt.TextElideMode.ElideRight, max(0, contents.width())
        )
        painter = QtWidgets.QStylePainter(self)
        painter.drawControl(QtWidgets.QStyle.ControlElement.CE_PushButton, option)


class TwoLineElidedLabel(QtWidgets.QLabel):
    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop
        )
        self.setWordWrap(False)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full_text = text
        self._update_display_text()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_display_text()

    def _fit_text_prefix(self, text: str, max_width: int) -> str:
        if not text or max_width <= 0:
            return ""

        font_metrics = self.fontMetrics()
        if font_metrics.horizontalAdvance(text) <= max_width:
            return text

        fitted_text = ""
        last_space_index = -1
        for index, char in enumerate(text):
            candidate = fitted_text + char
            if font_metrics.horizontalAdvance(candidate) > max_width:
                break
            fitted_text = candidate
            if char.isspace():
                last_space_index = index

        if last_space_index > 0:
            return text[:last_space_index].rstrip()
        return fitted_text.rstrip()

    def _update_display_text(self) -> None:
        if not self._full_text:
            super().setText("")
            return

        max_width = self.contentsRect().width()
        if max_width <= 0:
            super().setText(self._full_text)
            return

        font_metrics = self.fontMetrics()
        first_line = self._fit_text_prefix(self._full_text, max_width)

        if not first_line or first_line == self._full_text:
            display_text = font_metrics.elidedText(
                self._full_text, QtCore.Qt.TextElideMode.ElideRight, max_width * 2
            )
            super().setText(display_text)
            return

        remaining_text = self._full_text[len(first_line) :].lstrip()
        second_line = font_metrics.elidedText(
            remaining_text, QtCore.Qt.TextElideMode.ElideRight, max_width
        )
        super().setText(f"{first_line}\n{second_line}")


class FlowLayout(QtWidgets.QLayout):
    """Wrapping horizontal flow layout that vertically centers items on each line."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        margin: int = 0,
        h_spacing: int = 6,
        v_spacing: int = 4,
    ) -> None:
        super().__init__(parent)
        self.setContentsMargins(margin, margin, margin, margin)
        self._h_space = h_spacing
        self._v_space = v_spacing
        self._item_list: list[QtWidgets.QLayoutItem] = []

    def addItem(self, item: QtWidgets.QLayoutItem) -> None:
        self._item_list.append(item)

    def addWidget(self, widget: QtWidgets.QWidget) -> None:
        # Create a Python-owned QWidgetItemWrapper so Shiboken tracks its
        # lifetime directly instead of wrapping a raw C++ QWidgetItemV2 that
        # can collide with stale BindingManager entries.
        self.addChildWidget(widget)
        self.addItem(QtWidgets.QWidgetItem(widget))

    def horizontalSpacing(self) -> int:
        return self._h_space

    def verticalSpacing(self) -> int:
        return self._v_space

    def count(self) -> int:
        return len(self._item_list)

    def itemAt(self, index: int) -> QtWidgets.QLayoutItem | None:
        if 0 <= index < len(self._item_list):
            item = self._item_list[index]
            if not isValid(item):
                return None
            return item
        return None

    def takeAt(self, index: int) -> QtWidgets.QLayoutItem | None:
        if 0 <= index < len(self._item_list):
            item = self._item_list.pop(index)
            if not isValid(item):
                return None
            return item
        return None

    def expandingDirections(self) -> QtCore.Qt.Orientation:
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QtCore.QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QtCore.QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QtCore.QSize:
        return self.minimumSize()

    def minimumSize(self) -> QtCore.QSize:
        size = QtCore.QSize(0, 0)
        for item in self._item_list:
            if not isValid(item) or item.isEmpty():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QtCore.QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )
        return size

    def _do_layout(self, rect: QtCore.QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        left, top, right, bottom = (
            margins.left(),
            margins.top(),
            margins.right(),
            margins.bottom(),
        )
        effective_rect = rect.adjusted(left, top, -right, -bottom)
        max_width = effective_rect.width()
        space_x = max(0, self.horizontalSpacing())
        space_y = max(0, self.verticalSpacing())

        lines: list[list[tuple[QtWidgets.QLayoutItem, int, QtCore.QSize]]] = []
        current_line: list[tuple[QtWidgets.QLayoutItem, int, QtCore.QSize]] = []
        x = effective_rect.x()

        for item in self._item_list:
            if not isValid(item) or item.isEmpty():
                continue
            hint = item.sizeHint()
            placed_w = (
                min(hint.width(), max(1, max_width)) if max_width > 0 else hint.width()
            )
            placed_sz = QtCore.QSize(placed_w, hint.height())
            if (
                current_line
                and max_width > 0
                and x + placed_w > effective_rect.right() + 1
            ):
                lines.append(current_line)
                current_line = []
                x = effective_rect.x()
            current_line.append((item, x, placed_sz))
            x += placed_w + space_x

        if current_line:
            lines.append(current_line)

        if not lines:
            return top + bottom

        y = effective_rect.y()
        for line_idx, line in enumerate(lines):
            line_height = max(sz.height() for _, _, sz in line)
            if not test_only:
                for item, item_x, sz in line:
                    if not isValid(item):
                        continue
                    item_y = y + (line_height - sz.height()) // 2
                    item.setGeometry(QtCore.QRect(QtCore.QPoint(item_x, item_y), sz))
            y += line_height
            if line_idx < len(lines) - 1:
                y += space_y

        return y - rect.y() + bottom

    # Defense-in-depth against shiboken6 6.11.1 Sbk_GetPyOverride bug that
    # decrefs a borrowed method reference when a prior override error is pending.
    _SHIBOKEN_OVERRIDE_REFS = (
        addItem,
        count,
        itemAt,
        takeAt,
        expandingDirections,
        hasHeightForWidth,
        heightForWidth,
        setGeometry,
        sizeHint,
        minimumSize,
    )


class CardButton(QPushButton):
    def __init__(self, *args, **kwargs):
        self.main_window = kwargs.pop("main_window", None)
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setAutoDefault(False)
        self.setDefault(False)
        self.list_item = None
        self.list_widget = None
        self.popMenu = None
        self.toggled.connect(self._sync_checked_role)

    def _sync_checked_role(self, checked: bool) -> None:
        list_item = self.list_item
        if list_item is not None and hasattr(list_item, "setChecked"):
            try:
                desired = bool(checked)
                if hasattr(list_item, "isChecked") and list_item.isChecked() == desired:
                    return
                list_item.setChecked(desired)
                if self.list_widget is not None and isValid(self.list_widget):
                    viewport = self.list_widget.viewport()
                    if viewport is not None:
                        viewport.update()
            except RuntimeError:
                pass

    def setChecked(self, checked: bool) -> None:
        super().setChecked(checked)
        self._sync_checked_role(self.isChecked())

    def toggle(self) -> None:
        super().toggle()
        self._sync_checked_role(self.isChecked())

    def _get_card_from_item(self, list_item):
        if list_item is None:
            return None
        if hasattr(list_item, "cardButton"):
            card = list_item.cardButton()
            if card is not None:
                return card
        lw = (
            list_item.listWidget()
            if hasattr(list_item, "listWidget")
            else self.list_widget
        )
        if lw is not None:
            return lw.itemWidget(list_item)
        return None

    def _release_context_menu(self, *action_attrs: str) -> None:
        for attr in action_attrs:
            action = getattr(self, attr, None)
            if action is not None:
                try:
                    action.deleteLater()
                except RuntimeError:
                    pass
                setattr(self, attr, None)
        if self.popMenu is not None:
            try:
                self.popMenu.deleteLater()
            except RuntimeError:
                pass
            self.popMenu = None

    def _exec_context_menu(self, point) -> None:
        if self.popMenu is not None:
            self.popMenu.exec_(self.mapToGlobal(point))

    def _restore_pre_click_checked_state(self):
        self.blockSignals(True)
        self.setChecked(not self.isChecked())
        self.blockSignals(False)

    def get_item_position(self):
        if self.list_widget is None or self.list_item is None:
            return None
        if not isValid(self.list_widget) or not isValid(self.list_item):
            return None
        # row() is O(1) and stays correct after the list is re-sorted, unlike
        # scanning for the item whose widget is self.
        try:
            row = self.list_widget.row(self.list_item)
        except RuntimeError:
            return None
        return row if row >= 0 else None

    # To find the index of the anchor (previous) selected button by traversing the list
    # Mainly used as a helper for Shift Selection of CardButtons
    def get_index_of_second_last_selected_item(self):
        if self.list_widget is None or not isValid(self.list_widget):
            return None
        total_items_count = self.list_widget.count()
        if total_items_count < 2:
            return None
        for i in range(total_items_count - 1, -1, -1):
            list_item = self.list_widget.item(i)
            if list_item is None or list_item.isHidden():
                continue
            card_button = self._get_card_from_item(list_item)
            if card_button is None or card_button is self:
                continue
            if card_button.isChecked():
                return i
        return None

    # To find all the selected buttons behind 'item_index' (Only those which are sequentially selected)
    # Mainly used as a helper for Shift Selection of CardButtons
    def get_sequential_trailing_selected_items(
        self, item_index
    ) -> list[tuple[int, QPushButton]]:
        selected_items: list[tuple[int, QPushButton]] = []
        if self.list_widget is None or not isValid(self.list_widget):
            return selected_items
        for i in range(item_index - 1, -1, -1):
            list_item = self.list_widget.item(i)
            if list_item is None or list_item.isHidden():
                continue
            card_button = self._get_card_from_item(list_item)
            if card_button is None:
                continue
            if card_button.isChecked():
                selected_items.append((i, card_button))
            else:
                break
        return selected_items

    def deselect_all_trailing_items(self, item_index):
        if self.list_widget is None or not isValid(self.list_widget):
            return
        for i in range(item_index - 1, -1, -1):
            list_item = self.list_widget.item(i)
            if list_item is None:
                continue
            card_button = self._get_card_from_item(list_item)
            if card_button is None:
                continue
            card_button.blockSignals(True)
            card_button.setChecked(False)
            card_button.blockSignals(False)

    def select_all_items_between_range(
        self, lower_range, upper_range
    ) -> list[QPushButton]:
        card_buttons: list[QPushButton] = []
        if self.list_widget is None or not isValid(self.list_widget):
            return card_buttons
        # Include items in the lower_range and upper_range indexes too
        for i in range(lower_range, upper_range + 1):
            list_item = self.list_widget.item(i)
            if list_item is None or list_item.isHidden():
                continue
            card_button = self._get_card_from_item(list_item)
            if card_button is None:
                continue
            card_button.blockSignals(True)
            card_button.setChecked(True)
            card_button.blockSignals(False)
            card_buttons.append(card_button)
        return card_buttons


class TargetMediaCardButton(CardButton):
    def __init__(
        self,
        media_path: str,
        file_type: str,
        media_id: str,
        is_webcam=False,
        webcam_index=-1,
        webcam_backend=-1,
        *args,
        **kwargs,
    ):
        use_item_widget = bool(kwargs.pop("use_item_widget", False))
        super().__init__(*args, **kwargs)
        self.media_id = media_id
        self.file_type = file_type
        self.media_path = os.path.normpath(media_path)
        self.folder_key: str = ""
        self.is_webcam = is_webcam
        self.webcam_index = webcam_index
        self.webcam_backend = webcam_backend
        self.media_capture: cv2.VideoCapture | bool = False
        self._thumbnail_pixmap = QtGui.QPixmap()
        self.setCheckable(True)
        self.setText("")
        self.setToolTip(media_path)

        self.thumbnail_label: QtWidgets.QLabel | None = None
        self.text_label: TwoLineElidedLabel | None = None
        if use_item_widget:
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(3, 3, 3, 2)
            layout.setSpacing(0)

            self.thumbnail_label = QtWidgets.QLabel(self)
            self.thumbnail_label.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignHCenter
                | QtCore.Qt.AlignmentFlag.AlignBottom
            )
            self.thumbnail_label.setAttribute(
                QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
            )
            layout.addWidget(self.thumbnail_label, 1)

            filename = os.path.basename(media_path)
            self.text_label = TwoLineElidedLabel(filename, self)
            title_font = self.text_label.font()
            title_font.setPointSize(9)
            self.text_label.setFont(title_font)
            line_spacing = QtGui.QFontMetrics(title_font).lineSpacing()
            self.text_label.setFixedHeight((line_spacing * 2) + 4)
            self.text_label.setAttribute(
                QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
            )
            layout.addWidget(self.text_label, 0)

        self.clicked.connect(self.load_media)

        # Set the context menu policy to trigger the custom context menu on right-click
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        # Connect the custom context menu request signal to the custom slot
        self.customContextMenuRequested.connect(self.on_context_menu)

    def set_thumbnail_pixmap(self, pixmap: QtGui.QPixmap) -> None:
        if self.thumbnail_label is None:
            return
        self._thumbnail_pixmap = pixmap
        self._update_thumbnail_pixmap()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_thumbnail_pixmap()

    def _update_thumbnail_pixmap(self) -> None:
        if self.thumbnail_label is None:
            return
        if self._thumbnail_pixmap.isNull():
            self.thumbnail_label.clear()
            return

        target_size = self.thumbnail_label.contentsRect().size()
        if not target_size.isValid():
            return

        scaled_pixmap = self._thumbnail_pixmap.scaled(
            target_size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        self.thumbnail_label.setPixmap(scaled_pixmap)

    def reset_media_state(self):
        main_window = self.main_window
        # Deselect the currently selected video
        if main_window.selected_video_button:
            prev_btn = main_window.selected_video_button
            if not isinstance(prev_btn, QtCore.QObject) or isValid(prev_btn):
                if hasattr(prev_btn, "blockSignals") and hasattr(
                    prev_btn, "setChecked"
                ):
                    prev_btn.blockSignals(True)
                    prev_btn.setChecked(False)
                    prev_btn.blockSignals(False)
                elif hasattr(prev_btn, "toggle"):
                    prev_btn.toggle()
            main_window.selected_video_button = None

        # Stop the current video processing
        main_window.video_processor.stop_processing(refresh_current_frame=False)
        media_pipeline = getattr(main_window.video_processor, "media_pipeline", None)
        if media_pipeline is not None and hasattr(
            media_pipeline, "release_live_sound_source"
        ):
            media_pipeline.release_live_sound_source()

    def reset_related_widgets_and_values(self, *, keep_target_faces=False):
        main_window = self.main_window

        # Set up videoSeekLineEdit
        video_control_actions.set_up_video_seek_line_edit(main_window)
        if not keep_target_faces:
            card_actions.clear_target_faces(main_window, refresh_frame=False)
        main_window._removed_target_face_embeddings = []
        # Check if the user wants to keep input faces/embeddings selected
        # Keep Inputs checked if KeepInput, AutoSwap or Batch is active
        if not (
            keep_target_faces
            or main_window.control.get("KeepInputToggle", False)
            or getattr(main_window, "is_batch_processing", False)
            or main_window.control.get("AutoSwapToggle", False)
        ):
            # Default behavior: Uncheck input faces
            card_actions.uncheck_all_input_faces(main_window)
            # Default behavior: Uncheck merged embeddings
            card_actions.uncheck_all_merged_embeddings(main_window)
        # Remove all markers
        video_control_actions.remove_all_markers(main_window)

        if not keep_target_faces:
            main_window.cur_selected_target_face_button = None
            main_window.current_kv_tensors_map = None

        # Reset buttons and slider
        video_control_actions.reset_media_buttons(main_window)

    def _toggle_timeline_visibility(
        self, main_window: "MainWindow", is_visible: bool
    ) -> None:
        """Helper to show/hide timeline specific controls based on media type."""
        if (
            hasattr(main_window, "timelineScrollArea")
            and main_window.timelineScrollArea
        ):
            main_window.timelineScrollArea.setVisible(is_visible)
        if hasattr(main_window, "videoSeekLineEdit") and main_window.videoSeekLineEdit:
            main_window.videoSeekLineEdit.setVisible(is_visible)
        if hasattr(main_window, "videoTimeLineEdit") and main_window.videoTimeLineEdit:
            main_window.videoTimeLineEdit.setVisible(is_visible)
        if hasattr(main_window, "videoFpsLineEdit") and main_window.videoFpsLineEdit:
            main_window.videoFpsLineEdit.setVisible(is_visible)
        if hasattr(main_window, "zoomLabel") and main_window.zoomLabel:
            main_window.zoomLabel.setVisible(is_visible)
        if (
            hasattr(main_window, "timelineZoomSlider")
            and main_window.timelineZoomSlider
        ):
            main_window.timelineZoomSlider.setVisible(is_visible)

    def load_media(self):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "change target media"
        ):
            self._restore_pre_click_checked_state()
            return

        image_started = (
            time.perf_counter()
            if self.file_type == "image" and os.getenv("VMF_MEDIA_TIMING") == "1"
            else None
        )

        # Deselect the currently selected video
        if main_window.selected_video_button:
            prev_btn = main_window.selected_video_button
            if prev_btn is not self and (
                not isinstance(prev_btn, QtCore.QObject) or isValid(prev_btn)
            ):
                if hasattr(prev_btn, "blockSignals") and hasattr(
                    prev_btn, "setChecked"
                ):
                    prev_btn.blockSignals(True)
                    prev_btn.setChecked(False)
                    prev_btn.blockSignals(False)
                elif hasattr(prev_btn, "toggle"):
                    prev_btn.toggle()
            main_window.selected_video_button = None

        # Stop the current video processing and unload any previous QMediaPlayer source
        main_window.video_processor.stop_processing(refresh_current_frame=False)
        media_pipeline = getattr(main_window.video_processor, "media_pipeline", None)
        if media_pipeline is not None and hasattr(
            media_pipeline, "release_live_sound_source"
        ):
            media_pipeline.release_live_sound_source()
        main_window.video_processor._clear_single_frame_preview_caches()
        # Clear module-level VR/grid GPU caches on media switch even when idle
        from app.processors.utils import platform_support as _platform_support

        _platform_support.clear_all_vram_caches(
            getattr(getattr(main_window, "models_processor", None), "device_type", "")
        )

        keep_target_faces = main_window.control.get(
            "KeepFoundFacesToggle", False
        ) and bool(main_window.target_faces)
        if main_window.selected_target_face_id:
            main_window.current_widget_parameters = main_window.parameters[
                main_window.selected_target_face_id
            ].copy()

        # Reset the frame counter
        main_window.video_processor.current_frame_number = 0
        if not keep_target_faces:
            main_window.parameters = {}
            main_window.selected_target_face_id = None
        main_window.video_processor.current_frame = []

        # Release the previous media_capture if it exists
        if main_window.video_processor.media_capture:
            misc_helpers.release_capture(main_window.video_processor.media_capture)
            main_window.video_processor.media_capture = None

        # Publish the new path and type together before display or widget callbacks.
        main_window.video_processor.media_path = self.media_path
        main_window.video_processor.file_type = self.file_type

        frame = None
        max_frames_number = 0  # Initialize max_frames_number for either video or image
        rotation_angle = 0  # MODIFICATION: Added rotation variable

        if self.file_type == "video":
            # Get video rotation metadata before loading
            rotation_angle = get_video_rotation(self.media_path)
            network_media = misc_helpers.is_network_media_path(self.media_path)
            if network_media:
                print(
                    "[INFO] Media Load [1/3]: VFR check deferred until the network video opens."
                )
            else:
                vfr_start = time.perf_counter()
                misc_helpers.check_and_warn_vfr(self.media_path)
                print(
                    f"[INFO] Media Load [1/3]: Background VFR probe scheduled in "
                    f"{time.perf_counter() - vfr_start:.3f}s for '{self.media_path}'."
                )
            main_window.video_processor.media_rotation = rotation_angle
            open_start = time.perf_counter()
            media_capture = misc_helpers.open_video_capture(
                self.media_path,
                prefer_gpu=bool(
                    main_window.control.get("PyNvVideoCodecDecodeToggle", True)
                ),
                gpu_id=getattr(
                    getattr(main_window, "models_processor", None), "gpu_id", None
                ),
                opencv_open_timeout_ms=15000 if network_media else None,
            )
            opened = media_capture.isOpened()
            backend = (
                "PyNvVideoCodec NVDEC"
                if getattr(media_capture, "is_gpu_backed", False)
                else "OpenCV VideoCapture"
            )
            status = "completed" if opened else "failed"
            print(
                f"[INFO] Media Load [2/3]: {backend} initialization {status} in "
                f"{time.perf_counter() - open_start:.3f}s for '{self.media_path}'."
            )
            # Explicitly enable OpenCV's auto-rotation to let it handle metadata natively
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                media_capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            if not opened:
                print(f"[ERROR] Error opening video {self.media_path}")
                misc_helpers.release_capture(media_capture)
                main_window.video_processor.media_path = None
                main_window.video_processor.file_type = None
                main_window.video_processor.media_capture = None
                main_window.selected_video_button = None
                main_window.scene.clear()
                card_actions.clear_target_faces(main_window, refresh_frame=False)
                prev_blocked = self.blockSignals(True)
                try:
                    self.setChecked(False)
                finally:
                    self.blockSignals(prev_blocked)
                return  # If the video cannot be opened, exit the function

            if not network_media:
                media_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            max_frames_number = int(media_capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
            read_start = time.perf_counter()
            ret, frame = misc_helpers.read_frame(media_capture, rotation_angle)
            if not ret or frame is None:
                print(
                    f"[ERROR] Failed to read first frame from video {self.media_path}"
                )
                misc_helpers.release_capture(media_capture)
                main_window.video_processor.media_path = None
                main_window.video_processor.file_type = None
                main_window.video_processor.media_capture = None
                main_window.selected_video_button = None
                main_window.scene.clear()
                card_actions.clear_target_faces(main_window, refresh_frame=False)
                prev_blocked = self.blockSignals(True)
                try:
                    self.setChecked(False)
                finally:
                    self.blockSignals(prev_blocked)
                return
            print(
                f"[INFO] Media Load [3/3]: First frame decoded and read into memory in "
                f"{time.perf_counter() - read_start:.3f}s for '{self.media_path}'."
            )
            if network_media:
                misc_helpers.check_and_warn_vfr(self.media_path)
            main_window.video_processor.media_capture = media_capture
            self.media_capture = media_capture
            main_window.video_processor.fps = media_capture.get(cv2.CAP_PROP_FPS)
            main_window.video_processor.max_frame_number = max_frames_number
            main_window.video_processor.current_frame_number = 0
            main_window.video_processor.next_frame_to_display = 0

        elif self.file_type == "image":
            decode_started = time.perf_counter() if image_started is not None else None
            frame = main_window.video_processor.read_target_image(self.media_path)
            if decode_started is not None:
                elapsed_ms = (time.perf_counter() - decode_started) * 1000
                print(
                    f"[TIMING] target_image.read ms={elapsed_ms:.1f} ok={frame is not None}"
                )
            if frame is None:
                print(f"[ERROR] Error opening image {self.media_path}")
                main_window.video_processor.media_path = None
                main_window.video_processor.file_type = None
                main_window.video_processor.media_capture = None
                main_window.selected_video_button = None
                main_window.scene.clear()
                card_actions.clear_target_faces(main_window, refresh_frame=False)
                prev_blocked = self.blockSignals(True)
                try:
                    self.setChecked(False)
                finally:
                    self.blockSignals(prev_blocked)
                return
            max_frames_number = 0  # For an image, there is only one "frame"
            main_window.video_processor.max_frame_number = max_frames_number

        elif self.file_type == "webcam":
            # MODIFICATION: Set rotation to 0 for webcam
            main_window.video_processor.media_rotation = 0
            res_width, res_height = self.main_window.control[
                "WebcamMaxResSelection"
            ].split("x")

            media_capture = cv2.VideoCapture(self.webcam_index, self.webcam_backend)
            if not media_capture.isOpened():
                print(f"[ERROR] Error opening webcam {self.webcam_index}")
                misc_helpers.release_capture(media_capture)
                main_window.video_processor.media_path = None
                main_window.video_processor.file_type = None
                main_window.video_processor.media_capture = None
                main_window.selected_video_button = None
                main_window.scene.clear()
                card_actions.clear_target_faces(main_window, refresh_frame=False)
                prev_blocked = self.blockSignals(True)
                try:
                    self.setChecked(False)
                finally:
                    self.blockSignals(prev_blocked)
                return

            try:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                media_capture.set(cv2.CAP_PROP_FOURCC, fourcc)
            except Exception:
                pass

            media_capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(res_width))
            media_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(res_height))
            max_frames_number = 999999
            _, frame = misc_helpers.read_frame(media_capture, 0)  # 0 for webcam
            if frame is None:
                print(
                    f"[ERROR] Error reading initial frame from webcam {self.webcam_index}"
                )
                misc_helpers.release_capture(media_capture)
                main_window.video_processor.media_path = None
                main_window.video_processor.file_type = None
                main_window.video_processor.media_capture = None
                main_window.selected_video_button = None
                main_window.scene.clear()
                card_actions.clear_target_faces(main_window, refresh_frame=False)
                prev_blocked = self.blockSignals(True)
                try:
                    self.setChecked(False)
                finally:
                    self.blockSignals(prev_blocked)
                return
            main_window.video_processor.media_capture = media_capture
            self.media_capture = media_capture
            main_window.video_processor.fps = media_capture.get(cv2.CAP_PROP_FPS)
            main_window.video_processor.max_frame_number = max_frames_number

        if frame is not None:
            main_window.scene.clear()
            if self.file_type == "video":
                # restore initial video position after reading. == 0
                media_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

            main_window.video_processor.current_frame = frame
            pixmap = common_widget_actions.get_pixmap_from_frame(main_window, frame)
            graphics_view_actions.update_graphics_view(
                main_window, pixmap, 0, reset_fit=True
            )

        if image_started is not None:
            elapsed_ms = (time.perf_counter() - image_started) * 1000
            print(f"[TIMING] target_image.source_ready ms={elapsed_ms:.1f}")

        self.reset_related_widgets_and_values(keep_target_faces=keep_target_faces)

        main_window.videoSeekSlider.blockSignals(
            True
        )  # Block signals to prevent unnecessary updates
        main_window.videoSeekSlider.setMaximum(max_frames_number)
        main_window.videoSeekSlider.setValue(0)  # Set the slider to 0 for the new video
        main_window.videoSeekSlider.blockSignals(False)  # Unblock signals

        # --- FORCE TIMELINE & THUMBNAILS TO REFRESH ---
        main_window.videoSeekSlider.rangeChanged.emit(0, max_frames_number)
        if hasattr(main_window, "timelineContainer"):
            main_window.timelineContainer.thumbnail_track.request_thumbnails()

        # Toggle UI elements visibility based on file type
        self._toggle_timeline_visibility(
            main_window, self.file_type in ["video", "webcam"]
        )

        # Append the selected video button to the list
        main_window.selected_video_button = self
        if hasattr(self, "blockSignals") and hasattr(self, "setChecked"):
            self.blockSignals(True)
            self.setChecked(True)
            self.blockSignals(False)

        # Update the graphics frame after the reset
        main_window.graphicsViewFrame.update()

        if not keep_target_faces:
            common_widget_actions.set_widgets_values_using_face_id_parameters(
                main_window=main_window, face_id=None, refresh=False
            )

        if self.file_type == "image":
            # The source frame was already fitted above. Let it paint while the
            # single-frame worker applies the current preview settings.
            main_window.loading_new_media = False
            if image_started is not None:
                main_window.video_processor._target_image_timing_started_at = (
                    image_started
                )
            if not main_window.control.get("AutoSwapToggle"):
                common_widget_actions.refresh_frame(
                    main_window, debounce=False, fit_on_complete=True
                )
            else:
                main_window.graphicsViewFrame.viewport().repaint()
        else:
            main_window.loading_new_media = True
            common_widget_actions.refresh_frame(main_window, synchronous=True)

        if main_window.control.get("AutoSwapToggle"):
            # Run detect on 0 frame or image
            card_actions.find_target_faces(main_window)
            if main_window.target_faces and not main_window.selected_target_face_id:
                list(main_window.target_faces.values())[0].click()
            if self.file_type == "image":
                common_widget_actions.refresh_frame(
                    main_window, debounce=False, fit_on_complete=True
                )
            else:
                common_widget_actions.refresh_frame(main_window)
                from app.ui.widgets.actions import layout_actions

                layout_actions.fit_image_to_view_onchange(main_window)

        if (
            main_window.control["SendVirtCamFramesEnableToggle"]
            and self.file_type != "image"
        ):
            # Re-initialize virtualcam to reset its dimensions with that of the new video
            main_window.video_processor.enable_virtualcam()

        # --- AUTO-START WEBCAM FEED ---
        # A webcam is a live sensor, so it should stream immediately without waiting for "Play".
        if self.file_type == "webcam":
            main_window.buttonMediaPlay.blockSignals(True)
            main_window.buttonMediaPlay.setChecked(True)
            main_window.buttonMediaPlay.blockSignals(False)
            video_control_actions.set_play_button_icon_to_stop(main_window)

            # Start the live stream immediately
            main_window.video_processor.process_webcam()

        # list_view_actions.find_target_faces(main_window)

    def deselect_currently_selected_video(self, main_window):
        if video_control_actions.block_if_issue_scan_active(
            main_window, "deselect the current media"
        ):
            return

        # Deselect the currently selected video
        if main_window.selected_video_button == self:
            self.reset_media_state()

            # Reset the frame counter / media state
            main_window.video_processor.current_frame_number = 0
            main_window.video_processor.media_path = None
            main_window.parameters = {}
            main_window.selected_target_face_id = None

            if main_window.video_processor.media_capture:
                try:
                    misc_helpers.release_capture(
                        main_window.video_processor.media_capture
                    )
                except Exception:
                    pass
            main_window.video_processor.media_capture = None
            main_window.video_processor.current_frame = None
            main_window.video_processor.fps = 0
            main_window.video_processor.max_frame_number = 0
            main_window.video_processor.file_type = None
            main_window.video_processor._clear_single_frame_preview_caches()
            # Clear module-level VR/grid GPU caches on media switch even when idle
            from app.processors.utils import platform_support as _platform_support

            _platform_support.clear_all_vram_caches(
                getattr(
                    getattr(main_window, "models_processor", None), "device_type", ""
                )
            )

            self.main_window.scene.clear()
            self.reset_related_widgets_and_values()

            main_window.videoSeekSlider.blockSignals(True)
            main_window.videoSeekSlider.setMaximum(1)
            main_window.videoSeekSlider.setValue(0)
            main_window.videoSeekSlider.blockSignals(False)

            main_window.videoSeekSlider.rangeChanged.emit(0, 1)
            if hasattr(main_window, "timelineContainer"):
                main_window.timelineContainer.thumbnail_track.request_thumbnails()

            self._toggle_timeline_visibility(main_window, False)

            main_window.selected_video_button = None
            main_window.graphicsViewFrame.update()

            # Free media-related GPU memory only (keep models loaded)
            if not getattr(main_window, "is_batch_processing", False):
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

        # Always release this card's own capture handle even when unselected
        if self.media_capture:
            try:
                misc_helpers.release_capture(self.media_capture)
            except Exception:
                pass
            self.media_capture = None

        target_list = getattr(main_window, "targetVideosList", None)
        if (
            target_list is not None
            and isValid(target_list)
            and hasattr(target_list, "remove_media_items")
            and self.list_item is not None
            and isValid(self.list_item)
        ):
            try:
                target_list.remove_media_items([self.list_item])
            except RuntimeError:
                pass
        else:
            i = self.get_item_position()
            if i is not None and target_list is not None and isValid(target_list):
                try:
                    target_list.takeItem(i)
                except RuntimeError:
                    pass
        main_window.target_videos.pop(self.media_id, None)
        from app.ui.widgets import sortable_widgets

        if self.folder_key == sortable_widgets.DRAG_DROP_FOLDER_KEY and self.media_path:
            dropped_paths = getattr(main_window, "_dropped_target_file_paths", None)
            if isinstance(dropped_paths, list):
                norm_path = os.path.normcase(os.path.normpath(self.media_path))
                main_window._dropped_target_file_paths = [
                    p
                    for p in dropped_paths
                    if os.path.normcase(os.path.normpath(p)) != norm_path
                ]

        if (
            self.folder_key
            and self.folder_key != sortable_widgets.DRAG_DROP_FOLDER_KEY
            and target_list is not None
            and isValid(target_list)
            and hasattr(target_list, "has_any_items_under_folder")
        ):
            try:
                loaded = list(
                    getattr(main_window, "_loaded_target_folder_paths", None) or []
                )
                filtered = [
                    f for f in loaded if target_list.has_any_items_under_folder(f)
                ]
            except RuntimeError:
                loaded = []
                filtered = []
            if len(filtered) != len(loaded):
                main_window._loaded_target_folder_paths = filtered
                main_window.last_target_media_folder_path = (
                    filtered[-1] if filtered else ""
                )
                from app.ui.widgets.actions import (
                    list_view_actions,
                    target_videos_list_actions,
                )

                list_view_actions._sync_target_path_line_edit(main_window)
                target_videos_list_actions.update_target_folder_button_tooltip(
                    main_window
                )

        if not main_window.target_videos:
            main_window.placeholder_update_signal.emit(
                self.main_window.targetVideosList, False
            )

    def remove_target_media_from_list(self):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "remove target media"
        ):
            return
        self.deselect_currently_selected_video(main_window)
        self.deleteLater()

    def delete_target_media_to_trash(self):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "delete target media"
        ):
            return

        # Release background thumbnail workers and open capture handles before
        # attempting to move the file to the recycle bin (prevents Windows
        # sharing violations while keeping the UI card intact on failure).
        tl = getattr(main_window, "timelineContainer", None)
        thumb_track = getattr(tl, "thumbnail_track", None) if tl is not None else None
        if thumb_track is not None and hasattr(thumb_track, "stop_workers"):
            try:
                thumb_track.stop_workers()
            except Exception:
                pass

        if main_window.selected_video_button == self:
            try:
                main_window.video_processor.stop_processing(refresh_current_frame=False)
            except Exception:
                pass
            media_pipeline = getattr(
                main_window.video_processor, "media_pipeline", None
            )
            if media_pipeline is not None and hasattr(
                media_pipeline, "release_live_sound_source"
            ):
                try:
                    media_pipeline.release_live_sound_source()
                except Exception:
                    pass
            if main_window.video_processor.media_capture:
                try:
                    misc_helpers.release_capture(
                        main_window.video_processor.media_capture
                    )
                except Exception:
                    pass
                main_window.video_processor.media_capture = None
        if self.media_capture:
            try:
                misc_helpers.release_capture(self.media_capture)
            except Exception:
                pass
            self.media_capture = None

        # Send the file to the trash BEFORE removing the UI card
        if os.path.exists(self.media_path):
            try:
                send2trash(self.media_path)
                print(f"[INFO] {self.media_path} has been sent to the trash.")
            except Exception as exc:
                print(f"[ERROR] Failed to send {self.media_path} to trash: {exc}")
                try:
                    common_widget_actions.create_and_show_toast_message(
                        main_window,
                        "Delete Failed",
                        f"Could not move file to recycle bin: {exc}",
                        style_type="warning",
                    )
                except Exception:
                    pass
                return
        else:
            print(f"[ERROR] {self.media_path} does not exist.")

        self.deselect_currently_selected_video(main_window)
        self.deleteLater()

    def open_target_path_by_explorer(self):
        if os.path.exists(self.media_path):
            # Normalize path
            normalized_path = os.path.normpath(os.path.abspath(self.media_path))
            print(normalized_path)
            if sys.platform == "win32":
                # Windows - use full path to explorer.exe to avoid PATH issues
                try:
                    # Method 1: Using subprocess without shell (more secure and reliable)
                    subprocess.Popen(f'explorer /select,"{normalized_path}"')
                except FileNotFoundError:
                    # Fallback: Use full path to explorer.exe
                    subprocess.Popen(
                        f'C:\\Windows\\explorer.exe /select,"{normalized_path}"'
                    )
            elif sys.platform == "darwin":
                # macOS
                subprocess.Popen(["open", "-R", self.media_path])
            else:
                # Linux
                directory = os.path.dirname(os.path.abspath(self.media_path))
                subprocess.Popen(["xdg-open", directory])

    def create_context_menu(self):
        from app.ui.widgets.actions import list_view_actions

        self.popMenu = QtWidgets.QMenu(self)
        self.remove_action = QtGui.QAction("Remove from list", self)
        self.remove_action.triggered.connect(self.remove_target_media_from_list)
        self.popMenu.addAction(self.remove_action)

        self.delete_action = QtGui.QAction("Delete file to recycle bin", self)
        self.delete_action.triggered.connect(self.delete_target_media_to_trash)
        self.popMenu.addAction(self.delete_action)

        self.open_path_action = QtGui.QAction("Open file location", self)
        self.open_path_action.triggered.connect(self.open_target_path_by_explorer)
        self.popMenu.addAction(self.open_path_action)
        self.popMenu.addSeparator()

        self.clear_all_media_action = QtGui.QAction("Clear All Media", self)
        self.clear_all_media_action.triggered.connect(
            partial(list_view_actions.clear_all_target_media, self.main_window)
        )
        self.popMenu.addAction(self.clear_all_media_action)

        self.delete_all_files_action = QtGui.QAction(
            "⚠ Delete all files to recycle bin", self
        )
        self.delete_all_files_action.triggered.connect(
            partial(
                list_view_actions.delete_all_target_media_to_trash, self.main_window
            )
        )
        self.popMenu.addAction(self.delete_all_files_action)

    def on_context_menu(self, point):
        self.create_context_menu()
        try:
            scan_active = video_control_actions.is_issue_scan_active(self.main_window)
            self.remove_action.setEnabled(not scan_active)
            self.delete_action.setEnabled(not scan_active)
            self.clear_all_media_action.setEnabled(
                bool(self.main_window.target_videos) and not scan_active
            )
            has_files = any(
                not getattr(b, "is_webcam", False)
                and getattr(b, "media_path", None)
                and os.path.exists(b.media_path)
                for b in (self.main_window.target_videos or {}).values()
            )
            self.delete_all_files_action.setEnabled(has_files and not scan_active)
            self._exec_context_menu(point)
        finally:
            self._release_context_menu(
                "remove_action",
                "delete_action",
                "open_path_action",
                "clear_all_media_action",
                "delete_all_files_action",
            )


_ARCFACE_112_RECOGNITION_MODELS: tuple[str, ...] = (
    "Inswapper128ArcFace",
    "SimSwapArcFace",
    "GhostArcFace",
)


def _infer_crop_is_ffhq_aligned(embedding_store: Mapping[str, Any] | None) -> bool:
    """Infer whether a card's stored 112x112 cropped_face uses FFHQ (CSCS) alignment."""
    if not isinstance(embedding_store, Mapping):
        return False
    return "CSCSArcFace" in embedding_store and not any(
        m in embedding_store and getattr(embedding_store[m], "size", 0) > 0
        for m in _ARCFACE_112_RECOGNITION_MODELS
    )


def _kps5_within_frame(kps: Any, frame_w: int, frame_h: int) -> np.ndarray | None:
    """Validate 5-pt landmarks lie within [0, frame_w] x [0, frame_h] with usable eye span."""
    if kps is None or getattr(kps, "size", 0) == 0:
        return None
    try:
        arr = np.asarray(kps, dtype=np.float32)
    except Exception:
        return None
    if arr.shape != (5, 2) or not np.all(np.isfinite(arr)):
        return None
    if not (
        np.all((arr[:, 0] >= 0.0) & (arr[:, 0] <= float(frame_w)))
        and np.all((arr[:, 1] >= 0.0) & (arr[:, 1] <= float(frame_h)))
    ):
        return None
    if float(np.linalg.norm(arr[1] - arr[0])) < 2.0:
        return None
    return arr


def _has_valid_cached_input_kv(btn: Any) -> bool:
    """Return True if an input face button has a usable cached K/V map."""
    kv = getattr(btn, "kv_map", None)
    if not (isinstance(kv, dict) and len(kv) > 0):
        return False
    if getattr(btn, "kv_alignment", None) == KV_ALIGNMENT_VERSION:
        return True
    media_path = getattr(btn, "media_path", None)
    if media_path and os.path.exists(media_path):
        return False
    return True


def _needs_input_kv_extraction(btn: Any) -> bool:
    """Return True if an input face button should trigger K/V extraction."""
    if _has_valid_cached_input_kv(btn):
        return False
    kv = getattr(btn, "kv_map", None)
    if (
        isinstance(kv, dict)
        and len(kv) == 0
        and getattr(btn, "kv_alignment", None) == KV_ALIGNMENT_VERSION
    ):
        return False
    return True


def _snapshot_input_face_kps5(btn: Any) -> np.ndarray | None:
    """Safely snapshot a card's 5-point landmarks for KV reuse compatibility checks."""
    emb = getattr(btn, "embedding_store", None)
    if not isinstance(emb, Mapping):
        return None
    try:
        raw = emb.get("kps_5")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        arr: np.ndarray = np.asarray(raw, dtype=np.float32)
    except Exception:
        return None
    if arr.shape != (5, 2) or not np.all(np.isfinite(arr)):
        return None
    return arr.copy()


def _kps5_compatible_for_kv_reuse(
    kps_a: np.ndarray | None, kps_b: np.ndarray | None
) -> bool:
    """Return True when two cards' 5-point landmarks agree closely enough to share FFHQ K/V."""
    if kps_a is None or kps_b is None:
        return True
    iod_a = float(np.linalg.norm(kps_a[1] - kps_a[0]))
    iod_b = float(np.linalg.norm(kps_b[1] - kps_b[0]))
    tol = max(2.0, 0.03 * max(iod_a, iod_b, 1.0))
    max_diff = float(np.max(np.linalg.norm(kps_a - kps_b, axis=1)))
    return max_diff <= tol


def _publish_input_face_kv(
    btn: Any,
    kv_map: dict,
    *,
    kv_alignment: str = KV_ALIGNMENT_VERSION,
    extracted_size: int | None = None,
    extracted_sha256: str | None = None,
) -> None:
    """Publish KV metadata before ``kv_map`` so concurrent readers never observe torn state."""
    is_non_empty = isinstance(kv_map, dict) and len(kv_map) > 0
    try:
        btn._kv_extracted_size = extracted_size if is_non_empty else None
        btn._kv_extracted_sha256 = extracted_sha256 if is_non_empty else None
    except Exception:
        pass
    btn.kv_alignment = kv_alignment
    btn.kv_map = kv_map


def _get_input_face_file_sha256(
    btn: Any,
    *,
    media_path: str | None = None,
    stat_result: os.stat_result | None = None,
) -> str | None:
    """Return the cached SHA-256 hex digest for an input face card's media_path."""
    path = media_path if media_path is not None else getattr(btn, "media_path", None)
    if not path:
        return None
    if stat_result is None:
        try:
            st = os.stat(path)
        except OSError:
            return None
    else:
        st = stat_result
    norm = os.path.normcase(os.path.abspath(path))
    cached = getattr(btn, "_kv_media_sha256_sig", None)
    if (
        isinstance(cached, tuple)
        and len(cached) == 4
        and cached[0] == norm
        and cached[1] == st.st_size
        and cached[2] == st.st_mtime_ns
    ):
        return cached[3]
    try:
        digest = face_sets.file_sha256(path)
    except OSError:
        return None
    try:
        btn._kv_media_sha256_sig = (norm, st.st_size, st.st_mtime_ns, digest)
    except Exception:
        pass
    return digest


def _stat_and_hash_for_extraction(btn: Any) -> tuple[int | None, str | None]:
    """Stat once and compute SHA-256 for an input face card entering K/V extraction."""
    media_path = getattr(btn, "media_path", None)
    if not media_path:
        return None, None
    try:
        st = os.stat(media_path)
    except OSError:
        return None, None
    digest = _get_input_face_file_sha256(btn, media_path=media_path, stat_result=st)
    if not digest:
        return None, None
    return st.st_size, digest


def _find_extracted_kv_by_hash(
    extracted_by_hash: Mapping[str, list[tuple[np.ndarray | None, dict]]],
    digest: str | None,
    target_kps: np.ndarray | None,
) -> dict | None:
    if not digest:
        return None
    for donor_kps, kv_map in extracted_by_hash.get(digest, ()):
        if _kps5_compatible_for_kv_reuse(donor_kps, target_kps):
            return kv_map
    return None


def reuse_cached_kv_for_input_faces(
    main_window: Any, target_btns: Sequence[Any]
) -> int:
    """Reuse valid v2 cached K/V maps across loaded input face cards with identical image bytes.

    Filters by file size before hashing so non-duplicate cards only pay an ``os.stat``.
    Snapshots donor state before disk I/O so background callers never race with GUI edits.
    Returns the number of cards populated from an existing donor card.
    """
    target_list = list(target_btns)
    missing = [
        b
        for b in target_list
        if _needs_input_kv_extraction(b) and getattr(b, "media_path", None)
    ]
    if not missing:
        return 0
    input_faces = getattr(main_window, "input_faces", None)
    if not input_faces:
        return 0

    all_cards: list[Any] | None = None
    for _ in range(5):
        try:
            all_cards = list(input_faces.values())
            break
        except RuntimeError:
            continue
    if not all_cards:
        return 0

    missing_ids = {id(b) for b in missing}
    # Snapshot donor state BEFORE any disk I/O in acquire order (kv_map first, then
    # metadata) so concurrent GUI deletion/clearing cannot introduce None or torn state.
    donor_snaps: list[
        tuple[
            Any,
            str | None,
            dict,
            str,
            int | None,
            str | None,
            np.ndarray | None,
        ]
    ] = []
    for c in all_cards:
        if id(c) in missing_ids:
            continue
        donor_kv = getattr(c, "kv_map", None)
        donor_align = getattr(c, "kv_alignment", None)
        if not (
            isinstance(donor_kv, dict)
            and len(donor_kv) > 0
            and donor_align == KV_ALIGNMENT_VERSION
        ):
            continue
        donor_ext_size = getattr(c, "_kv_extracted_size", None)
        donor_ext_sha = getattr(c, "_kv_extracted_sha256", None)
        donor_media = getattr(c, "media_path", None)
        has_recorded_sig = (
            isinstance(donor_ext_size, int)
            and not isinstance(donor_ext_size, bool)
            and isinstance(donor_ext_sha, str)
            and bool(donor_ext_sha)
        )
        if not donor_media and not has_recorded_sig:
            continue
        donor_kps = _snapshot_input_face_kps5(c)
        donor_snaps.append(
            (
                c,
                donor_media,
                donor_kv,
                donor_align,
                donor_ext_size if has_recorded_sig else None,
                donor_ext_sha if has_recorded_sig else None,
                donor_kps,
            )
        )
    if not donor_snaps:
        return 0

    missing_by_size: dict[
        int, list[tuple[Any, str, os.stat_result, np.ndarray | None]]
    ] = {}
    for btn in missing:
        media_path = getattr(btn, "media_path", None)
        if not media_path:
            continue
        try:
            st = os.stat(media_path)
        except OSError:
            continue
        missing_by_size.setdefault(st.st_size, []).append(
            (btn, media_path, st, _snapshot_input_face_kps5(btn))
        )
    if not missing_by_size:
        return 0

    donors_by_hash: dict[str, list[tuple[dict, str, int, np.ndarray | None]]] = {}
    matched_sizes: set[int] = set()
    for (
        donor,
        donor_media,
        donor_kv,
        donor_align,
        donor_ext_size,
        donor_ext_sha,
        donor_kps,
    ) in donor_snaps:
        if donor_ext_size is not None and donor_ext_sha is not None:
            if donor_ext_size not in missing_by_size:
                continue
            donors_by_hash.setdefault(donor_ext_sha, []).append(
                (donor_kv, donor_align, donor_ext_size, donor_kps)
            )
            matched_sizes.add(donor_ext_size)
            continue
        if not donor_media:
            continue
        try:
            st = os.stat(donor_media)
        except OSError:
            continue
        if st.st_size not in missing_by_size:
            continue
        digest = _get_input_face_file_sha256(
            donor, media_path=donor_media, stat_result=st
        )
        if digest:
            donors_by_hash.setdefault(digest, []).append(
                (donor_kv, donor_align, st.st_size, donor_kps)
            )
            matched_sizes.add(st.st_size)
    if not donors_by_hash:
        return 0

    reused = 0
    for sz in matched_sizes:
        for btn, media_path, st, target_kps in missing_by_size[sz]:
            if not _needs_input_kv_extraction(btn):
                continue
            digest = _get_input_face_file_sha256(
                btn, media_path=media_path, stat_result=st
            )
            if not digest:
                continue
            candidates = donors_by_hash.get(digest)
            if not candidates:
                continue
            matched = None
            for donor_kv, donor_align, donor_size, donor_kps in candidates:
                if _kps5_compatible_for_kv_reuse(donor_kps, target_kps):
                    matched = (donor_kv, donor_align, donor_size)
                    break
            if matched is not None:
                donor_kv, donor_align, donor_size = matched
                _publish_input_face_kv(
                    btn,
                    donor_kv,
                    kv_alignment=donor_align,
                    extracted_size=donor_size,
                    extracted_sha256=digest,
                )
                reused += 1
    return reused


def prepare_input_face_pil_512_ffhq(
    input_face_button: Any,
    main_window: Any = None,
):
    """Build a sharp 512x512 FFHQ-aligned RGB PIL.Image for an input face card.

    Prefers warping directly from the full-resolution source image on disk using
    ``embedding_store['kps_5']`` (zero 112->512 Lanczos blur and exact FFHQ
    framing for ReF-LDM K/V extraction and face re-aging). Falls back cleanly to
    ``cropped_face`` aligned to ``FFHQ_KPS`` when the source file is unavailable.
    """
    import cv2
    from PIL import Image

    from app.processors.models_data import FFHQ_KPS
    from app.processors.utils import faceutil

    media_path = getattr(input_face_button, "media_path", None)
    emb_store = getattr(input_face_button, "embedding_store", None)
    if media_path and os.path.exists(media_path):
        try:
            frame_bgr = misc_helpers.read_image_file(media_path)
            if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
                frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                raw_kps_5 = (
                    emb_store.get("kps_5") if isinstance(emb_store, Mapping) else None
                )
                kps_arr = _kps5_within_frame(raw_kps_5, frame_w, frame_h)
                if kps_arr is None and main_window is not None:
                    fw = getattr(main_window, "function_worker", None)
                    mp = getattr(main_window, "models_processor", None)
                    if fw is not None and mp is not None:
                        control = getattr(main_window, "control", {}) or {}
                        detect_mode = (
                            misc_helpers.resolve_kps5_detector_mode(control)
                            or "RetinaFace"
                        )
                        detector_input_size = misc_helpers.resolve_detector_input_size(
                            control, detect_mode
                        )
                        detect_score = (
                            float(control.get("DetectorScoreSlider", 50)) / 100.0
                        )
                        detect_rot_angles = (
                            [0, 90, 180, 270]
                            if bool(control.get("AutoRotationToggle", False))
                            else [0]
                        )
                        frame_rgb_det = np.ascontiguousarray(frame_bgr[..., ::-1])
                        img_chw = (
                            torch.from_numpy(frame_rgb_det)
                            .to(mp.device)
                            .permute(2, 0, 1)
                        )
                        _, det_kpss_5, _ = fw.run_detect(
                            img_chw,
                            detect_mode,
                            max_num=1,
                            score=detect_score,
                            input_size=detector_input_size,
                            use_landmark_detection=False,
                            rotation_angles=detect_rot_angles,
                            bypass_bytetrack=True,
                        )
                        del img_chw
                        if det_kpss_5 is not None and len(det_kpss_5) > 0:
                            kps_arr = _kps5_within_frame(
                                det_kpss_5[0], frame_w, frame_h
                            )
                            if kps_arr is not None and isinstance(emb_store, dict):
                                emb_store["kps_5"] = kps_arr

                if kps_arr is not None:
                    tform = faceutil.estimate_face_similarity(kps_arr, FFHQ_KPS)
                    if (
                        tform is not None
                        and np.isfinite(float(tform.scale))
                        and float(tform.scale) > 0.0
                    ):
                        frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
                        scale = float(tform.scale)
                        if scale < 0.49:
                            # cv2.warpAffine maps INTER_AREA to INTER_LINEAR internally;
                            # pre-downscale with true INTER_AREA for crisp anti-aliasing.
                            ds = min(0.75, scale * 1.25)
                            new_w = max(64, int(round(frame_w * ds)))
                            new_h = max(64, int(round(frame_h * ds)))
                            if new_w < frame_w and new_h < frame_h:
                                frame_rgb = cv2.resize(
                                    frame_rgb,
                                    (new_w, new_h),
                                    interpolation=cv2.INTER_AREA,
                                )
                                sx = new_w / float(frame_w)
                                sy = new_h / float(frame_h)
                                kps_ds = np.empty_like(kps_arr)
                                kps_ds[:, 0] = (kps_arr[:, 0] + 0.5) * sx - 0.5
                                kps_ds[:, 1] = (kps_arr[:, 1] + 0.5) * sy - 0.5
                                tform_ds = faceutil.estimate_face_similarity(
                                    kps_ds, FFHQ_KPS
                                )
                                if tform_ds is not None:
                                    tform = tform_ds
                            interp = cv2.INTER_CUBIC
                        elif scale < 1.0:
                            interp = cv2.INTER_LINEAR
                        else:
                            interp = cv2.INTER_CUBIC
                        m_mat = np.asarray(tform.params[0:2], dtype=np.float32)
                        warped_rgb = cv2.warpAffine(
                            frame_rgb,
                            m_mat,
                            (512, 512),
                            flags=interp,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        return Image.fromarray(warped_rgb)
        except Exception as exc:
            print(
                f"[WARN] Full-res FFHQ crop failed for '{media_path}', falling back to cropped_face: {exc}"
            )

    cropped_face_np = getattr(input_face_button, "cropped_face", None)
    if cropped_face_np is None or getattr(cropped_face_np, "size", 0) == 0:
        raise ValueError(
            "Input face has neither a readable source image nor cropped_face"
        )

    crop_rgb = np.ascontiguousarray(cropped_face_np[..., ::-1])
    h, w = int(crop_rgb.shape[0]), int(crop_rgb.shape[1])
    is_ffhq_crop = getattr(input_face_button, "_crop_is_ffhq_aligned", None)
    if is_ffhq_crop is None:
        is_ffhq_crop = _infer_crop_is_ffhq_aligned(emb_store)

    if is_ffhq_crop:
        pil_img = Image.fromarray(crop_rgb)
        if pil_img.size != (512, 512):
            pil_img = pil_img.resize((512, 512), Image.Resampling.LANCZOS)
        return pil_img

    src_kps = faceutil.arcface_src[0].copy() * np.array(
        [w / 112.0, h / 112.0], dtype=np.float32
    )
    tform_fb = faceutil.estimate_face_similarity(src_kps, FFHQ_KPS)
    if tform_fb is not None:
        m_fb = np.asarray(tform_fb.params[0:2], dtype=np.float32)
        warped_fb = cv2.warpAffine(
            crop_rgb,
            m_fb,
            (512, 512),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return Image.fromarray(warped_fb)

    pil_img = Image.fromarray(crop_rgb)
    if pil_img.size != (512, 512):
        pil_img = pil_img.resize((512, 512), Image.Resampling.LANCZOS)
    return pil_img


class TargetFaceCardButton(CardButton):
    _kv_bg_active_lock = threading.Lock()
    _kv_bg_active_count: int = 0
    _kv_bg_pending_unload: bool = False
    # Set only while the Face Set dialog previews a merge method on this face.
    preview_merge_method: str | None = None

    def __init__(
        self,
        media_path,
        cropped_face,
        embedding_store: dict[str, np.ndarray],
        face_id: str,
        *args,
        source_roi: np.ndarray | None = None,
        source_kps_5: np.ndarray | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # if self.main_window.target_faces:
        #     self.face_id = max([target_face.face_id for target_face in self.main_window.target_faces]) + 1
        # else:
        #     self.face_id = 0
        self.face_id = face_id
        self.display_name: str = ""
        self.media_path = media_path
        self.cropped_face = cropped_face
        # Optional loose unaligned BGR ROI + local 5-pt landmarks for lossless lazy embedding extraction
        self._source_roi: np.ndarray | None = source_roi
        self._source_kps_5: np.ndarray | None = source_kps_5

        self.embedding_store = (
            embedding_store  # Key: embedding_swap_model, Value: embedding
        )
        # Latch the alignment of cropped_face once at construction before lazy
        # embeddings for other models are added to embedding_store.
        self._crop_is_ffhq_aligned: bool = _infer_crop_is_ffhq_aligned(
            self.embedding_store
        )

        self.assigned_input_faces: dict[
            str, dict[str, np.ndarray]
        ] = {}  # Inside Dict (key - input face_id): {Key: embedding_swap_model, Value: InputFaceCardButton.embedding_store}
        self.assigned_merged_embeddings: dict[
            str, dict[str, np.ndarray]
        ] = {}  # Key: embedding_swap_model, Value: EmbeddingCardButton.embedding_store
        self.assigned_input_embedding: dict[
            str, np.ndarray
        ] = {}  # Key: embedding_swap_model, Value: np.ndarray
        self.assigned_kv_map: dict | None = None
        self._assigned_kv_average_mode: bool | None = None
        self._assigned_kv_merge_sig: tuple[bool, bool, int] | None = None
        self._kv_state: tuple[dict | None, bool | None] | None = None

        # Face re-aging: aged versions of embedding/KV map (populated by Apply button)
        self.aged_input_embedding: dict[str, np.ndarray] = {}
        self.aged_kv_map: dict | None = None

        # Auto-mouth expression: per-face EMA state
        from app.processors.iris_color import IrisTemporalState
        from app.processors.mouth_openness import MouthOpennessState

        self.mouth_openness_state: MouthOpennessState = MouthOpennessState()
        self.iris_color_state: IrisTemporalState = IrisTemporalState()

        self.setCheckable(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)

        self.display_label = QtWidgets.QLabel("", self)
        self.display_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignBottom)
        title_font = self.display_label.font()
        title_font.setPointSize(9)
        title_font.setBold(True)
        self.display_label.setFont(title_font)
        self.display_label.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        layout.addStretch(1)
        layout.addWidget(self.display_label)
        self.clicked.connect(self.load_target_face)

        # Set the context menu policy to trigger the custom context menu on right-click
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        # Connect the custom context menu request signal to the custom slot
        self.customContextMenuRequested.connect(self.on_context_menu)

        # Create parameter dict for the target
        if not self.main_window.parameters.get(self.face_id):
            common_widget_actions.create_parameter_dict_for_face_id(
                self.main_window, self.face_id
            )

    def set_embedding(self, embedding_swap_model: str, embedding: np.ndarray):
        self.embedding_store[embedding_swap_model] = embedding

    def get_embedding(self, embedding_swap_model: str) -> np.ndarray:
        """
        Retrieves the embedding for the specified model.
        If the embedding for the requested model is not already stored,
        it calculates, stores, and returns it on the fly.
        """
        # Check if the embedding for the requested model is already in the store
        stored_embedding = self.embedding_store.get(embedding_swap_model)
        if stored_embedding is not None and stored_embedding.size > 0:
            return stored_embedding
        else:
            # Embedding not found or empty, calculate it now
            print(
                f"[INFO] TargetFaceCardButton {self.face_id}: Calculating missing embedding for model '{embedding_swap_model}'..."
            )
            if self.cropped_face is None or self.cropped_face.size == 0:
                print(
                    f"[ERROR] TargetFaceCardButton {self.face_id}: Cannot calculate embedding, cropped_face is missing or empty."
                )
                return np.array([])  # Return empty array on error

            try:
                similarity_type = "Auto"
                src_roi = getattr(self, "_source_roi", None)
                src_kps = getattr(self, "_source_kps_5", None)

                # Path 1: Loose unaligned ROI + local 5-pt landmarks captured at Find Faces time
                # (zero double-warp degradation across all recognition models including CSCS).
                if (
                    src_roi is not None
                    and getattr(src_roi, "size", 0) > 0
                    and src_kps is not None
                    and len(src_kps) == 5
                ):
                    roi_rgb_np = np.ascontiguousarray(src_roi[..., ::-1])
                    roi_chw = (
                        torch.from_numpy(roi_rgb_np)
                        .to(self.main_window.models_processor.device)
                        .permute(2, 0, 1)
                    )
                    new_embedding, _ = (
                        self.main_window.function_worker.run_recognize_direct(
                            roi_chw,
                            src_kps,
                            similarity_type,
                            embedding_swap_model,
                        )
                    )
                else:
                    # Path 2: Fallback for saved workspaces / legacy cards without loose ROI.
                    # Prepare the cropped face image (BGR uint8 -> RGB CHW tensor).
                    face_img_rgb_np = self.cropped_face[..., ::-1]
                    face_img_rgb_tensor = torch.from_numpy(
                        np.ascontiguousarray(face_img_rgb_np)
                    ).to(self.main_window.models_processor.device)
                    face_img_rgb_tensor_chw = face_img_rgb_tensor.permute(2, 0, 1)

                    h, w = self.cropped_face.shape[:2]
                    # CSCSArcFace produces 112x112 crops in FFHQ alignment (zoomed further
                    # out than arcface112). Use the latched alignment flag so adding other
                    # models into embedding_store never flips an FFHQ crop to skip_align=True.
                    _is_ffhq_crop = getattr(self, "_crop_is_ffhq_aligned", None)
                    if _is_ffhq_crop is None:
                        _is_ffhq_crop = _infer_crop_is_ffhq_aligned(
                            self.embedding_store
                        )
                        self._crop_is_ffhq_aligned = _is_ffhq_crop
                    # Inswapper128ArcFace / SimSwapArcFace / GhostArcFace all share the exact
                    # same 112x112 ArcFace alignment — feed directly without double-warping.
                    if (
                        embedding_swap_model != "CSCSArcFace"
                        and (h, w) == (112, 112)
                        and not _is_ffhq_crop
                    ):
                        new_embedding, _ = (
                            self.main_window.function_worker.run_recognize_direct(
                                face_img_rgb_tensor_chw,
                                None,
                                similarity_type,
                                embedding_swap_model,
                                skip_align=True,
                            )
                        )
                    else:
                        # For CSCS (FFHQ alignment) or non-112 crops, detect 5-pt landmarks
                        # on a 25% replicate-padded crop (so RetinaFace/SCRFD anchors handle
                        # tight 112px/512px crops reliably at both 512px and 640px), falling
                        # back to canonical coordinates matching the stored crop's alignment.
                        crop_kps_5 = None
                        try:
                            control = getattr(self.main_window, "control", None)
                            detect_mode = (
                                misc_helpers.resolve_kps5_detector_mode(control)
                                or "RetinaFace"
                            )
                            detector_input_size = (
                                misc_helpers.resolve_detector_input_size(
                                    control, detect_mode
                                )
                            )
                            _, det_kpss_5, _ = (
                                self.main_window.function_worker.run_detect(
                                    face_img_rgb_tensor_chw,
                                    detect_mode=detect_mode,
                                    max_num=1,
                                    score=0.3,
                                    input_size=detector_input_size,
                                    use_landmark_detection=False,
                                    bypass_bytetrack=True,
                                    pad_frac=0.25,
                                )
                            )
                            if det_kpss_5 is not None and len(det_kpss_5) > 0:
                                crop_kps_5 = det_kpss_5[0]
                        except Exception:
                            crop_kps_5 = None

                        if crop_kps_5 is None:
                            if _is_ffhq_crop:
                                from app.processors.models_data import FFHQ_KPS

                                crop_kps_5 = FFHQ_KPS.copy() * np.array(
                                    [w / 512.0, h / 512.0], dtype=np.float32
                                )
                            else:
                                from app.processors.utils import faceutil

                                crop_kps_5 = faceutil.arcface_src[0].copy() * np.array(
                                    [w / 112.0, h / 112.0], dtype=np.float32
                                )

                        new_embedding, _ = (
                            self.main_window.function_worker.run_recognize_direct(
                                face_img_rgb_tensor_chw,
                                crop_kps_5,
                                similarity_type,
                                embedding_swap_model,
                            )
                        )

                if new_embedding is not None and new_embedding.size > 0:
                    # Store the newly calculated embedding
                    self.embedding_store[embedding_swap_model] = new_embedding
                    print(
                        f"[INFO] TargetFaceCardButton {self.face_id}: Stored new embedding for '{embedding_swap_model}'."
                    )
                    return new_embedding
                else:
                    print(
                        f"[ERROR] TargetFaceCardButton {self.face_id}: Failed to calculate embedding for '{embedding_swap_model}'."
                    )
                    # Store an empty array to prevent repeated calculation attempts within the same run
                    self.embedding_store[embedding_swap_model] = np.array([])
                    return np.array([])

            except Exception as e:
                print(
                    f"[ERROR] TargetFaceCardButton {self.face_id}: Exception during on-the-fly embedding calculation for '{embedding_swap_model}': {e}"
                )
                traceback.print_exc()
                # Store an empty array to prevent repeated calculation attempts
                self.embedding_store[embedding_swap_model] = np.array([])
                return np.array([])

    def load_target_face(self):
        main_window = self.main_window
        main_window.cur_selected_target_face_button = self
        self.setChecked(True)
        for _, target_face_button in main_window.target_faces.items():
            # Uncheck all other target faces
            if target_face_button != self:
                target_face_button.setChecked(False)

        # Check if KeepInput toggle, or Autoswap or Batch
        if (
            main_window.control.get("KeepInputToggle", False)
            or getattr(main_window, "is_batch_processing", False)
            or main_window.control.get("AutoSwapToggle", False)
        ):
            # KeepInputToggle/Batch/AutoSwap are ON
            # 1. Update assigned faces to correspond on global selection
            self.assigned_input_faces.clear()
            self.assigned_merged_embeddings.clear()

            for input_face_id, input_face_button in main_window.input_faces.items():
                if input_face_button.isChecked():
                    self.assigned_input_faces[input_face_id] = (
                        input_face_button.embedding_store
                    )

            for (
                embedding_id,
                embed_button,
            ) in list_view_actions.get_all_merged_embeddings(main_window).items():
                if embed_button.isChecked():
                    self.assigned_merged_embeddings[embedding_id] = (
                        embed_button.embedding_store
                    )

            # 2. Recalculate assigned embedding (Inputs might have changed)
            self.calculate_assigned_input_embedding()

        else:
            # KeepInputToggle/Batch/AutoSwap are OFF (Default run)
            # 1. Uncheck all inputs/embeddings
            card_actions.uncheck_all_input_faces(main_window)
            card_actions.uncheck_all_merged_embeddings(main_window)

            # 2. Check only inputs/embeddings assigned fpr this face
            for input_face_id in self.assigned_input_faces.keys():
                if main_window.input_faces.get(input_face_id):
                    main_window.input_faces[input_face_id].setChecked(True)
            for embedding_id in self.assigned_merged_embeddings.keys():
                if list_view_actions.get_all_merged_embeddings(main_window).get(
                    embedding_id
                ):
                    list_view_actions.get_all_merged_embeddings(main_window)[
                        embedding_id
                    ].setChecked(True)

        main_window.selected_target_face_id = self.face_id
        main_window.current_kv_tensors_map = self.assigned_kv_map
        video_control_actions.refresh_issue_frames_for_selected_face(main_window)
        video_control_actions.update_scan_review_button_states(main_window)

        common_widget_actions.set_widgets_values_using_face_id_parameters(
            main_window=main_window, face_id=self.face_id
        )

        main_window.current_widget_parameters = main_window.parameters[
            self.face_id
        ].copy()

        if hasattr(main_window, "refresh_iris_source_preview"):
            main_window.refresh_iris_source_preview()
        face_set_actions.sync_active_face_set(main_window)

    def calculate_assigned_input_embedding(
        self,
        control_override: dict[str, Any] | None = None,
        *,
        allow_async_kv: bool = True,
    ) -> None:
        """
        Gathers and processes selected embeddings and K/V Maps dynamically based on UI state.
        Defers tensor concatenation/averaging to execution time to respect real-time UI toggles.
        """
        control = (
            control_override.copy()
            if isinstance(control_override, dict)
            else self.main_window.control.copy()
        )

        # Lazily ensure any active swapper's ArcFace model is computed on assigned
        # InputFaceCardButtons so switching swappers (SimSwap / GhostFace / CSCS)
        # never silently yields s_e = None.
        required_models: set[str] = set()
        try:
            from app.processors.models_data import arcface_mapping_model_dict

            face_id = getattr(self, "face_id", None)
            face_params = (
                getattr(self.main_window, "parameters", {}).get(face_id, {})
                if face_id is not None
                else {}
            )
            primary_swapper = face_params.get("SwapModelSelection")
            if primary_swapper in arcface_mapping_model_dict:
                required_models.add(arcface_mapping_model_dict[primary_swapper])
            if face_params.get("SecondarySwapperEnableToggle", False):
                sec_swapper = face_params.get("SecondarySwapModelSelection")
                if sec_swapper in arcface_mapping_model_dict:
                    required_models.add(arcface_mapping_model_dict[sec_swapper])
            rec_sel = control.get("RecognitionModelSelection")
            if isinstance(rec_sel, str) and rec_sel:
                required_models.add(rec_sel)
        except Exception as exc:
            print(
                f"[WARN] Failed to resolve required embedding models for face {getattr(self, 'face_id', None)}: {exc}"
            )

        input_faces_map = getattr(self.main_window, "input_faces", None) or {}
        if required_models and input_faces_map:
            for input_face_id, embedding_store in self.assigned_input_faces.items():
                if not isinstance(embedding_store, dict):
                    continue
                input_btn = input_faces_map.get(input_face_id)
                if input_btn is None or not hasattr(input_btn, "ensure_embedding"):
                    continue
                for req_model in required_models:
                    existing = embedding_store.get(req_model)
                    if existing is None or getattr(existing, "size", 0) == 0:
                        emb = input_btn.ensure_embedding(req_model)
                        if emb is not None and getattr(emb, "size", 0) > 0:
                            embedding_store[req_model] = emb

        all_input_embeddings: list[dict[str, np.ndarray]] = []
        all_embedding_swap_models: set[str] = set()

        # Itera su `assigned_input_faces` e raccogli gli embedding e i modelli
        for _, embedding_store in self.assigned_input_faces.items():
            if embedding_store:  # Verifica se l'embedding_store non è vuoto
                all_embedding_swap_models.update(embedding_store.keys())
                all_input_embeddings.append(embedding_store)  # Aggiungi l'intero store

        # Itera su `assigned_merged_embeddings` e raccogli gli embedding e i modelli
        for _, embedding_store in self.assigned_merged_embeddings.items():
            if embedding_store:  # Verifica se l'embedding_store non è vuoto
                all_embedding_swap_models.update(embedding_store.keys())
                all_input_embeddings.append(embedding_store)  # Aggiungi l'intero store

        # Build embedding dictionary locally and assign atomically so concurrent
        # worker threads never observe a half-populated or cleared dict.
        new_assigned_input_embedding: dict[str, np.ndarray] = {}
        if len(all_input_embeddings) > 0:
            # A Face Set keeps the merge method it was saved with; any other
            # selection follows the global setting.
            face_set = face_sets.active_face_set(self.main_window, self)
            merge_method = getattr(self, "preview_merge_method", None) or (
                face_set.merge_method
                if face_set is not None
                else control.get("EmbMergeMethodSelection", "Mean")
            )
            for model in all_embedding_swap_models:
                # Gather all embeddings for the current swap model
                embeddings_to_merge = [
                    store[model] for store in all_input_embeddings if model in store
                ]
                if not embeddings_to_merge:
                    continue

                # Isolate spatial keypoints to prevent L2 normalization (which destroys pixel coordinates)
                if model == "kps_5":
                    new_assigned_input_embedding[model] = np.mean(
                        embeddings_to_merge, axis=0
                    )
                    continue

                if model == "CSCSArcFace":
                    new_assigned_input_embedding[model] = misc_helpers.merge_embeddings(
                        embeddings_to_merge,
                        merge_type=merge_method,
                        preserve_norm=True,
                    )
                else:
                    new_assigned_input_embedding[model] = misc_helpers.merge_embeddings(
                        embeddings_to_merge, merge_type=merge_method
                    )

        self.assigned_input_embedding = new_assigned_input_embedding

        # --- New KV Map Logic ---
        main_window = self.main_window
        denoiser_on = (
            control.get("DenoiserUNetEnableBeforeRestorersToggle", False)
            or control.get("DenoiserAfterFirstRestorerToggle", False)
            or control.get("DenoiserAfterRestorersToggle", False)
        )

        # 1. READ K/V MERGE CONTROLS
        average_kv_maps = bool(control.get("AverageKVToggle", False))
        kv_token_merge_enabled = bool(control.get("KVTokenMergeToggle", True))
        kv_token_merge_max_sources = max(
            1, int(control.get("KVTokenMergeMaxSourcesSlider", 4))
        )
        kv_merge_sig = (
            average_kv_maps,
            kv_token_merge_enabled,
            kv_token_merge_max_sources,
        )

        # Build the K/V map completely locally and publish atomically at the end so
        # sibling worker threads never see assigned_kv_map=None mid-recalculation.
        new_kv_map: dict[str, dict[str, Any]] | None = None
        self.kv_data_color_transferred = False

        app_inst = QtCore.QCoreApplication.instance()
        on_gui_thread = (
            app_inst is not None and QtCore.QThread.currentThread() == app_inst.thread()
        )
        if on_gui_thread:
            self._kv_bg_gen = getattr(self, "_kv_bg_gen", 0) + 1
            face_set_actions.sync_active_face_set(main_window)

        if denoiser_on and (
            self.assigned_input_faces or self.assigned_merged_embeddings
        ):
            all_kv_maps = []

            # 1. Embeddings priority
            for embedding_id in self.assigned_merged_embeddings.keys():
                embed_button = list_view_actions.get_all_merged_embeddings(
                    main_window
                ).get(embedding_id)
                if not embed_button:
                    continue

                # NEW LOGIC: Use `.extend()` to inject the unbaked list of raw tensors
                if hasattr(embed_button, "kv_map_list") and embed_button.kv_map_list:
                    all_kv_maps.extend(embed_button.kv_map_list)

                # BACKWARD COMPATIBILITY: Support old saved embeddings that have a baked map
                elif (
                    hasattr(embed_button, "kv_map")
                    and embed_button.kv_map is not None
                    and len(embed_button.kv_map) > 0
                ):
                    all_kv_maps.append(embed_button.kv_map)

            # 2. Fallback to Input Faces
            if len(all_kv_maps) == 0:
                assigned_btns = [
                    btn
                    for input_face_id in self.assigned_input_faces.keys()
                    if (btn := main_window.input_faces.get(input_face_id)) is not None
                ]
                missing_btns = [
                    btn for btn in assigned_btns if _needs_input_kv_extraction(btn)
                ]
                fw_obj = getattr(main_window, "function_worker", None)

                if (
                    allow_async_kv
                    and on_gui_thread
                    and missing_btns
                    and fw_obj is not None
                ):
                    # Offload disk decode, detector inference, and KV extraction to a
                    # daemon thread so the Qt GUI event loop is never blocked.
                    gen = getattr(self, "_kv_bg_gen", 0)
                    was_qt_valid = isinstance(self, QtCore.QObject) and isValid(self)
                    control_override_snap = (
                        control_override.copy()
                        if isinstance(control_override, dict)
                        else None
                    )
                    btns_snap = list(missing_btns)

                    self._kv_absent_sig = None
                    self._assigned_kv_average_mode = None
                    self._assigned_kv_merge_sig = None
                    self.assigned_kv_map = None
                    self._kv_state = (None, None)
                    if getattr(main_window, "selected_target_face_id", None) == getattr(
                        self, "face_id", None
                    ):
                        main_window.current_kv_tensors_map = None

                    if (
                        control_override is None
                        and hasattr(self.main_window, "video_processor")
                        and self.main_window.video_processor
                    ):
                        self.main_window.video_processor.ui_state_is_dirty = True

                    if (
                        control_override is None
                        and self
                        is getattr(main_window, "cur_selected_target_face_button", None)
                        and not getattr(main_window, "_batch_update_in_progress", False)
                        and hasattr(main_window, "refresh_iris_source_preview")
                    ):
                        main_window.refresh_iris_source_preview()

                    def _bg_extract_and_publish() -> None:
                        extracted_any = False
                        extracted_by_hash: dict[
                            str, list[tuple[np.ndarray | None, dict]]
                        ] = {}
                        kv_lock = getattr(fw_obj, "denoiser_kv_extraction_lock", None)
                        try:
                            if getattr(self, "_kv_bg_gen", 0) == gen and not getattr(
                                main_window, "_closing", False
                            ):
                                try:
                                    reuse_cached_kv_for_input_faces(
                                        main_window, btns_snap
                                    )
                                except Exception as e:
                                    print(f"[WARN] Skipped K/V reuse lookup: {e}")
                            for btn in btns_snap:
                                if getattr(self, "_kv_bg_gen", 0) != gen or getattr(
                                    main_window, "_closing", False
                                ):
                                    break
                                if not _needs_input_kv_extraction(btn):
                                    continue
                                btn_kps = _snapshot_input_face_kps5(btn)
                                btn_size, btn_hash = _stat_and_hash_for_extraction(btn)
                                matched_kv = _find_extracted_kv_by_hash(
                                    extracted_by_hash, btn_hash, btn_kps
                                )
                                if matched_kv is not None:
                                    _publish_input_face_kv(
                                        btn,
                                        matched_kv,
                                        extracted_size=btn_size,
                                        extracted_sha256=btn_hash,
                                    )
                                    continue
                                print(
                                    f"[INFO] Generating K/V map for input face: {getattr(btn, 'media_path', '')}"
                                )
                                try:
                                    # Prepare 512x512 FFHQ crop OUTSIDE denoiser_kv_extraction_lock
                                    pil_img = prepare_input_face_pil_512_ffhq(
                                        btn, main_window
                                    )
                                    if getattr(self, "_kv_bg_gen", 0) != gen or getattr(
                                        main_window, "_closing", False
                                    ):
                                        break
                                    if kv_lock is not None:
                                        with kv_lock:
                                            if not _needs_input_kv_extraction(btn):
                                                continue
                                            kv_map = fw_obj.get_kv_map_for_face(
                                                pil_img, unload_after=False
                                            )
                                            if kv_map:
                                                _publish_input_face_kv(
                                                    btn,
                                                    kv_map,
                                                    extracted_size=btn_size,
                                                    extracted_sha256=btn_hash,
                                                )
                                                if btn_hash:
                                                    extracted_kps = (
                                                        _snapshot_input_face_kps5(btn)
                                                        if btn_kps is None
                                                        else btn_kps
                                                    )
                                                    extracted_by_hash.setdefault(
                                                        btn_hash, []
                                                    ).append((extracted_kps, kv_map))
                                                extracted_any = True
                                                print(
                                                    "[INFO] Generated and cached K/V map."
                                                )
                                            else:
                                                _publish_input_face_kv(btn, {})
                                    else:
                                        kv_map = fw_obj.get_kv_map_for_face(
                                            pil_img, unload_after=False
                                        )
                                        if kv_map:
                                            _publish_input_face_kv(
                                                btn,
                                                kv_map,
                                                extracted_size=btn_size,
                                                extracted_sha256=btn_hash,
                                            )
                                            if btn_hash:
                                                extracted_kps = (
                                                    _snapshot_input_face_kps5(btn)
                                                    if btn_kps is None
                                                    else btn_kps
                                                )
                                                extracted_by_hash.setdefault(
                                                    btn_hash, []
                                                ).append((extracted_kps, kv_map))
                                            extracted_any = True
                                        else:
                                            _publish_input_face_kv(btn, {})
                                except Exception as e:
                                    print(f"[ERROR] Error generating K/V map: {e}")
                                    traceback.print_exc()
                                    _publish_input_face_kv(btn, {})
                        finally:
                            should_unload = False
                            with TargetFaceCardButton._kv_bg_active_lock:
                                if extracted_any:
                                    TargetFaceCardButton._kv_bg_pending_unload = True
                                TargetFaceCardButton._kv_bg_active_count = max(
                                    0, TargetFaceCardButton._kv_bg_active_count - 1
                                )
                                if (
                                    TargetFaceCardButton._kv_bg_active_count == 0
                                    and TargetFaceCardButton._kv_bg_pending_unload
                                ):
                                    TargetFaceCardButton._kv_bg_pending_unload = False
                                    should_unload = True
                            if should_unload:
                                try:
                                    fw_obj.unload_denoiser_kv_extractor()
                                except Exception:
                                    pass

                        if getattr(self, "_kv_bg_gen", 0) != gen or getattr(
                            main_window, "_closing", False
                        ):
                            return

                        def _finalize_on_gui() -> None:
                            if was_qt_valid and not isValid(self):
                                return
                            if getattr(self, "_kv_bg_gen", 0) != gen:
                                return
                            if getattr(main_window, "_closing", False):
                                return
                            try:
                                self.calculate_assigned_input_embedding(
                                    control_override=control_override_snap,
                                    allow_async_kv=False,
                                )
                            except Exception as e:
                                print(
                                    f"[ERROR] Failed publishing background K/V map: {e}"
                                )
                                return
                            common_widget_actions.refresh_frame(main_window)

                        live_app = QtCore.QCoreApplication.instance()
                        if live_app is not None:
                            # Pass QApplication context so Qt posts to the GUI thread's
                            # event loop (2-arg QTimer.singleShot is a silent no-op from
                            # a plain Python threading.Thread).
                            QtCore.QTimer.singleShot(0, live_app, _finalize_on_gui)

                    with TargetFaceCardButton._kv_bg_active_lock:
                        TargetFaceCardButton._kv_bg_active_count += 1
                    bg_thread = threading.Thread(
                        target=_bg_extract_and_publish,
                        name=f"kv-extract-{getattr(self, 'face_id', 'face')}",
                        daemon=True,
                    )
                    try:
                        bg_thread.start()
                    except Exception:
                        with TargetFaceCardButton._kv_bg_active_lock:
                            TargetFaceCardButton._kv_bg_active_count = max(
                                0, TargetFaceCardButton._kv_bg_active_count - 1
                            )
                        raise
                    return

                if missing_btns:
                    try:
                        reuse_cached_kv_for_input_faces(main_window, missing_btns)
                    except Exception as e:
                        print(f"[WARN] Skipped K/V reuse lookup: {e}")

                extracted_new_kv = False
                extracted_by_hash_sync: dict[
                    str, list[tuple[np.ndarray | None, dict]]
                ] = {}
                for input_face_button in assigned_btns:
                    if _has_valid_cached_input_kv(input_face_button):
                        all_kv_maps.append(input_face_button.kv_map)
                        continue
                    if not _needs_input_kv_extraction(input_face_button):
                        continue
                    btn_kps = _snapshot_input_face_kps5(input_face_button)
                    btn_size, btn_hash = _stat_and_hash_for_extraction(
                        input_face_button
                    )
                    matched_kv = _find_extracted_kv_by_hash(
                        extracted_by_hash_sync, btn_hash, btn_kps
                    )
                    if matched_kv is not None:
                        _publish_input_face_kv(
                            input_face_button,
                            matched_kv,
                            extracted_size=btn_size,
                            extracted_sha256=btn_hash,
                        )
                        all_kv_maps.append(matched_kv)
                        continue

                    print(
                        f"[INFO] Generating K/V map for input face: {input_face_button.media_path}"
                    )
                    try:
                        # Prepare 512x512 FFHQ crop OUTSIDE denoiser_kv_extraction_lock
                        pil_img = prepare_input_face_pil_512_ffhq(
                            input_face_button, main_window
                        )
                        with main_window.function_worker.denoiser_kv_extraction_lock:
                            if _has_valid_cached_input_kv(input_face_button):
                                all_kv_maps.append(input_face_button.kv_map)
                            else:
                                # Batch processing: Keep the extractor loaded for the duration of the loop
                                kv_map = (
                                    main_window.function_worker.get_kv_map_for_face(
                                        pil_img,
                                        unload_after=False,
                                    )
                                )

                                if kv_map:
                                    _publish_input_face_kv(
                                        input_face_button,
                                        kv_map,
                                        extracted_size=btn_size,
                                        extracted_sha256=btn_hash,
                                    )
                                    if btn_hash:
                                        extracted_kps = (
                                            _snapshot_input_face_kps5(input_face_button)
                                            if btn_kps is None
                                            else btn_kps
                                        )
                                        extracted_by_hash_sync.setdefault(
                                            btn_hash, []
                                        ).append((extracted_kps, kv_map))
                                    all_kv_maps.append(kv_map)
                                    extracted_new_kv = True
                                    print("[INFO] Generated and cached K/V map.")
                                else:
                                    _publish_input_face_kv(input_face_button, {})
                    except Exception as e:
                        print(f"[ERROR] Error generating K/V map: {e}")
                        traceback.print_exc()
                        _publish_input_face_kv(input_face_button, {})

                # Cleanup: Unload the extractor once the batch is fully processed
                if extracted_new_kv:
                    main_window.function_worker.unload_denoiser_kv_extractor()

            # 3. Merge all collected KV Maps and strictly enforce VRAM localization
            if all_kv_maps:
                import torch

                from app.processors.utils.kv_token_merge import build_merged_kv_map

                target_device = main_window.models_processor.device

                if len(all_kv_maps) > 1:
                    if average_kv_maps:
                        print(
                            f"[INFO] Averaging K/V maps across {len(all_kv_maps)} prioritized sources..."
                        )
                    elif (
                        kv_token_merge_enabled
                        and len(all_kv_maps) > kv_token_merge_max_sources
                    ):
                        print(
                            f"[INFO] Concatenating K/V maps across {len(all_kv_maps)} prioritized sources "
                            f"(High-Res 32x32 Token Merge budget: {kv_token_merge_max_sources})..."
                        )
                    else:
                        print(
                            f"[INFO] Concatenating K/V maps across {len(all_kv_maps)} prioritized sources..."
                        )

                new_kv_map = build_merged_kv_map(
                    all_kv_maps,
                    target_device,
                    average_kv_maps=average_kv_maps,
                    token_merge_enabled=kv_token_merge_enabled,
                    token_merge_max_sources=kv_token_merge_max_sources,
                )

        if (
            new_kv_map is not None
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            try:
                _dev = torch.device(target_device)
                if _dev.type == "cuda":
                    torch.cuda.current_stream(_dev).synchronize()
            except Exception:
                pass

        new_kv_avg_mode = bool(average_kv_maps) if new_kv_map is not None else None
        new_kv_sig = kv_merge_sig if new_kv_map is not None else None
        self._kv_absent_sig = None
        self._assigned_kv_average_mode = new_kv_avg_mode
        self._assigned_kv_merge_sig = new_kv_sig
        # Publish assigned_kv_map BEFORE _kv_state so concurrent workers observing
        # _kv_state immediately see the finished map rather than stale None.
        self.assigned_kv_map = new_kv_map
        self._kv_state = (new_kv_map, new_kv_avg_mode)

        if getattr(main_window, "selected_target_face_id", None) == getattr(
            self, "face_id", None
        ):
            main_window.current_kv_tensors_map = new_kv_map

        # Dirty Flag (only for UI-initiated updates, not lazy worker promotion)
        if (
            control_override is None
            and hasattr(self.main_window, "video_processor")
            and self.main_window.video_processor
        ):
            self.main_window.video_processor.ui_state_is_dirty = True

        if (
            control_override is None
            and self is getattr(main_window, "cur_selected_target_face_button", None)
            and not getattr(main_window, "_batch_update_in_progress", False)
            and hasattr(main_window, "refresh_iris_source_preview")
        ):
            main_window.refresh_iris_source_preview()

    def create_context_menu(self):
        # create context menu
        from app.ui.widgets.actions import list_view_actions

        self.popMenu = QtWidgets.QMenu(self)
        self.face_header_action = QtGui.QAction(self.get_display_label(), self)
        header_font = self.popMenu.font()
        header_font.setBold(True)
        self.face_header_action.setFont(header_font)
        self.face_header_action.setEnabled(False)
        self.popMenu.addAction(self.face_header_action)
        self.popMenu.addSeparator()
        self.parameters_copy_action = QtGui.QAction("Copy Parameters", self)
        self.parameters_copy_action.triggered.connect(self.copy_parameters)
        self.parameters_paste_action = QtGui.QAction("Paste Parameters", self)
        self.parameters_paste_action.triggered.connect(self.paste_and_apply_parameters)
        self.save_parameters_action = QtGui.QAction(
            "Save Parameters and Settings", self
        )
        self.save_parameters_action.triggered.connect(
            partial(
                save_load_actions.save_current_parameters_and_control,
                self.main_window,
                self.face_id,
            )
        )
        self.load_parameters_action = QtGui.QAction("Load Parameters Only", self)
        self.load_parameters_action.triggered.connect(
            partial(
                save_load_actions.load_parameters_and_settings,
                self.main_window,
                self.face_id,
            )
        )
        self.load_parameters_and_settings_action = QtGui.QAction(
            "Load Parameters and Settings", self
        )
        self.load_parameters_and_settings_action.triggered.connect(
            partial(
                save_load_actions.load_parameters_and_settings,
                self.main_window,
                self.face_id,
                True,
            )
        )
        current_face_size = getattr(
            self.main_window, "face_thumbnail_button_size", None
        )
        self.thumbnail_size_action_group = QtGui.QActionGroup(self.popMenu)
        self.thumbnail_size_action_group.setExclusive(True)

        self.small_thumbnails_action = QtGui.QAction("Small Thumbnails", self)
        self.small_thumbnails_action.setCheckable(True)
        self.small_thumbnails_action.setChecked(current_face_size == (70, 70))
        self.thumbnail_size_action_group.addAction(self.small_thumbnails_action)
        self.small_thumbnails_action.triggered.connect(
            partial(
                list_view_actions.apply_face_thumbnail_size, self.main_window, (70, 70)
            )
        )
        self.large_thumbnails_action = QtGui.QAction("Large Thumbnails", self)
        self.large_thumbnails_action.setCheckable(True)
        self.large_thumbnails_action.setChecked(current_face_size == (96, 96))
        self.thumbnail_size_action_group.addAction(self.large_thumbnails_action)
        self.large_thumbnails_action.triggered.connect(
            partial(
                list_view_actions.apply_face_thumbnail_size, self.main_window, (96, 96)
            )
        )
        self.remove_action = QtGui.QAction("Remove from List", self)
        self.remove_action.triggered.connect(self.remove_target_face_from_list)
        self.remove_others_action = QtGui.QAction("Remove Other Faces from List", self)
        self.remove_others_action.triggered.connect(
            lambda: self.remove_target_face_from_list(remove_others=True)
        )
        self.popMenu.addAction(self.parameters_copy_action)
        self.popMenu.addAction(self.parameters_paste_action)
        self.popMenu.addAction(self.save_parameters_action)
        self.popMenu.addAction(self.load_parameters_action)
        self.popMenu.addAction(self.load_parameters_and_settings_action)
        self.popMenu.addSeparator()
        self.popMenu.addAction(self.small_thumbnails_action)
        self.popMenu.addAction(self.large_thumbnails_action)
        self.popMenu.addSeparator()
        self.popMenu.addAction(self.remove_action)
        self.popMenu.addAction(self.remove_others_action)

    def on_context_menu(self, point):
        # show context menu
        self.create_context_menu()
        try:
            scan_active = video_control_actions.is_issue_scan_active(self.main_window)
            current_face_size = getattr(
                self.main_window, "face_thumbnail_button_size", None
            )
            self.face_header_action.setText(self.get_display_label())
            self.parameters_paste_action.setEnabled(not scan_active)
            self.load_parameters_action.setEnabled(not scan_active)
            self.load_parameters_and_settings_action.setEnabled(not scan_active)
            self.remove_action.setEnabled(not scan_active)
            self.remove_others_action.setEnabled(
                not scan_active and len(self.main_window.target_faces) > 1
            )
            self.small_thumbnails_action.setChecked(current_face_size == (70, 70))
            self.large_thumbnails_action.setChecked(current_face_size == (96, 96))
            self._exec_context_menu(point)
        finally:
            self._release_context_menu(
                "face_header_action",
                "parameters_copy_action",
                "parameters_paste_action",
                "save_parameters_action",
                "load_parameters_action",
                "load_parameters_and_settings_action",
                "thumbnail_size_action_group",
                "small_thumbnails_action",
                "large_thumbnails_action",
                "remove_action",
                "remove_others_action",
            )

    def remove_target_face_from_list(self, *, remove_others=False):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "remove a target face"
        ):
            return

        if remove_others:
            if main_window.target_faces.get(self.face_id) is not self:
                return
            faces_to_remove = [
                face for face in main_window.target_faces.values() if face is not self
            ]
            if not faces_to_remove:
                return
        else:
            faces_to_remove = [self]

        if main_window.video_processor.processing:
            # --- WEBCAM GUARD ---
            # Do not kill the live hardware sensor. Just flag the UI state as dirty
            # so the background threads adapt to the removed face seamlessly.
            if main_window.video_processor.file_type == "webcam":
                main_window.video_processor.ui_state_is_dirty = True
            else:
                main_window.video_processor.stop_processing()

        for face in faces_to_remove:
            face._remove_from_target_face_list()

        from app.ui.widgets.actions import list_view_actions

        list_view_actions.refresh_target_face_display_labels(main_window)
        if main_window.target_faces:
            face_to_select = (
                self if remove_others else next(iter(main_window.target_faces.values()))
            )
            face_to_select.click()
        else:
            common_widget_actions.set_widgets_values_using_face_id_parameters(
                main_window, face_id=None
            )
            main_window.selected_target_face_id = None
            main_window.cur_selected_target_face_button = None
            main_window.current_kv_tensors_map = None
            face_set_actions.sync_active_face_set(main_window)
            video_control_actions.refresh_issue_frames_for_selected_face(main_window)
        video_control_actions.update_scan_review_button_states(main_window)
        for face in faces_to_remove:
            video_control_actions.remove_face_parameters_and_control_from_markers(
                main_window, face.face_id, preserve_other_markers=remove_others
            )
        common_widget_actions.refresh_frame(main_window)
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def _remove_from_target_face_list(self):
        main_window = self.main_window
        row = self.get_item_position()
        if row is not None:
            main_window.targetFacesList.takeItem(row)

        # Remember this face so AutoSwap / seek will not re-add it
        # until the user presses Find Faces again.
        recognition_model = str(
            main_window.control.get("RecognitionModelSelection", "Inswapper128ArcFace")
        )
        try:
            emb = self.get_embedding(recognition_model)
            if emb is not None:
                removed = getattr(main_window, "_removed_target_face_embeddings", None)
                if removed is None:
                    removed = []
                    main_window._removed_target_face_embeddings = removed
                removed.append(emb.copy() if hasattr(emb, "copy") else emb)
        except Exception:
            pass

        main_window.target_faces.pop(self.face_id)
        # Pop parameters using the target's face_id
        main_window.parameters.pop(self.face_id)
        if hasattr(main_window, "issue_frames_by_face"):
            main_window.issue_frames_by_face.pop(str(self.face_id), None)
        # Clear dangling selection reference before switching or resetting
        if main_window.cur_selected_target_face_button is self:
            main_window.cur_selected_target_face_button = None
            main_window.current_kv_tensors_map = None

        # Explicitly release large data before Qt schedules widget destruction.
        # KV maps can be 10-100 MB; embeddings are smaller but numpy arrays that
        # benefit from prompt deallocation. deleteLater() only schedules the C++
        # widget object; Python-side attributes survive until GC runs otherwise.
        self.assigned_kv_map = None
        self._assigned_kv_average_mode = None
        self._assigned_kv_merge_sig = None
        self._kv_state = None
        self._kv_absent_sig = None
        self.aged_kv_map = None
        self.assigned_input_embedding.clear()
        self.aged_input_embedding.clear()
        self.embedding_store.clear()
        self.assigned_input_faces.clear()
        self.assigned_merged_embeddings.clear()

        self.deleteLater()

    def get_display_label(self) -> str:
        item_position = self.get_item_position()
        if item_position is None:
            return "Face"
        return f"Face {item_position + 1}"

    def refresh_display_label(self):
        display_label = self.get_display_label()
        self.display_name = display_label
        self.display_label.setText(display_label)
        face_header_action = getattr(self, "face_header_action", None)
        if face_header_action is not None:
            face_header_action.setText(display_label)

    def remove_assigned_input_face(self, input_face_id):
        if self.assigned_input_faces.get(input_face_id):
            self.assigned_input_faces.pop(input_face_id)
            self.calculate_assigned_input_embedding()

    def remove_assigned_merged_embedding(self, embedding_id):
        if self.assigned_merged_embeddings.get(embedding_id):
            self.assigned_merged_embeddings.pop(embedding_id)
            self.calculate_assigned_input_embedding()

    def copy_parameters(self):
        common_widget_actions.copy_selected_face_parameters(
            self.main_window, self.face_id
        )

    def paste_and_apply_parameters(self):
        common_widget_actions.paste_selected_face_parameters(
            self.main_window, self.face_id
        )


class InputFaceCardButton(CardButton):
    def __init__(
        self,
        media_path,
        cropped_face,
        embedding_store: dict[str, np.ndarray],
        face_id: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.face_id = face_id
        self.cropped_face = cropped_face
        self.embedding_store = (
            embedding_store  # Key: embedding_swap_model, Value: embedding
        )
        # Latch the alignment of cropped_face once at construction before lazy
        # embeddings for other models are added to embedding_store.
        self._crop_is_ffhq_aligned: bool = _infer_crop_is_ffhq_aligned(
            self.embedding_store
        )
        self.media_path = media_path
        self.folder_key: str = ""
        self.kv_map: dict | None = None
        self.kv_alignment: str | None = None
        self._kv_extracted_sha256: str | None = None
        self._kv_extracted_size: int | None = None

        self.setCheckable(True)
        self.setToolTip(media_path)
        self.clicked.connect(self.load_input_face)

        # Set the context menu policy to trigger the custom context menu on right-click
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        # Connect the custom context menu request signal to the custom slot
        self.customContextMenuRequested.connect(self.on_context_menu)

    def set_embedding(self, embedding_swap_model: str, embedding: np.ndarray):
        self.embedding_store[embedding_swap_model] = embedding

    def ensure_embedding(self, embedding_swap_model: str) -> np.ndarray:
        """
        Lazily extracts and caches the embedding for `embedding_swap_model` from
        the full-resolution source image on disk (using stored `kps_5`), falling
        back to `cropped_face` if the file is unavailable.
        """
        stored = self.embedding_store.get(embedding_swap_model)
        if stored is not None and getattr(stored, "size", 0) > 0:
            return stored

        fw = getattr(self.main_window, "function_worker", None)
        mp = getattr(self.main_window, "models_processor", None)
        if fw is None or mp is None:
            return np.array([])

        try:
            # Path 1: Full-resolution source image on disk
            if self.media_path and os.path.exists(self.media_path):
                frame_bgr = misc_helpers.read_image_file(self.media_path)
                if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
                    frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                    frame_rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
                    img_chw = torch.from_numpy(frame_rgb).to(mp.device).permute(2, 0, 1)
                    kps_5 = _kps5_within_frame(
                        self.embedding_store.get("kps_5"), frame_w, frame_h
                    )
                    if kps_5 is None:
                        control = getattr(self.main_window, "control", {}) or {}
                        detect_mode = (
                            misc_helpers.resolve_kps5_detector_mode(control)
                            or "RetinaFace"
                        )
                        detector_input_size = misc_helpers.resolve_detector_input_size(
                            control, detect_mode
                        )
                        detect_score = (
                            float(control.get("DetectorScoreSlider", 50)) / 100.0
                        )
                        detect_rot_angles = (
                            [0, 90, 180, 270]
                            if bool(control.get("AutoRotationToggle", False))
                            else [0]
                        )
                        _, det_kpss_5, _ = fw.run_detect(
                            img_chw,
                            detect_mode,
                            max_num=1,
                            score=detect_score,
                            input_size=detector_input_size,
                            use_landmark_detection=False,
                            rotation_angles=detect_rot_angles,
                            bypass_bytetrack=True,
                        )
                        if det_kpss_5 is not None and len(det_kpss_5) > 0:
                            kps_5 = _kps5_within_frame(det_kpss_5[0], frame_w, frame_h)
                            if kps_5 is not None:
                                self.embedding_store["kps_5"] = kps_5
                    if kps_5 is not None and getattr(kps_5, "size", 0) > 0:
                        new_emb, _ = fw.run_recognize_direct(
                            img_chw, kps_5, "Auto", embedding_swap_model
                        )
                        del img_chw
                        if new_emb is not None and getattr(new_emb, "size", 0) > 0:
                            self.embedding_store[embedding_swap_model] = new_emb
                            return new_emb
                    else:
                        del img_chw

            # Path 2: Fallback to cropped_face when source file is missing
            if (
                self.cropped_face is not None
                and getattr(self.cropped_face, "size", 0) > 0
            ):
                crop_rgb = np.ascontiguousarray(self.cropped_face[..., ::-1])
                crop_chw = torch.from_numpy(crop_rgb).to(mp.device).permute(2, 0, 1)
                h, w = self.cropped_face.shape[:2]
                _is_ffhq_crop = getattr(self, "_crop_is_ffhq_aligned", None)
                if _is_ffhq_crop is None:
                    _is_ffhq_crop = _infer_crop_is_ffhq_aligned(self.embedding_store)
                    self._crop_is_ffhq_aligned = _is_ffhq_crop
                if (
                    embedding_swap_model != "CSCSArcFace"
                    and (h, w) == (112, 112)
                    and not _is_ffhq_crop
                ):
                    new_emb, _ = fw.run_recognize_direct(
                        crop_chw,
                        None,
                        "Auto",
                        embedding_swap_model,
                        skip_align=True,
                    )
                else:
                    if _is_ffhq_crop:
                        from app.processors.models_data import FFHQ_KPS

                        crop_kps_5 = FFHQ_KPS.copy() * np.array(
                            [w / 512.0, h / 512.0], dtype=np.float32
                        )
                    else:
                        from app.processors.utils import faceutil

                        crop_kps_5 = faceutil.arcface_src[0].copy() * np.array(
                            [w / 112.0, h / 112.0], dtype=np.float32
                        )
                    new_emb, _ = fw.run_recognize_direct(
                        crop_chw, crop_kps_5, "Auto", embedding_swap_model
                    )
                if new_emb is not None and getattr(new_emb, "size", 0) > 0:
                    self.embedding_store[embedding_swap_model] = new_emb
                    return new_emb
        except Exception as e:
            print(
                f"[WARN] InputFaceCardButton {self.face_id}: lazy embedding extraction failed for '{embedding_swap_model}': {e}"
            )

        return self.embedding_store.get(embedding_swap_model, np.array([]))

    def get_embedding(self, embedding_swap_model: str) -> np.ndarray:
        return self.ensure_embedding(embedding_swap_model)

    def load_input_face(self):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "change input-face assignments"
        ):
            self._restore_pre_click_checked_state()
            return

        cur_selected_target_face_button = main_window.cur_selected_target_face_button
        if (
            cur_selected_target_face_button is not None
            and isinstance(cur_selected_target_face_button, QtCore.QObject)
            and not isValid(cur_selected_target_face_button)
        ):
            main_window.cur_selected_target_face_button = None
            cur_selected_target_face_button = None

        if cur_selected_target_face_button:
            if QtWidgets.QApplication.keyboardModifiers() == QtCore.Qt.ShiftModifier:
                # Step 1: Find the index of the last selected item before selecting the 'current_item_position' item. If this is None, then shift select shouldn't work
                # Step 2: Find and store the details of all sequentially selected items behind 'second_last_item_position'
                # Step 3: If there are trailing items, then deselect all checked items behind the last sequentially trailing item (This is to make sure all unsequentially selected items are deselected)
                # Step 4: Now select all the items between second_last_item_position (or last trailed item, if there was trailing selected items) and the current_item_position, to complete the Shift Selection
                current_item_position = self.get_item_position()
                second_last_item_position = (
                    self.get_index_of_second_last_selected_item()
                )
                if (
                    current_item_position is not None
                    and second_last_item_position is not None
                ):
                    selected_input_faces = []
                    if current_item_position >= second_last_item_position:
                        trailing_selected_items = (
                            self.get_sequential_trailing_selected_items(
                                second_last_item_position
                            )
                        )
                        if trailing_selected_items:
                            self.deselect_all_trailing_items(
                                trailing_selected_items[-1][0]
                            )

                            selected_input_faces = self.select_all_items_between_range(
                                trailing_selected_items[-1][0], current_item_position
                            )
                        else:
                            selected_input_faces = self.select_all_items_between_range(
                                second_last_item_position, current_item_position
                            )

                    else:
                        for input_face_id in list(
                            cur_selected_target_face_button.assigned_input_faces.keys()
                        ):
                            input_face_button = main_window.input_faces.get(
                                input_face_id
                            )
                            if input_face_button and input_face_button != self:
                                input_face_button.blockSignals(True)
                                input_face_button.setChecked(False)
                                input_face_button.blockSignals(False)
                        selected_input_faces = self.select_all_items_between_range(
                            current_item_position, second_last_item_position
                        )

                    cur_selected_target_face_button.assigned_input_faces = {}
                    for input_face in selected_input_faces:
                        cur_selected_target_face_button.assigned_input_faces[
                            input_face.face_id
                        ] = input_face.embedding_store

            elif (
                not QtWidgets.QApplication.keyboardModifiers()
                == QtCore.Qt.ControlModifier
            ):
                for input_face_id in list(
                    cur_selected_target_face_button.assigned_input_faces.keys()
                ):
                    input_face_button = main_window.input_faces.get(input_face_id)
                    if input_face_button is not None and input_face_button != self:
                        input_face_button.setChecked(False)
                cur_selected_target_face_button.assigned_input_faces = {}

            cur_selected_target_face_button.assigned_input_faces[self.face_id] = (
                self.embedding_store
            )

            if not self.isChecked():
                cur_selected_target_face_button.assigned_input_faces.pop(self.face_id)
            cur_selected_target_face_button.calculate_assigned_input_embedding()
            if not self.isChecked():
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
        else:
            modifiers = QtWidgets.QApplication.keyboardModifiers()
            if modifiers == QtCore.Qt.ShiftModifier:
                current_item_position = self.get_item_position()
                second_last_item_position = (
                    self.get_index_of_second_last_selected_item()
                )
                if (
                    current_item_position is not None
                    and second_last_item_position is not None
                ):
                    lo = min(current_item_position, second_last_item_position)
                    hi = max(current_item_position, second_last_item_position)
                    self.select_all_items_between_range(lo, hi)
            elif modifiers != QtCore.Qt.ControlModifier:
                # If there is no target face selected, uncheck all other input faces
                for _, input_face_button in main_window.input_faces.items():
                    if input_face_button != self:
                        input_face_button.setChecked(False)

        common_widget_actions.refresh_frame(main_window)

    def remove_kv_data_file(self):
        if isinstance(self.kv_map, str) and os.path.exists(self.kv_map):
            try:
                os.remove(self.kv_map)
                print(f"[INFO] Removed K/V data file: {self.kv_map}")
            except Exception as e:
                print(f"[ERROR] Error removing K/V data file {self.kv_map}: {e}")

    def _remove_face_from_lists(self):
        main_window = self.main_window
        faces_list = getattr(main_window, "inputFacesList", None)
        removed = False
        if (
            faces_list is not None
            and isValid(faces_list)
            and hasattr(faces_list, "remove_media_items")
            and self.list_item is not None
            and isValid(self.list_item)
        ):
            try:
                if faces_list.row(self.list_item) >= 0:
                    faces_list.remove_media_items([self.list_item])
                    removed = True
            except RuntimeError:
                pass
        else:
            i = self.get_item_position()
            if i is not None and faces_list is not None and isValid(faces_list):
                try:
                    faces_list.takeItem(i)
                    removed = True
                except RuntimeError:
                    pass

        if removed:
            main_window.input_faces.pop(self.face_id, None)
            from app.ui.widgets import sortable_widgets

            if (
                self.folder_key == sortable_widgets.DRAG_DROP_FOLDER_KEY
                and self.media_path
            ):
                dropped_paths = getattr(main_window, "_dropped_input_face_paths", None)
                if isinstance(dropped_paths, list):
                    norm_path = os.path.normcase(os.path.normpath(self.media_path))
                    main_window._dropped_input_face_paths = [
                        p
                        for p in dropped_paths
                        if os.path.normcase(os.path.normpath(p)) != norm_path
                    ]
            if (
                self.folder_key
                and self.folder_key != sortable_widgets.DRAG_DROP_FOLDER_KEY
                and faces_list is not None
                and isValid(faces_list)
                and hasattr(faces_list, "has_any_items_under_folder")
            ):
                try:
                    loaded = list(
                        getattr(main_window, "_loaded_input_face_folder_paths", None)
                        or []
                    )
                    filtered = [
                        f for f in loaded if faces_list.has_any_items_under_folder(f)
                    ]
                except RuntimeError:
                    loaded = []
                    filtered = []
                if len(filtered) != len(loaded):
                    main_window._loaded_input_face_folder_paths = filtered
                    main_window.last_input_media_folder_path = (
                        filtered[-1] if filtered else ""
                    )
                    from app.ui.widgets.actions import (
                        input_faces_list_actions,
                        list_view_actions,
                    )

                    list_view_actions._sync_input_faces_path_line_edit(main_window)
                    input_faces_list_actions.update_input_faces_folder_button_tooltip(
                        main_window
                    )
            for target_face_id in main_window.target_faces:
                main_window.target_faces[target_face_id].remove_assigned_input_face(
                    self.face_id
                )
            self.kv_map = None
            self.kv_alignment = None
            self._kv_extracted_sha256 = None
            self._kv_extracted_size = None
            self.cropped_face = None
            if hasattr(self, "embedding_store") and isinstance(
                self.embedding_store, dict
            ):
                self.embedding_store.clear()
            self.deleteLater()
            return True
        return False

    def deselect_currently_selected_face(self, main_window):
        self.remove_kv_data_file()
        self._remove_face_from_lists()

        common_widget_actions.refresh_frame(self.main_window)

        if not main_window.input_faces:
            main_window.placeholder_update_signal.emit(
                self.main_window.inputFacesList, False
            )

    def remove_input_face_from_list(self):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "remove input faces"
        ):
            return
        faces_to_remove = [
            face_button
            for _, face_button in main_window.input_faces.items()
            if face_button.isChecked()
        ]

        if not faces_to_remove:
            faces_to_remove = [self]

        was_removed = False

        for face_to_remove in faces_to_remove:
            face_to_remove.remove_kv_data_file()
            if face_to_remove._remove_face_from_lists():
                was_removed = True

        if was_removed:
            common_widget_actions.refresh_frame(main_window)
            if not main_window.input_faces:
                main_window.placeholder_update_signal.emit(
                    main_window.inputFacesList, False
                )

    def delete_input_face_to_trash(self):
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "delete input faces"
        ):
            return

        # Send the file to the trash BEFORE removing KV data and the UI card
        stored = face_set_actions.stored_photos(main_window, [self])
        if stored:
            face_set_actions.tell_photos_kept(main_window, stored)
        elif os.path.exists(self.media_path):
            try:
                send2trash(self.media_path)
                print(f"[INFO] {self.media_path} has been sent to the trash.")
            except Exception as exc:
                print(f"[ERROR] Failed to send {self.media_path} to trash: {exc}")
                try:
                    common_widget_actions.create_and_show_toast_message(
                        main_window,
                        "Delete Failed",
                        f"Could not move file to recycle bin: {exc}",
                        style_type="warning",
                    )
                except Exception:
                    pass
                return
        else:
            print(f"[ERROR] {self.media_path} does not exist.")

        self.remove_kv_data_file()
        self._remove_face_from_lists()

        common_widget_actions.refresh_frame(main_window)
        if not main_window.input_faces:
            main_window.placeholder_update_signal.emit(
                main_window.inputFacesList, False
            )

    def open_target_path_by_explorer(self):
        if os.path.exists(self.media_path):
            # Normalize path
            normalized_path = os.path.normpath(os.path.abspath(self.media_path))

            if sys.platform == "win32":
                # Windows - use full path to explorer.exe to avoid PATH issues
                try:
                    # Method 1: Using subprocess without shell (more secure and reliable)
                    subprocess.Popen(f'explorer /select,"{normalized_path}"')
                except FileNotFoundError:
                    # Fallback: Use full path to explorer.exe
                    subprocess.Popen(
                        f'C:\\Windows\\explorer.exe /select,"{normalized_path}"'
                    )
            elif sys.platform == "darwin":
                # macOS
                subprocess.Popen(["open", "-R", self.media_path])
            else:
                # Linux
                directory = os.path.dirname(os.path.abspath(self.media_path))
                subprocess.Popen(["xdg-open", directory])

    def create_context_menu(self):
        # create context menu
        from app.ui.widgets.actions import list_view_actions

        self.popMenu = QtWidgets.QMenu(self)
        self.create_embed_action = QtGui.QAction(
            "Create embedding from selected faces", self
        )
        self.create_embed_action.triggered.connect(
            self.create_embedding_from_selected_faces
        )
        self.popMenu.addAction(self.create_embed_action)

        self.remove_action = QtGui.QAction("Remove from list", self)
        self.remove_action.triggered.connect(self.remove_input_face_from_list)
        self.popMenu.addAction(self.remove_action)

        self.delete_action = QtGui.QAction("Delete file to recycle bin", self)
        self.delete_action.triggered.connect(self.delete_input_face_to_trash)
        self.popMenu.addAction(self.delete_action)

        self.open_path_action = QtGui.QAction("Open file location", self)
        self.open_path_action.triggered.connect(self.open_target_path_by_explorer)
        self.popMenu.addAction(self.open_path_action)
        self.popMenu.addSeparator()

        current_face_size = getattr(
            self.main_window, "face_thumbnail_button_size", None
        )
        self.thumbnail_size_action_group = QtGui.QActionGroup(self.popMenu)
        self.thumbnail_size_action_group.setExclusive(True)

        self.small_thumbnails_action = QtGui.QAction("Small Thumbnails", self)
        self.small_thumbnails_action.setCheckable(True)
        self.small_thumbnails_action.setChecked(current_face_size == (70, 70))
        self.thumbnail_size_action_group.addAction(self.small_thumbnails_action)
        self.small_thumbnails_action.triggered.connect(
            partial(
                list_view_actions.apply_face_thumbnail_size, self.main_window, (70, 70)
            )
        )
        self.popMenu.addAction(self.small_thumbnails_action)

        self.large_thumbnails_action = QtGui.QAction("Large Thumbnails", self)
        self.large_thumbnails_action.setCheckable(True)
        self.large_thumbnails_action.setChecked(current_face_size == (96, 96))
        self.thumbnail_size_action_group.addAction(self.large_thumbnails_action)
        self.large_thumbnails_action.triggered.connect(
            partial(
                list_view_actions.apply_face_thumbnail_size, self.main_window, (96, 96)
            )
        )
        self.popMenu.addAction(self.large_thumbnails_action)
        self.popMenu.addSeparator()

        self.clear_all_faces_action = QtGui.QAction("Clear All Faces", self)
        self.clear_all_faces_action.triggered.connect(
            partial(list_view_actions.clear_all_input_faces, self.main_window)
        )
        self.popMenu.addAction(self.clear_all_faces_action)

    def on_context_menu(self, point):
        # show context menu
        self.create_context_menu()
        try:
            scan_active = video_control_actions.is_issue_scan_active(self.main_window)
            current_face_size = getattr(
                self.main_window, "face_thumbnail_button_size", None
            )
            self.create_embed_action.setEnabled(not scan_active)
            self.remove_action.setEnabled(not scan_active)
            self.delete_action.setEnabled(not scan_active)
            self.small_thumbnails_action.setChecked(current_face_size == (70, 70))
            self.large_thumbnails_action.setChecked(current_face_size == (96, 96))
            self.clear_all_faces_action.setEnabled(
                bool(self.main_window.input_faces) and not scan_active
            )
            self._exec_context_menu(point)
        finally:
            self._release_context_menu(
                "create_embed_action",
                "remove_action",
                "delete_action",
                "open_path_action",
                "thumbnail_size_action_group",
                "small_thumbnails_action",
                "large_thumbnails_action",
                "clear_all_faces_action",
            )

    def create_embedding_from_selected_faces(
        self, _checked: bool = False, *, faces_override=None
    ):
        if video_control_actions.block_if_issue_scan_active(
            self.main_window, "create embeddings"
        ):
            return

        # Allow callers passing a sequence positionally while ignoring QAction.triggered(bool)
        if (
            faces_override is None
            and not isinstance(_checked, bool)
            and _checked is not None
        ):
            faces_override = _checked

        # Raccogli i bottoni (oggetti) invece che solo gli store.
        # Abbiamo bisogno del 'cropped_face' per estrarre le KV map.
        if faces_override is not None:
            selected_faces = list(faces_override)
        else:
            selected_faces = [
                input_face
                for _, input_face in self.main_window.input_faces.items()
                if input_face.isChecked()
            ]

        # Controlla se ci sono facce selezionate
        if len(selected_faces) == 0:
            common_widget_actions.create_and_show_messagebox(
                self.main_window,
                "No Faces Selected!",
                "You need to select at least one face to create a merged embedding!",
                self.main_window,
            )
        else:
            # Passa i bottoni completi al dialogo
            embed_create_dialog = CreateEmbeddingDialog(
                self.main_window, selected_faces
            )
            embed_create_dialog.exec_()


class EmbeddingCardButton(CardButton):
    _iris_sample_finished = QtCore.Signal(object, str)
    _iris_profile_bg_ready = QtCore.Signal(object)

    def __init__(
        self,
        embedding_name: str,
        embedding_store: dict[str, np.ndarray],
        embedding_id: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.embedding_id = embedding_id
        self.embedding_store = (
            embedding_store  # Key: embedding_swap_model, Value: embedding
        )
        self.embedding_name = embedding_name

        # Support both legacy dictionary maps and new batched list maps
        self._kv_map: dict | None = None
        self._kv_map_list: list[dict] | None = None
        self.kv_alignment: str | None = None
        self.iris_profile: dict[str, Any] | None = None
        self._iris_sampling_in_progress: bool = False
        self._iris_sample_finished.connect(self._on_iris_sample_finished)
        self._iris_profile_bg_ready.connect(self._on_iris_profile_bg_ready)

        self.setCheckable(True)
        self.setText(embedding_name)
        self.setToolTip(embedding_name)
        self.clicked.connect(self.load_embedding)

        # Set the context menu policy to trigger the custom context menu on right-click
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        # Connect the custom context menu request signal to the custom slot
        self.customContextMenuRequested.connect(self.on_context_menu)

    # --- Property definitions to intercept when a K/V map is assigned ---

    @property
    def kv_map(self) -> dict | None:
        """Getter for the legacy single K/V map."""
        return self._kv_map

    @kv_map.setter
    def kv_map(self, value: dict | None) -> None:
        """Setter for legacy K/V maps. Updates the UI color automatically."""
        self._kv_map = value
        self._update_ui_state()

    @property
    def kv_map_list(self) -> list[dict] | None:
        """Getter for the new raw K/V map lists."""
        return self._kv_map_list

    @kv_map_list.setter
    def kv_map_list(self, value: list[dict] | None) -> None:
        """Setter for the dynamic unbaked K/V map lists. Updates UI color automatically."""
        self._kv_map_list = value
        self._update_ui_state()

    def _update_ui_state(self) -> None:
        """
        Consolidated UI updater.
        Checks if either a legacy baked map or a new raw map list is present and valid.
        """
        has_legacy_map = self._kv_map is not None and len(self._kv_map) > 0
        has_new_map_list = self._kv_map_list is not None and len(self._kv_map_list) > 0

        # If valid tensors are loaded, change the text color to the accent and update tooltip
        if has_legacy_map or has_new_map_list:
            # Using the UI's native accent color (#4090a3) for consistency
            self.setStyleSheet("color: #4090a3;")
            self.setToolTip(f"{self.embedding_name} (Includes K/V Maps)")
        else:
            # Reset to default UI style
            self.kv_alignment = None
            self.setStyleSheet("")
            self.setToolTip(self.embedding_name)

    def set_embedding(self, embedding_swap_model: str, embedding: np.ndarray) -> None:
        self.embedding_store[embedding_swap_model] = embedding

    def get_embedding(self, embedding_swap_model: str) -> np.ndarray | None:
        """Restituisce l'embedding associato a un embedding_swap_model, se esiste."""
        return self.embedding_store.get(embedding_swap_model, None)

    def load_embedding(self) -> None:
        main_window = self.main_window
        if video_control_actions.block_if_issue_scan_active(
            main_window, "change merged-embedding assignments"
        ):
            self._restore_pre_click_checked_state()
            return

        def _uncheck_other_embeddings():
            # Active tab
            for embedding_id, embed_button in main_window.merged_embeddings.items():
                if embed_button != self:
                    embed_button.setChecked(False)
            # Other tabs
            for state in getattr(main_window, "embedding_tab_states", None) or []:
                for embedding_id, embed_button in (
                    state.get("embeddings") or {}
                ).items():
                    if embed_button != self:
                        try:
                            embed_button.setChecked(False)
                        except RuntimeError:
                            pass

        cur_selected_target_face_button = main_window.cur_selected_target_face_button
        if (
            cur_selected_target_face_button is not None
            and isinstance(cur_selected_target_face_button, QtCore.QObject)
            and not isValid(cur_selected_target_face_button)
        ):
            main_window.cur_selected_target_face_button = None
            cur_selected_target_face_button = None

        if (
            self.isChecked()
            and QtWidgets.QApplication.keyboardModifiers() != QtCore.Qt.ControlModifier
        ):
            face_set_actions.release_face_set(main_window)

        if cur_selected_target_face_button:
            if (
                not QtWidgets.QApplication.keyboardModifiers()
                == QtCore.Qt.ControlModifier
            ):
                for embedding_id in list(
                    cur_selected_target_face_button.assigned_merged_embeddings.keys()
                ):
                    embed_button = list_view_actions.get_all_merged_embeddings(
                        main_window
                    ).get(embedding_id)
                    if embed_button is None:
                        continue
                    if embed_button != self:
                        embed_button.setChecked(False)
                _uncheck_other_embeddings()
                cur_selected_target_face_button.assigned_merged_embeddings = {}

            cur_selected_target_face_button.assigned_merged_embeddings[
                self.embedding_id
            ] = self.embedding_store

            if not self.isChecked():
                cur_selected_target_face_button.assigned_merged_embeddings.pop(
                    self.embedding_id
                )
            cur_selected_target_face_button.calculate_assigned_input_embedding()
            if not self.isChecked():
                gc.collect()
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
        else:
            if (
                not QtWidgets.QApplication.keyboardModifiers()
                == QtCore.Qt.ControlModifier
            ):
                _uncheck_other_embeddings()

        common_widget_actions.refresh_frame(main_window)

    def create_context_menu(self) -> None:
        # create context menu
        from app.ui.widgets.actions import list_view_actions

        self.popMenu = QtWidgets.QMenu(self)
        self.sample_iris_action = QtGui.QAction("Sample Iris from Image...", self)
        self.sample_iris_action.triggered.connect(self.sample_iris_from_image)
        self.popMenu.addAction(self.sample_iris_action)
        self.popMenu.addSeparator()

        self.remove_action = QtGui.QAction("Remove Embedding", self)
        self.remove_action.triggered.connect(self.remove_embedding_from_list)
        self.popMenu.addAction(self.remove_action)
        self.popMenu.addSeparator()

        self.clear_all_embeddings_action = QtGui.QAction("Clear All Embeddings", self)
        self.clear_all_embeddings_action.triggered.connect(
            partial(list_view_actions.clear_all_embeddings, self.main_window)
        )
        self.popMenu.addAction(self.clear_all_embeddings_action)

    def on_context_menu(self, point: QtCore.QPoint) -> None:
        # show context menu
        self.create_context_menu()
        try:
            scan_active = video_control_actions.is_issue_scan_active(self.main_window)
            self.sample_iris_action.setEnabled(not scan_active)
            self.remove_action.setEnabled(not scan_active)
            self.clear_all_embeddings_action.setEnabled(
                bool(self.main_window.merged_embeddings) and not scan_active
            )
            self._exec_context_menu(point)
        finally:
            self._release_context_menu(
                "sample_iris_action",
                "remove_action",
                "clear_all_embeddings_action",
            )

    def sample_iris_from_image(self) -> None:
        if video_control_actions.block_if_issue_scan_active(
            self.main_window, "sample iris color"
        ):
            return
        vp = getattr(self.main_window, "video_processor", None)
        if vp is not None and (
            getattr(vp, "recording", False) or getattr(vp, "processing", False)
        ):
            common_widget_actions.create_and_show_toast_message(
                self.main_window,
                "Playback / Recording Active",
                "Stop playback or recording before sampling an iris image.",
                style_type="warning",
            )
            return
        if self._iris_sampling_in_progress:
            return
        start_dir = getattr(self.main_window, "last_input_media_folder_path", "") or ""
        image_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.main_window,
            "Select Reference Image for Iris Color",
            start_dir,
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if not image_path:
            return

        fw = getattr(self.main_window, "function_worker", None)
        mp = getattr(self.main_window, "models_processor", None)
        control_snap = dict(getattr(self.main_window, "control", None) or {})
        self._iris_sampling_in_progress = True
        common_widget_actions.create_and_show_toast_message(
            self.main_window,
            "Sampling Iris Color",
            "Analyzing selected reference image in the background...",
        )

        def _worker() -> None:
            prof = None
            try:
                from app.processors import iris_color

                prof = iris_color.analyze_image_file_profile(
                    image_path,
                    fw,
                    models_processor=mp,
                    control=control_snap,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[WARN] Could not sample iris from '{image_path}': {type(exc).__name__}: {exc}"
                )
                prof = None
            try:
                if isValid(self):
                    self._iris_sample_finished.emit(prof, image_path)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, daemon=True, name="iris-image-sample").start()

    def _on_iris_sample_finished(self, profile: object, _image_path: str) -> None:
        self._iris_sampling_in_progress = False
        if not isValid(self):
            return
        if not isinstance(profile, dict):
            common_widget_actions.create_and_show_toast_message(
                self.main_window,
                "Iris Sample Failed",
                "Could not detect open eyes in the selected image.",
            )
            return

        profile["source_label"] = f"Embedding: {self.embedding_name}"
        self.iris_profile = profile
        if hasattr(self.main_window, "refresh_iris_source_preview"):
            self.main_window.refresh_iris_source_preview()
        common_widget_actions.refresh_frame(self.main_window)
        common_widget_actions.create_and_show_toast_message(
            self.main_window,
            "Iris Color Sampled",
            f"Saved iris profile for embedding '{self.embedding_name}'.",
        )

    def _on_iris_profile_bg_ready(self, profile: object) -> None:
        if not isValid(self) or not isinstance(profile, dict):
            return
        self.iris_profile = profile
        if hasattr(self.main_window, "refresh_iris_source_preview"):
            self.main_window.refresh_iris_source_preview()

    def remove_embedding_from_list(self) -> None:
        if video_control_actions.block_if_issue_scan_active(
            self.main_window, "remove embeddings"
        ):
            return

        main_window = self.main_window
        for i in range(main_window.inputEmbeddingsList.count() - 1, -1, -1):
            list_item = main_window.inputEmbeddingsList.item(i)
            if list_item.listWidget().itemWidget(list_item) == self:
                main_window.inputEmbeddingsList.takeItem(i)
                main_window.merged_embeddings.pop(self.embedding_id)
                for target_face_id in main_window.target_faces:
                    main_window.target_faces[
                        target_face_id
                    ].remove_assigned_merged_embedding(self.embedding_id)
        common_widget_actions.refresh_frame(self.main_window)
        self._kv_map = None
        self._kv_map_list = None
        self.kv_alignment = None
        if hasattr(self, "embedding_store") and isinstance(self.embedding_store, dict):
            self.embedding_store.clear()
        self.deleteLater()


class CreateEmbeddingDialog(QtWidgets.QDialog):
    def __init__(self, main_window: "MainWindow", selected_faces: list | None = None):
        super().__init__()
        # InputFaceCardButton for acces to .cropped_face and .embedding_store
        self.selected_faces = selected_faces or []
        self.main_window = main_window
        self.embedding_name = ""
        self.merge_type = ""
        self.setWindowTitle("Create Embedding")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))

        # Create widgets
        self.embed_name_edit = QtWidgets.QLineEdit(self)
        self.embed_name_edit.setPlaceholderText("Enter embedding name")

        self.merge_type_selection = QtWidgets.QComboBox(self)
        self.merge_type_selection.addItems(["Mean", "Median"])
        self.merge_type_selection.setCurrentText(
            main_window.control["EmbMergeMethodSelection"]
        )

        # Checkbox to optionally generate and include K/V maps
        self.include_kv_checkbox = QtWidgets.QCheckBox(
            "Generate and include K/V Maps (For Denoiser)", self
        )
        self.include_kv_checkbox.setChecked(
            False
        )  # Optional feature, default to false to save time
        self.include_kv_checkbox.setToolTip(
            "Will extract K/V Maps from selected faces and merge them. This might take a moment."
        )

        # Checkbox to optionally extract Iris Color profile in background
        self.include_iris_checkbox = QtWidgets.QCheckBox(
            "Extract Iris Color profile (background)", self
        )
        iris_any_enabled = any(
            bool(p.get("IrisColorEnableToggle", False))
            for p in (getattr(main_window, "parameters", None) or {}).values()
        )
        self.include_iris_checkbox.setChecked(iris_any_enabled)
        self.include_iris_checkbox.setToolTip(
            "Samples eye colors from up to 12 selected faces in the background so "
            "'Sample input face' works with this embedding without keeping input faces loaded. "
            "You can also sample later via right-click -> Sample Iris from Image."
        )

        # Create button box
        QBtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonBox = QtWidgets.QDialogButtonBox(QBtn)
        self.buttonBox.accepted.connect(self.create_embedding)
        self.buttonBox.rejected.connect(self.reject)

        # Create layout and add widgets
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(QtWidgets.QLabel("Embedding Name:"))
        layout.addWidget(self.embed_name_edit)
        layout.addWidget(QtWidgets.QLabel("Merge Type:"))
        layout.addWidget(self.merge_type_selection)
        layout.addWidget(self.include_kv_checkbox)
        layout.addWidget(self.include_iris_checkbox)
        layout.addWidget(self.buttonBox)

        # Set dialog layout
        self.setLayout(layout)

    def create_embedding(self) -> None:
        self.embedding_name = self.embed_name_edit.text().strip()
        self.merge_type = self.merge_type_selection.currentText()

        if self.embedding_name == "":
            common_widget_actions.create_and_show_messagebox(
                self.main_window,
                "Empty Embedding Name!",
                "Embedding Name cannot be empty!",
                self,
            )
            return

        # 1. Classic embedding merge and KPS separation
        merged_embedding_store: dict[str, list[np.ndarray]] = {}
        kps_5_list: list[np.ndarray] = []  # List to safely collect spatial keypoints

        for input_face in self.selected_faces:
            for embedding_swap_model, embedding in input_face.embedding_store.items():
                # Isolate keypoints to prevent L2 Normalization (which destroys spatial pixel coordinates)
                if embedding_swap_model == "kps_5":
                    kps_5_list.append(embedding)
                    continue

                if embedding_swap_model not in merged_embedding_store:
                    merged_embedding_store[embedding_swap_model] = []
                merged_embedding_store[embedding_swap_model].append(embedding)

        # Calculate the merged embedding for each arcface model
        final_embedding_store = {}
        for swap_model, embeddings in merged_embedding_store.items():
            if swap_model == "CSCSArcFace":
                final_embedding_store[swap_model] = misc_helpers.merge_embeddings(
                    embeddings, merge_type=self.merge_type, preserve_norm=True
                )
            else:
                final_embedding_store[swap_model] = misc_helpers.merge_embeddings(
                    embeddings, merge_type=self.merge_type
                )

        # Process kps_5 spatial averaging (Always use Mean, never L2 Normalize)
        if kps_5_list:
            final_embedding_store["kps_5"] = np.mean(kps_5_list, axis=0)

        # 2. Extract and Collect RAW K/V Maps (Deferred Merging)
        final_kv_map_list = []
        all_sources_ffhq_v2 = True
        if self.include_kv_checkbox.isChecked():
            all_kv_maps = []

            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)

            try:
                try:
                    reuse_cached_kv_for_input_faces(
                        self.main_window, self.selected_faces
                    )
                except Exception as e:
                    print(f"[WARN] Skipped K/V reuse lookup: {e}")
                extracted_new_kv = False
                extracted_by_hash_dlg: dict[
                    str, list[tuple[np.ndarray | None, dict]]
                ] = {}
                for input_face in self.selected_faces:
                    if _has_valid_cached_input_kv(input_face):
                        all_kv_maps.append(input_face.kv_map)
                        if (
                            getattr(input_face, "kv_alignment", None)
                            != KV_ALIGNMENT_VERSION
                        ):
                            all_sources_ffhq_v2 = False
                        continue
                    if not _needs_input_kv_extraction(input_face):
                        continue
                    btn_kps = _snapshot_input_face_kps5(input_face)
                    btn_size, btn_hash = _stat_and_hash_for_extraction(input_face)
                    matched_kv = _find_extracted_kv_by_hash(
                        extracted_by_hash_dlg, btn_hash, btn_kps
                    )
                    if matched_kv is not None:
                        _publish_input_face_kv(
                            input_face,
                            matched_kv,
                            extracted_size=btn_size,
                            extracted_sha256=btn_hash,
                        )
                        all_kv_maps.append(matched_kv)
                        continue

                    # Generate Cache: prepare 512x512 FFHQ crop OUTSIDE denoiser_kv_extraction_lock
                    print(
                        f"[INFO] Dialog: Generating K/V map for {input_face.media_path}"
                    )
                    try:
                        pil_img = prepare_input_face_pil_512_ffhq(
                            input_face, self.main_window
                        )
                        with (
                            self.main_window.function_worker.denoiser_kv_extraction_lock
                        ):
                            if _has_valid_cached_input_kv(input_face):
                                all_kv_maps.append(input_face.kv_map)
                                if (
                                    getattr(input_face, "kv_alignment", None)
                                    != KV_ALIGNMENT_VERSION
                                ):
                                    all_sources_ffhq_v2 = False
                            else:
                                # Batch processing: Keep the extractor loaded for the duration of the loop
                                # average_refs has no mathematical impact here because we process 1 image at a time
                                kv_map = self.main_window.function_worker.get_kv_map_for_face(
                                    pil_img,
                                    unload_after=False,
                                )

                                if kv_map:
                                    _publish_input_face_kv(
                                        input_face,
                                        kv_map,
                                        extracted_size=btn_size,
                                        extracted_sha256=btn_hash,
                                    )
                                    if btn_hash:
                                        extracted_kps = (
                                            _snapshot_input_face_kps5(input_face)
                                            if btn_kps is None
                                            else btn_kps
                                        )
                                        extracted_by_hash_dlg.setdefault(
                                            btn_hash, []
                                        ).append((extracted_kps, kv_map))
                                    all_kv_maps.append(kv_map)
                                    extracted_new_kv = True
                                else:
                                    _publish_input_face_kv(input_face, {})
                    except Exception as e:
                        print(f"[ERROR] Error generating K/V map: {e}")
                        traceback.print_exc()

                # Cleanup: Unload the extractor once the batch is fully processed
                if extracted_new_kv:
                    self.main_window.function_worker.unload_denoiser_kv_extractor()

                # Two-tier KV residency (MEM-02): keep unmerged embedding source K/V
                # maps on CPU with independent per-layer dicts (no GPU VRAM pin, no aliasing).
                if all_kv_maps:
                    final_kv_map_list = [
                        {
                            layer_key: {
                                k: (
                                    v.detach().cpu().contiguous()
                                    if isinstance(v, torch.Tensor)
                                    else v
                                )
                                for k, v in layer_dict.items()
                            }
                            for layer_key, layer_dict in m.items()
                            if isinstance(layer_dict, dict)
                        }
                        for m in all_kv_maps
                    ]

            finally:
                QtWidgets.QApplication.restoreOverrideCursor()

        # 3. Button Creation and Injection
        from app.ui.widgets.actions import list_view_actions

        embedding_id = str(uuid.uuid1().int)

        list_view_actions.create_and_add_embed_button_to_list(
            main_window=self.main_window,
            embedding_name=self.embedding_name,
            embedding_store=final_embedding_store,
            embedding_id=embedding_id,
        )

        # 4. Assign the RAW K/V Map list and auto-extracted Iris Profile to the new button
        if embedding_id in self.main_window.merged_embeddings:
            new_embed_btn = self.main_window.merged_embeddings[embedding_id]
            if final_kv_map_list:
                # Store the unmerged list so calculate_assigned_input_embedding can merge it dynamically
                new_embed_btn.kv_map_list = final_kv_map_list
                if all_sources_ffhq_v2:
                    new_embed_btn.kv_alignment = KV_ALIGNMENT_VERSION
                print(
                    f"[INFO] Successfully linked {len(final_kv_map_list)} raw K/V maps to embedding '{self.embedding_name}'."
                )
            try:
                from app.processors import iris_color

                label = f"Embedding: {self.embedding_name}"
                cached_prof, needs_infer = iris_color.peek_cached_cards_iris_profile(
                    self.selected_faces[:12],
                    include_thumbnail=True,
                    source_label=label,
                )
                if cached_prof is not None:
                    new_embed_btn.iris_profile = cached_prof

                if needs_infer and self.include_iris_checkbox.isChecked():
                    vp = getattr(self.main_window, "video_processor", None)
                    busy = bool(
                        (
                            vp is not None
                            and (
                                getattr(vp, "recording", False)
                                or getattr(vp, "processing", False)
                            )
                        )
                        or video_control_actions.is_issue_scan_active(self.main_window)
                    )
                    if not busy:
                        snaps = iris_color.snapshot_input_face_cards(
                            self.selected_faces, max_faces=12
                        )
                        fw = getattr(self.main_window, "function_worker", None)

                        def _bg_extract_iris() -> None:
                            try:
                                prof = iris_color.analyze_card_snapshots(
                                    snaps,
                                    fw,
                                    include_thumbnail=True,
                                    source_label=label,
                                )
                                if prof is not None and isValid(new_embed_btn):
                                    new_embed_btn._iris_profile_bg_ready.emit(prof)
                            except Exception as bg_exc:  # noqa: BLE001
                                print(
                                    f"[WARN] Could not extract iris profile for embedding '{self.embedding_name}': {bg_exc}"
                                )

                        threading.Thread(
                            target=_bg_extract_iris,
                            daemon=True,
                            name="iris-embed-extract",
                        ).start()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[WARN] Could not extract iris profile for embedding '{self.embedding_name}': {exc}"
                )

        self.accept()


class LoadingDialog(QtWidgets.QDialog):
    def __init__(
        self, message="Loading Models, please wait...\nDon't panic if it looks stuck!"
    ):
        super().__init__()
        self.setWindowTitle("Loading Models")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))
        self.setWindowFlag(QtCore.Qt.WindowCloseButtonHint, False)
        self.setModal(True)  # Block interaction with other windows
        self.setFixedSize(225, 125)  # Increased size for better layout

        # Create main layout
        layout = QtWidgets.QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)  # Add some padding
        layout.setSpacing(8)  # Add spacing between elements

        # Icon Label
        self.icon_label = QtWidgets.QLabel()
        self.icon_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.icon_label.setPixmap(
            QtGui.QPixmap(":/media/media/repeat.png").scaled(
                30,
                30,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
        )

        # Message Label
        self.label = QtWidgets.QLabel(message)
        self.label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label.setWordWrap(True)  # Allow text to wrap within the dialog
        self.label.setStyleSheet("""
            font-size: 12px;  /* Set font size */
            font-weight: bold;  /* Make the text bold */
        """)

        # Add widgets to layout
        layout.addWidget(self.icon_label)
        layout.addWidget(self.label)
        self.setLayout(layout)


# Custom progress dialog
class ProgressDialog(QtWidgets.QProgressDialog):
    """
    QProgressDialog with confirmation-before-cancel behavior that works with PySide6.

    IMPORTANT:
    - Do NOT rely on overriding cancel()/wasCanceled(); QProgressDialog's cancel is not virtual.
    - Use the `canceled` signal to intercept cancellation.
    - Batch code must check confirmedCanceled() instead of wasCanceled().
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._confirmed_cancelled = False
        self._confirm_dialog_open = False
        self._confirmation_disabled = False

        # Prevent Qt from auto-closing/resetting the dialog unexpectedly
        try:
            self.setAutoClose(False)
        except Exception:
            pass
        try:
            self.setAutoReset(False)
        except Exception:
            pass

        # Ensure cancel text exists
        try:
            self.setCancelButtonText("Cancel")
        except Exception:
            pass

        # Intercept Qt's cancel flow via signal (this is reliable in PySide6)
        self.canceled.connect(self._on_canceled)

    def confirmedCanceled(self) -> bool:
        """Return True only if the user confirmed stopping."""
        return self._confirmed_cancelled

    def close_without_confirmation(self):
        """
        Close the dialog for normal teardown without treating it as a user cancel.
        """
        self._confirmation_disabled = True
        blocker = None
        try:
            blocker = QtCore.QSignalBlocker(self)
        except Exception:
            blocker = None

        try:
            try:
                self.reset()
            except Exception:
                pass

            try:
                self.close()
            except Exception:
                pass
        finally:
            del blocker

    def _on_canceled(self):
        """
        Qt has already marked the dialog as canceled and may hide it.
        We show confirmation ASAP (queued to the event loop) and then either:
        - confirm: keep _confirmed_cancelled=True (batch loop will stop)
        - decline: reset & re-show dialog, and keep _confirmed_cancelled=False (batch continues)
        """
        if self._confirmation_disabled:
            return
        if self._confirmed_cancelled:
            return
        if self._confirm_dialog_open:
            return

        # Defer confirmation to next event loop turn to avoid showing behind/after close
        QtCore.QTimer.singleShot(0, self._show_confirm_and_apply)

    def _show_confirm_and_apply(self):
        if self._confirmation_disabled:
            return
        if self._confirmed_cancelled:
            return
        if self._confirm_dialog_open:
            return

        self._confirm_dialog_open = True
        try:
            parent = self.parent() or self

            box = QtWidgets.QMessageBox(parent)
            box.setIcon(QtWidgets.QMessageBox.Warning)
            box.setWindowTitle("Confirm stop")
            box.setText("Stop the current task?")
            box.setInformativeText(
                "Processing will stop immediately.\nOutputs may be incomplete."
            )
            box.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            box.setDefaultButton(QtWidgets.QMessageBox.No)

            # Force on-top to avoid “dialog appears only after main window closes”
            try:
                box.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
            except Exception:
                pass

            ret = box.exec()

            if ret == QtWidgets.QMessageBox.Yes:
                self._confirmed_cancelled = True
                # leave as-is; batch loop will see confirmedCanceled()==True and stop
                return

            # User declined: undo the cancel state and re-show progress dialog
            self._confirmed_cancelled = False

            # reset() clears internal canceled/hidden state; safe even if already hidden
            try:
                self.reset()
            except Exception:
                pass

            try:
                self.show()
                self.raise_()
                self.activateWindow()
            except Exception:
                pass

        finally:
            self._confirm_dialog_open = False


class LoadLastWorkspaceDialog(QtWidgets.QDialog):
    def __init__(
        self,
        main_window: "MainWindow",
    ):
        super().__init__()
        self.main_window = main_window
        self.setWindowTitle("Load Last Workspace")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))

        # Create button box
        QBtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonBox = QtWidgets.QDialogButtonBox(QBtn)
        self.buttonBox.setCenterButtons(True)  # <-- ADD THIS LINE
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        # Create layout and add widgets
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(QtWidgets.QLabel("Do you want to load your last workspace?"))
        layout.addWidget(self.buttonBox)

        # Set dialog layout
        self.setLayout(layout)

    def load_workspace(self):
        self.accept()
        save_load_actions.load_saved_workspace(
            self.main_window, str(self.main_window.last_workspace_path)
        )


class JobLoadingDialog(QtWidgets.QDialog):
    def __init__(self, total_steps, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Loading Job Data...")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))
        self.setWindowFlag(QtCore.Qt.WindowCloseButtonHint, False)
        self.setModal(True)
        self.setFixedSize(300, 120)

        self.layout = QtWidgets.QVBoxLayout()
        self.label = QtWidgets.QLabel("Loading job data...")
        self.label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, total_steps)
        self.progress_bar.setValue(0)
        self.step_label = QtWidgets.QLabel("")
        self.step_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        self.layout.addWidget(self.label)
        self.layout.addWidget(self.progress_bar)
        self.layout.addWidget(self.step_label)
        self.setLayout(self.layout)

    def update_progress(self, current, total, step_name):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.step_label.setText(f"{step_name} ({current}/{total})")
        QtWidgets.QApplication.processEvents()


class SaveJobDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, input_filename=""):
        super().__init__(parent)
        self.setWindowTitle("Save Job")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))

        # Widgets
        self.job_name_label = QtWidgets.QLabel("Job Name:")
        self.job_name_edit = QtWidgets.QLineEdit(self)
        # self.job_name_edit.setPlaceholderText("Enter job name")
        self.job_name_edit.setText(input_filename)

        self.set_output_name_checkbox = QtWidgets.QCheckBox(
            "Use job name for output file name", self
        )
        self.set_output_name_checkbox.setChecked(True)

        self.output_name_label = QtWidgets.QLabel("Output File Name:")
        self.output_name_edit = QtWidgets.QLineEdit(self)
        # self.output_name_edit.setPlaceholderText("Leave blank for default")
        self.output_name_edit.setText(input_filename)

        # Button box
        QBtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonBox = QtWidgets.QDialogButtonBox(QBtn)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        # Layout
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.job_name_label)
        layout.addWidget(self.job_name_edit)
        layout.addWidget(self.set_output_name_checkbox)
        layout.addWidget(self.output_name_label)
        layout.addWidget(self.output_name_edit)
        layout.addWidget(self.buttonBox)
        self.setLayout(layout)

        # Connect checkbox signal to slot
        self.set_output_name_checkbox.toggled.connect(self._toggle_output_name_field)

        # Initial state
        self._toggle_output_name_field(self.set_output_name_checkbox.isChecked())

    def _toggle_output_name_field(self, checked):
        """Show/hide the output file name field based on checkbox state."""
        self.output_name_label.setVisible(not checked)
        self.output_name_edit.setVisible(not checked)
        # Adjust dialog size hint based on visibility
        self.adjustSize()

    @property
    def job_name(self):
        return self.job_name_edit.text().strip()

    @property
    def use_job_name_for_output(self):
        return self.set_output_name_checkbox.isChecked()

    @property
    def output_file_name(self):
        # Return the output file name only if the checkbox is unchecked and the field is not empty
        if not self.use_job_name_for_output:
            name = self.output_name_edit.text().strip()
            return name if name else None  # Return None if empty, job_name will be used
        return None  # Return None if checkbox is checked


class ParametersWidget:
    def __init__(self, *args, **kwargs):
        self.default_value = kwargs.get("default_value", False)
        self.min_value = kwargs.get("min_value", False)
        self.max_value = kwargs.get("max_value", False)
        self.group_layout_data: dict[str, dict[str, Any]] = kwargs.get(
            "group_layout_data", {}
        )
        self.widget_name = kwargs.get("widget_name", False)
        self.label_widget: QtWidgets.QLabel = kwargs.get("label_widget", False)
        self.group_widget: QtWidgets.QGroupBox = kwargs.get("group_widget", False)
        self.main_window: MainWindow = kwargs.get("main_window", False)
        self.line_edit: ParameterLineEdit | ParameterLineDecimalEdit | None = (
            None  # Only sliders have textbox currently
        )
        self.reset_default_button: QPushButton = False
        self.enable_refresh_frame = True  # This flag can be used to temporarily disable refreshing the frame when the widget value is changed


class SelectionBox(QtWidgets.QComboBox, ParametersWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ParametersWidget.__init__(self, *args, **kwargs)
        self.selection_values = kwargs.get("selection_values", [])
        self.currentTextChanged.connect(
            partial(
                common_widget_actions.show_hide_related_widgets,
                self.main_window,
                self,
                self.widget_name,
            )
        )

    def reset_to_default_value(self):
        # Check if selection values are dynamically retrieved
        if callable(self.selection_values) and callable(self.default_value):
            self.clear()
            self.addItems(self.selection_values())
            self.set_value(self.default_value())
        else:
            self.set_value(self.default_value)

    def set_value(self, value):
        resolved_value = value() if callable(value) else value
        data_index = self.findData(resolved_value)
        if data_index != -1:
            self.setCurrentIndex(data_index)
        else:
            self.setCurrentText(resolved_value)

    def showPopup(self):
        view = self.view()
        if view and self.count() > 0:
            view.setUniformItemSizes(True)
            view.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
            row_height = max(view.sizeHintForRow(0), self.sizeHint().height())
            frame = view.frameWidth() * 2
            desired_height = (row_height * self.count()) + frame
            popup_origin = self.mapToGlobal(QtCore.QPoint(0, 0))
            app = QtWidgets.QApplication.instance()
            screen = app.screenAt(popup_origin) if app else None
            if screen is None:
                screen = self.screen()
            available = (
                screen.availableGeometry() if screen else QtCore.QRect(0, 0, 800, 600)
            )
            space_below = available.bottom() - (popup_origin.y() + self.height()) - 8
            space_above = popup_origin.y() - available.top() - 8
            max_space = max(space_below, space_above, 0)

            if desired_height <= max(space_below, 0) or desired_height <= max(
                space_above, 0
            ):
                popup_height = desired_height
            else:
                popup_height = max(min(desired_height, max_space), row_height + frame)

            view.setMinimumHeight(popup_height)
            view.setMaximumHeight(popup_height)
        super().showPopup()

    def wheelEvent(self, event: QtGui.QWheelEvent):
        wheel_control_enabled = bool(
            self.main_window.control.get("SliderMouseWheelControlToggle", False)
        )
        ctrl_pressed = bool(
            QtWidgets.QApplication.keyboardModifiers()
            & QtCore.Qt.KeyboardModifier.ControlModifier
        )
        if not wheel_control_enabled and not ctrl_pressed:
            event.ignore()
            return
        super().wheelEvent(event)


_KV_RECALC_DENOISER_TOGGLES = frozenset(
    {
        "DenoiserUNetEnableBeforeRestorersToggle",
        "DenoiserAfterFirstRestorerToggle",
        "DenoiserAfterRestorersToggle",
    }
)


class ToggleButton(QtWidgets.QPushButton, ParametersWidget):
    _circle_position = None

    def __init__(
        self,
        bg_color="#000000",
        circle_color="#ffffff",
        active_color="#4facc9",
        default_value=False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        ParametersWidget.__init__(self, *args, **kwargs)

        self.setFixedSize(30, 15)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setCheckable(True)

        self._bg_color = bg_color
        self._circle_color = circle_color
        self._active_color = active_color
        self.default_value = bool(default_value)
        self._circle_position = 1  # Start position of the circle
        self.animation_curve = QtCore.QEasingCurve.OutCubic

        # Animation
        self.animation = QtCore.QPropertyAnimation(self, b"circle_position", self)
        self.animation.setDuration(300)  # Animation duration in milliseconds
        self.animation.setEasingCurve(self.animation_curve)

        self.toggled.connect(
            partial(
                common_widget_actions.show_hide_related_widgets,
                self.main_window,
                self,
                self.widget_name,
                None,
            )
        )

        # Check Denoiser pass enable toggles that actually affect K/V map loading
        if self.widget_name in _KV_RECALC_DENOISER_TOGGLES:
            self.toggled.connect(self._trigger_kv_recalc)

    def _trigger_kv_recalc(self, checked):
        """
        Forces the update of K/V Maps and refreshes the image if any target face
        still lacks a promoted K/V map after toggling a denoiser pass ON.
        Uses a QTimer fallback in case main_window.control was updated after toggled.
        """
        if (
            not checked
            or not getattr(self, "enable_refresh_frame", True)
            or getattr(self.main_window, "_batch_update_in_progress", False)
        ):
            return

        def delayed_recalc():
            if (
                not isValid(self)
                or not self.main_window
                or getattr(self.main_window, "_batch_update_in_progress", False)
            ):
                return
            if getattr(self.main_window, "_denoiser_kv_promoted_at_toggle", False):
                self.main_window._denoiser_kv_promoted_at_toggle = False
                return
            target_faces = getattr(self.main_window, "target_faces", None) or {}
            for face in target_faces.values():
                face.calculate_assigned_input_embedding()

            import app.ui.widgets.actions.common_actions as common_widget_actions

            common_widget_actions.refresh_frame(self.main_window)

        # 50 ms delay for PySide6
        QtCore.QTimer.singleShot(50, delayed_recalc)

    # Property for animation
    def _get_circle_position(self):
        return self._circle_position

    def _set_circle_position(self, pos: int):
        self._circle_position = pos
        self.update()  # Update the widget to trigger paintEvent

    circle_position = QtCore.Property(
        int, fget=_get_circle_position, fset=_set_circle_position
    )

    def start_animation(self):
        # Animate circle position when toggled
        start_pos = 1 if self.isChecked() else 15
        end_pos = 15 if self.isChecked() else 1

        self.animation.setStartValue(start_pos)
        self.animation.setEndValue(end_pos)
        self.animation.start()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)

        rect = QtCore.QRect(0, 0, self.width(), self.height())

        if self.isChecked():
            p.setBrush(QtGui.QColor(self._active_color))
            p.drawRoundedRect(
                0, 0, rect.width(), self.height(), self.height() / 2, self.height() / 2
            )
        else:
            p.setBrush(QtGui.QColor(self._bg_color))
            p.drawRoundedRect(
                0, 0, rect.width(), self.height(), self.height() / 2, self.height() / 2
            )

        # Draw the circle at the animated position
        p.setBrush(QtGui.QColor(self._circle_color))
        p.drawEllipse(self._circle_position, 1, 13, 13)

        p.end()

    def reset_to_default_value(self):
        self.setChecked(bool(self.default_value))

    # Custom method in all parameter widgets to set value
    def set_value(self, value):
        self.setChecked(value)


class ParameterSlider(QtWidgets.QSlider, ParametersWidget):
    valueCommitted = QtCore.Signal()

    def __init__(
        self,
        min_value=0,
        max_value=0,
        default_value=0,
        step_size=1,
        fixed_width=130,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        ParametersWidget.__init__(self, *args, **kwargs)
        self.min_value = int(min_value)
        self.max_value = int(max_value)
        self.step_size = int(step_size)
        self.default_value = int(default_value)

        # Debounce timer for handle_slider_moved
        self.debounce_timer = QtCore.QTimer()
        self.debounce_timer.setSingleShot(
            True
        )  # Assicura che il timer scatti una sola volta
        self.debounce_timer.timeout.connect(
            self.handle_slider_moved
        )  # Collega il timeout al metodo

        self.setMinimum(int(min_value))
        self.setMaximum(int(max_value))
        self.setValue(self.default_value)
        self.setOrientation(QtCore.Qt.Orientation.Horizontal)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Minimum
        )
        # Set a fixed width for the slider
        self.setFixedWidth(fixed_width)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover)

        # Connect sliderMoved with debounce
        self.sliderMoved.connect(self.start_debounce)

    def start_debounce(self):
        """Start debounce timer for slider movements."""
        self.debounce_timer.start(300)  # Attendi 300ms dopo lo spostamento dello slider

    def handle_slider_moved(self):
        """Handle the slider movement after debounce."""
        position = self.sliderPosition()  # Ottieni la posizione attuale dello slider
        # """Handle the slider movement (dragging) and set the correct value."""
        new_value = round(position / self.step_size) * self.step_size

        # Set the scaled value without firing line_edit signals mid-drag
        if self.line_edit:
            prev_blocked = self.line_edit.blockSignals(True)
            try:
                self.setValue(new_value)
            finally:
                self.line_edit.blockSignals(prev_blocked)
        else:
            self.setValue(new_value)

        # print(f"Slider moved to: {new_value}")  # Debugging: log the final value

    def _commit_user_value(self, value):
        """Set slider value from a direct user action (click/wheel/arrow/reset) and emit valueCommitted once."""
        self.debounce_timer.stop()
        if self.line_edit:
            prev_blocked = self.line_edit.blockSignals(True)
            try:
                self.setValue(value)
            finally:
                self.line_edit.blockSignals(prev_blocked)
        else:
            self.setValue(value)
        self.valueCommitted.emit()

    def reset_to_default_value(self):
        self._commit_user_value(int(self.default_value))

    # def value(self):
    #     # """Return the slider value as a float, scaled by the decimals."""
    #     return super().value()

    def setValue(self, value):
        """Set the slider value, scaling it from a float to the internal integer."""
        super().setValue(int(value))
        if self.line_edit:
            self.line_edit.set_value(
                int(value)
            )  # Aggiorna immediatamente il valore nel line edit

    def wheelEvent(self, event):
        """Override wheel event to define custom increments/decrements with the mouse wheel."""
        wheel_control_enabled = bool(
            self.main_window.control.get("SliderMouseWheelControlToggle", False)
        )
        ctrl_pressed = bool(
            QtWidgets.QApplication.keyboardModifiers()
            & QtCore.Qt.KeyboardModifier.ControlModifier
        )
        if not wheel_control_enabled and not ctrl_pressed:
            event.ignore()
            return

        num_steps = event.angleDelta().y() / 120  # 120 is one step of the wheel

        # Adjust the current value based on the number of steps
        current_value = self.value()

        # Calculate the new value based on the step size and num_steps
        new_value = current_value + (self.step_size * num_steps)

        # Ensure the new value is within the valid range
        new_value = min(max(new_value, self.min_value), self.max_value)

        # Update the slider's internal value (ensuring precision) and commit once
        self._commit_user_value(new_value)

        # Accept the event
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        """Override key press event to handle arrow key increments/decrements."""
        # Get the current value of the slider
        current_value = self.value()

        # Check which key is pressed
        if event.key() == QtCore.Qt.Key_Right:
            # Increment value by step_size when right arrow is pressed
            new_value = current_value + self.step_size
        elif event.key() == QtCore.Qt.Key_Left:
            # Decrement value by step_size when left arrow is pressed
            new_value = current_value - self.step_size
        else:
            # Pass the event to the base class if it's not an arrow key
            super().keyPressEvent(event)
            return

        # Ensure the new value is within the valid range
        new_value = min(max(new_value, self.min_value), self.max_value)

        # Set the new value to the slider and commit once
        self._commit_user_value(new_value)

        # Accept the event
        event.accept()

    def mousePressEvent(self, event):
        """Handle the mouse press event to update the slider value immediately."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._commit_user_value(self.pos_to_value(event.pos().x()))

        # Chiama il metodo della classe base per gestire il resto dell'evento
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        new_value = self.pos_to_value(event.pos().x())
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), f"{new_value}")
        super().mouseMoveEvent(event)

    def set_value(self, value):
        self.setValue(value)

    def pos_to_value(self, x) -> float:
        # Calcola la posizione cliccata lungo la barra dello slider
        new_position = QtWidgets.QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), x, self.width()
        )
        # Applica lo step size, arrotondando il valore allo step più vicino
        return round(new_position / self.step_size) * self.step_size


class ParameterDecimalSlider(QtWidgets.QSlider, ParametersWidget):
    valueCommitted = QtCore.Signal()

    def __init__(
        self,
        min_value=0.0,
        max_value=1.0,
        default_value=0.00,
        decimals=2,
        step_size=0.01,
        fixed_width=130,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        ParametersWidget.__init__(self, *args, **kwargs)

        # Ensure min, max, and default are floats
        min_value = float(min_value)
        max_value = float(max_value)
        default_value = float(default_value)

        # Store step size and decimal precision
        self.step_size = step_size
        self.decimals = decimals

        # Debounce timer for handle_slider_moved
        self.debounce_timer = QtCore.QTimer()
        self.debounce_timer.setSingleShot(
            True
        )  # Assicura che il timer scatti una sola volta
        self.debounce_timer.timeout.connect(
            self.handle_slider_moved
        )  # Collega il timeout al metodo

        # Scale values for internal handling (to manage decimals)
        self.scale_factor = 10**self.decimals
        self.min_value = int(min_value * self.scale_factor)
        self.max_value = int(max_value * self.scale_factor)
        self.default_value = int(default_value * self.scale_factor)

        # Set slider properties
        self.setMinimum(self.min_value)
        self.setMaximum(self.max_value)
        self.setValue(float(self.default_value) / self.scale_factor)
        self.setOrientation(QtCore.Qt.Orientation.Horizontal)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Minimum
        )
        self.setFixedWidth(fixed_width)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover)

        # Connect sliderMoved with debounce
        self.sliderMoved.connect(self.start_debounce)

    def start_debounce(self):
        """Start debounce timer for slider movements."""
        self.debounce_timer.start(300)  # Attendi 300ms dopo lo spostamento dello slider

    def handle_slider_moved(self):
        """Handle the slider movement after debounce."""
        position = self.sliderPosition()  # Ottieni la posizione attuale dello slider
        new_value = position / self.scale_factor
        new_value = round(new_value / self.step_size) * self.step_size

        # Imposta il nuovo valore without firing line_edit signals mid-drag
        if self.line_edit:
            prev_blocked = self.line_edit.blockSignals(True)
            try:
                self.setValue(new_value)
            finally:
                self.line_edit.blockSignals(prev_blocked)
        else:
            self.setValue(new_value)

        # print(f"Slider moved to: {new_value}")  # Debugging: log the final value

    def _commit_user_value(self, value):
        """Set decimal slider value from a direct user action (click/wheel/arrow/reset) and emit valueCommitted once."""
        self.debounce_timer.stop()
        if self.line_edit:
            prev_blocked = self.line_edit.blockSignals(True)
            try:
                self.setValue(value)
            finally:
                self.line_edit.blockSignals(prev_blocked)
        else:
            self.setValue(value)
        self.valueCommitted.emit()

    def reset_to_default_value(self):
        """Reset the slider to its default value."""
        self._commit_user_value(float(self.default_value) / self.scale_factor)

    def value(self):
        """Return the slider value as a float, scaled by the decimals."""
        return super().value() / self.scale_factor

    def setValue(self, value):
        """Set the slider value, scaling it from a float to the internal integer."""
        # Arrotonda il valore a 2 decimali, come specificato in decimals
        value = round(value, self.decimals)

        # Moltiplica per il fattore di scala e arrotonda prima di convertirlo in intero
        scaled_value = int(round(float(value) * float(self.scale_factor)))

        super().setValue(scaled_value)
        if self.line_edit:
            self.line_edit.set_value(float(value))

    def wheelEvent(self, event):
        """Override wheel event to define custom increments/decrements with the mouse wheel."""
        wheel_control_enabled = bool(
            self.main_window.control.get("SliderMouseWheelControlToggle", False)
        )
        ctrl_pressed = bool(
            QtWidgets.QApplication.keyboardModifiers()
            & QtCore.Qt.KeyboardModifier.ControlModifier
        )
        if not wheel_control_enabled and not ctrl_pressed:
            event.ignore()
            return

        num_steps = event.angleDelta().y() / 120  # 120 is one step of the wheel

        # Adjust the current value based on the number of steps
        current_value = self.value()

        # Calculate the new value based on the step size and num_steps
        new_value = current_value + (self.step_size * num_steps)

        # Ensure the new value is within the valid range
        new_value = min(
            max(round(new_value, self.decimals), self.min_value / self.scale_factor),
            self.max_value / self.scale_factor,
        )

        # Update the slider's internal value (ensuring precision) and commit once
        self._commit_user_value(new_value)

        # Accept the event
        event.accept()

    def keyPressEvent(self, event):
        """Override key press event to handle arrow key increments/decrements."""
        # Get the current value of the slider
        current_value = self.value()

        # Check which key is pressed
        if event.key() == QtCore.Qt.Key_Right:
            # Increment value by step_size when right arrow is pressed
            new_value = current_value + self.step_size
        elif event.key() == QtCore.Qt.Key_Left:
            # Decrement value by step_size when left arrow is pressed
            new_value = current_value - self.step_size
        else:
            # Pass the event to the base class if it's not an arrow key
            super().keyPressEvent(event)
            return

        # Ensure the new value is within the valid range
        new_value = min(
            max(round(new_value, self.decimals), self.min_value / self.scale_factor),
            self.max_value / self.scale_factor,
        )

        # Set the new value to the slider and commit once
        self._commit_user_value(new_value)

        # Accept the event
        event.accept()

    def mousePressEvent(self, event):
        """Handle the mouse press event to update the slider value immediately."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._commit_user_value(self.pos_to_value(event.pos().x()))

        # Chiama il metodo della classe base per gestire il resto dell'evento
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        new_value = self.pos_to_value(event.pos().x())
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), f"{new_value}")
        super().mouseMoveEvent(event)

    def set_value(self, value):
        self.setValue(value)

    def pos_to_value(self, x) -> float:
        new_position = QtWidgets.QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), x, self.width()
        )

        # Converti la nuova posizione nello spazio decimale
        new_value = new_position / self.scale_factor

        # Applica lo step size, arrotondando il valore allo step più vicino
        new_value = round(new_value / self.step_size) * self.step_size

        # Imposta il nuovo valore con la precisione corretta
        return round(new_value, self.decimals)


class ParameterLineEdit(QtWidgets.QLineEdit):
    def __init__(
        self,
        min_value: int,
        max_value: int,
        default_value: str,
        fixed_width: int = 38,
        max_length: int = 3,
        alignment: int = 1,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        effective_max_len = max(
            int(max_length), len(str(int(min_value))), len(str(int(max_value)))
        )
        effective_width = (
            max(int(fixed_width), 44) if effective_max_len >= 4 else int(fixed_width)
        )
        self.setFixedWidth(effective_width)  # Make the line edit narrower
        self.setMaxLength(effective_max_len)
        self.setValidator(
            QtGui.QIntValidator(min_value, max_value)
        )  # Restrict input to numbers

        # Optional: Align text to the right for better readability
        if alignment == 0:
            self.setAlignment(QtGui.Qt.AlignLeft)
        elif alignment == 1:
            self.setAlignment(QtGui.Qt.AlignCenter)
        else:
            self.setAlignment(QtGui.Qt.AlignRight)

        self.setText(default_value)

    def set_value(self, value: int):
        """Set the line edit's value."""
        self.setText(str(value))


class ParameterLineDecimalEdit(QtWidgets.QLineEdit):
    def __init__(
        self,
        min_value: float,
        max_value: float,
        default_value: str,
        decimals: int = 2,
        step_size=0.01,
        fixed_width: int = 38,
        max_length: int = 5,
        alignment: int = 1,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.setFixedWidth(fixed_width)  # Adjust the width for decimal numbers
        self.decimals = decimals
        self.step_size = step_size
        self.min_value = min_value
        self.max_value = max_value
        float_default_value = float(default_value)
        self.setMaxLength(max_length)
        self.setValidator(QtGui.QDoubleValidator(min_value, max_value, decimals))
        # Optional: Align text to the right for better readability
        if alignment == 0:
            self.setAlignment(QtGui.Qt.AlignLeft)
        elif alignment == 1:
            self.setAlignment(QtGui.Qt.AlignCenter)
        else:
            self.setAlignment(QtGui.Qt.AlignRight)
        self.setText(f"{float_default_value:.{self.decimals}f}")

    def set_value(self, value: float):
        """Set the line edit's value with proper handling for step size and rounding."""
        # Clamp the value to ensure it's within min and max range
        new_value = max(min(value, self.max_value), self.min_value)

        # Round the value to the nearest step size
        rounded_value = round(new_value / self.step_size) * self.step_size

        # Ensure the value is rounded to the specified number of decimals
        rounded_value = round(rounded_value, self.decimals)

        # Ensure the formatted value has exactly 'self.decimals' decimal places, even for negative numbers
        format_string = f"{{:.{self.decimals}f}}"

        formatted_value = format_string.format(rounded_value)

        # Set the text with the correct number of decimal places
        self.setText(formatted_value)

    def get_value(self) -> float:
        """Get the current value from the line edit."""
        return float(self.text())


class ParameterText(QtWidgets.QLineEdit, ParametersWidget):
    def __init__(
        self,
        default_value: str,
        fixed_width: int = 130,
        max_length: int = 500,
        alignment: int = 0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        ParametersWidget.__init__(self, *args, **kwargs)
        self.data_type = kwargs.get("data_type")
        self.exec_function = kwargs.get("exec_function")
        self.exec_function_args = kwargs.get("exec_function_args", [])

        self.setFixedWidth(fixed_width)  # Make the line edit narrower
        self.setMaxLength(max_length)
        self.default_value = default_value

        # Optional: Align text to the right for better readability
        if alignment == 0:
            self.setAlignment(QtGui.Qt.AlignLeft)
        elif alignment == 1:
            self.setAlignment(QtGui.Qt.AlignCenter)
        else:
            self.setAlignment(QtGui.Qt.AlignRight)

        # Set the initial text to the default value
        self.setText(self.default_value)

    def reset_to_default_value(self):
        """Reset the line edit to its default value."""
        self.setText(self.default_value)
        if self.data_type == "parameter":
            common_widget_actions.update_parameter(
                self.main_window,
                self.widget_name,
                self.text(),
                enable_refresh_frame=self.enable_refresh_frame,
            )
        else:
            common_widget_actions.update_control(
                self.main_window,
                self.widget_name,
                self.text(),
                exec_function=self.exec_function,
                exec_function_args=self.exec_function_args,
                enable_refresh_frame=self.enable_refresh_frame,
            )

    def focusOutEvent(self, event):
        """Handle the focus out event (when the QLineEdit loses focus)."""
        if self.data_type == "parameter":
            common_widget_actions.update_parameter(
                self.main_window,
                self.widget_name,
                self.text(),
                enable_refresh_frame=self.enable_refresh_frame,
            )
        else:
            common_widget_actions.update_control(
                self.main_window,
                self.widget_name,
                self.text(),
                exec_function=self.exec_function,
                exec_function_args=self.exec_function_args,
                enable_refresh_frame=self.enable_refresh_frame,
            )

        # Call the base class method to ensure normal behavior
        super().focusOutEvent(event)

    def set_value(self, value):
        self.setText(value)


class ParameterResetDefaultButton(QtWidgets.QPushButton):
    def __init__(
        self,
        related_widget: ParameterSlider | ParameterDecimalSlider | SelectionBox,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.related_widget = related_widget
        button_icon = QtGui.QIcon(QtGui.QPixmap(":/media/media/reset_default.png"))
        self.setIcon(button_icon)
        self.setFixedWidth(30)  # Make the line edit narrower
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("Reset to default value")

        self.clicked.connect(related_widget.reset_to_default_value)


class SectionHeaderButton(QtWidgets.QPushButton):
    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(title, parent)
        self._indicator_angle: float = 90.0 if expanded else 0.0
        self._fixed_height = 24
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFlat(True)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.setFixedHeight(self._fixed_height)
        self.setText("")
        self.setStyleSheet("QPushButton {border: none;background: transparent;}")
        self._title = title

    def _get_indicator_angle(self) -> float:
        return self._indicator_angle

    def _set_indicator_angle(self, angle: float):
        self._indicator_angle = angle
        self.update()

    indicator_angle = QtCore.Property(
        float,
        fget=_get_indicator_angle,
        fset=_set_indicator_angle,
    )

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        background_rect = self.rect().adjusted(0, 0, -1, -1)
        background_color = self.palette().buttonText().color()
        background_color.setAlpha(20 if self.underMouse() else 10)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(background_color)
        painter.drawRoundedRect(background_rect, 4, 4)

        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(self.palette().buttonText())

        triangle = QtGui.QPolygonF(
            [
                QtCore.QPointF(-3.5, -4.5),
                QtCore.QPointF(-3.5, 4.5),
                QtCore.QPointF(4.5, 0),
            ]
        )
        center = QtCore.QPointF(11, self.height() / 2)
        painter.translate(center)
        painter.rotate(self._indicator_angle)
        painter.drawPolygon(triangle)
        painter.resetTransform()

        text_rect = self.rect().adjusted(24, 0, -8, 0)
        painter.setPen(self.palette().buttonText().color())
        font = painter.font()
        font.setWeight(QtGui.QFont.Weight.Bold)
        painter.setFont(font)
        painter.drawText(
            text_rect,
            QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
            self._title,
        )
        painter.end()


class CollapsibleSection(QtWidgets.QWidget):
    _expanded_layout_spacing = 2
    _collapsed_layout_spacing = 0
    _expanded_bottom_margin = 2
    _collapsed_bottom_margin = 2

    def __init__(
        self,
        main_window: "MainWindow",
        title: str,
        section_id: str,
        expanded: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.main_window = main_window
        self.section_id = section_id
        self._expanded = expanded

        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Maximum,
        )

        self.header_button = SectionHeaderButton(title, expanded=expanded, parent=self)
        self.header_button.clicked.connect(
            lambda _checked=False: self.toggle_expanded()
        )

        self.content_widget = QtWidgets.QWidget(self)
        self.content_widget.setVisible(expanded)
        self.content_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Maximum,
        )

        self.indicator_animation = QtCore.QPropertyAnimation(
            self.header_button, b"indicator_angle", self
        )
        self.indicator_animation.setDuration(160)
        self.indicator_animation.setEasingCurve(QtCore.QEasingCurve.Type.OutCubic)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, self._expanded_bottom_margin)
        layout.setSpacing(self._expanded_layout_spacing)
        layout.addWidget(self.header_button)
        layout.addWidget(self.content_widget)
        self._apply_layout_mode(expanded)

    def content_layout(self) -> QtWidgets.QVBoxLayout:
        existing_layout = self.content_widget.layout()
        if existing_layout is None:
            content_layout = QtWidgets.QVBoxLayout(self.content_widget)
            content_layout.setContentsMargins(0, 0, 0, 0)
            content_layout.setSpacing(0)
            return content_layout
        return existing_layout

    def is_expanded(self) -> bool:
        return self._expanded

    def _collapsed_height(self) -> int:
        margins = self.layout().contentsMargins()
        return margins.top() + self.header_button.height() + margins.bottom()

    def _collapsed_size(self) -> QtCore.QSize:
        return QtCore.QSize(0, self._collapsed_height())

    def _apply_layout_mode(self, expanded: bool) -> None:
        layout = self.layout()
        if expanded:
            layout.setContentsMargins(0, 0, 0, self._expanded_bottom_margin)
            layout.setSpacing(self._expanded_layout_spacing)
            self.content_widget.setVisible(True)
            self.content_widget.setMinimumHeight(0)
            self.content_widget.setMaximumHeight(16777215)
        else:
            layout.setContentsMargins(0, 0, 0, self._collapsed_bottom_margin)
            layout.setSpacing(self._collapsed_layout_spacing)
            self.content_widget.setVisible(False)
            self.content_widget.setMinimumHeight(0)
            self.content_widget.setMaximumHeight(0)
        self.content_widget.updateGeometry()
        layout.invalidate()
        layout.activate()

    def minimumSizeHint(self) -> QtCore.QSize:
        if not self._expanded:
            return self._collapsed_size()
        return super().minimumSizeHint()

    def sizeHint(self) -> QtCore.QSize:
        if not self._expanded:
            return self._collapsed_size()
        return super().sizeHint()

    def set_expanded(
        self,
        expanded: bool,
        animate: bool = True,
        update_state: bool = True,
    ):
        expanded = bool(expanded)
        previous_state = self._expanded
        self._expanded = expanded

        self._apply_layout_mode(expanded)
        self.adjustSize()
        self.updateGeometry()
        parent_layout = self.parentWidget().layout() if self.parentWidget() else None
        if parent_layout is not None:
            parent_layout.invalidate()
            parent_layout.activate()

        start_angle = 90 if previous_state else 0
        end_angle = 90 if expanded else 0
        if animate:
            self.indicator_animation.stop()
            self.indicator_animation.setStartValue(start_angle)
            self.indicator_animation.setEndValue(end_angle)
            self.indicator_animation.start()
        else:
            self.header_button.indicator_angle = end_angle

        if update_state:
            self.main_window.parameter_section_states[self.section_id] = expanded

    def toggle_expanded(self):
        self.set_expanded(not self._expanded)
