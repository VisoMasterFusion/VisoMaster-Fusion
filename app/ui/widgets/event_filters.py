import os
from typing import TYPE_CHECKING

from PySide6 import QtWidgets, QtGui, QtCore
from app.ui.widgets.actions import list_view_actions
from app.ui.widgets.actions import video_control_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


class GraphicsViewEventFilter(QtCore.QObject):
    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(self, graphics_object: QtWidgets.QGraphicsView, event):
        if event.type() == QtCore.QEvent.Type.MouseButtonPress:
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                self.main_window.buttonMediaPlay.click()
                # You can emit a signal or call another function here
                return True  # Mark the event as handled
        return False  # Pass the event to the original handler


class videoSeekSliderLineEditEventFilter(QtCore.QObject):
    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(self, line_edit: QtWidgets.QLineEdit, event):
        if event.type() == QtCore.QEvent.KeyPress:
            # Check if the pressed key is Enter/Return
            if event.key() in (QtCore.Qt.Key_Enter, QtCore.Qt.Key_Return):
                if video_control_actions.is_issue_scan_active(self.main_window):
                    return True
                new_value = line_edit.text().strip()
                max_frame_number = max(
                    0, int(self.main_window.video_processor.max_frame_number)
                )
                # Reset the line edit value to the slider value if empty or non-numeric
                if not new_value:
                    parsed_value = int(self.main_window.videoSeekSlider.value())
                else:
                    try:
                        parsed_value = int(new_value)
                    except ValueError:
                        parsed_value = int(self.main_window.videoSeekSlider.value())
                parsed_value = max(0, min(parsed_value, max_frame_number))
                # Update values of line edit and slider
                line_edit.setText(str(parsed_value))
                self.main_window.videoSeekSlider.setValue(parsed_value)
                self.main_window.video_processor.process_current_frame()  # Process the current frame

                return True
        return False


class VideoSeekSliderEventFilter(QtCore.QObject):
    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(self, slider, event):
        if event.type() == QtCore.QEvent.Type.KeyPress:
            if event.key() == QtCore.Qt.Key_Right:
                # Force strictly 1 frame advance through our controlled pipeline
                video_control_actions.advance_video_slider_by_n_frames(
                    self.main_window, 1
                )
                return True  # Stop QT from applying default values

            elif event.key() == QtCore.Qt.Key_Left:
                # Force strictly 1 frame rewind through our controlled pipeline
                video_control_actions.rewind_video_slider_by_n_frames(
                    self.main_window, 1
                )
                return True  # Stop QT from applying default values

        elif event.type() == QtCore.QEvent.Type.Wheel:
            # Intercept mousewheel to use FrameSkipStepSlider logic
            delta = event.angleDelta().y()
            if delta > 0:
                # If wheel up (Advance)
                video_control_actions.advance_video_slider_by_n_frames(self.main_window)
            elif delta < 0:
                # If wheel down (Rewind)
                video_control_actions.rewind_video_slider_by_n_frames(self.main_window)

            return True  # Stop QT from applying default values

        # For other events, use the default behavior
        return super().eventFilter(slider, event)


class DockDropEventFilter(QtCore.QObject):
    """Forwards file/folder drag-and-drop onto an entire dock widget."""

    def __init__(self, on_paths_dropped, parent=None):
        super().__init__(parent)
        self._on_paths_dropped = on_paths_dropped

    def eventFilter(self, watched, event):
        ev_type = event.type()
        if ev_type in (
            QtCore.QEvent.Type.DragEnter,
            QtCore.QEvent.Type.DragMove,
        ):
            mime = event.mimeData()
            if mime is not None and mime.hasUrls():
                if any(u.isLocalFile() for u in mime.urls()):
                    event.acceptProposedAction()
                    return True
        elif ev_type == QtCore.QEvent.Type.Drop:
            mime = event.mimeData()
            if mime is not None and mime.hasUrls():
                paths = [
                    p
                    for u in mime.urls()
                    if u.isLocalFile() and (p := u.toLocalFile()) and os.path.exists(p)
                ]
                if paths:
                    self._on_paths_dropped(paths)
                    event.acceptProposedAction()
                    return True
        return False


class ListWidgetEventFilter(QtCore.QObject):
    """Handles empty-list click-to-browse fallback when legacy lists are used."""

    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(
        self,
        list_widget: QtWidgets.QListWidget,
        event: QtCore.QEvent | QtGui.QDropEvent | QtGui.QMouseEvent,
    ):
        # During application shutdown, Qt deletes the C++ widgets before the
        # Python wrappers; events may still fire on this filter while the
        # underlying QListWidget / its viewport have already been destroyed.
        try:
            target_videos_list = self.main_window.targetVideosList
            target_videos_viewport = target_videos_list.viewport()
            input_faces_list = self.main_window.inputFacesList
            input_faces_viewport = input_faces_list.viewport()
        except RuntimeError:
            return False

        # Drag-and-drop on SortableListWidget is handled directly by
        # SortableListWidget.pathsDropped and DockDropEventFilter.
        if list_widget == target_videos_list or list_widget == target_videos_viewport:
            if event.type() == QtCore.QEvent.Type.MouseButtonPress:
                if (
                    event.button() == QtCore.Qt.MouseButton.LeftButton
                    and not self.main_window.target_videos
                    and target_videos_list.count() == 0
                ):
                    list_view_actions.select_target_medias(self.main_window, "folder")

        elif list_widget == input_faces_list or list_widget == input_faces_viewport:
            if event.type() == QtCore.QEvent.Type.MouseButtonPress:
                if (
                    event.button() == QtCore.Qt.MouseButton.LeftButton
                    and not self.main_window.input_faces
                    and input_faces_list.count() == 0
                ):
                    list_view_actions.select_input_face_images(
                        self.main_window, "folder"
                    )
        return super().eventFilter(list_widget, event)
