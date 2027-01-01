from typing import Any, TYPE_CHECKING, TypedDict, cast

import copy
from functools import partial
import os
from pathlib import Path
import time
import traceback

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QMenu
from shiboken6 import isValid
import cv2
import numpy
from PIL import Image
from PySide6 import QtGui, QtWidgets, QtCore

from app.helpers.typing_helper import (
    ControlTypes,
    FacesParametersTypes,
    MarkerData,
    ParametersTypes,
)
from app.helpers.miscellaneous import get_video_rotation
from app.processors.step_times import step_times

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow
import app.helpers.miscellaneous as misc_helpers
from app.ui.widgets.actions import common_actions as common_widget_actions
from app.ui.widgets.actions import graphics_view_actions
import app.ui.widgets.actions.layout_actions as layout_actions
from app.ui.widgets.actions import card_actions, face_set_actions
from app.ui.widgets import widget_components
from app.ui.widgets import ui_workers


def _is_valid_qobject(obj: Any) -> bool:
    if obj is None:
        return False
    qobj_cls = getattr(QtCore, "QObject", None)
    if isinstance(qobj_cls, type) and isinstance(obj, qobj_cls):
        return bool(isValid(obj))
    return True


def _get_selected_embedding_name(main_window: "MainWindow") -> str:
    target_face_button = getattr(main_window, "cur_selected_target_face_button", None)
    if target_face_button is not None and not _is_valid_qobject(target_face_button):
        main_window.cur_selected_target_face_button = None
        return ""
    assigned_embeddings = (
        getattr(target_face_button, "assigned_merged_embeddings", None)
        if target_face_button
        else None
    )
    embedding_id = (
        next(iter(assigned_embeddings), None) if assigned_embeddings else None
    )
    if embedding_id is not None:
        from app.ui.widgets.actions import list_view_actions

        all_embeddings = list_view_actions.get_all_merged_embeddings(main_window)
        embedding_button = all_embeddings.get(embedding_id)
    else:
        embedding_button = None
    return (
        str(getattr(embedding_button, "embedding_name", "")).strip()
        if embedding_button is not None
        else ""
    )


def _get_target_media_root(main_window: "MainWindow") -> str:
    target_path_line_edit = getattr(main_window, "targetVideosPathLineEdit", None)
    if target_path_line_edit is not None and hasattr(target_path_line_edit, "text"):
        root = str(target_path_line_edit.text() or "").strip()
        if root:
            return os.path.abspath(root)
    fallback = str(
        getattr(main_window, "last_target_media_folder_path", "") or ""
    ).strip()
    return os.path.abspath(fallback) if fallback else ""


def _get_relative_source_parent(media_path: str, source_root: str) -> str:
    if not media_path or not source_root:
        return ""
    try:
        media_parent = os.path.abspath(os.path.dirname(str(media_path)))
        root_abs = os.path.abspath(source_root)
        common = os.path.commonpath([media_parent, root_abs])
        if os.path.normcase(common) != os.path.normcase(root_abs):
            return ""
        relative_parent = os.path.relpath(media_parent, root_abs)
        if relative_parent in ("", ".") or relative_parent.startswith(".."):
            return ""
        return relative_parent
    except Exception:
        return ""


def resolve_output_folder(main_window: "MainWindow", media_path: str) -> str:
    output_folder = str(main_window.control.get("OutputMediaFolder", "")).strip()

    if main_window.control.get("OutputToTargetLocationToggle", False):
        output_folder = os.path.dirname(str(media_path))
    elif main_window.control.get("PreserveOutputDirectoryStructureToggle", False):
        source_root = _get_target_media_root(main_window)
        relative_parent = _get_relative_source_parent(media_path, source_root)
        if relative_parent:
            output_folder = os.path.join(output_folder, relative_parent)

    if main_window.control.get("ClusterOutputBySourceToggle", False):
        embedding_name = _get_selected_embedding_name(main_window)
        if embedding_name:
            output_folder = os.path.join(output_folder, embedding_name)

    return output_folder


def set_up_video_seek_line_edit(main_window: "MainWindow"):
    """Configures the video seek line-edit widget: centres text and restricts input to valid frame numbers."""
    video_processor = main_window.video_processor
    videoSeekLineEdit = main_window.videoSeekLineEdit
    videoSeekLineEdit.setAlignment(QtCore.Qt.AlignCenter)
    videoSeekLineEdit.setText("0")
    videoSeekLineEdit.setValidator(
        QtGui.QIntValidator(0, video_processor.max_frame_number)
    )  # Restrict input to numbers


def update_video_time_line_edit(
    main_window: "MainWindow", current_frame_number: int | None = None
) -> None:
    video_time_line_edit = getattr(main_window, "videoTimeLineEdit", None)
    if video_time_line_edit is None:
        return

    if current_frame_number is None:
        current_frame_number = int(
            getattr(main_window.videoSeekSlider, "value", lambda: 0)()
        )

    fps = float(getattr(main_window.video_processor, "fps", 0.0) or 0.0)

    # When FPS-cap recording is active, the slider and UI are in source-frame
    # space (Approach 2). Use the source FPS for time calculations to avoid
    # inflating displayed time when an output FPS cap is lower than the
    # original source FPS.
    vp = getattr(main_window, "video_processor", None)

    # Initialize as float to guarantee type stability for downstream math and logic
    source_fps: float = 0.0
    if vp is not None:
        source_fps = float(getattr(vp, "recording_source_fps", 0.0) or 0.0)

    if getattr(vp, "_used_ffmpeg_cap", False) and source_fps > 0.0:
        fps_to_use = source_fps
    else:
        fps_to_use = fps

    total_seconds = (
        max(0.0, float(current_frame_number) / fps_to_use) if fps_to_use > 0.0 else 0.0
    )

    minutes = int(total_seconds // 60)
    seconds = int(total_seconds % 60)
    formatted_time = f"{minutes:02d}:{seconds:02d}"
    if video_time_line_edit.text() != formatted_time:
        video_time_line_edit.setText(formatted_time)


def set_up_timeline_zoom(main_window: "MainWindow"):
    """
    Configures the timeline zoom slider and dynamically adjusts the video seek slider's physical width.
    Uses an exponential mapping formula for fine-grained control.
    Uses a deferred connection to ensure the dynamically generated settings slider exists before binding.
    """
    from PySide6 import QtCore

    zoom_slider = getattr(main_window, "timelineZoomSlider", None)
    scroll_area = getattr(main_window, "timelineScrollArea", None)
    zoom_label = getattr(main_window, "zoomLabel", None)

    if not zoom_slider or not scroll_area:
        print("[WARN] Timeline zoom widgets not found in UI. Skipping setup.")
        return

    SLIDER_RESOLUTION = 1000  # Abstract linear steps for the physical QSlider
    zoom_slider.calculated_max_zoom = 100.0

    def get_target_frames() -> int:
        """Safely fetches the current target frames from the control dict."""
        target = int(main_window.control.get("VideoSeekMaxFrameSlider", 20))
        return max(1, target)

    def recalculate_max_zoom(max_frames: int) -> float:
        """Calculates the absolute maximum zoom percentage based on video length and user settings."""
        target_frames = get_target_frames()
        if max_frames <= target_frames:
            return 100.0
        return (max_frames / target_frames) * 100.0

    def on_video_duration_changed(max_frames: int) -> None:
        """Triggered when a new video loads. Resets the zoom state to x1.0."""
        zoom_slider.calculated_max_zoom = recalculate_max_zoom(max_frames)

        zoom_slider.blockSignals(True)
        zoom_slider.setRange(0, SLIDER_RESOLUTION)
        zoom_slider.setValue(0)
        zoom_slider.blockSignals(False)

        if zoom_label:
            zoom_label.setText("Zoom - x1.0")

        main_window.timelineContainer.setMinimumWidth(0)

    def on_settings_changed(*args) -> None:
        """Triggered instantly when the user adjusts the Max Frames setting slider."""
        # Force an update of the control dictionary directly from the widget to ensure perfection
        settings_slider = getattr(main_window, "parameter_widgets", {}).get(
            "VideoSeekMaxFrameSlider"
        )
        if settings_slider:
            main_window.control["VideoSeekMaxFrameSlider"] = settings_slider.value()
        elif args and isinstance(args[0], int):
            main_window.control["VideoSeekMaxFrameSlider"] = args[0]

        max_frames = main_window.videoSeekSlider.maximum()
        zoom_slider.calculated_max_zoom = recalculate_max_zoom(max_frames)

        # Force the timeline to visually update its width immediately
        on_zoom_changed(zoom_slider.value())

    # Because parameter_widgets are generated dynamically after core UI initialization,
    # we must wait a fraction of a second for the Settings tab to finish building itself.
    def connect_dynamic_settings():
        settings_slider = getattr(main_window, "parameter_widgets", {}).get(
            "VideoSeekMaxFrameSlider"
        )
        if settings_slider and hasattr(settings_slider, "valueChanged"):
            settings_slider.valueChanged.connect(on_settings_changed)
            # print("[SUCCESS] Successfully hooked VideoSeekMaxFrameSlider into the timeline zoom engine.")
        else:
            print(
                "[WARN] VideoSeekMaxFrameSlider still not found. Real-time timeline sync disabled."
            )

    # Wait 500ms after startup to connect the signal
    QtCore.QTimer.singleShot(500, connect_dynamic_settings)

    # Expose the manual refresh hook just in case
    main_window.refresh_timeline_zoom = on_settings_changed

    # We use the native Qt signal emitted whenever setMaximum() or setRange() is called on the slider.
    main_window.videoSeekSlider.rangeChanged.connect(
        lambda min_val, max_val: on_video_duration_changed(max_val)
    )

    # Initialize bounds for the currently loaded video
    on_video_duration_changed(main_window.videoSeekSlider.maximum())

    def on_zoom_changed(slider_val: int) -> None:
        video_processor = getattr(main_window, "video_processor", None)
        if not video_processor or video_processor.max_frame_number <= 0:
            return

        # --- EXPONENTIAL MATH MAPPING ---
        min_z = 100.0
        max_z = getattr(zoom_slider, "calculated_max_zoom", 100.0)

        if max_z <= min_z:
            actual_zoom = min_z
        else:
            exponent = slider_val / float(SLIDER_RESOLUTION)
            actual_zoom = min_z * ((max_z / min_z) ** exponent)

        multiplier = actual_zoom / 100.0

        if zoom_label:
            zoom_label.setText(f"Zoom - x{multiplier:.1f}")

        # 1. Store the relative mathematical position of the current frame
        current_val = main_window.videoSeekSlider.value()
        max_val = main_window.videoSeekSlider.maximum()
        relative_pos = current_val / max(1, max_val)

        # 2. Calculate base width from the scroll area viewport
        viewport_width = scroll_area.viewport().width()
        if viewport_width < 100:
            viewport_width = 800

        # 3. Apply new physical width using the EXPONENTIAL zoom value
        # Clamp to QWIDGETSIZE_MAX (16777215) to avoid Qt geometry overflow.
        new_width = max(0, min(int(viewport_width * (actual_zoom / 100.0)), 16_777_215))
        main_window.timelineContainer.setMinimumWidth(new_width)

        # 4. Adjust the horizontal scrollbar to stay centered on the playhead
        scrollbar = scroll_area.horizontalScrollBar()
        target_scroll_pos = int((new_width * relative_pos) - (viewport_width / 2))
        scrollbar.setValue(max(0, target_scroll_pos))

    zoom_slider.valueChanged.connect(on_zoom_changed)


def add_video_slider_marker(main_window: "MainWindow"):
    """
    Adds a standard parameter marker at the current slider position.

    Requires a video to be loaded and at least one target face to be present.
    Shows an error message box if either precondition is not met, or if a marker
    already exists at that position.
    """
    if common_widget_actions.recording_parameters_locked(
        main_window
    ) or block_if_issue_scan_active(main_window, "add a marker"):
        return

    if (
        not isinstance(
            main_window.selected_video_button, widget_components.TargetMediaCardButton
        )
        or main_window.selected_video_button.file_type != "video"
    ):
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Markers Not Available",
            "Markers can only be used for videos!",
            main_window.videoSeekSlider,
        )
        return

    current_position = int(main_window.videoSeekSlider.value())

    if not main_window.target_faces:
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "No Target Face Found",
            "You need to have at least one target face to create a marker",
            main_window.videoSeekSlider,
        )
    elif main_window.markers.get(current_position):
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Marker Already Exists!",
            "A Marker already exists for this position!",
            main_window.videoSeekSlider,
        )
    else:
        # Deepcopy both parameters and control to guarantee total memory
        # isolation and prevent state bleeding across timeline boundaries.
        control_snapshot = copy.deepcopy(main_window.control)

        # Remove environment/output specific keys from the snapshot.
        # These settings dictate global I/O state for the batch/render session
        # and must never be tied to specific timeline frames.
        for key in PROTECTED_MARKER_CONTROL_KEYS:
            control_snapshot.pop(key, None)

        add_marker(
            main_window,
            copy.deepcopy(main_window.parameters),
            control_snapshot,
            current_position,
        )


def show_add_marker_menu(main_window: "MainWindow"):
    """Shows a context menu for adding different types of markers."""
    if common_widget_actions.recording_parameters_locked(
        main_window
    ) or block_if_issue_scan_active(main_window, "edit scan markers"):
        return

    if (
        not isinstance(
            main_window.selected_video_button, widget_components.TargetMediaCardButton
        )
        or main_window.selected_video_button.file_type != "video"
    ):
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Markers Not Available",
            "Markers can only be used for videos!",
            main_window.videoSeekSlider,
        )
        return

    button = main_window.addMarkerButton
    menu = QMenu(main_window)

    # Action for standard marker
    add_standard_action = menu.addAction("Add Standard Marker")
    add_standard_action.triggered.connect(lambda: add_video_slider_marker(main_window))

    menu.addSeparator()

    # Determine if the next action should be adding a start or an end marker
    can_add_start = True
    can_add_end = False
    if main_window.job_marker_pairs:
        last_pair = main_window.job_marker_pairs[-1]
        if last_pair[1] is None:  # Last pair is incomplete (start set, end not set)
            can_add_start = False
            can_add_end = True

    # Action for job start marker
    set_start_action = menu.addAction("Add Record Start Marker")
    set_start_action.triggered.connect(lambda: set_job_start_frame(main_window))
    set_start_action.setEnabled(can_add_start)

    # Action for job end marker
    set_end_action = menu.addAction("Add Record End Marker")
    set_end_action.triggered.connect(lambda: set_job_end_frame(main_window))
    set_end_action.setEnabled(can_add_end)

    # Show the menu below the button
    menu.exec(button.mapToGlobal(QPoint(0, button.height())))


def set_job_start_frame(main_window: "MainWindow"):
    """Adds a new job marker pair starting at the current slider position."""
    if block_if_issue_scan_active(main_window, "add a record start marker"):
        return

    current_pos = int(main_window.videoSeekSlider.value())

    # Basic validation: Ensure we are not adding a start if the last pair is incomplete
    if main_window.job_marker_pairs and main_window.job_marker_pairs[-1][1] is None:
        QtWidgets.QMessageBox.warning(
            main_window,
            "Invalid Action",
            "Cannot add a new Start marker before completing the previous End marker.",
        )
        return

    # Add the new start marker (end frame is initially None)
    main_window.job_marker_pairs.append((current_pos, None))
    main_window.videoSeekSlider.update()  # Trigger repaint to show the new marker
    print(
        f"[INFO] Job Start Marker added for pair {len(main_window.job_marker_pairs)} at Frame: {current_pos}"
    )


def set_job_end_frame(main_window: "MainWindow"):
    """Sets the job end frame marker for the last incomplete pair."""
    if block_if_issue_scan_active(main_window, "add a record end marker"):
        return

    current_pos = int(main_window.videoSeekSlider.value())

    # Validation: Check if there's an incomplete pair to add an end to
    if (
        not main_window.job_marker_pairs
        or main_window.job_marker_pairs[-1][1] is not None
    ):
        QtWidgets.QMessageBox.critical(
            main_window,
            "Error",
            "Cannot set End marker without a preceding Start marker.",
        )
        return

    last_pair_index = len(main_window.job_marker_pairs) - 1
    start_frame = main_window.job_marker_pairs[last_pair_index][0]

    # Validation: Check end frame is after start frame
    if current_pos <= start_frame:
        QtWidgets.QMessageBox.warning(
            main_window,
            "Invalid Position",
            "Job end frame must be after the job start frame.",
        )
        return

    # Update the last pair with the end frame
    main_window.job_marker_pairs[last_pair_index] = (start_frame, current_pos)
    main_window.videoSeekSlider.update()  # Trigger repaint to show the new marker
    print(
        f"[INFO] Job End Marker added for pair {last_pair_index + 1} at Frame: {current_pos}"
    )


def remove_video_slider_marker(main_window: "MainWindow"):
    """
    Removes the marker (standard or job-bracket) at the current slider position.

    If the position belongs to a job marker pair, the entire pair is removed.
    If no marker exists at the position, an error message box is shown.
    """
    if common_widget_actions.recording_parameters_locked(
        main_window
    ) or block_if_issue_scan_active(main_window, "remove a marker"):
        return

    if (
        not isinstance(
            main_window.selected_video_button, widget_components.TargetMediaCardButton
        )
        or main_window.selected_video_button.file_type != "video"
    ):
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Markers Not Available",
            "Markers can only be used for videos!",
            main_window.videoSeekSlider,
        )
        return

    current_position = int(main_window.videoSeekSlider.value())
    pair_removed = False

    removed_pair_indices = []
    for i, (start_frame, end_frame) in enumerate(main_window.job_marker_pairs):
        if start_frame == current_position or end_frame == current_position:
            print(
                f"[INFO] Removing Job Marker Pair {i + 1} ({start_frame}, {end_frame}) because marker found at position: {current_position}"
            )
            removed_pair_indices.append(i)
            pair_removed = True

    main_window.job_marker_pairs = [
        pair
        for i, pair in enumerate(main_window.job_marker_pairs)
        if i not in removed_pair_indices
    ]

    if pair_removed:
        main_window.videoSeekSlider.update()
        return

    if main_window.markers.get(current_position):
        remove_marker(main_window, current_position)
    else:
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "No Marker Found!",
            "No Marker Found for this position!",
            main_window.videoSeekSlider,
        )


def add_marker(
    main_window: "MainWindow",
    parameters,
    control,
    position,
):
    """Stores a snapshot of the current parameters and control state at the given frame position."""
    main_window.videoSeekSlider.add_marker_and_paint(position)
    main_window.markers[position] = {"parameters": parameters, "control": control}
    print(f"[INFO] Marker Added for Frame: {position}")


def remove_marker(main_window: "MainWindow", position):
    """Removes the marker at the specified frame position, if one exists."""
    if main_window.markers.get(position):
        main_window.videoSeekSlider.remove_marker_and_paint(position)
        main_window.markers.pop(position)
        print(f"[INFO] Marker Removed from position: {position}")


def move_slider_to_nearest_marker(main_window: "MainWindow", direction: str):
    """
    Move the slider to the nearest marker in the specified direction.

    :param direction: 'next' to move to the next marker, 'previous' to move to the previous marker.
    """
    new_position = None
    current_position = int(main_window.videoSeekSlider.value())

    # Combine standard markers with all job start/end markers from pairs
    all_markers = set(main_window.markers.keys())
    for start_frame, end_frame in main_window.job_marker_pairs:
        if start_frame is not None:
            all_markers.add(start_frame)
        if end_frame is not None:
            all_markers.add(end_frame)

    if not all_markers:
        return  # No markers to navigate to

    sorted_markers = sorted(list(all_markers))

    if direction == "next":
        filtered_markers = [
            marker for marker in sorted_markers if marker > current_position
        ]
        new_position = filtered_markers[0] if filtered_markers else None
    elif direction == "previous":
        filtered_markers = [
            marker for marker in sorted_markers if marker < current_position
        ]
        new_position = filtered_markers[-1] if filtered_markers else None

    if new_position is not None:
        main_window.videoSeekSlider.setValue(new_position)
        main_window.video_processor.process_current_frame()


# Wrappers for specific directions
def move_slider_to_next_nearest_marker(main_window: "MainWindow"):
    """Moves the slider to the nearest marker that is after the current position."""
    move_slider_to_nearest_marker(main_window, "next")


def move_slider_to_previous_nearest_marker(main_window: "MainWindow"):
    """Moves the slider to the nearest marker that is before the current position."""
    move_slider_to_nearest_marker(main_window, "previous")


def add_scan_review_controls(main_window: "MainWindow"):
    """Creates a collapsible second row of scan/review controls."""
    if hasattr(main_window, "scanToolsToggleButton"):
        return

    def create_divider(parent, height: int = 16, margin: int = 3):
        divider_container = QtWidgets.QWidget(parent)
        divider_layout = QtWidgets.QHBoxLayout(divider_container)
        divider_layout.setContentsMargins(margin, 0, margin, 0)
        divider_layout.setSpacing(0)
        divider = QtWidgets.QFrame(divider_container)
        divider.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        divider.setFrameShadow(QtWidgets.QFrame.Shadow.Plain)
        divider.setLineWidth(1)
        divider.setMidLineWidth(0)
        divider.setFixedHeight(height)
        divider.setStyleSheet("color: rgba(180, 180, 180, 110);")
        divider_layout.addWidget(divider)
        return divider_container

    toggle_button = QtWidgets.QPushButton("Scan Tools")
    toggle_button.setCheckable(True)
    toggle_button.setChecked(False)
    toggle_button.setFlat(True)
    toggle_button.setToolTip("Show or hide the scan tools.")
    toggle_button.clicked.connect(
        lambda checked: set_scan_tools_expanded(main_window, checked)
    )
    main_window.scanToolsToggleButton = toggle_button

    step_times_button = QtWidgets.QPushButton("Bench")
    step_times_button.setCheckable(True)
    step_times_button.setFlat(True)
    step_times_button.setToolTip(
        "Show over the picture how many milliseconds each step takes per frame\n"
        "(detection, swap, restorer, masks...), slowest first.\n"
        "It is an average of the last seconds, while playing or recording: let it\n"
        "run for about ten seconds, and do not expect exact figures.\n"
        "On pause nothing is timed: the last figures stay.\n"
        "It is never in the recorded video."
    )
    step_times_button.toggled.connect(lambda on: show_step_times(main_window, on))
    main_window.stepTimesButton = step_times_button

    media_layout = getattr(
        main_window,
        "mediaControlsTransportLayout",
        main_window.horizontalLayoutMediaButtons,
    )
    media_layout.addWidget(step_times_button)
    media_layout.addWidget(toggle_button)
    if hasattr(main_window, "_sync_media_controls_balance"):
        main_window._sync_media_controls_balance()

    section, center, row = layout_actions.create_centered_toolbar(main_window)
    main_window.scanControlsLayout = row
    main_window.scanControlsContainer = section
    main_window.scanToolsSection = section
    if hasattr(main_window, "_queue_media_controls_balance"):
        section.installEventFilter(main_window)

    run_scan_button = widget_components.ElidedPushButton("Scan for Issues")
    run_scan_button.setToolTip(
        "Predicts detect/match misses using your current render-time settings.\n"
        "If record start/end markers exist, only those ranges are scanned.\n"
        "Saved settings markers are applied during the scan.\n"
        "Honors detection, tracking, KPS smoothing, recognition, and threshold settings.\n"
        "Flags detection or similarity misses for the loaded target faces.\n"
        "Single-frame preview may differ from playback on borderline frames."
    )
    run_scan_button.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed
    )
    run_scan_button.setFlat(True)
    run_scan_button.clicked.connect(lambda: toggle_issue_scan(main_window))
    main_window.runScanButton = run_scan_button

    button_specs = [
        (
            "prevIssueButton",
            "Prev Issue",
            "Move to the previous issue frame for the selected target face.",
            lambda: move_slider_to_previous_issue(main_window),
            "navigation",
        ),
        (
            "nextIssueButton",
            "Next Issue",
            "Move to the next issue frame for the selected target face.",
            lambda: move_slider_to_next_issue(main_window),
            "navigation",
        ),
        (
            "dropFrameButton",
            "Drop Frame",
            "Drops the current frame from render output.",
            lambda: toggle_drop_frame(main_window),
            "frame",
        ),
        (
            "dropAllIssueFramesButton",
            "Drop Issue Frames",
            "Marks the selected target face's issue frames as dropped.\n"
            "Dropped frames are excluded from render output.",
            lambda: drop_all_issue_frames(main_window),
            "frame",
        ),
        (
            "clearScanResultsButton",
            "Clear Issues",
            "Removes the current scan issue markers.\nDoes not affect dropped frames.",
            lambda: clear_scan_results(main_window),
            "cleanup",
        ),
        (
            "clearDroppedFramesButton",
            "Restore Dropped",
            "Restores all dropped frames to render output.",
            lambda: clear_dropped_frames(main_window),
            "cleanup",
        ),
    ]

    row.addWidget(run_scan_button)
    previous_group = "scan"

    for attr_name, text, tooltip, handler, group_name in button_specs:
        button = widget_components.ElidedPushButton(text)
        button.setToolTip(tooltip)
        button.setFlat(True)
        button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed
        )
        button.clicked.connect(handler)
        setattr(main_window, attr_name, button)
        if group_name != previous_group:
            row.addWidget(create_divider(center))
            previous_group = group_name
        row.addWidget(button)

    main_window.verticalLayoutMediaControls.addWidget(section)
    set_scan_tools_expanded(
        main_window, getattr(main_window, "scan_tools_expanded", False)
    )

    update_drop_frame_button_label(main_window)
    update_scan_review_button_states(main_window)


# --- Scan / Issue / Drop UI state helpers ---
def show_step_times(main_window: "MainWindow", shown: bool) -> None:
    """Turn the time per step on or off, also during a recording."""
    step_times.set_enabled(shown)
    indicator = getattr(main_window, "step_times_indicator", None)
    if indicator is not None:
        indicator.refresh()


def set_scan_tools_expanded(main_window: "MainWindow", expanded: bool):
    """Shows or hides the scan-tools row and updates the toggle label."""
    main_window.scan_tools_expanded = expanded
    toggle_button = getattr(main_window, "scanToolsToggleButton", None)
    container = getattr(main_window, "scanControlsContainer", None)
    if toggle_button is not None:
        toggle_button.blockSignals(True)
        toggle_button.setChecked(expanded)
        toggle_button.blockSignals(False)
    if container is not None:
        container.setVisible(expanded)
        if expanded and hasattr(main_window, "_queue_media_controls_balance"):
            main_window._queue_media_controls_balance()


def update_drop_frame_button_label(main_window: "MainWindow"):
    """Updates the drop-frame button text to reflect the current frame state."""
    button = getattr(main_window, "dropFrameButton", None)
    if button is None:
        return
    current_frame = int(main_window.videoSeekSlider.value())
    if current_frame in main_window.dropped_frames:
        button.setText("Restore Frame")
        button.setToolTip("Restore this frame so it is included in render output.")
    else:
        button.setText("Drop Frame")
        button.setToolTip("Drop this frame from render output.")
    if hasattr(main_window, "_queue_media_controls_balance"):
        main_window._queue_media_controls_balance()


def update_scan_review_button_states(main_window: "MainWindow"):
    """Enable scan/review actions based on available target-face context."""
    has_target_faces = bool(getattr(main_window, "target_faces", {}))
    has_selected_face = (
        getattr(main_window, "selected_target_face_id", None) is not None
    )
    scan_active = is_issue_scan_active(main_window)

    scan_button = getattr(main_window, "runScanButton", None)
    if scan_button is not None:
        scan_button.setEnabled(True if scan_active else has_target_faces)

    for button_name in (
        "runScanButton",
        "prevIssueButton",
        "nextIssueButton",
        "dropAllIssueFramesButton",
    ):
        button = getattr(main_window, button_name, None)
        if button is not None:
            if button_name == "runScanButton":
                continue
            button.setEnabled(has_selected_face and not scan_active)


def _set_slider_marker_values(
    slider: QtWidgets.QSlider,
    attr_set_name: str,
    attr_sorted_name: str,
    values: list[int],
):
    slider_set = set(values)
    setattr(slider, attr_set_name, slider_set)
    setattr(slider, attr_sorted_name, sorted(slider_set))


def get_selected_face_issue_frames(main_window: "MainWindow") -> set[int]:
    selected_face_id = getattr(main_window, "selected_target_face_id", None)
    if selected_face_id is None:
        return set()
    return set(main_window.issue_frames_by_face.get(str(selected_face_id), set()))


def refresh_issue_frames_for_selected_face(main_window: "MainWindow"):
    """Refresh visible issue markers to match the currently selected target face."""
    visible_issue_frames = get_selected_face_issue_frames(main_window)
    main_window.issue_frames = visible_issue_frames
    _set_slider_marker_values(
        main_window.videoSeekSlider,
        "issue_markers",
        "issue_markers_sorted",
        list(visible_issue_frames),
    )
    main_window.videoSeekSlider.update()
    update_scan_review_button_states(main_window)


def set_issue_frames_for_face(main_window: "MainWindow", face_id, frames):
    """Stores issue frames for a specific target face and refreshes visible markers if selected."""
    if face_id is None:
        return
    normalized = {int(frame) for frame in frames}
    main_window.issue_frames_by_face[str(face_id)] = normalized
    if str(face_id) == str(getattr(main_window, "selected_target_face_id", None)):
        refresh_issue_frames_for_selected_face(main_window)


def add_issue_frame_for_face(main_window: "MainWindow", face_id, frame_number: int):
    """Merge a single issue frame into the stored per-face mapping."""
    if face_id is None:
        return
    normalized_face_id = str(face_id)
    face_frames = main_window.issue_frames_by_face.setdefault(normalized_face_id, set())
    normalized_frame = int(frame_number)
    if normalized_frame in face_frames:
        return
    face_frames.add(normalized_frame)
    if normalized_face_id == str(getattr(main_window, "selected_target_face_id", None)):
        refresh_issue_frames_for_selected_face(main_window)


def set_issue_frames_by_face(main_window: "MainWindow", frames_by_face):
    """Replaces all stored issue results and refreshes visible markers for the selected face."""
    normalized_mapping: dict[str, set[int]] = {}
    for face_id, frames in (frames_by_face or {}).items():
        normalized_mapping[str(face_id)] = {int(frame) for frame in frames}
    main_window.issue_frames_by_face = normalized_mapping
    refresh_issue_frames_for_selected_face(main_window)


def set_dropped_frames(main_window: "MainWindow", frames):
    """Replaces the current dropped-frame set and refreshes slider visuals."""
    if common_widget_actions.recording_parameters_locked(main_window):
        return
    normalized = {int(frame) for frame in frames}
    main_window.dropped_frames = normalized
    _set_slider_marker_values(
        main_window.videoSeekSlider,
        "dropped_markers",
        "dropped_markers_sorted",
        list(normalized),
    )
    main_window.videoSeekSlider.update()
    update_drop_frame_button_label(main_window)


def clear_scan_results(main_window: "MainWindow"):
    selected_face_id = getattr(main_window, "selected_target_face_id", None)
    if selected_face_id is None:
        main_window.issue_frames_by_face.clear()
    else:
        main_window.issue_frames_by_face[str(selected_face_id)] = set()
    refresh_issue_frames_for_selected_face(main_window)


def clear_dropped_frames(main_window: "MainWindow"):
    set_dropped_frames(main_window, [])


def toggle_drop_frame(main_window: "MainWindow"):
    if common_widget_actions.recording_parameters_locked(main_window):
        return
    current_position = int(main_window.videoSeekSlider.value())
    if current_position in main_window.dropped_frames:
        main_window.dropped_frames.remove(current_position)
        main_window.videoSeekSlider.remove_dropped_marker_and_paint(current_position)
    else:
        main_window.dropped_frames.add(current_position)
        main_window.videoSeekSlider.add_dropped_marker_and_paint(current_position)
    update_drop_frame_button_label(main_window)


def drop_all_issue_frames(main_window: "MainWindow"):
    selected_issue_frames = get_selected_face_issue_frames(main_window)
    if not selected_issue_frames:
        return
    reply = QtWidgets.QMessageBox.question(
        main_window,
        "Drop Issue Frames",
        "Mark all current issue frames as dropped for render output?",
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        QtWidgets.QMessageBox.No,
    )
    if reply != QtWidgets.QMessageBox.Yes:
        return
    merged = set(main_window.dropped_frames)
    merged.update(selected_issue_frames)
    set_dropped_frames(main_window, merged)


# --- Issue scan execution / progress helpers ---
def _move_slider_to_nearest_issue(main_window: "MainWindow", direction: str):
    current_position = int(main_window.videoSeekSlider.value())
    review_frames = sorted(
        get_selected_face_issue_frames(main_window) | set(main_window.dropped_frames)
    )
    if not review_frames:
        return

    new_position = None
    if direction == "next":
        filtered = [frame for frame in review_frames if frame > current_position]
        new_position = filtered[0] if filtered else None
    else:
        filtered = [frame for frame in review_frames if frame < current_position]
        new_position = filtered[-1] if filtered else None

    if new_position is not None:
        main_window.videoSeekSlider.setValue(new_position)
        main_window.video_processor.process_current_frame()


def move_slider_to_next_issue(main_window: "MainWindow"):
    _move_slider_to_nearest_issue(main_window, "next")


def move_slider_to_previous_issue(main_window: "MainWindow"):
    _move_slider_to_nearest_issue(main_window, "previous")


def _set_slider_frame_without_side_effects(
    main_window: "MainWindow", frame_number: int
) -> None:
    slider = main_window.videoSeekSlider
    slider.blockSignals(True)
    slider.setValue(int(frame_number))
    slider.blockSignals(False)
    slider.update()


def _get_issue_scan_ui_state(main_window: "MainWindow") -> dict:
    state = getattr(main_window, "scan_issue_ui_state", None)
    if state is None:
        state = {}
        main_window.scan_issue_ui_state = state
    return state


def _restore_issue_scan_display(main_window: "MainWindow") -> None:
    video_processor = getattr(main_window, "video_processor", None)
    process_current_frame = getattr(video_processor, "process_current_frame", None)
    if callable(process_current_frame):
        process_current_frame()


def is_issue_scan_active(main_window: "MainWindow") -> bool:
    return bool(
        getattr(main_window, "scan_issue_worker", None) is not None
        or _get_issue_scan_ui_state(main_window).get("active", False)
    )


def block_if_issue_scan_active(
    main_window: "MainWindow", action_name: str, parent=None
) -> bool:
    if not is_issue_scan_active(main_window):
        return False

    common_widget_actions.create_and_show_toast_message(
        main_window,
        "Scan In Progress",
        f"Cannot {action_name} while an issue scan is running.\nAbort the scan first, then retry the action.",
        style_type="warning",
    )
    return True


def _mark_pending_target_media_refresh(main_window: "MainWindow") -> None:
    _get_issue_scan_ui_state(main_window)["pending_target_media_refresh"] = True


def _replay_pending_target_media_refresh(main_window: "MainWindow") -> None:
    state = _get_issue_scan_ui_state(main_window)
    if not state.get("pending_target_media_refresh", False):
        return

    from app.ui.widgets.actions import filter_actions

    state["pending_target_media_refresh"] = False
    filter_actions.filter_target_videos(main_window)
    from app.ui.widgets.actions import list_view_actions

    list_view_actions.load_target_webcams(main_window)


def _get_ui_object_enabled_state(widget) -> bool:
    if widget is None:
        return False
    if hasattr(widget, "isEnabled") and callable(widget.isEnabled):
        return bool(widget.isEnabled())
    return bool(getattr(widget, "enabled", True))


def _set_ui_object_enabled_state(widget, enabled: bool) -> None:
    if widget is None:
        return
    if hasattr(widget, "setEnabled") and callable(widget.setEnabled):
        widget.setEnabled(bool(enabled))
        return
    if hasattr(widget, "setDisabled") and callable(widget.setDisabled):
        widget.setDisabled(not bool(enabled))
        return
    if hasattr(widget, "enabled"):
        widget.enabled = bool(enabled)


def _get_issue_scan_mutation_lock_targets(main_window: "MainWindow") -> list:
    targets = []
    for attr_name in (
        "findTargetFacesButton",
        "clearTargetFacesButton",
        "buttonTargetVideosPath",
        "buttonInputFacesPath",
        "targetVideosSubfoldersCheckBox",
        "targetVideosKeepFoldersCheckBox",
        "targetVideosFilterMenuButton",
        "inputFacesSubfoldersCheckBox",
        "inputFacesKeepFoldersCheckBox",
        "inputFacesFilterMenuButton",
        "openEmbeddingButton",
        "addMarkerButton",
        "removeMarkerButton",
        "videoSeekSlider",
        "videoSeekLineEdit",
        "frameAdvanceButton",
        "frameRewindButton",
        "nextMarkerButton",
        "previousMarkerButton",
        "swapfacesButton",
        "editFacesButton",
        "targetVideosList",
        "inputFacesList",
        "inputEmbeddingsList",
        "jobQueueList",
        "loadJobButton",
        "buttonProcessAll",
        "buttonProcessSelected",
        "actionLoad_SavedWorkspace",
        "actionOpen_Videos_Folder",
        "actionOpen_Video_Files",
        "actionLoad_Source_Image_Files",
        "actionLoad_Source_Images_Folder",
        "actionLoad_Embeddings",
        "embeddingTabs",
    ):
        widget = getattr(main_window, attr_name, None)
        if widget is not None:
            targets.append(widget)

    for collection_name in ("target_videos", "input_faces", "merged_embeddings"):
        targets.extend(getattr(main_window, collection_name, {}).values())

    for tab_state in getattr(main_window, "embedding_tab_states", None) or ():
        if not isinstance(tab_state, dict):
            continue
        lw = tab_state.get("list_widget")
        if lw is not None:
            targets.append(lw)
        embs = tab_state.get("embeddings")
        if isinstance(embs, dict):
            targets.extend(embs.values())

    unique_targets = []
    seen_ids = set()
    for target in targets:
        if target is None:
            continue
        target_id = id(target)
        if target_id in seen_ids:
            continue
        seen_ids.add(target_id)
        unique_targets.append(target)
    return unique_targets


def _set_issue_scan_mutation_lock_state(
    main_window: "MainWindow", scan_active: bool
) -> None:
    state = _get_issue_scan_ui_state(main_window)
    if scan_active:
        lock_targets = _get_issue_scan_mutation_lock_targets(main_window)
        state["mutation_lock_enabled_states"] = [
            (target, _get_ui_object_enabled_state(target)) for target in lock_targets
        ]
        for target in lock_targets:
            _set_ui_object_enabled_state(target, False)
        return

    for target, was_enabled in state.pop("mutation_lock_enabled_states", []):
        _set_ui_object_enabled_state(target, was_enabled)


def _set_issue_scan_tool_button_state(
    main_window: "MainWindow", scan_active: bool
) -> None:
    run_button = getattr(main_window, "runScanButton", None)
    if run_button is not None:
        run_button.setEnabled(
            True if scan_active else bool(getattr(main_window, "target_faces", {}))
        )

    for button_name in (
        "prevIssueButton",
        "nextIssueButton",
        "dropFrameButton",
        "dropAllIssueFramesButton",
        "clearScanResultsButton",
        "clearDroppedFramesButton",
    ):
        button = getattr(main_window, button_name, None)
        if button is not None:
            button.setEnabled(not scan_active)


def _start_issue_scan_ui(
    main_window: "MainWindow",
    worker,
    scope_text: str,
) -> None:
    state = _get_issue_scan_ui_state(main_window)
    state.clear()
    state.update(
        {
            "active": True,
            "start_frame": int(main_window.videoSeekSlider.value()),
            "scope_text": scope_text,
            "keep_controls": bool(main_window.control.get("KeepControlsToggle", False)),
            "frames_scanned": 0,
        }
    )

    _set_issue_scan_mutation_lock_state(main_window, True)

    if not state["keep_controls"]:
        layout_actions.disable_all_parameters_and_control_widget(main_window)

    _set_issue_scan_tool_button_state(main_window, True)

    run_button = getattr(main_window, "runScanButton", None)
    if run_button is not None:
        run_button.setText("Abort Scan")
        run_button.setToolTip(
            f"{scope_text}\nAbort the active issue scan and keep only issue frames found during this scan attempt."
        )

    play_button = getattr(main_window, "buttonMediaPlay", None)
    if play_button is not None:
        play_button.setEnabled(False)

    record_button = getattr(main_window, "buttonMediaRecord", None)
    if record_button is not None:
        record_button.setEnabled(False)

    toggle_button = getattr(main_window, "scanToolsToggleButton", None)
    if toggle_button is not None:
        toggle_button.setEnabled(False)

    QtCore.QCoreApplication.processEvents()


def _restore_issue_scan_ui(main_window: "MainWindow") -> None:
    state = _get_issue_scan_ui_state(main_window)
    if not state.get("active"):
        return

    if not state.get("keep_controls", False):
        layout_actions.enable_all_parameters_and_control_widget(main_window)

    start_frame = int(state.get("start_frame", main_window.videoSeekSlider.value()))
    _set_slider_frame_without_side_effects(main_window, start_frame)
    main_window.video_processor.current_frame_number = start_frame

    run_button = getattr(main_window, "runScanButton", None)
    if run_button is not None:
        run_button.setText("Scan for Issues")
        run_button.setToolTip(
            "Predicts detect/match misses using your current render-time settings.\n"
            "If record start/end markers exist, only those ranges are scanned.\n"
            "Saved settings markers are applied during the scan.\n"
            "Honors detection, tracking, KPS smoothing, recognition, and threshold settings.\n"
            "Flags detection or similarity misses for the loaded target faces.\n"
            "Single-frame preview may differ from playback on borderline frames."
        )

    play_button = getattr(main_window, "buttonMediaPlay", None)
    if play_button is not None:
        play_button.setEnabled(True)

    record_button = getattr(main_window, "buttonMediaRecord", None)
    if record_button is not None:
        record_button.setEnabled(True)

    toggle_button = getattr(main_window, "scanToolsToggleButton", None)
    if toggle_button is not None:
        toggle_button.setEnabled(True)

    _set_issue_scan_mutation_lock_state(main_window, False)
    # Mark the scan inactive before replaying deferred refreshes so the
    # refresh path does not treat teardown as an active scan.
    state["active"] = False
    _replay_pending_target_media_refresh(main_window)
    state.clear()
    _set_issue_scan_tool_button_state(main_window, False)
    update_scan_review_button_states(main_window)
    update_drop_frame_button_label(main_window)
    _restore_issue_scan_display(main_window)
    QtCore.QCoreApplication.processEvents()


def toggle_issue_scan(main_window: "MainWindow") -> None:
    worker = getattr(main_window, "scan_issue_worker", None)
    if worker is not None:
        worker.cancel()
        return
    run_issue_scan(main_window)


def _handle_issue_scan_progress(
    main_window: "MainWindow",
    scope_text: str,
    processed: int,
    total: int,
    frame_number: int,
    scan_fps: float,
):
    _get_issue_scan_ui_state(main_window)["frames_scanned"] = int(processed)
    _set_slider_frame_without_side_effects(main_window, frame_number)
    run_button = getattr(main_window, "runScanButton", None)
    if run_button is not None:
        run_button.setText(f"Abort Scan ({processed}/{max(total, 1)})")


def _handle_issue_scan_issue_found(
    main_window: "MainWindow", face_id: str, frame_number: int
) -> None:
    add_issue_frame_for_face(main_window, face_id, frame_number)


def _handle_issue_scan_issues_batch(
    main_window: "MainWindow", batch: list[tuple[str, int]]
) -> None:
    """Merges a batch of issue findings and refreshes the selected face at most once."""
    if not batch:
        return
    selected_id = str(getattr(main_window, "selected_target_face_id", None))
    selected_changed = False
    for face_id, frame_number in batch:
        if face_id is None:
            continue
        normalized_face_id = str(face_id)
        face_frames = main_window.issue_frames_by_face.setdefault(
            normalized_face_id, set()
        )
        normalized_frame = int(frame_number)
        if normalized_frame not in face_frames:
            face_frames.add(normalized_frame)
            if normalized_face_id == selected_id:
                selected_changed = True
    if selected_changed:
        refresh_issue_frames_for_selected_face(main_window)


def _cleanup_issue_scan_worker(main_window: "MainWindow"):
    worker = getattr(main_window, "scan_issue_worker", None)
    if worker is not None:
        # Disconnect custom signals immediately so a timed-out retired worker can
        # never emit late progress/issue/completion events into a subsequent scan.
        for sig_name in (
            "progress",
            "issue_found",
            "issues_batch_found",
            "completed",
            "cancelled",
            "failed",
        ):
            sig = getattr(worker, sig_name, None)
            if sig is not None and hasattr(sig, "disconnect"):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
        is_running = hasattr(worker, "isRunning") and worker.isRunning()
        if is_running:
            if hasattr(worker, "cancel"):
                try:
                    worker.cancel()
                except Exception:
                    pass
            if hasattr(worker, "wait"):
                worker.wait(5000)
            is_running = hasattr(worker, "isRunning") and worker.isRunning()
        if is_running:
            retiring = getattr(main_window, "_retiring_scan_workers", None)
            if not isinstance(retiring, list):
                retiring = []
                main_window._retiring_scan_workers = retiring
            if worker not in retiring:
                retiring.append(worker)

            def _finalize_retired_worker(w=worker, bucket=retiring):
                try:
                    if w in bucket:
                        bucket.remove(w)
                except Exception:
                    pass
                try:
                    w.deleteLater()
                except Exception:
                    pass

            try:
                worker.finished.connect(_finalize_retired_worker)
            except Exception:
                pass
        else:
            worker.deleteLater()
        main_window.scan_issue_worker = None
    update_scan_review_button_states(main_window)


def _handle_issue_scan_completed(
    main_window: "MainWindow",
    issue_frames_by_face: dict,
    frames_scanned: int,
    faces_with_issues: int,
    scope_text: str,
    elapsed_seconds: float,
    cancelled: bool = False,
):
    set_issue_frames_by_face(main_window, issue_frames_by_face)
    _cleanup_issue_scan_worker(main_window)
    _restore_issue_scan_ui(main_window)
    total_issue_frames = sum(
        len(set(frames)) for frames in issue_frames_by_face.values()
    )
    scan_fps = (frames_scanned / elapsed_seconds) if elapsed_seconds > 0 else 0.0
    print(
        f"[INFO] Scan: Scope: {scope_text.removeprefix('Scanning ')} | Frames: {frames_scanned} | Time: {elapsed_seconds:.1f}s | FPS: {scan_fps:.1f} | Issues: {total_issue_frames} | Faces with issues: {faces_with_issues} | Cancelled: {cancelled}"
    )
    if cancelled:
        common_widget_actions.create_and_show_toast_message(
            main_window,
            "Scan Aborted",
            f"Stopped after {frames_scanned} scanned frames. Kept {total_issue_frames} issue frames from this scan attempt.",
            style_type="warning",
        )
    elif total_issue_frames:
        common_widget_actions.create_and_show_toast_message(
            main_window,
            "Scan Complete",
            f"Scanned {frames_scanned} frames in {elapsed_seconds:.1f}s ({scan_fps:.1f} FPS). Found {total_issue_frames} issues across {faces_with_issues} faces.",
        )
    else:
        common_widget_actions.create_and_show_toast_message(
            main_window,
            "Scan Complete",
            f"Scanned {frames_scanned} frames in {elapsed_seconds:.1f}s ({scan_fps:.1f} FPS). No issue frames found.",
        )


def _handle_issue_scan_cancelled(main_window: "MainWindow"):
    _cleanup_issue_scan_worker(main_window)
    _restore_issue_scan_ui(main_window)
    current_issue_frames = sum(
        len(set(frames))
        for frames in getattr(main_window, "issue_frames_by_face", {}).values()
    )
    common_widget_actions.create_and_show_toast_message(
        main_window,
        "Scan Cancelled",
        f"Issue scan aborted before finalizing. Kept {current_issue_frames} issue frames from this scan attempt.",
        style_type="warning",
    )


def _handle_issue_scan_failed(main_window: "MainWindow", error_message: str):
    state = _get_issue_scan_ui_state(main_window)
    active_scan = bool(state.get("active", False))
    _cleanup_issue_scan_worker(main_window)
    _restore_issue_scan_ui(main_window)
    message = error_message
    if active_scan:
        message = (
            f"{error_message}\n\n"
            "Any previous issue findings were cleared when this scan started. "
            "Only findings from the current scan attempt remain visible."
        )
    common_widget_actions.create_and_show_messagebox(
        main_window,
        "Scan Failed",
        message,
        main_window.runScanButton,
    )


def run_issue_scan(main_window: "MainWindow"):
    video_processor = main_window.video_processor
    if not getattr(main_window, "target_faces", {}):
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Scan Not Available",
            "No target faces found. Use Find Faces before running a scan.",
            main_window.videoSeekSlider,
        )
        return
    if video_processor.file_type != "video" or not video_processor.media_path:
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Scan Not Available",
            "Issue scans are only available when a video is loaded.",
            main_window.videoSeekSlider,
        )
        return
    if not Path(video_processor.media_path).is_file():
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Scan Not Available",
            "The selected video could not be found on disk.",
            main_window.videoSeekSlider,
        )
        return
    scan_ranges = (
        video_processor._get_issue_scan_ranges()
        if hasattr(video_processor, "_get_issue_scan_ranges")
        else None
    )
    unsupported_reason = video_processor.get_issue_scan_unavailable_reason(
        getattr(main_window, "control", None),
        scan_ranges=scan_ranges,
        markers=getattr(main_window, "markers", None),
    )
    if unsupported_reason:
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Scan Not Available",
            unsupported_reason,
            main_window.videoSeekSlider,
        )
        return
    if getattr(main_window, "scan_issue_worker", None) is not None:
        return

    was_processing = video_processor.stop_processing(refresh_current_frame=False)
    if was_processing:
        print("[INFO] Stopped active processing before running issue scan.")

    try:
        worker = ui_workers.IssueScanWorker(main_window)
    except Exception as exc:
        _handle_issue_scan_failed(main_window, str(exc))
        return
    main_window.scan_issue_worker = worker
    scope_text = worker._scan_scope_text
    set_issue_frames_by_face(main_window, {})
    _start_issue_scan_ui(main_window, worker, scope_text)
    worker.progress.connect(
        lambda processed, total, frame_number, scan_fps: _handle_issue_scan_progress(
            main_window, scope_text, processed, total, frame_number, scan_fps
        )
    )
    worker.issue_found.connect(
        lambda face_id, frame_number: _handle_issue_scan_issue_found(
            main_window, face_id, frame_number
        )
    )
    if hasattr(worker, "issues_batch_found"):
        worker.issues_batch_found.connect(
            lambda batch: _handle_issue_scan_issues_batch(main_window, batch)
        )
    worker.completed.connect(
        lambda issue_frames_by_face, frames_scanned, faces_with_issues, completed_scope_text, elapsed_seconds, cancelled: (
            _handle_issue_scan_completed(
                main_window,
                issue_frames_by_face,
                frames_scanned,
                faces_with_issues,
                completed_scope_text,
                elapsed_seconds,
                cancelled,
            )
        )
    )
    worker.cancelled.connect(lambda: _handle_issue_scan_cancelled(main_window))
    worker.failed.connect(
        lambda error_message: _handle_issue_scan_failed(main_window, error_message)
    )
    worker.start()


def remove_face_parameters_and_control_from_markers(
    main_window: "MainWindow", face_id, *, preserve_other_markers: bool = False
):
    """
    Removes all stored parameter entries for *face_id* from every marker.

    If any marker's parameter dict becomes empty after the removal, all markers are
    deleted because there is no longer any face data to track.
    """
    empty_positions = []
    for position, marker_data in main_window.markers.items():
        if preserve_other_markers and face_id not in marker_data["parameters"]:
            continue
        marker_data["parameters"].pop(
            face_id, None
        )  # Use .pop with default to avoid KeyError
        # If the parameters is empty, then there is no longer any marker to be set for any target face
        if not marker_data["parameters"]:
            if preserve_other_markers:
                if not marker_data.get("control"):
                    empty_positions.append(position)
                continue
            delete_all_markers(main_window)
            break
    for position in empty_positions:
        remove_marker(main_window, position)


def remove_all_markers(main_window: "MainWindow"):
    """Removes all standard, issue, and dropped-frame markers plus job pairs."""
    if block_if_issue_scan_active(main_window, "clear markers"):
        return

    standard_markers_positions = list(main_window.markers.keys())
    for marker_position in standard_markers_positions:
        remove_marker(main_window, marker_position)
    main_window.markers.clear()
    set_issue_frames_by_face(main_window, {})
    set_dropped_frames(main_window, [])
    if main_window.job_marker_pairs:
        print("[INFO] Clearing job marker pairs.")
        main_window.job_marker_pairs.clear()
    slider = getattr(main_window, "videoSeekSlider", None)
    if slider is not None:
        if hasattr(slider, "_cached_baseline_params"):
            slider._cached_baseline_params = {}
        if hasattr(slider, "_cached_baseline_ctrl"):
            slider._cached_baseline_ctrl = {}


def advance_video_slider_by_n_frames(main_window: "MainWindow", n=None):
    """
    Advances the seek slider forward by *n* frames (clamped to the last frame).

    Relies on the slider's valueChanged signal to handle raw frame reading and
    post-seek actions natively, avoiding duplicated heavy processing.
    """
    video_processor = main_window.video_processor
    if video_processor.media_capture:
        if n is None:
            n = int(main_window.control.get("FrameSkipStepSlider", 30))

        current_position = int(main_window.videoSeekSlider.value())
        new_position = current_position + n
        if new_position > video_processor.max_frame_number:
            new_position = video_processor.max_frame_number

        # --- CONTEXT-AWARE NAVIGATION (STEPPING) ---
        is_compare_active = getattr(main_window, "view_face_compare_enabled", False)
        is_mask_active = getattr(main_window, "view_face_mask_enabled", False)
        suppress_flash = is_compare_active or is_mask_active

        # Raise the flag to prevent raw frame rendering during slider update
        if suppress_flash:
            main_window._is_stepping_media = True

        try:
            # 1. Setting the value triggers 'on_change_video_seek_slider' automatically.
            # Since the slider is not being dragged (isSliderDown() == False),
            # that slot will naturally execute 'run_post_seek_actions' ONCE.
            main_window.videoSeekSlider.setValue(new_position)
        finally:
            # Always drop the flag safely
            if suppress_flash:
                main_window._is_stepping_media = False

        # 2. Check if this is a single frame step (like 'V' key)
        is_single_frame_step = n == 1

        # 3. Run AI models. Explicitly suppress raw preview if special mode is active!
        main_window.video_processor.process_current_frame(
            synchronous=is_single_frame_step, suppress_raw_preview=suppress_flash
        )


def rewind_video_slider_by_n_frames(main_window: "MainWindow", n=None):
    """
    Rewinds the seek slider backward by *n* frames (clamped to frame 0).

    Relies on the slider's valueChanged signal to handle raw frame reading and
    post-seek actions natively, avoiding duplicated heavy processing.
    """
    video_processor = main_window.video_processor
    if video_processor.media_capture:
        if n is None:
            n = int(main_window.control.get("FrameSkipStepSlider", 30))

        current_position = int(main_window.videoSeekSlider.value())
        new_position = current_position - n
        if new_position < 0:
            new_position = 0

        # --- CONTEXT-AWARE NAVIGATION (STEPPING) ---
        is_compare_active = getattr(main_window, "view_face_compare_enabled", False)
        is_mask_active = getattr(main_window, "view_face_mask_enabled", False)
        suppress_flash = is_compare_active or is_mask_active

        # Raise the flag to prevent raw frame rendering during slider update
        if suppress_flash:
            main_window._is_stepping_media = True

        try:
            # 1. Setting the value triggers 'on_change_video_seek_slider' automatically.
            # Prevents double execution of heavy Face Detection.
            main_window.videoSeekSlider.setValue(new_position)
        finally:
            # Always drop the flag safely
            if suppress_flash:
                main_window._is_stepping_media = False

        # 2. Check if this is a single frame step (like 'C' key)
        is_single_frame_step = n == 1

        # 3. Run AI models. Explicitly suppress raw preview if special mode is active!
        main_window.video_processor.process_current_frame(
            synchronous=is_single_frame_step, suppress_raw_preview=suppress_flash
        )


def delete_all_markers(main_window: "MainWindow"):
    """Clears all slider marker overlays and marker dictionaries without removing job pairs."""
    main_window.videoSeekSlider.markers = set()
    main_window.videoSeekSlider.markers_sorted = []
    main_window.videoSeekSlider.issue_markers = set()
    main_window.videoSeekSlider.issue_markers_sorted = []
    main_window.videoSeekSlider.dropped_markers = set()
    main_window.videoSeekSlider.dropped_markers_sorted = []
    if hasattr(main_window.videoSeekSlider, "_cached_baseline_params"):
        main_window.videoSeekSlider._cached_baseline_params = {}
    if hasattr(main_window.videoSeekSlider, "_cached_baseline_ctrl"):
        main_window.videoSeekSlider._cached_baseline_ctrl = {}
    main_window.videoSeekSlider.update()
    main_window.markers.clear()
    main_window.issue_frames_by_face.clear()
    main_window.issue_frames.clear()
    main_window.dropped_frames.clear()
    update_drop_frame_button_label(main_window)


def _restore_window_base_mode(
    main_window: "MainWindow",
    *,
    restore_to_fullscreen: bool,
    restore_to_maximized: bool,
    restore_geometry=None,
):
    if restore_to_fullscreen:
        try:
            main_window.setWindowState(QtCore.Qt.WindowState.WindowFullScreen)
        except Exception:
            main_window.showFullScreen()
        main_window.is_full_screen = True
        return

    if restore_to_maximized:
        main_window.showMaximized()
    else:
        main_window.showNormal()
        if restore_geometry is not None:
            main_window.setGeometry(restore_geometry)
    main_window.is_full_screen = False


def view_fullscreen(main_window: "MainWindow"):
    """Toggle fullscreen without changing theatre mode."""

    if main_window.isFullScreen():
        restore_to_maximized = bool(
            getattr(main_window, "_fullscreen_restore_was_maximized", False)
        )
        restore_geometry = getattr(main_window, "_fullscreen_restore_geometry", None)
        _restore_window_base_mode(
            main_window,
            restore_to_fullscreen=False,
            restore_to_maximized=restore_to_maximized,
            restore_geometry=restore_geometry,
        )
        main_window._fullscreen_restore_was_maximized = False
        main_window._fullscreen_restore_geometry = None
    else:
        was_maximized = main_window.isMaximized()
        main_window._fullscreen_restore_was_maximized = was_maximized
        main_window._fullscreen_restore_geometry = (
            main_window.normalGeometry() if was_maximized else main_window.geometry()
        )
        main_window.showFullScreen()  # Enter full-screen mode
        main_window.is_full_screen = True

    sync_theatre_snapshot = getattr(
        main_window, "_sync_theatre_base_window_snapshot", None
    )
    if callable(sync_theatre_snapshot):
        sync_theatre_snapshot()

    sync_actions = getattr(main_window, "_sync_viewer_menu_actions", None)

    if callable(sync_actions):
        sync_actions()


def fit_view_to_current_image(main_window: "MainWindow"):
    layout_actions.fit_image_to_view_onchange(main_window)


def zoom_current_image_100(main_window: "MainWindow"):
    view = main_window.graphicsViewFrame
    if not view.scene():
        return
    pixmap_item = graphics_view_actions.get_display_pixmap_item(main_window)
    if pixmap_item is None:
        return

    view.resetTransform()
    view.setSceneRect(pixmap_item.boundingRect())
    view.centerOn(pixmap_item)
    view.zoom_value = 0
    view.last_scale_factor = 1.0


def show_graphics_view_context_menu(
    main_window: "MainWindow", global_pos: QtCore.QPoint
):
    menu = QtWidgets.QMenu(main_window.graphicsViewFrame)
    viewer_mode_actions_enabled = bool(
        getattr(main_window, "viewer_mode_actions_enabled", True)
    )
    fit_action = menu.addAction("Fit to View")
    zoom_100_action = menu.addAction("100% Zoom")
    menu.addSeparator()
    fullscreen_action = menu.addAction("Fullscreen")
    fullscreen_action.setCheckable(True)
    fullscreen_action.setChecked(bool(main_window._is_fullscreen_menu_active()))
    theatre_action = menu.addAction("Theatre Mode")
    theatre_action.setCheckable(True)
    theatre_action.setChecked(bool(getattr(main_window, "is_theatre_mode", False)))
    menu.addSeparator()
    face_compare_action = menu.addAction("Face Compare")
    face_compare_action.setCheckable(True)
    face_compare_action.setChecked(bool(main_window.view_face_compare_enabled))
    face_compare_action.setEnabled(viewer_mode_actions_enabled)
    menu.addSeparator()
    current_mask_value = main_window._get_current_mask_show_value()
    mask_actions = {}
    for option in main_window._get_mask_show_options():
        action = menu.addAction(main_window._mask_show_context_menu_label(option))
        action.setCheckable(True)
        action.setChecked(
            bool(main_window.view_face_mask_enabled) and option == current_mask_value
        )
        action.setEnabled(viewer_mode_actions_enabled)
        mask_actions[action] = option
    menu.addSeparator()
    save_action = menu.addAction("Save Image")
    selected_action = menu.exec(global_pos)
    if selected_action is fit_action:
        fit_view_to_current_image(main_window)
    elif selected_action is zoom_100_action:
        zoom_current_image_100(main_window)
    elif selected_action is fullscreen_action:
        view_fullscreen(main_window)
        main_window._sync_viewer_menu_actions()
    elif selected_action is theatre_action:
        QtCore.QTimer.singleShot(
            0,
            lambda: _run_context_menu_theatre_toggle(main_window),
        )
    elif selected_action is face_compare_action:
        main_window._set_compare_mode("compare", face_compare_action.isChecked())
        main_window._sync_viewer_menu_actions()
    elif selected_action is save_action:
        save_current_frame_to_file(main_window)
    elif selected_action in mask_actions:
        selected_value = mask_actions[selected_action]
        main_window._handle_viewer_mask_action(
            selected_value, selected_action.isChecked()
        )


def enable_zoom_and_pan(
    main_window: "MainWindow", view: QtWidgets.QGraphicsView
) -> None:
    """
    Attaches mouse-wheel zoom, middle-click pan, and context-menu behaviour to a
    QGraphicsView instance.

    Monkey-patches zoom, reset_zoom, wheelEvent, mousePressEvent, mouseMoveEvent,
    mouseReleaseEvent, and contextMenuEvent directly onto the view object so no
    subclass is required.
    """
    SCALE_FACTOR: float = 1.1
    view.zoom_value = 0  # Track zoom level
    view.last_scale_factor = 1.0  # Track the last scale factor (1.0 = no scaling)
    view.is_panning = False  # Track whether panning is active
    view.pan_start_pos = QtCore.QPoint()  # Store the initial mouse position for panning

    def zoom(self: QtWidgets.QGraphicsView, step: int | bool = False) -> None:
        """Zoom in or out by a step."""
        if not step:
            factor = self.last_scale_factor
        else:
            self.zoom_value += int(step)
            factor = SCALE_FACTOR ** int(step)
            self.last_scale_factor *= factor  # Update the last scale factor

        if factor > 0:
            self.scale(factor, factor)

    # SHIFT + MOUSE WHEEL EMBEDDING CYCLING
    def cycle_embedding(direction: int) -> bool:
        """
        Select the previous or next merged embedding.

        direction:
            -1 = previous embedding
             1 = next embedding
        """
        target_face_button = getattr(
            main_window,
            "cur_selected_target_face_button",
            None,
        )

        # Embeddings are assigned to the currently selected target face.
        if not _is_valid_qobject(target_face_button):
            if target_face_button is not None:
                main_window.cur_selected_target_face_button = None
            return False

        embedding_buttons = [
            button
            for button in getattr(
                main_window,
                "merged_embeddings",
                {},
            ).values()
            if _is_valid_qobject(button) and button.isEnabled()
        ]

        if not embedding_buttons:
            return False

        checked_indices = [
            index
            for index, button in enumerate(embedding_buttons)
            if button.isChecked()
        ]

        if checked_indices:
            current_index = checked_indices[0]
            next_index = (current_index + direction) % len(embedding_buttons)
        else:
            # When no embedding is active, start at the appropriate end.
            next_index = 0 if direction > 0 else len(embedding_buttons) - 1

        next_button = embedding_buttons[next_index]

        # Deactivate the old embedding through its normal click handler.
        # This allows VisoMaster to update its internal assignment data.
        for button in embedding_buttons:
            if button is not next_button and button.isChecked():
                button.click()

        # Activate the new embedding through its normal click handler.
        if not next_button.isChecked():
            next_button.click()

        # KEEP ACTIVE EMBEDDING VISIBLE
        embeddings_list = getattr(
            main_window,
            "inputEmbeddingsList",
            None,
        )
        embedding_list_item = getattr(
            next_button,
            "list_item",
            None,
        )

        if embeddings_list is not None and embedding_list_item is not None:
            # Run after the button click has finished updating the UI to prevent Race Conditions.
            def _safe_scroll_to_embedding(
                _list=embeddings_list, _item=embedding_list_item
            ) -> None:
                if not _is_valid_qobject(_list) or not _is_valid_qobject(_item):
                    return
                try:
                    _list.scrollToItem(
                        _item,
                        QtWidgets.QAbstractItemView.ScrollHint.EnsureVisible,
                    )
                except RuntimeError:
                    pass

            QtCore.QTimer.singleShot(0, _safe_scroll_to_embedding)

        return True

    def wheelEvent(self: QtWidgets.QGraphicsView, event: QtGui.QWheelEvent) -> None:
        """
        Mouse wheel controls:
        Wheel alone: Zoom the displayed video or image.
        Shift + wheel: Change the selected embedding.
        """
        delta = event.angleDelta().y()

        if delta == 0:
            event.ignore()
            return

        shift_held = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)

        if shift_held:
            # Wheel up selects the previous embedding.
            # Wheel down selects the next embedding.
            direction = -1 if delta > 0 else 1

            if cycle_embedding(direction):
                event.accept()
            else:
                event.ignore()
            return

        # Original mouse-wheel zoom behavior.
        zoom(self, delta // abs(delta))
        event.accept()

    def reset_zoom(self: QtWidgets.QGraphicsView) -> None:
        """Resets the view transform so the scene content fits the viewport exactly."""
        fit_view_to_current_image(main_window)

    def mousePressEvent(
        self: QtWidgets.QGraphicsView, event: QtGui.QMouseEvent
    ) -> None:
        """Handle mouse press event for panning."""
        if event.button() == QtCore.Qt.MouseButton.MiddleButton:
            self.is_panning = True
            self.pan_start_pos = event.pos()  # Store the initial mouse position
            self.setCursor(
                QtCore.Qt.CursorShape.ClosedHandCursor
            )  # Change cursor to indicate panning
        else:
            # Explicitly call the base class implementation
            QtWidgets.QGraphicsView.mousePressEvent(self, event)

    def mouseMoveEvent(self: QtWidgets.QGraphicsView, event: QtGui.QMouseEvent) -> None:
        """Handle mouse move event for panning."""
        if self.is_panning:
            # Calculate the distance moved
            delta = event.pos() - self.pan_start_pos
            self.pan_start_pos = event.pos()  # Update the start position

            # Translate the view safely
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - delta.x())
            v_bar.setValue(v_bar.value() - delta.y())
        else:
            # Explicitly call the base class implementation
            QtWidgets.QGraphicsView.mouseMoveEvent(self, event)

    def mouseReleaseEvent(
        self: QtWidgets.QGraphicsView, event: QtGui.QMouseEvent
    ) -> None:
        """Handle mouse release event for panning."""
        if event.button() == QtCore.Qt.MouseButton.MiddleButton:
            self.is_panning = False
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)  # Reset the cursor
        else:
            # Explicitly call the base class implementation
            QtWidgets.QGraphicsView.mouseReleaseEvent(self, event)

    def contextMenuEvent(
        self: QtWidgets.QGraphicsView, event: QtGui.QContextMenuEvent
    ) -> None:
        show_graphics_view_context_menu(main_window, event.globalPos())
        event.accept()

    # Attach methods to the view via partial (Monkey-patching)
    view.zoom = partial(zoom, view)
    view.reset_zoom = partial(reset_zoom, view)
    view.wheelEvent = partial(wheelEvent, view)
    view.mousePressEvent = partial(mousePressEvent, view)
    view.mouseMoveEvent = partial(mouseMoveEvent, view)
    view.mouseReleaseEvent = partial(mouseReleaseEvent, view)
    view.contextMenuEvent = partial(contextMenuEvent, view)

    # Set anchors for better interaction
    view.setTransformationAnchor(
        QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse
    )
    view.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)


def play_video(main_window: "MainWindow", checked: bool):
    """
    Starts or stops video/webcam playback in response to the Play button toggle.

    When *checked* is True: starts playback (or webcam stream) if not already running.
    If playback is started at the end of the video, it auto-rewinds to the beginning.
    When *checked* is False: stops any active processing and resets button states.
    """
    video_processor = main_window.video_processor
    if checked and video_processor.file_type == "webcam":
        if video_processor.processing:
            print(
                "[WARN] Webcam already streaming. Stopping the stream before restarting."
            )
            video_processor.stop_processing()
        print("[INFO] Starting webcam stream processing.")
        common_widget_actions.forget_cancelled_builds(main_window)
        set_play_button_icon_to_stop(main_window)
        video_processor.process_webcam()
        return

    if checked:
        if video_processor.processing:
            print(
                "[WARN] Video already playing. Stopping the current video before starting a new one."
            )
            video_processor.stop_processing()
            return

        # --- Standard Media Player Auto-Rewind ---
        # If the user hits play at the absolute end of the file, rewind to 0 automatically.
        # This bypasses the old restriction and allows process_video to handle loop/segment snapping natively.
        if video_processor.current_frame_number >= video_processor.max_frame_number:
            print("[INFO] Play pressed at End of File. Auto-rewinding to start.")
            # We block signals to prevent triggering a redundant heavy frame read (on_change_video_seek_slider)
            # since process_video() will immediately read the start frame anyway.
            main_window.videoSeekSlider.blockSignals(True)
            main_window.videoSeekSlider.setValue(0)
            main_window.videoSeekSlider.blockSignals(False)
            video_processor.current_frame_number = 0

        print("[INFO] Starting video processing.")
        common_widget_actions.forget_cancelled_builds(main_window)
        set_play_button_icon_to_stop(main_window)
        video_processor.process_video()
    else:
        video_processor = main_window.video_processor
        # print("play_video: Stopping video processing.")
        set_play_button_icon_to_play(main_window)
        video_processor.stop_processing()
        main_window.buttonMediaRecord.blockSignals(True)
        main_window.buttonMediaRecord.setChecked(False)
        main_window.buttonMediaRecord.blockSignals(False)
        set_record_button_icon_to_play(main_window)


def report_recording_error(main_window: "MainWindow", title: str, message: str) -> None:
    processor = main_window.video_processor
    processor.last_processing_error = message
    job_processor = getattr(main_window, "job_processor", None)
    if (
        getattr(main_window, "is_batch_processing", False) is True
        or getattr(main_window, "job_manager_initiated_record", False) is True
        or getattr(processor, "triggered_by_job_manager", False) is True
        or (job_processor is not None and job_processor.isRunning() is True)
    ):
        print(f"[ERROR] {title}: {message}")
    else:
        common_widget_actions.create_and_show_messagebox(
            main_window, title, message, main_window
        )


def _prepare_recording_recovery(
    main_window: "MainWindow", job_context: bool, batch_processing: bool
) -> bool:
    from app.processors.video_utils.recovery_bridge import begin_recording
    from app.processors.video_utils.recording_checkpoint import CheckpointError

    try:
        main_window.video_processor.recovery_state = begin_recording(
            main_window, job_context=job_context, batch_processing=batch_processing
        )
        return True
    except Exception as exc:
        from app.processors.video_utils.recovery_session import exit_on_cuda_error

        exit_on_cuda_error(exc)
        print(f"[ERROR] Could not prepare recording recovery: {exc}")
        traceback.print_exc()
        main_window.buttonMediaRecord.blockSignals(True)
        main_window.buttonMediaRecord.setChecked(False)
        main_window.buttonMediaRecord.blockSignals(False)
        report_recording_error(
            main_window,
            "Recording Error",
            f"Could not prepare recording recovery: {exc}",
        )
        if job_context:
            main_window.job_manager_initiated_record = False
            main_window.video_processor.processing_stopped_signal.emit()
        elif isinstance(exc, CheckpointError) and getattr(
            main_window, "_recoverable_media_item", None
        ):
            raise
        return False


def _start_recording_with_recovery(main_window: "MainWindow", start) -> None:
    from app.processors.video_utils.recovery_session import exit_on_cuda_error

    processor = main_window.video_processor
    common_widget_actions.forget_cancelled_builds(main_window)
    try:
        start()
    except Exception as exc:
        exit_on_cuda_error(exc)
        processor.last_processing_error = f"Could not start recording: {exc}"
        print(f"[ERROR] {processor.last_processing_error}")
        traceback.print_exc()
        try:
            stopped = processor.stop_processing()
        finally:
            processor._close_recording_journal(cancelled=True)
            reset_media_buttons(main_window)
        if stopped is False:
            processor.processing_stopped_signal.emit()
        report_recording_error(
            main_window, "Recording Error", processor.last_processing_error
        )
    else:
        # process_video()/start_multi_segment_recording() can return early without
        # raising; a journal left active would block recording and trigger restarts.
        if processor.recovery_state is not None and not (
            processor.processing
            or processor.recording
            or processor.is_processing_segments
        ):
            processor.last_processing_error = (
                "Recording stopped before the encoder started."
            )
            processor._close_recording_journal(cancelled=True)
            stopped = getattr(processor, "processing_stopped_signal", None)
            if stopped is not None:
                stopped.emit()


def record_video(main_window: "MainWindow", checked: bool):
    """
    Starts or stops recording in response to the Record button toggle.

    Supports three recording modes:
      - Default style (no job markers): records from the current slider position.
      - Multi-segment style (job markers set): records each marker-pair segment.
      - Batch processing: forces recording from frame 0.

    When *checked* is False: prompts the user to confirm stopping (unless triggered
    programmatically by the Job Manager) and finalises the current recording.
    """
    video_processor = main_window.video_processor
    # Determine if this record action was initiated by the Job Manager
    job_mgr_flag = getattr(main_window, "job_manager_initiated_record", False)

    # Check if Batch processing
    is_batch_processing = getattr(main_window, "is_batch_processing", False)

    if checked and job_mgr_flag:
        job = getattr(main_window, "job_processor", None)
        cancelled = getattr(job, "cancel_requested_event", None)
        if cancelled is not None and cancelled.is_set() is True:
            main_window.job_manager_initiated_record = False
            reset_media_buttons(main_window)
            return

    def reject_start(title, message):
        report_recording_error(main_window, title, message)
        if job_mgr_flag or is_batch_processing:
            main_window.job_manager_initiated_record = False
            reset_media_buttons(main_window)
            video_processor.processing_stopped_signal.emit()
        else:
            main_window.buttonMediaRecord.setChecked(False)

    if video_processor.file_type not in ["video", "image"]:
        if checked and (job_mgr_flag or is_batch_processing):
            reject_start(
                "Recording Not Supported", "The target is not a recordable media file."
            )
            return
        main_window.buttonMediaRecord.blockSignals(True)
        main_window.buttonMediaRecord.setChecked(False)
        main_window.buttonMediaRecord.blockSignals(False)
        if video_processor.file_type == "webcam":
            common_widget_actions.create_and_show_messagebox(
                main_window,
                "Recording Not Supported",
                "Recording webcam stream is not supported yet.",
                main_window,
            )
        return

    if checked:
        if video_processor.processing or video_processor.is_processing_segments:
            print("[WARN] Processing already active. Request ignored.")
            main_window.buttonMediaRecord.blockSignals(True)
            main_window.buttonMediaRecord.setChecked(True)
            main_window.buttonMediaRecord.blockSignals(False)
            set_record_button_icon_to_stop(main_window)
            return
        video_processor.last_recording_incomplete = False
        video_processor.last_processing_error = None
        if not str(main_window.control.get("OutputMediaFolder", "")).strip():
            reject_start(
                "No Output Folder Selected",
                "Please select an Output folder before recording!",
            )
            return
        if not misc_helpers.is_ffmpeg_in_path():
            reject_start(
                "FFMPEG Not Found",
                "FFMPEG was not found in your system. Check installation!",
            )
            return

        marker_pairs = main_window.job_marker_pairs

        # If no Markers OR Batch processing, use default style recording
        if not marker_pairs or (
            is_batch_processing and video_processor.file_type == "video"
        ):
            # --- Default Recording Style ---

            # If not Batch processing, use slider position
            # If Batch processing, use frame position 0
            current_frame = 0
            if not is_batch_processing:
                current_frame = main_window.videoSeekSlider.value()

            max_frame = video_processor.max_frame_number
            if max_frame is None or max_frame <= 0:
                reject_start("Error", "Cannot determine video length.")
                return

            # Check start position (0 for batch, slider for manual)
            if current_frame >= max_frame:
                reject_start(
                    "Recording Error",
                    f"Cannot start recording from frame {current_frame}. Scrubber is at or past the end of the video ({max_frame}).",
                )
                return
            if not _prepare_recording_recovery(
                main_window, job_mgr_flag, is_batch_processing
            ):
                return
            # --- Proceed with Default Recording ---
            print(
                "[INFO] Record button pressed: Starting default recording (full video or from slider)."
            )
            _disable_compare_preview_modes_for_recording(main_window)
            set_record_button_icon_to_stop(main_window)
            # Disable play button during recording
            main_window.buttonMediaPlay.setEnabled(False)
            video_processor.recording = True  # SET THE FLAG FOR DEFAULT RECORDING

            # If batch process force slider to 0 so that process_video() begins at start.
            if is_batch_processing:
                main_window.videoSeekSlider.blockSignals(True)
                main_window.videoSeekSlider.setValue(0)
                main_window.videoSeekSlider.blockSignals(False)
                print(
                    "[INFO] Batch processing: Forcing video record to start from frame 0."
                )

            _start_recording_with_recovery(main_window, video_processor.process_video)

        else:  # MARKERS ARE SET (and not in batch) -> Multi-Segment Recording Style
            # --- Validate Marker Pairs ---
            valid_pairs = []
            for i, pair in enumerate(marker_pairs):
                if pair[1] is None:
                    reject_start(
                        "Incomplete Segment",
                        f"Marker pair {i + 1} ({pair[0]}, None) is incomplete. Please set an End marker.",
                    )
                    return  # Stop if invalid
                elif pair[0] >= pair[1]:
                    reject_start(
                        "Invalid Segment",
                        f"Marker pair {i + 1} ({pair[0]}, {pair[1]}) is invalid. Start must be before End.",
                    )
                    return  # Stop if invalid
                else:
                    # Force cast to tuple of ints.
                    valid_pairs.append((int(pair[0]), int(pair[1])))

            # Proceed if we have valid marker pairs
            if valid_pairs:
                if not _prepare_recording_recovery(
                    main_window, job_mgr_flag, is_batch_processing
                ):
                    return
                print(
                    f"[INFO] Record button pressed: Starting multi-segment recording for {len(valid_pairs)} segment(s)."
                )
                _disable_compare_preview_modes_for_recording(main_window)
                set_record_button_icon_to_stop(main_window)
                # Disable play button during segment recording
                main_window.buttonMediaPlay.setEnabled(False)
                is_job_context = job_mgr_flag
                print(f"[INFO] Is job manager flag = {is_job_context}")
                _start_recording_with_recovery(
                    main_window,
                    lambda: video_processor.start_multi_segment_recording(
                        valid_pairs, triggered_by_job_manager=is_job_context
                    ),
                )
                try:
                    main_window.job_manager_initiated_record = False
                except Exception:
                    pass
            else:
                print(
                    "[WARN] Recording not started due to invalid marker configuration."
                )

    else:
        # --- Stop confirmation (manual UI only) ---
        # The record button is toggle-based, and many call sites do not check return
        # values. Therefore, cancellation must be handled here without relying on
        # callers.
        #
        # Do NOT prompt when this stop was initiated programmatically by Job Manager.
        should_confirm_stop = bool(
            main_window.control.get("ConfirmBeforeStoppingRecordingToggle", True)
        )
        if (
            (video_processor.is_processing_segments or video_processor.recording)
            and not job_mgr_flag
            and should_confirm_stop
        ):
            try:
                box = QtWidgets.QMessageBox(main_window)
                box.setIcon(QtWidgets.QMessageBox.Warning)
                box.setWindowTitle("Confirm stop")
                box.setText("Stop recording?")
                box.setInformativeText(
                    "Recording will stop immediately. Output may be incomplete."
                )
                box.setStandardButtons(
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
                )
                box.setDefaultButton(QtWidgets.QMessageBox.No)

                if box.exec() != QtWidgets.QMessageBox.Yes:
                    # User declined. Re-arm the toggle to the ON state.
                    main_window.buttonMediaRecord.blockSignals(True)
                    main_window.buttonMediaRecord.setChecked(True)
                    main_window.buttonMediaRecord.blockSignals(False)
                    set_record_button_icon_to_stop(main_window)
                    return
            except Exception:
                # If anything goes wrong with the dialog, fail safe by NOT stopping.
                main_window.buttonMediaRecord.blockSignals(True)
                main_window.buttonMediaRecord.setChecked(True)
                main_window.buttonMediaRecord.blockSignals(False)
                set_record_button_icon_to_stop(main_window)
                return

        # If a job queue is actively running, treat manual record-stop as a request
        # to cancel remaining queued jobs after this stop.
        job_processor = getattr(main_window, "job_processor", None)
        if (
            job_processor is not None
            and hasattr(job_processor, "isRunning")
            and job_processor.isRunning()
            and not job_mgr_flag
            and hasattr(job_processor, "request_cancel")
        ):
            try:
                job_processor.request_cancel(
                    "Cancelled by user via Record stop while batch queue is active.",
                    stop_processing=False,
                )
            except Exception as e:
                print(f"[WARN] Failed to request queue cancellation from UI stop: {e}")

        if video_processor.is_processing_segments:
            print(
                "[INFO] Record button released: User requested stop during segment processing. Finalizing..."
            )
            # Finalize segment concatenation with segments processed so far
            video_processor.finalize_segment_concatenation()
        elif video_processor.recording:  # Check if default style recording was active
            print(
                "[INFO] Record button released: User requested stop during default recording. Finalizing..."
            )
            # Finalize the default style recording
            video_processor._finalize_default_style_recording()
        else:
            # No recording was active (maybe an immediate click-off or already stopped)
            print("[WARN] Record button released: No active recording found.")
            set_record_button_icon_to_play(main_window)
            main_window.buttonMediaPlay.setEnabled(True)
            reset_media_buttons(main_window)


def set_record_button_icon_to_play(main_window: "MainWindow"):
    """Sets the Record button icon and tooltip to the 'ready-to-record' (stopped) state."""
    main_window.buttonMediaRecord.setIcon(QtGui.QIcon(":/media/media/rec_hover.png"))
    main_window.buttonMediaRecord.setToolTip("Start Recording")


def set_record_button_icon_to_stop(main_window: "MainWindow"):
    """Sets the Record button icon and tooltip to the 'recording active' (stop) state."""
    main_window.buttonMediaRecord.setIcon(QtGui.QIcon(":/media/media/rec_on.png"))
    main_window.buttonMediaRecord.setToolTip("Stop Recording")


def _disable_compare_preview_modes_for_recording(main_window: "MainWindow") -> None:
    disabled_modes = []
    if getattr(main_window, "view_face_compare_enabled", False):
        main_window._set_compare_mode("compare", False)
        disabled_modes.append("Face Compare")
    if getattr(main_window, "view_face_mask_enabled", False):
        main_window._set_compare_mode("mask", False)
        disabled_modes.append("Face Mask")

    if not disabled_modes:
        return

    disabled_modes_text = " and ".join(disabled_modes)
    print(
        f"[INFO] Disabled {disabled_modes_text} preview for recording to keep frame size stable."
    )
    common_widget_actions.create_and_show_toast_message(
        main_window,
        "Preview Disabled for Recording",
        f"Disabled {disabled_modes_text} preview before recording.",
        style_type="warning",
    )


def initialize_media_button_icons(main_window: "MainWindow"):
    """Assign default icons for the visible centered media-control strip."""
    icon_map = {
        "frameRewindButton": ":/media/media/tl_left_hover.png",
        "frameAdvanceButton": ":/media/media/tl_right_hover.png",
        "addMarkerButton": ":/media/media/add_marker_hover.png",
        "removeMarkerButton": ":/media/media/remove_marker_hover.png",
        "previousMarkerButton": ":/media/media/previous_marker_hover.png",
        "nextMarkerButton": ":/media/media/next_marker_hover.png",
        "liveSoundButton": ":/media/media/audio_toggle.png",
        "viewFullScreenButton": ":/media/media/fullscreen_v2.png",
        "theatreModeButton": ":/media/media/theatre_mode.png",
    }
    for button_name, icon_path in icon_map.items():
        button = getattr(main_window, button_name, None)
        if button is not None:
            button.setIcon(QtGui.QIcon(icon_path))

    set_play_button_icon(main_window)
    set_record_button_icon(main_window)


def set_play_button_icon_to_play(main_window: "MainWindow"):
    """Sets the Play button icon and tooltip to the 'ready-to-play' (stopped) state."""
    main_window.buttonMediaPlay.setIcon(QtGui.QIcon(":/media/media/play_hover.png"))
    main_window.buttonMediaPlay.setToolTip("Play")


def set_play_button_icon_to_stop(main_window: "MainWindow"):
    """Sets the Play button icon and tooltip to the 'playing active' (stop) state."""
    main_window.buttonMediaPlay.setIcon(QtGui.QIcon(":/media/media/play_on.png"))
    main_window.buttonMediaPlay.setToolTip("Stop")


def reset_media_buttons(main_window: "MainWindow"):
    """
    Resets the Play and Record buttons to their unchecked, enabled state without
    triggering their toggled/clicked signals.  Updates icons to match the new state.
    """
    # Rest the state and icons of the buttons without triggering Onchange methods
    main_window.buttonMediaPlay.blockSignals(True)
    main_window.buttonMediaPlay.setChecked(False)
    main_window.buttonMediaPlay.setEnabled(True)  # Re-enable the button
    main_window.buttonMediaPlay.blockSignals(False)
    main_window.buttonMediaRecord.blockSignals(True)
    main_window.buttonMediaRecord.setChecked(False)
    main_window.buttonMediaRecord.blockSignals(False)
    set_play_button_icon(main_window)
    set_record_button_icon(main_window)


def set_play_button_icon(main_window: "MainWindow"):
    """Updates the Play button icon and tooltip to reflect its current checked state."""
    if main_window.buttonMediaPlay.isChecked():
        main_window.buttonMediaPlay.setIcon(QtGui.QIcon(":/media/media/play_on.png"))
        main_window.buttonMediaPlay.setToolTip("Stop")
    else:
        main_window.buttonMediaPlay.setIcon(QtGui.QIcon(":/media/media/play_hover.png"))
        main_window.buttonMediaPlay.setToolTip("Play")


def set_record_button_icon(main_window: "MainWindow"):
    """Updates the Record button icon and tooltip to reflect its current checked state."""
    if main_window.buttonMediaRecord.isChecked():
        main_window.buttonMediaRecord.setIcon(QtGui.QIcon(":/media/media/rec_on.png"))
        main_window.buttonMediaRecord.setToolTip("Stop Recording")
    else:
        main_window.buttonMediaRecord.setIcon(
            QtGui.QIcon(":/media/media/rec_hover.png")
        )
        main_window.buttonMediaRecord.setToolTip("Start Recording")


# @misc_helpers.benchmark
@QtCore.Slot(int)
def on_change_video_seek_slider(main_window: "MainWindow", new_position=0):
    """
    Slot connected to the slider's valueChanged signal.

    Stops any active processing, seeks the capture to the new position, reads the
    raw frame for immediate preview, and defers heavy post-seek work (marker
    application, AutoSwap) until the slider is released.
    """
    video_processor = main_window.video_processor

    is_actively_processing = (
        video_processor.processing
        or video_processor.is_processing_segments
        or video_processor.recording
    )
    capture_needs_recovery = (
        video_processor.file_type == "video"
        and bool(video_processor.media_path)
        and (
            not video_processor.media_capture
            or not video_processor.media_capture.isOpened()
        )
    )

    if is_actively_processing or capture_needs_recovery:
        was_processing = video_processor.stop_processing(refresh_current_frame=False)
        if was_processing:
            print("[WARN] Processing in progress. Stopping current processing.")
    else:
        # Cancel any in-flight single-frame preview asynchronously without blocking the GUI thread,
        # wiping the frame caches, or reloading button icons on every slider drag tick.
        video_processor._cancel_single_frame_preview_state(wait=False)

    video_processor.current_frame_number = new_position
    video_processor.next_frame_to_display = new_position
    update_video_time_line_edit(main_window, new_position)
    update_drop_frame_button_label(main_window)
    if video_processor.media_capture:
        target_height = video_processor._get_target_input_height()
        is_cached = (
            video_processor._cached_raw_frame_media_path == video_processor.media_path
            and video_processor._cached_raw_frame_number == new_position
            and video_processor._cached_raw_frame_target_height == target_height
            and video_processor._cached_raw_frame_bgr is not None
        )

        if is_cached:
            ret = True
            frame = video_processor._cached_raw_frame_bgr
        else:
            misc_helpers.seek_frame(video_processor.media_capture, new_position)

            # Read the raw frame (applying target_height if GlobalInputResizeToggle is active)
            # so process_current_frame() can reuse it directly without a second seek/decode.
            ret, frame = misc_helpers.read_frame(
                video_processor.media_capture,
                video_processor.media_rotation,
                preview_target_height=target_height,
            )

        if ret and frame is not None:
            # Cache the raw frame for both process_current_frame() and near-EOF fallback
            video_processor._seek_cached_frame = (new_position, frame)
            video_processor._cached_raw_frame_media_path = video_processor.media_path
            video_processor._cached_raw_frame_number = new_position
            video_processor._cached_raw_frame_target_height = target_height
            video_processor._cached_raw_frame_bgr = frame
            video_processor._last_requested_frame_num = new_position

            # --- HYBRID NAVIGATION PREVIEW ---
            is_stepping = getattr(main_window, "_is_stepping_media", False)
            is_compare_active = getattr(main_window, "view_face_compare_enabled", False)
            is_mask_active = getattr(main_window, "view_face_mask_enabled", False)

            # Suppress raw frame display ONLY if we are stepping via actions/shortcuts
            # AND a special preview mode (Compare/Mask) is currently active.
            suppress_flash = is_stepping and (is_compare_active or is_mask_active)

            if not suppress_flash:
                # Standard scrubbing: push the raw frame to the UI immediately for fast response
                pixmap = common_widget_actions.get_pixmap_from_frame(main_window, frame)
                graphics_view_actions.update_graphics_view(
                    main_window,
                    pixmap,
                    new_position,
                    size_mode="native_pixmap_size",
                )

        else:
            # VP-34: Read failed. Trigger a stop/reopen cycle to recover from silent handle failures.
            print(
                f"[WARN] on_change_video_seek_slider: Read failed at frame {new_position}. Attempting recovery..."
            )
            video_processor._seek_cached_frame = None
            main_window.last_seek_read_failed = True
            video_processor.stop_processing()

    # Only update parameters and widgets if the slider is NOT being actively dragged.
    # This ensures playback, clicks, and button presses update the UI,
    # but fast scrubbing does not cause lag or skip marker updates.
    if not main_window.videoSeekSlider.isSliderDown():
        run_post_seek_actions(main_window, new_position)
    # Do not automatically restart the video, let the user press Play to resume
    # print("on_change_video_seek_slider: Video stopped after slider movement.")


def _get_marker_data_for_position(
    main_window: "MainWindow", new_position: int
) -> MarkerData | None:
    """
    Finds the marker data that should be active at a given frame position.
    It looks for the marker at the exact position, or the nearest one *before* it.
    """
    if not main_window.markers:
        return None

    # 1. Check for an exact match first (most common case for playback/buttons)
    if new_position in main_window.markers:
        return main_window.markers.get(new_position)

    # 2. If no exact match, find the last marker *before* this position
    # Get all marker keys that are less than or equal to the current position
    relevant_marker_keys = [k for k in main_window.markers.keys() if k <= new_position]

    if not relevant_marker_keys:
        # No markers at or before this position
        return None

    # 3. Get the most recent (largest) key from that list
    last_marker_key = max(relevant_marker_keys)
    return main_window.markers.get(last_marker_key)


APPLICATION_CONTROL_KEYS = frozenset(
    {
        "ThemeSelection",
        "KeepControlsToggle",
        "KeepFoundFacesToggle",
        "KeepInputToggle",
        "ConfirmBeforeStoppingRecordingToggle",
        "ConfirmRecordingRecoveryToggle",
        "AutoSaveLastWorkspaceToggle",
        "AutoLoadWorkspaceToggle",
        "SliderMouseWheelControlToggle",
        "SortEmbeddingsAZToggle",
        "SkipClearConfirmationToggle",
        "EnableMediaToastToggle",
        "ToastDurationText",
        "ShowSeekBarThumbnailsToggle",
        "VideoSeekMaxFrameSlider",
        "TheatreModeUsesFullscreenToggle",
        "TargetMediaFolderRecursiveToggle",
        "InputFacesFolderRecursiveToggle",
        "AutoLoadTargetFolderToggle",
    }
)

PROTECTED_MARKER_CONTROL_KEYS = APPLICATION_CONTROL_KEYS | {
    "FindFacesMergeSimilarToggle",
    "TrackMarkersToggle",
    "AutoSwapToggle",
    "ProvidersPrioritySelection",
    "TrtContextMemorySharingToggle",
    "nThreadsSlider",
    "nStreamSlider",
    "KeepModelsAliveToggle",
    "PyNvVideoCodecDecodeToggle",
    "HdVideoColorsToggle",
    "ForceFragmentedRecordingToggle",
    "OutputMediaFolder",
    "OutputToTargetLocationToggle",
    "PreserveOutputDirectoryStructureToggle",
    "ClusterOutputBySourceToggle",
    "OutputFpsCapEnableToggle",
    "OutputMaxFpsSlider",
    "FrameEnhancerDownToggle",
    "KeyFrameIntervalSlider",
    "PyNvVideoCodecEncodeToggle",
    "HDREncodeToggle",
    "FFMpegOptionsToggle",
    "NvEncCodecSelection",
    "NvEncTuningSelection",
    "FFPresetsSDRSelection",
    "FFPresetsHDRSelection",
    "FFQualitySlider",
    "FFAutoMatchSourceQualityToggle",
    "FFSpatialAQToggle",
    "FFTemporalAQToggle",
    "OpenOutputToggle",
    "AutoSaveWorkspaceToggle",
    "ImageFormatToggle",
    "VideoPlaybackCustomFpsToggle",
    "VideoPlaybackCustomFpsSlider",
    "VideoPlaybackBufferingToggle",
    "VideoPlaybackSegmentsToggle",
    "VideoPlaybackLoopToggle",
    "FrameSkipStepSlider",
    "LiveSoundVolumeDecimalSlider",
    "WebcamMaxNoSelection",
    "WebcamBackendSelection",
    "WebcamMaxResSelection",
    "WebCamMaxFPSSelection",
    "SendVirtCamFramesEnableToggle",
    "VirtCamBackendSelection",
}


def merge_marker_state(
    base_params: FacesParametersTypes,
    base_control: ControlTypes,
    marker_data: MarkerData | None,
    parameter_widgets: dict[str, Any] | None,
    default_params: Any,
    active_face_ids: list[str] | tuple[str, ...],
    protected_keys: frozenset[str] = PROTECTED_MARKER_CONTROL_KEYS,
) -> tuple[FacesParametersTypes, ControlTypes]:
    """Pure state merge for applying a marker onto current parameters & control.

    Shared between GUI single-frame seeking (update_parameters_and_control_from_marker)
    and background playback/recording (_detector_loop) so both honor protected keys,
    preserve non-widget controls, and fill defaults for newly added target faces.
    """
    if not marker_data:
        return base_params, base_control

    # 1. Parameters: clone marker parameters and ensure all active faces have entries
    merged_params: FacesParametersTypes = copy.deepcopy(
        marker_data.get("parameters", {})
    )
    default_dict = (
        dict(default_params.data)
        if hasattr(default_params, "data")
        else (dict(default_params) if isinstance(default_params, dict) else {})
    )
    for face_id_key in active_face_ids:
        fid = str(face_id_key)
        if fid not in merged_params:
            merged_params[fid] = ParametersTypes(
                misc_helpers.ParametersDict(copy.deepcopy(default_dict), default_dict)
            )

    # 2. Control: preserve non-widget keys; only reset widget-backed controls when
    # marker_data actually supplies a "control" dict.
    merged_control: ControlTypes = cast(ControlTypes, dict(base_control))
    marker_control = marker_data.get("control")
    if isinstance(marker_control, dict) and marker_control:
        widgets = parameter_widgets or {}
        for widget_name, widget in widgets.items():
            if (
                widget_name in merged_control
                and widget_name not in protected_keys
                and hasattr(widget, "default_value")
            ):
                raw_default = widget.default_value
                if callable(raw_default):
                    raw_default = raw_default()
                elif (
                    hasattr(widget, "scale_factor")
                    and isinstance(raw_default, (int, float))
                    and not isinstance(raw_default, bool)
                ):
                    scale = getattr(widget, "scale_factor", 1) or 1
                    raw_default = float(raw_default) / float(scale)
                merged_control[widget_name] = raw_default
        merged_control.update(
            {
                key: copy.deepcopy(value)
                for key, value in marker_control.items()
                if key not in protected_keys
            }
        )

    return merged_params, merged_control


def update_parameters_and_control_from_marker(
    main_window: "MainWindow", new_position: int
):
    """
    Loads the parameters and control state stored in the nearest marker at or before
    *new_position* into the live main_window state.

    If no marker is found, the current state is left unchanged. Protected global
    control keys are always preserved after the load.
    """
    marker_data = _get_marker_data_for_position(main_window, new_position)
    if not marker_data:
        return

    active_face_ids = [str(fid) for fid in main_window.target_faces.keys()]
    merged_params, merged_control = merge_marker_state(
        main_window.parameters,
        main_window.control,
        marker_data,
        getattr(main_window, "parameter_widgets", None),
        getattr(main_window, "default_parameters", {}),
        active_face_ids,
    )
    main_window.parameters = merged_params
    # Update live control dict in place without .clear() so concurrent reader threads
    # never observe an empty control dictionary mid-transition.
    main_window.control.update(merged_control)
    for _k in list(main_window.control.keys()):
        if _k not in merged_control:
            main_window.control.pop(_k, None)


def update_widget_values_from_markers(main_window: "MainWindow", new_position: int):
    """
    Refreshes all UI widgets to reflect the parameter and control state that was
    loaded by update_parameters_and_control_from_marker for *new_position*.
    """
    prev_sync = getattr(main_window, "_syncing_marker_widgets", False)
    main_window._syncing_marker_widgets = True
    try:
        # 1. Update Parameter-based widgets (Face Swap, Editor, Restorers)
        if main_window.selected_target_face_id is not None:
            common_widget_actions.set_widgets_values_using_face_id_parameters(
                main_window, main_window.selected_target_face_id
            )
        else:
            # If no face is selected, update widgets to the "current" state
            # (which might be default or from the last marker).
            common_widget_actions.set_widgets_values_using_face_id_parameters(
                main_window, False
            )

        # 2. Update Control-based widgets (Settings, Denoiser)
        common_widget_actions.set_control_widgets_values(
            main_window, enable_exec_func=False
        )
    finally:
        main_window._syncing_marker_widgets = prev_sync
        if (
            not prev_sync
            and not getattr(main_window, "_batch_update_in_progress", False)
            and getattr(main_window, "_iris_preview_dirty", False)
            and hasattr(main_window, "refresh_iris_source_preview")
        ):
            main_window._iris_preview_dirty = False
            main_window.refresh_iris_source_preview()


def on_slider_moved(main_window: "MainWindow"):
    """Slot connected to sliderMoved; currently a no-op placeholder for future drag-time logic."""
    # print("Called on_slider_moved()")
    main_window.videoSeekSlider.value()
    # print(f"\nSlider Moved. position: {position}\n")


def on_slider_pressed(main_window: "MainWindow"):
    """Slot connected to sliderPressed; currently a no-op placeholder for future press-time logic."""
    main_window.videoSeekSlider.value()
    # print(f"\nSlider Pressed. position: {position}\n")


def run_post_seek_actions(main_window: "MainWindow", new_position: int):
    """
    Executes heavy operations (markers, AutoSwap) after a seek.
    This function is called after a slider release or a jump via button/shortcut.
    """

    # Reset ByteTracker state on every user-initiated seek so stale Kalman predictions
    # from the previous position do not corrupt detection on the new position.
    main_window.function_worker.reset_face_tracker()
    from app.processors import iris_color

    iris_color.reset_temporal_states(main_window)

    # Check if the user wants to update the UI based on markers when seeking
    track_markers_enabled = main_window.control.get("TrackMarkersToggle", False)

    if track_markers_enabled:
        # 1. Update parameters if the slider lands on a marker.
        # Acquire model_lock only around parameter/control mutation; release it
        # BEFORE updating Qt widgets so widget signals cannot deadlock on model_lock.
        with main_window.models_processor.model_lock:
            update_parameters_and_control_from_marker(main_window, new_position)
        update_widget_values_from_markers(main_window, new_position)
    # If tracking is disabled, we do nothing, preserving the user's manual changes.

    # 2. If AutoSwap is enabled, run face detection/matching NOW.
    # This is independent of marker tracking.
    if main_window.control.get("AutoSwapToggle", False):
        # Find new faces and add them to the target list.
        card_actions.find_target_faces(main_window)

        # This block is necessary to auto-select the first face and assign inputs.
        if main_window.target_faces and not main_window.selected_target_face_id:
            list(main_window.target_faces.values())[0].click()


# @misc_helpers.benchmark
def on_slider_released(main_window: "MainWindow"):
    """
    This function is connected to the sliderReleased signal.
    It triggers
    the full processing pipeline ONLY AFTER the user has finished dragging.
    """
    # print("Called on_slider_released()")

    new_position = main_window.videoSeekSlider.value()  # Get the final position
    # print(f"\nSlider released. New position: {new_position}\n")

    video_processor = main_window.video_processor
    if video_processor.media_capture:
        # Execute post seek (Markers, Autoswap)
        # Run post-seek actions ONCE on slider release to apply
        # the parameters for the final frame position.
        run_post_seek_actions(main_window, new_position)

        # This is the heavy processing call that runs the AI models (swap, etc.)
        # It will now use the correct faces and parameters from the functions above.
        video_processor.process_current_frame()


def process_swap_faces(main_window: "MainWindow"):
    """Triggers a single-frame re-process after the Swap Faces button state changes.

    Runs synchronously so the processed result (including any required model loading
    or first-time CUDA graph builds) is applied to the currently displayed frame
    before control returns to the UI, matching the behaviour of the single-frame-step
    advance button.  Build-progress dialogs are shown via show_build_dialog signals
    emitted before each TensorRT build; those signals call processEvents() so the
    dialog paints even while the main thread is occupied.
    """
    if main_window.swapfacesButton.isChecked():
        common_widget_actions.forget_cancelled_builds(main_window)
    video_processor = main_window.video_processor
    video_processor.process_current_frame(synchronous=True)


def process_edit_faces(main_window: "MainWindow"):
    """Triggers a single-frame re-process after the Edit Faces button state changes.

    Runs synchronously for the same reason as process_swap_faces.
    """
    if main_window.editFacesButton.isChecked():
        common_widget_actions.forget_cancelled_builds(main_window)
    video_processor = main_window.video_processor
    video_processor.process_current_frame(synchronous=True)


def process_compare_checkboxes(main_window: "MainWindow"):
    """Triggers a single-frame re-process and view resize after a compare/mask checkbox changes."""
    main_window.video_processor.process_current_frame(fit_on_complete=True)


def save_current_frame_to_file(main_window: "MainWindow"):
    """
    Saves the currently displayed (processed) frame to an image file in the output folder.

    The format (PNG or JPEG) is determined by the ImageFormatToggle control.
    Shows an error message if no output folder is configured or no valid frame is available.
    """
    if not main_window.outputFolderLineEdit.text():
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "No Output Folder Selected",
            "Please select an Output folder to save the Images/Videos before Saving/Recording!",
            main_window,
        )
        return
    output_folder = resolve_output_folder(
        main_window, str(main_window.video_processor.media_path)
    )
    raw_frame = main_window.video_processor.current_frame
    frame = raw_frame.copy() if isinstance(raw_frame, numpy.ndarray) else None
    image_format = "image"
    if main_window.control["ImageFormatToggle"]:
        image_format = "jpegimage"

    if isinstance(frame, numpy.ndarray):
        os.makedirs(output_folder, exist_ok=True)
        save_filename = misc_helpers.get_output_file_path(
            main_window.video_processor.media_path,
            output_folder,
            media_type=image_format,
        )
        if save_filename:
            # frame is main_window.video_processor.current_frame, which is already RGB.
            frame = frame[..., ::-1]
            pil_image = Image.fromarray(
                frame
            )  # Correct: Pass RGB frame directly to Pillow.
            if main_window.control["ImageFormatToggle"]:
                pil_image.save(save_filename, "JPEG", quality=95)
            else:
                pil_image.save(save_filename, "PNG")
            common_widget_actions.create_and_show_toast_message(
                main_window,
                "Image Saved",
                f"Saved Current Image to file: {save_filename}",
            )

    else:
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "Invalid Frame",
            "Cannot save the current frame!",
            parent_widget=main_window.saveImageButton,
        )


class _BatchImageOptions(TypedDict, total=False):
    quality: int


def media_processing_active(main_window: "MainWindow") -> bool:
    """Guard both queue entry points, including before a journal is created."""
    processor = main_window.video_processor
    depth = getattr(processor, "_finalizing_depth", 0)
    return (
        getattr(main_window, "is_batch_processing", False) is True
        or getattr(processor, "recording", False) is True
        or getattr(processor, "is_processing_segments", False) is True
        or (isinstance(depth, int) and depth > 0)
    )


def process_batch_images(
    main_window: "MainWindow",
    process_all_faces: bool,
    *,
    recovery_queue=None,
    recovery_options=None,
):
    """
    Processes a batch of images and/or videos from the target list.

    If 'process_all_faces' is True (Batch Process All Faces):
    - Processes ONLY images.
    - Finds all faces in each image and applies current settings.

    If 'process_all_faces' is False (Batch Process Selected Face):
    - Processes BOTH images and videos.
    - Images: Applies current UI settings (target faces, inputs) to the image.
    - Videos: Applies current UI settings (markers, inputs, etc.) by running a full 'record' operation.
    """
    from app.processors.video_utils.job_recovery_queue import JobRecoveryQueue
    from app.processors.video_utils.recording_checkpoint import (
        CheckpointError,
        RecoveryDependencyUnavailable,
    )
    from app.processors.video_utils.recovery_session import (
        MEDIA_RETRY_EXIT_CODE,
        RECOVERY_DEFERRED_EXIT_CODE,
        exit_on_cuda_error,
        recovery_directory,
    )
    from app.ui.widgets.actions import list_view_actions

    job_processor = getattr(main_window, "job_processor", None)
    if media_processing_active(main_window) or (
        job_processor is not None and job_processor.isRunning()
    ):
        if recovery_options is not None:
            raise RecoveryDependencyUnavailable("Media processor is busy")
        return
    if block_if_issue_scan_active(main_window, "batch process media"):
        if recovery_options is not None:
            raise RecoveryDependencyUnavailable("Issue scan is active")
        return

    # 1. Check if output folder is set
    if not main_window.outputFolderLineEdit.text():
        if recovery_options is not None:
            raise CheckpointError("Missing batch output folder")
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "No Output Folder Selected",
            "Please select an Output folder to save the Images/Videos before Saving/Recording!",
            main_window,
        )
        return

    common_widget_actions.forget_cancelled_builds(main_window)

    # 2. Collect all media paths from the target list
    media_files_to_process = []  # List of tuples: (media_path, file_type)
    num_images = 0
    num_videos = 0

    # Iterate through the TargetVideosList to find items
    for i in range(
        main_window.targetVideosList.count() if recovery_queue is None else 0
    ):
        item = main_window.targetVideosList.item(i)
        widget = (
            item.cardButton()
            if item is not None and hasattr(item, "cardButton")
            else None
        ) or main_window.targetVideosList.itemWidget(item)
        if not widget:
            continue

        file_type = widget.file_type
        media_path = widget.media_path

        if process_all_faces:
            # "All Faces" mode only processes images
            if file_type == "image":
                media_files_to_process.append((media_path, file_type))
                num_images += 1
        else:
            # "Selected Face" mode processes images AND videos
            if file_type == "image":
                media_files_to_process.append((media_path, file_type))
                num_images += 1
            elif file_type == "video":
                media_files_to_process.append((media_path, file_type))
                num_videos += 1

    # 3. Check if any media files were found
    if recovery_queue is not None:
        media_files_to_process = [
            (item["media"], item["type"]) for item in recovery_queue.data["jobs"]
        ]
    if not media_files_to_process:
        if recovery_options is not None:
            raise CheckpointError("Empty recovery queue")
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "No Media Found",
            "No compatible images (or videos) found in the target list to process.",
            main_window,
        )
        return

    # We need a copy of the current UI parameters (for 'all faces' mode)
    saved_current_parameters = None
    if process_all_faces:
        if main_window.current_widget_parameters is not None:
            saved_current_parameters = main_window.current_widget_parameters.copy()

    # Get the currently selected source faces and embeddings (for both modes)
    embeddings = list_view_actions.get_all_merged_embeddings(main_window)
    saved_input_faces = [
        face for face in main_window.input_faces.values() if face.isChecked()
    ]
    saved_embeddings = [embed for embed in embeddings.values() if embed.isChecked()]
    if recovery_options is not None:
        for key, assets in (
            ("assigned_input_faces", main_window.input_faces),
            ("assigned_merged_embeddings", embeddings),
        ):
            missing = [item for item in recovery_options[key] if item not in assets]
            if missing:
                raise CheckpointError(f"Missing batch {key}: {missing}")
        saved_input_faces = [
            main_window.input_faces[face_id]
            for face_id in recovery_options["assigned_input_faces"]
        ]
        saved_embeddings = [
            embeddings[embedding_id]
            for embedding_id in recovery_options["assigned_merged_embeddings"]
        ]
        parameters = recovery_options["parameters"]
        saved_current_parameters = (
            misc_helpers.ParametersDict(parameters, main_window.default_parameters.data)
            if parameters is not None
            else None
        )

    # Check if at least one source is selected (for both modes)
    if not saved_input_faces and not saved_embeddings:
        if recovery_options is not None:
            raise CheckpointError("No saved batch face assignments")
        common_widget_actions.create_and_show_messagebox(
            main_window,
            "No Input Faces",
            "Please select at least one Input Face or Embedding to use for swapping.",
            main_window,
        )
        return

    # 4. Confirmation Dialog
    if process_all_faces:
        confirm_title = "Confirm Batch Swap (All Faces)"
        confirm_msg = (
            f"Found {num_images} images in the target list.\n\n"
            "This will find ALL faces in each image and process them using the "
            "currently selected input faces and parameters.\n\n"
            "Proceed with batch swap?"
        )
    else:
        confirm_title = "Confirm Batch Swap (Current Config)"
        confirm_msg = (
            f"Found {num_images} images and {num_videos} videos in the target list.\n\n"
            "This will process each item using the current UI configuration "
            "(Using the selected inputs faces and parameters on the selected Target Face).\n\n"
            "Proceed with batch swap?"
        )

    if recovery_queue is None:
        reply = QtWidgets.QMessageBox.question(
            main_window,
            confirm_title,
            confirm_msg,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )

        if reply == QtWidgets.QMessageBox.No:
            return

        directory = recovery_directory()
        if directory is not None:
            from app.processors.video_utils.recovery_bridge import begin_media_batch
            from app.ui.widgets.actions import job_manager_actions

            try:
                parameters = (
                    job_manager_actions.convert_parameters_to_job_type(
                        main_window, saved_current_parameters, dict
                    )
                    if saved_current_parameters is not None
                    else None
                )
                options = {
                    "all_faces": process_all_faces,
                    "assigned_input_faces": [
                        str(key)
                        for key, face in main_window.input_faces.items()
                        if face.isChecked()
                    ],
                    "assigned_merged_embeddings": [
                        str(key)
                        for key, embed in embeddings.items()
                        if embed.isChecked()
                    ],
                    "parameters": parameters,
                }
                recovery_queue = begin_media_batch(
                    main_window, media_files_to_process, options
                )
            except Exception as exc:
                traceback.print_exc()
                common_widget_actions.create_and_show_messagebox(
                    main_window, "Batch Recovery Error", str(exc), main_window
                )
                return

    # 5. Store original state to restore it later
    original_media_path = main_window.video_processor.media_path
    original_file_type = main_window.video_processor.file_type
    original_frame_num = main_window.video_processor.current_frame_number
    original_fps = getattr(main_window.video_processor, "fps", 0)
    original_media_rotation = getattr(main_window.video_processor, "media_rotation", 0)

    # Store target faces to restore in finally:
    # For process_all_faces=True, clear_target_faces deletes the Qt card widgets and
    # clears their embedding_store dicts, so snapshot pure-Python data to rebuild them.
    original_target_faces = {}
    original_selected_target_face_id = getattr(
        main_window, "selected_target_face_id", None
    )
    original_target_face_snapshots = []
    if not process_all_faces:
        original_target_faces = main_window.target_faces.copy()
    else:
        for fid, tf in (getattr(main_window, "target_faces", None) or {}).items():
            cropped = getattr(tf, "cropped_face", None)
            cropped_copy = (
                cropped.copy()
                if cropped is not None and hasattr(cropped, "copy")
                else cropped
            )
            emb_store_copy = {
                k: v.copy() if hasattr(v, "copy") else v
                for k, v in (getattr(tf, "embedding_store", None) or {}).items()
            }
            assigned_inputs = dict(getattr(tf, "assigned_input_faces", None) or {})
            assigned_embeds = dict(
                getattr(tf, "assigned_merged_embeddings", None) or {}
            )
            params_copy = (
                main_window.parameters[fid].copy()
                if fid in (getattr(main_window, "parameters", None) or {})
                else None
            )
            aged_emb_raw = getattr(tf, "aged_input_embedding", None) or {}
            aged_emb_copy = {
                k: v.copy() if hasattr(v, "copy") else v
                for k, v in aged_emb_raw.items()
            }
            aged_kv_copy = getattr(tf, "aged_kv_map", None)
            original_target_face_snapshots.append(
                (
                    fid,
                    cropped_copy,
                    emb_store_copy,
                    assigned_inputs,
                    assigned_embeds,
                    params_copy,
                    aged_emb_copy,
                    aged_kv_copy,
                )
            )

    # 6. Setup Progress Dialog
    progress_dialog = widget_components.ProgressDialog(
        "Starting batch processing...",
        "Cancel",
        0,
        len(media_files_to_process),
        main_window,
    )
    progress_dialog.setWindowModality(QtCore.Qt.WindowModal)
    progress_dialog.setWindowTitle("Batch Processing Media")
    progress_dialog.setValue(0)
    progress_dialog.show()

    completed = recovery_queue.data["completed"] if recovery_queue else []
    failed_count = sum(item.get("incomplete") is True for item in completed)
    processed_count = len(completed) - failed_count
    batch_error: Exception | None = None
    loading_resumed_video = False
    cancel_timed_out = False
    main_window.is_batch_processing = True
    if recovery_queue:
        from app.processors.video_utils.recovery_bridge import finish_batch_item

    try:
        # 7. Processing Loop
        for i in range(len(completed), len(media_files_to_process)):
            media_path, file_type = media_files_to_process[i]
            # Update progress and check for cancellation
            progress_dialog.setValue(i)
            progress_dialog.setLabelText(f"Processing: {os.path.basename(media_path)}")
            QtWidgets.QApplication.processEvents()  # Keep UI responsive

            if progress_dialog.confirmedCanceled():
                break

            if recovery_queue:
                main_window._recoverable_media_item = recovery_queue.data["jobs"][i]
                if file_type == "image" and recovery_queue.finish_prepared_image():
                    processed_count += 1
                    continue
            image_to_publish = None
            try:
                # --- PROCESSING LOGIC ---

                # 7a.
                # Set the video_processor state to the new media
                main_window.video_processor.media_path = media_path
                main_window.video_processor.file_type = file_type
                main_window.video_processor._clear_single_frame_preview_caches()

                # --- Minimal Media Load ---
                # Release previous capture if it exists
                if main_window.video_processor.media_capture:
                    misc_helpers.release_capture(
                        main_window.video_processor.media_capture
                    )
                    main_window.video_processor.media_capture = None

                frame_bgr = None
                if file_type == "image":
                    frame_bgr = main_window.video_processor.read_target_image(
                        media_path
                    )
                    main_window.video_processor.max_frame_number = 0
                    main_window.video_processor.fps = 0
                    # Update the slider for images
                    prev_blocked = main_window.videoSeekSlider.blockSignals(True)
                    try:
                        main_window.videoSeekSlider.setMaximum(0)
                    finally:
                        main_window.videoSeekSlider.blockSignals(prev_blocked)

                elif file_type == "video":
                    # Only an existing recording needs a retry on input failure.
                    # A bad new video must not block the rest of the batch.
                    loading_resumed_video = (
                        recovery_queue is not None
                        and recovery_queue.data["current_recording"] is not None
                    )
                    # Get rotation for batch processing
                    rotation_angle = get_video_rotation(media_path)
                    main_window.video_processor.media_rotation = rotation_angle
                    media_capture = misc_helpers.open_video_capture(
                        media_path,
                        prefer_gpu=bool(
                            main_window.control.get("PyNvVideoCodecDecodeToggle", False)
                        ),
                        gpu_id=getattr(
                            getattr(main_window, "models_processor", None),
                            "gpu_id",
                            None,
                        ),
                    )
                    # Explicitly enable OpenCV's auto-rotation ---
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                        media_capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                    if not media_capture.isOpened():
                        misc_helpers.release_capture(media_capture)
                        raise RuntimeError(f"Could not open video file: {media_path}")

                    main_window.video_processor.media_capture = media_capture
                    max_frames = int(media_capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
                    if loading_resumed_video and max_frames <= 0:
                        raise RuntimeError(
                            f"Cannot determine video length: {media_path}"
                        )
                    main_window.video_processor.max_frame_number = max_frames
                    main_window.video_processor.fps = media_capture.get(
                        cv2.CAP_PROP_FPS
                    )

                    # Update the slider for this video
                    main_window.videoSeekSlider.blockSignals(True)
                    main_window.videoSeekSlider.setMaximum(max_frames)
                    main_window.videoSeekSlider.blockSignals(False)

                    ret, frame_bgr = misc_helpers.read_frame(
                        media_capture, rotation_angle
                    )
                    if not ret or frame_bgr is None:
                        raise RuntimeError(
                            f"Could not read first frame from: {media_path}"
                        )
                    misc_helpers.seek_frame(media_capture, 0)
                    loading_resumed_video = False

                if frame_bgr is None:
                    raise RuntimeError(f"Could not read image: {media_path}")
                main_window.video_processor.current_frame = frame_bgr[..., ::-1]
                main_window.video_processor.current_frame_number = 0
                main_window.video_processor.next_frame_to_display = 0
                # --- End Minimal Media Load ---

                if file_type == "image":
                    # --- IMAGE PROCESSING ---
                    if process_all_faces:
                        # --- "ALL FACES" LOGIC ---
                        card_actions.clear_target_faces(
                            main_window, refresh_frame=False
                        )
                        if saved_current_parameters is not None:
                            main_window.current_widget_parameters = (
                                saved_current_parameters.copy()
                            )
                        card_actions.find_target_faces(main_window)
                        for target_face in main_window.target_faces.values():
                            if saved_current_parameters:
                                main_window.parameters[target_face.face_id] = (
                                    saved_current_parameters.copy()
                                )
                            # Find Faces may have copied checked UI sources onto
                            # the new card. Use only the batch's saved selection.
                            target_face.assigned_input_faces.clear()
                            target_face.assigned_merged_embeddings.clear()
                            for input_face in saved_input_faces:
                                target_face.assigned_input_faces[input_face.face_id] = (
                                    input_face.embedding_store
                                )
                            for embed in saved_embeddings:
                                target_face.assigned_merged_embeddings[
                                    embed.embedding_id
                                ] = embed.embedding_store
                            target_face.calculate_assigned_input_embedding()

                    # Single-frame workers can fail without emitting a result.
                    # Never commit a raw preview or the previous frame as output.
                    processor = main_window.video_processor
                    processor.current_frame = None
                    processor.process_current_frame(
                        synchronous=True, suppress_raw_preview=True
                    )
                    frame = processor.current_frame
                    if not isinstance(frame, numpy.ndarray) or frame.size == 0:
                        raise RuntimeError("Image processing produced no frame")

                    image_format = "image"
                    if main_window.control["ImageFormatToggle"]:
                        image_format = "jpegimage"
                    output_folder = resolve_output_folder(main_window, str(media_path))
                    os.makedirs(output_folder, exist_ok=True)
                    save_filename = misc_helpers.get_output_file_path(
                        media_path,
                        output_folder,
                        media_type=image_format,
                    )

                    if save_filename:
                        image_format_name = (
                            "JPEG" if image_format == "jpegimage" else "PNG"
                        )
                        save_options: _BatchImageOptions = (
                            {"quality": 95} if image_format_name == "JPEG" else {}
                        )
                        # The processor emits BGR and Pillow expects RGB.
                        pil_image = Image.fromarray(
                            frame[..., ::-1]
                        )  # Convert BGR -> RGB for PIL
                        if recovery_queue:
                            image_to_publish = (
                                pil_image,
                                image_format_name,
                                save_options,
                                save_filename,
                            )
                        else:
                            pil_image.save(
                                save_filename, image_format_name, **save_options
                            )
                            processed_count += 1
                    else:
                        raise Exception("Could not generate output filename.")

                elif file_type == "video":
                    # --- VIDEO PROCESSING (Selected Face Mode Only) ---
                    # This will use the markers, inputs, etc., currently set in the UI
                    # and will block until the video is fully processed and saved.

                    # 1. Purge the tracker and the Temporal EMA state for the new video
                    if hasattr(main_window, "video_processor") and hasattr(
                        main_window.video_processor, "sequential_detector"
                    ):
                        main_window.video_processor.sequential_detector.reset_state()
                        print(
                            "[INFO] Batch: Detector state and Temporal EMA cleared for the new video."
                        )

                    # 2. Trigger the recording. This will start the async process.
                    record_video(main_window, True)

                    # Cancellation can be queued while the muxer owns the capture.
                    processor = main_window.video_processor
                    cancel_deadline = None
                    stop_requested = False
                    while (
                        processor.processing
                        or processor.is_processing_segments
                        or getattr(processor, "_finalizing_depth", 0)
                    ):
                        QtWidgets.QApplication.processEvents()
                        if progress_dialog.confirmedCanceled():
                            if cancel_deadline is None:
                                cancel_deadline = time.monotonic() + 180
                            elif time.monotonic() >= cancel_deadline:
                                cancel_timed_out = True
                                batch_error = TimeoutError("Video teardown timed out")
                                break
                            if not stop_requested and not getattr(
                                processor, "_finalizing_depth", 0
                            ):
                                stop_requested = True
                                processor.stop_processing()
                        QtCore.QThread.msleep(1)
                    if cancel_timed_out:
                        break

                    # 4. At this point, record_video has completed (or been aborted)
                    # We must check *again* if the loop was exited due to cancellation
                    # to avoid incorrectly incrementing the 'processed_count'.
                    error = getattr(
                        main_window.video_processor, "last_processing_error", None
                    )
                    if not progress_dialog.confirmedCanceled() and (
                        error
                        or getattr(
                            main_window.video_processor,
                            "last_recording_incomplete",
                            False,
                        )
                    ):
                        if not recovery_queue:
                            failed_count += 1
                        print(
                            f"[WARN] Batch: {media_path}: {error or 'Incomplete video'}. Continuing."
                        )
                    elif not progress_dialog.confirmedCanceled() and not recovery_queue:
                        print(f"[INFO] Finished processing video: {media_path}")
                        processed_count += 1
                    elif progress_dialog.confirmedCanceled():
                        print(
                            f"[WARN] Video processing was cancelled for: {media_path}"
                        )

            except Exception as e:
                if loading_resumed_video:
                    # Leave the journal untouched. The outer handler checks for
                    # fatal CUDA errors before scheduling a watchdog restart.
                    raise
                exit_on_cuda_error(e)
                # A failed resume check must not be committed as a skipped video.
                if (
                    recovery_queue
                    and file_type == "video"
                    and (
                        isinstance(e, RecoveryDependencyUnavailable)
                        or (
                            isinstance(e, CheckpointError)
                            and recovery_queue.data["current_recording"]
                        )
                    )
                ):
                    raise
                # Log the error for this specific file and continue
                print(f"[ERROR] Failed to process {media_path}: {e}")
                traceback.print_exc()
                if not recovery_queue:
                    failed_count += 1
                # Ensure processing is stopped if an error occurred
                if (
                    main_window.video_processor.processing
                    or main_window.video_processor.is_processing_segments
                ):
                    main_window.video_processor.stop_processing()

            if recovery_queue and not progress_dialog.confirmedCanceled():
                name = main_window._recoverable_media_item["name"]
                if file_type == "image":
                    succeeded = image_to_publish is not None
                    if image_to_publish is not None:
                        pil_image, format_name, save_options, filename = (
                            image_to_publish
                        )
                        if recovery_queue.data["current_recording"] is None:
                            recovery_queue.begin(
                                {
                                    "job_name": name,
                                    "strategy": "restart",
                                    "media": media_path,
                                    "output": filename,
                                }
                            )
                        staged = recovery_queue.image_stage_path()
                        try:
                            with staged.open("wb") as stream:
                                pil_image.save(stream, format_name, **save_options)
                                stream.flush()
                                os.fsync(stream.fileno())
                        except Exception as exc:
                            exit_on_cuda_error(exc)
                            print(f"[ERROR] Failed to save {media_path}: {exc}")
                            traceback.print_exc()
                            try:
                                staged.unlink(missing_ok=True)
                            except OSError as cleanup_error:
                                print(f"[WARN] Cannot remove {staged}: {cleanup_error}")
                            succeeded = False
                        else:
                            # Publication and journal errors must keep the item active.
                            recovery_queue.publish_image()
                    if not succeeded:
                        recovery_queue.skip_incomplete(name)
                else:
                    # The recorder may have already committed this video.
                    succeeded = finish_batch_item(name)
                    recovery_queue = JobRecoveryQueue.load(recovery_queue.directory)
                    if succeeded:
                        print(f"[INFO] Finished processing video: {media_path}")
                if succeeded:
                    processed_count += 1
                else:
                    failed_count += 1

        if recovery_queue and not cancel_timed_out:
            JobRecoveryQueue.load(recovery_queue.directory).finish(
                cancelled=progress_dialog.confirmedCanceled()
            )
    except Exception as exc:
        exit_on_cuda_error(exc)
        if recovery_queue is None:
            raise
        batch_error = exc
        traceback.print_exc()
    finally:
        main_window._recoverable_media_item = None
        # 8. Close the progress dialog
        progress_dialog.close_without_confirmation()

        # 9. Show completion message
        if batch_error is not None:
            kept = " Recovery progress was kept." if recovery_queue else ""
            result_msg = f"Batch interrupted.{kept}\n\n{batch_error}"
        elif progress_dialog.confirmedCanceled():
            result_msg = (
                f"Batch processing cancelled.\n\n"
                f"Processed: {processed_count}\n"
                f"Failed: {failed_count}"
            )
        else:
            result_msg = (
                f"Batch processing complete.\n\n"
                f"Successfully processed: {processed_count}\n"
                f"Failed to process: {failed_count}"
            )

        restart_for_retry = (
            loading_resumed_video and os.environ.get("VISOMASTER_WATCHDOG_CHILD") == "1"
        )
        defer_recovery = (
            batch_error is not None
            and recovery_queue is not None
            and not restart_for_retry
            and (
                recovery_options is not None
                or os.environ.get("VISOMASTER_WATCHDOG_CHILD") == "1"
            )
        )
        if restart_for_retry or defer_recovery:
            print(f"[WARN] {result_msg}", flush=True)

        def restore_original_state() -> None:
            # Clear faces from the last processed image IF we were in 'all faces' mode,
            # then rebuild any pre-existing target faces from the pre-batch snapshot (M-24).
            if process_all_faces:
                card_actions.clear_target_faces(main_window, refresh_frame=False)
                for (
                    fid,
                    cropped_copy,
                    emb_store_copy,
                    assigned_inputs,
                    assigned_embeds,
                    params_copy,
                    aged_emb_copy,
                    aged_kv_copy,
                ) in original_target_face_snapshots:
                    try:
                        pixmap = (
                            common_widget_actions.get_pixmap_from_frame(
                                main_window, cropped_copy
                            )
                            if cropped_copy is not None
                            else QtGui.QPixmap()
                        )
                        list_view_actions.add_media_thumbnail_to_target_faces_list(
                            main_window, cropped_copy, emb_store_copy, pixmap, fid
                        )
                        restored_tf = main_window.target_faces.get(fid)
                        if params_copy is not None:
                            main_window.parameters[fid] = params_copy
                        if restored_tf is not None:
                            restored_tf.assigned_input_faces = dict(assigned_inputs)
                            restored_tf.assigned_merged_embeddings = dict(
                                assigned_embeds
                            )
                            restored_tf.calculate_assigned_input_embedding()
                            if aged_emb_copy:
                                restored_tf.aged_input_embedding = dict(aged_emb_copy)
                            if aged_kv_copy is not None:
                                restored_tf.aged_kv_map = aged_kv_copy
                    except Exception as restore_exc:
                        print(
                            f"[WARN] Failed to restore target face '{fid}' after batch: {restore_exc}"
                        )
                if (
                    original_selected_target_face_id is not None
                    and original_selected_target_face_id in main_window.target_faces
                ):
                    main_window.selected_target_face_id = (
                        original_selected_target_face_id
                    )
                    restored_btn = main_window.target_faces[
                        original_selected_target_face_id
                    ]
                    main_window.cur_selected_target_face_button = restored_btn
                    face_set_actions.sync_active_face_set(main_window)
                    if hasattr(restored_btn, "setChecked"):
                        prev_blk = restored_btn.blockSignals(True)
                        try:
                            restored_btn.setChecked(True)
                        finally:
                            restored_btn.blockSignals(prev_blk)
                    if original_selected_target_face_id in main_window.parameters:
                        main_window.current_widget_parameters = main_window.parameters[
                            original_selected_target_face_id
                        ].copy()
                    common_widget_actions.set_widgets_values_using_face_id_parameters(
                        main_window, original_selected_target_face_id
                    )
                elif saved_current_parameters is not None:
                    main_window.current_widget_parameters = (
                        saved_current_parameters.copy()
                    )
                    common_widget_actions.set_widgets_values_using_face_id_parameters(
                        main_window, None
                    )
            else:
                # Otherwise, restore the original target faces
                main_window.target_faces = original_target_faces

            # A broken decoder must not turn a retry into a cancelled recovery.
            if main_window.video_processor.media_capture:
                try:
                    misc_helpers.release_capture(
                        main_window.video_processor.media_capture
                    )
                except Exception as exc:
                    if not loading_resumed_video and not defer_recovery:
                        raise
                    print(
                        f"[WARN] Failed to release the video capture: {exc}", flush=True
                    )

            main_window.video_processor.media_path = original_media_path
            main_window.video_processor.file_type = original_file_type
            main_window.video_processor.current_frame_number = original_frame_num
            main_window.video_processor.fps = original_fps
            main_window.video_processor.media_rotation = original_media_rotation

            # Do not restore the old capture object
            main_window.video_processor.media_capture = None  # original_media_capture

            # Never reopen the failed source for a preview while exiting.
            if restart_for_retry:
                QtWidgets.QApplication.exit(MEDIA_RETRY_EXIT_CODE)
            elif defer_recovery:
                QtWidgets.QApplication.exit(RECOVERY_DEFERRED_EXIT_CODE)
            elif main_window.video_processor.media_path and not (
                loading_resumed_video
                and os.path.normcase(os.path.normpath(original_media_path))
                == os.path.normcase(os.path.normpath(media_path))
            ):
                # Reload and re-process the frame that was active before the batch
                if main_window.video_processor.file_type == "video":
                    # --- Re-open the original video capture ---
                    print(
                        f"[INFO] Restoring original video capture: {original_media_path}"
                    )
                    new_capture = misc_helpers.open_video_capture(
                        original_media_path,
                        prefer_gpu=bool(
                            main_window.control.get("PyNvVideoCodecDecodeToggle", False)
                        ),
                        gpu_id=getattr(
                            getattr(main_window, "models_processor", None),
                            "gpu_id",
                            None,
                        ),
                    )
                    # Explicitly enable OpenCV's auto-rotation ---
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                        new_capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                    if new_capture and new_capture.isOpened():
                        main_window.video_processor.media_capture = new_capture
                        # Set the slider max back to the original video's max
                        original_max_frames = (
                            int(new_capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
                        )
                        main_window.videoSeekSlider.blockSignals(True)
                        main_window.videoSeekSlider.setMaximum(original_max_frames)
                        main_window.videoSeekSlider.setValue(original_frame_num)
                        main_window.videoSeekSlider.blockSignals(False)
                        main_window.video_processor.max_frame_number = (
                            original_max_frames
                        )
                    else:
                        print(
                            f"[ERROR] Failed to re-open original media capture: {original_media_path}"
                        )

                    main_window.video_processor.process_current_frame(synchronous=True)

                elif main_window.video_processor.file_type == "image":
                    # Correctly restore the slider for the image
                    main_window.videoSeekSlider.blockSignals(True)
                    main_window.videoSeekSlider.setMaximum(0)
                    main_window.videoSeekSlider.setValue(0)
                    main_window.videoSeekSlider.blockSignals(False)
                    main_window.video_processor.max_frame_number = 0
                    main_window.video_processor.process_current_frame(synchronous=True)
            else:
                # If no media was loaded, clear the scene
                main_window.scene.clear()
                # Manually update graphics view to show nothing
                graphics_view_actions.update_graphics_view(
                    main_window, QtGui.QPixmap(), 0
                )
                # Reset the slider
                main_window.videoSeekSlider.blockSignals(True)
                main_window.videoSeekSlider.setMaximum(0)
                main_window.videoSeekSlider.setValue(0)
                main_window.videoSeekSlider.blockSignals(False)
                main_window.video_processor.max_frame_number = 0

        try:
            if cancel_timed_out:
                # The recorder still owns the capture and its journal.
                if defer_recovery:
                    QtWidgets.QApplication.exit(RECOVERY_DEFERRED_EXIT_CODE)
            else:
                restore_original_state()
        finally:
            main_window.is_batch_processing = False

        if not restart_for_retry and not defer_recovery:
            common_widget_actions.create_and_show_messagebox(
                main_window,
                "Batch Interrupted" if batch_error is not None else "Batch Complete",
                result_msg,
                main_window,
            )


def toggle_live_sound(main_window: "MainWindow", toggle_value: bool):
    """
    Enables or disables live audio playback during video preview.

    A video that is playing goes on, the sound joins it or stops.
    """
    video_processor = main_window.video_processor
    if not toggle_value:
        video_processor.media_pipeline.stop_live_sound()
    elif (
        video_processor.processing
        and video_processor.file_type == "video"
        and not video_processor.recording
        and not video_processor.is_processing_segments
    ):
        video_processor.media_pipeline.start_live_sound()


def _set_media_controls_visible(main_window: "MainWindow", visible: bool):
    """
    Role: Recursively shows/hides media control widgets and safely manages layout spacers.
    Impact: Avoids blank spaces (cadres) by cleanly detaching spacers using takeAt()
            instead of forcing their sizes to 0. Also preserves the original visibility
            state of widgets to ensure media-specific elements (like timelines for images)
            remain hidden when restored.
    """
    if not hasattr(main_window, "_media_controls_currently_visible"):
        main_window._media_controls_currently_visible = True

    if main_window._media_controls_currently_visible == visible:
        return  # State unchanged

    main_window._media_controls_currently_visible = visible

    if not visible:
        main_window._media_spacers_storage = []
        main_window._media_widgets_state = {}

        def hide_and_remove(layout):
            # Iterate backwards to safely use takeAt() without breaking layout indices
            for i in reversed(range(layout.count())):
                item = layout.itemAt(i)
                if item.widget():
                    main_window._media_widgets_state[item.widget()] = (
                        item.widget().isVisible()
                    )
                    item.widget().hide()
                elif item.spacerItem():
                    spacer = layout.takeAt(i)
                    main_window._media_spacers_storage.append((layout, i, spacer))
                elif item.layout():
                    hide_and_remove(item.layout())

        hide_and_remove(main_window.verticalLayoutMediaControls)
    else:
        # Restore spacers safely in the exact original order
        storage = getattr(main_window, "_media_spacers_storage", [])
        for layout, i, spacer in reversed(storage):
            layout.insertItem(i, spacer)
        main_window._media_spacers_storage = []

        def show_widgets(layout):
            for i in range(layout.count()):
                item = layout.itemAt(i)
                if item.widget():
                    was_visible = getattr(main_window, "_media_widgets_state", {}).get(
                        item.widget(), True
                    )
                    item.widget().setVisible(was_visible)
                elif item.layout():
                    show_widgets(item.layout())

        show_widgets(main_window.verticalLayoutMediaControls)

    main_window.verticalLayout.invalidate()


def toggle_theatre_mode(main_window: "MainWindow"):
    """
    Role: Activates Theatre Mode by safely detaching UI elements and preventing layout crushing.
    Impact: Solves the "squashed text" bug and preserves exact QDockWidget sizes using saveState/restoreState.
    """

    is_theatre = getattr(main_window, "is_theatre_mode", False)
    if not is_theatre:
        # --- ENTER THEATRE MODE ---
        main_window.is_theatre_mode = True
        use_fullscreen_with_theatre = bool(
            getattr(main_window, "control", {}).get(
                "TheatreModeUsesFullscreenToggle", False
            )
        )

        if hasattr(main_window, "cancel_pending_dock_state_restore"):
            main_window.cancel_pending_dock_state_restore()

        # 0. Save the exact state of all docks and toolbars (sizes, proportions, splitters)
        main_window._saved_window_state = main_window.saveState()
        main_window._was_maximized = main_window.isMaximized()
        main_window._was_custom_fullscreen = main_window.isFullScreen()
        main_window._theatre_forced_fullscreen = bool(
            use_fullscreen_with_theatre and not main_window._was_custom_fullscreen
        )
        if main_window.isMaximized() or main_window.isFullScreen():
            main_window._was_normal_geometry = main_window.normalGeometry()
        else:
            main_window._was_normal_geometry = main_window.geometry()

        # 1. Save state and hide Docks, MenuBar
        main_window._saved_dock_states = {
            "input_Target_DockWidget": main_window.input_Target_DockWidget.isVisible(),
            "input_Faces_DockWidget": main_window.input_Faces_DockWidget.isVisible(),
            "jobManagerDockWidget": main_window.jobManagerDockWidget.isVisible(),
            "controlOptionsDockWidget": main_window.controlOptionsDockWidget.isVisible(),
            "menuBar": main_window.menuBar().isVisible(),
            "facesPanelGroupBox": main_window.facesPanelGroupBox.isVisible(),
        }

        main_window.input_Target_DockWidget.hide()
        main_window.input_Faces_DockWidget.hide()
        main_window.jobManagerDockWidget.hide()
        main_window.controlOptionsDockWidget.hide()
        main_window.menuBar().hide()
        main_window.facesPanelGroupBox.hide()

        # 2. Save and remove layout margins/spacings (Removes borders)
        main_window._saved_layout_props = {
            "h_margin": main_window.horizontalLayout.contentsMargins(),
            "v_margin": main_window.verticalLayout.contentsMargins(),
            "h_spacing": main_window.horizontalLayout.spacing(),
            "v_spacing": main_window.verticalLayout.spacing(),
            "frame_shape": main_window.graphicsViewFrame.frameShape(),
            "media_controls_margin": main_window.verticalLayoutMediaControls.contentsMargins(),
        }

        main_window.horizontalLayout.setContentsMargins(0, 0, 0, 0)
        main_window.verticalLayout.setContentsMargins(0, 0, 0, 0)
        main_window.horizontalLayout.setSpacing(0)
        main_window.verticalLayout.setSpacing(0)
        main_window.verticalLayoutMediaControls.setContentsMargins(0, 0, 0, 16)

        # 3. Safely detach spacers and hide Top Bar widgets
        main_window._top_bar_spacers = []
        main_window._top_bar_widgets_state = {}

        for i in reversed(range(main_window.panelVisibilityCheckBoxLayout.count())):
            item = main_window.panelVisibilityCheckBoxLayout.itemAt(i)
            if item.widget():
                main_window._top_bar_widgets_state[item.widget()] = (
                    item.widget().isVisible()
                )
                item.widget().hide()
            elif item.spacerItem():
                spacer = main_window.panelVisibilityCheckBoxLayout.takeAt(i)
                main_window._top_bar_spacers.append(
                    (main_window.panelVisibilityCheckBoxLayout, i, spacer)
                )

        # Detach main layout stray spacers (top/bottom empty spaces)
        main_window._main_v_spacers = []
        for i in reversed(range(main_window.verticalLayout.count())):
            item = main_window.verticalLayout.itemAt(i)
            if item.spacerItem():
                spacer = main_window.verticalLayout.takeAt(i)
                main_window._main_v_spacers.append(
                    (main_window.verticalLayout, i, spacer)
                )

        # 4. Hide media controls safely
        main_window._media_controls_currently_visible = True
        _set_media_controls_visible(main_window, False)

        # 5. Clean GraphicsView Frame for edge-to-edge video
        main_window.graphicsViewFrame.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        main_window.graphicsViewFrame.setStyleSheet("background-color: black;")
        main_window.graphicsViewFrame.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        main_window.graphicsViewFrame.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        # 6. Preserve the base window mode; optionally enter fullscreen with theatre.
        if main_window._was_custom_fullscreen or main_window._theatre_forced_fullscreen:
            if main_window._theatre_forced_fullscreen:
                main_window._fullscreen_restore_was_maximized = (
                    main_window._was_maximized
                )
                main_window._fullscreen_restore_geometry = (
                    None
                    if main_window._was_maximized
                    else main_window._was_normal_geometry
                )
            main_window.setWindowState(QtCore.Qt.WindowState.WindowFullScreen)
            main_window.showFullScreen()
            QtWidgets.QApplication.processEvents()
            main_window.is_full_screen = True
        else:
            main_window.is_full_screen = False

        # 7. Activate Hover Timer for media controls overlay
        if not hasattr(main_window, "theatre_hover_timer"):
            main_window.theatre_hover_timer = QtCore.QTimer(main_window)
            main_window.theatre_hover_timer.setInterval(100)

            def check_mouse_pos():
                if not getattr(main_window, "is_theatre_mode", False):
                    return
                mouse_pos = main_window.mapFromGlobal(QtGui.QCursor.pos())
                if mouse_pos.y() > main_window.height() * 0.85:
                    _set_media_controls_visible(main_window, True)
                else:
                    _set_media_controls_visible(main_window, False)

            main_window.theatre_hover_timer.timeout.connect(check_mouse_pos)

        main_window.theatre_hover_timer.start()

    else:
        # --- EXIT THEATRE MODE ---
        main_window.is_theatre_mode = False
        main_window.setUpdatesEnabled(False)

        if hasattr(main_window, "theatre_hover_timer"):
            main_window.theatre_hover_timer.stop()

        # 1. Force media controls to become visible and restore their spacers
        _set_media_controls_visible(main_window, True)

        # 2. Re-attach main layout stray spacers
        for layout, i, spacer in reversed(getattr(main_window, "_main_v_spacers", [])):
            layout.insertItem(i, spacer)
        main_window._main_v_spacers = []

        # 3. Re-attach top bar spacers and restore widget visibility
        for layout, i, spacer in reversed(getattr(main_window, "_top_bar_spacers", [])):
            layout.insertItem(i, spacer)
        main_window._top_bar_spacers = []

        for i in range(main_window.panelVisibilityCheckBoxLayout.count()):
            item = main_window.panelVisibilityCheckBoxLayout.itemAt(i)
            if item.widget():
                was_visible = getattr(main_window, "_top_bar_widgets_state", {}).get(
                    item.widget(), True
                )
                item.widget().setVisible(was_visible)

        # 4. Restore Main Layout Props (restores spaces and margins)
        props = getattr(main_window, "_saved_layout_props", {})
        if "h_margin" in props:
            main_window.horizontalLayout.setContentsMargins(props["h_margin"])
        if "v_margin" in props:
            main_window.verticalLayout.setContentsMargins(props["v_margin"])
        if "h_spacing" in props:
            main_window.horizontalLayout.setSpacing(props["h_spacing"])
        if "v_spacing" in props:
            main_window.verticalLayout.setSpacing(props["v_spacing"])
        if "frame_shape" in props:
            main_window.graphicsViewFrame.setFrameShape(props["frame_shape"])
        if "media_controls_margin" in props:
            main_window.verticalLayoutMediaControls.setContentsMargins(
                props["media_controls_margin"]
            )

        main_window.graphicsViewFrame.setStyleSheet("")
        main_window.graphicsViewFrame.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        main_window.graphicsViewFrame.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        # 5. Restore Docks & Panels
        states = getattr(main_window, "_saved_dock_states", {})
        if states.get("input_Target_DockWidget"):
            main_window.input_Target_DockWidget.show()
        if states.get("input_Faces_DockWidget"):
            main_window.input_Faces_DockWidget.show()
        if states.get("jobManagerDockWidget"):
            main_window.jobManagerDockWidget.show()
        if states.get("controlOptionsDockWidget"):
            main_window.controlOptionsDockWidget.show()
        if states.get("menuBar"):
            main_window.menuBar().show()
        if states.get("facesPanelGroupBox"):
            main_window.facesPanelGroupBox.show()
            hint_height = main_window.facesPanelGroupBox.sizeHint().height()
            main_window.facesPanelGroupBox.setMinimumHeight(hint_height)

        # Exit Fullscreen mode
        was_custom_fullscreen = getattr(main_window, "_was_custom_fullscreen", False)
        was_maximized = getattr(main_window, "_was_maximized", False)
        saved_normal_geometry = getattr(main_window, "_was_normal_geometry", None)
        main_window._theatre_forced_fullscreen = False

        _restore_window_base_mode(
            main_window,
            restore_to_fullscreen=was_custom_fullscreen,
            restore_to_maximized=was_maximized and not was_custom_fullscreen,
            restore_geometry=saved_normal_geometry,
        )

        # Restores the exact layout state of docks (fixes the Input Faces / Target Video sizing)
        if hasattr(main_window, "_saved_window_state"):
            main_window.restoreState(main_window._saved_window_state)

        # Force the application layout engine to process the new geometry immediately
        QtWidgets.QApplication.processEvents()
        main_window.verticalLayout.invalidate()

        # Release the minimum height lock so the UI is dynamically responsive again
        if states.get("facesPanelGroupBox"):
            main_window.facesPanelGroupBox.setMinimumHeight(0)

        main_window.setUpdatesEnabled(True)

    layout_actions.fit_image_to_view_onchange(main_window)


def _run_context_menu_theatre_toggle(main_window: "MainWindow") -> None:
    toggle_theatre_mode(main_window)
    graphics_view = main_window.graphicsViewFrame
    graphics_view.update()
    graphics_view.viewport().update()
    graphics_view.repaint()
    graphics_view.viewport().repaint()
    main_window.update()
    main_window._sync_viewer_menu_actions()
