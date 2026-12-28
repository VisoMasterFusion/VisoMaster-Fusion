import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

import cv2
import numpy as np
from pyqttoast import Toast, ToastPreset, ToastPosition
from PySide6 import QtWidgets, QtCore, QtGui

from app.ui.widgets import widget_components
import app.helpers.miscellaneous as misc_helpers
from app.helpers.miscellaneous import get_video_rotation
from app.helpers.typing_helper import (
    ControlTypes,
    FacesParametersTypes,
    ParametersTypes,
)
from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# PERF-01: Lazily built once from layout data (avoids circular import with control_actions)
_ALL_CONTROL_WIDGET_OPTIONS: Optional[dict] = None


def _get_all_control_widget_options() -> dict:
    global _ALL_CONTROL_WIDGET_OPTIONS
    if _ALL_CONTROL_WIDGET_OPTIONS is None:
        from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA
        from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA
        from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA

        options: dict = {}
        for _layout_source in (
            SETTINGS_LAYOUT_DATA,
            COMMON_LAYOUT_DATA,
            DENOISER_LAYOUT_DATA,
        ):
            for _group_data in _layout_source.values():
                for _widget_key, _widget_data in _group_data.items():
                    options[_widget_key] = _widget_data
        _ALL_CONTROL_WIDGET_OPTIONS = options
    return _ALL_CONTROL_WIDGET_OPTIONS


@QtCore.Slot(str, str, QtWidgets.QWidget)
def create_and_show_messagebox(
    main_window: "MainWindow",
    window_title: str,
    message: str,
    parent_widget: QtWidgets.QWidget,
):
    messagebox = QtWidgets.QMessageBox(parent_widget)
    messagebox.setWindowTitle(window_title)
    messagebox.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))

    messagebox.setText(message)
    messagebox.exec_()


def create_and_show_toast_message(
    main_window: "MainWindow", title: str, message: str, style_type="information"
):
    if hasattr(main_window, "control") and not main_window.control.get(
        "EnableMediaToastToggle", True
    ):
        return

    style_preset_map = {
        "success": ToastPreset.SUCCESS,
        "warning": ToastPreset.WARNING,
        "error": ToastPreset.ERROR,
        "information": ToastPreset.INFORMATION,
        "success_dark": ToastPreset.SUCCESS_DARK,
        "warning_dark": ToastPreset.WARNING_DARK,
        "error_dark": ToastPreset.ERROR_DARK,
        "information_dark": ToastPreset.INFORMATION_DARK,
    }
    toast = Toast(main_window)
    toast.setTitle(title)
    toast.setText(message)
    duration = 2000
    if hasattr(main_window, "control") and "ToastDurationText" in main_window.control:
        try:
            duration = int(float(main_window.control["ToastDurationText"]))
        except (ValueError, TypeError):
            pass
    toast.setDuration(duration)
    toast.setPosition(ToastPosition.TOP_RIGHT)  # Default: ToastPosition.BOTTOM_RIGHT
    toast.applyPreset(style_preset_map[style_type])  # Apply style preset
    toast.show()


def create_control(main_window: "MainWindow", control_name, control_value):
    main_window.control[control_name] = control_value


def recording_parameters_locked(main_window: "MainWindow") -> bool:
    processor = getattr(main_window, "video_processor", None)
    state = getattr(processor, "recovery_state", None)
    return (
        isinstance(state, dict)
        and state.get("strategy") == "resume"
        and bool(
            getattr(processor, "recording", False)
            or getattr(processor, "is_processing_segments", False)
        )
    )


# Options that choose a model or turn one on, unlike a folder, a theme or a color mode.
_MODEL_OPTION = re.compile(
    r"^(?!.*(Color|FFPresets|NvEnc|VirtCam|Theme)).*"
    r"((Model|Type2?|Mode|Res|Priority)Selection|Enable(Both|2)?Toggle)$"
)
_OTHER_MODEL_OPTIONS = {"LandmarkDetectToggle"} | {
    toggle.key for toggles in MODELS_TOGGLE_MAP.values() for toggle in toggles
}


def forget_cancelled_builds(main_window: "MainWindow") -> None:
    """For a new action: a model whose build was cancelled can be asked for again."""
    processor = getattr(main_window, "models_processor", None)
    if hasattr(processor, "forget_cancelled_builds"):
        processor.forget_cancelled_builds()


def _allow_cancelled_builds(
    main_window: "MainWindow", name: str, old_value, value
) -> None:
    """A new choice or option can need a model whose build was cancelled before."""
    if not (_MODEL_OPTION.match(name) or name in _OTHER_MODEL_OPTIONS):
        return
    if value != old_value and (value is True or isinstance(value, str)):
        forget_cancelled_builds(main_window)


def update_control(
    main_window: "MainWindow",
    control_name,
    control_value,
    exec_function: Optional[Callable] = None,
    exec_function_args: Optional[list] = None,
    enable_refresh_frame: bool = True,
):
    if getattr(
        main_window, "_syncing_marker_widgets", False
    ) or recording_parameters_locked(main_window):
        return
    exec_function_args = exec_function_args or []
    current_position = main_window.videoSeekSlider.value()

    # Update marker control too
    # FIX: We MUST update the dictionary value regardless of the exec_function,
    # otherwise marker data becomes stale and reverts user changes on seek.
    if main_window.markers.get(current_position):
        main_window.markers[current_position].setdefault(
            "control", cast(ControlTypes, {})
        )[control_name] = control_value

    _allow_cancelled_builds(
        main_window,
        control_name,
        main_window.control.get(control_name),
        control_value,
    )

    if exec_function:
        # Only execute the function if the value is different from current
        if main_window.control[control_name] != control_value:
            # By default an exec function definition should have atleast one parameter : MainWindow
            exec_function_args = [main_window, control_value] + exec_function_args
            exec_function(*exec_function_args)

    main_window.control[control_name] = control_value

    # Also update the feeder's state if it's running
    # BUG-16 / THREAD-03: feeder_control None check moved inside the lock to prevent TOCTOU race
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        # --- DIRTY FLAG ---
        main_window.video_processor.ui_state_is_dirty = True
        with main_window.video_processor.state_lock:
            # Cast to ControlTypes to satisfy the type checker, as feeder_control is typed
            if main_window.video_processor.feeder_control and control_name in cast(
                ControlTypes, main_window.video_processor.feeder_control
            ):
                cast(ControlTypes, main_window.video_processor.feeder_control)[
                    control_name
                ] = control_value

    if enable_refresh_frame:
        refresh_frame(main_window)


def create_default_parameter(
    main_window: "MainWindow", parameter_name, parameter_value
):
    main_window.default_parameters[parameter_name] = parameter_value


def create_parameter_dict_for_face_id(main_window: "MainWindow", face_id: str):
    if not main_window.parameters.get(face_id):
        parameters = (
            main_window.parameters.get(main_window.selected_target_face_id)
            or main_window.current_widget_parameters
            or main_window.default_parameters
        )
        if isinstance(parameters, dict):
            parameters = misc_helpers.ParametersDict(
                parameters, main_window.default_parameters
            )
        main_window.parameters[face_id] = parameters.copy()
    # print("Created parameter_dict_for_face_id", face_id)


def update_parameter(
    main_window: "MainWindow",
    parameter_name,
    parameter_value,
    enable_refresh_frame=True,
    exec_function: Optional[Callable] = None,
    exec_function_args: Optional[list] = None,
):
    if getattr(
        main_window, "_syncing_marker_widgets", False
    ) or recording_parameters_locked(main_window):
        return
    exec_function_args = exec_function_args or []
    current_position = main_window.videoSeekSlider.value()
    face_id = main_window.selected_target_face_id

    # Get the old value for comparison before any updates
    old_parameter_value = None
    if (
        main_window.target_faces
        and face_id
        and parameter_name in main_window.parameters[face_id]
    ):
        old_parameter_value = main_window.parameters[face_id][parameter_name]
    elif (
        main_window.current_widget_parameters
        and parameter_name in main_window.current_widget_parameters
    ):
        old_parameter_value = main_window.current_widget_parameters[parameter_name]

    _allow_cancelled_builds(
        main_window, parameter_name, old_parameter_value, parameter_value
    )

    # --- Update the data dictionaries ---

    # Update marker parameters if applicable
    if main_window.markers.get(current_position) and face_id:
        marker_params = main_window.markers[current_position].setdefault(
            "parameters", cast(FacesParametersTypes, {})
        )
        face_marker_params = marker_params.setdefault(
            face_id, cast(ParametersTypes, {})
        )
        face_marker_params[parameter_name] = parameter_value

    # Update parameters for the selected face
    if main_window.target_faces and face_id:
        main_window.parameters[face_id][parameter_name] = parameter_value
        # Also update the feeder's state if it's running
        # BUG-16 / THREAD-03: feeder_parameters None check moved inside the lock to prevent TOCTOU race
        if hasattr(main_window, "video_processor") and main_window.video_processor:
            # --- DIRTY FLAG ---
            main_window.video_processor.ui_state_is_dirty = True
            with main_window.video_processor.state_lock:
                if (
                    main_window.video_processor.feeder_parameters
                    and face_id in main_window.video_processor.feeder_parameters
                ):
                    main_window.video_processor.feeder_parameters[face_id][
                        parameter_name
                    ] = parameter_value

    # Always update the current widget state
    if main_window.current_widget_parameters:
        main_window.current_widget_parameters[parameter_name] = parameter_value

    # Lazily extract missing source embeddings when switching to a swapper family
    # that uses a different ArcFace recognition model (e.g. SimSwap / GhostFace / CSCS).
    if (
        parameter_name
        in (
            "SwapModelSelection",
            "SecondarySwapModelSelection",
            "SecondarySwapperEnableToggle",
        )
        and main_window.target_faces
        and face_id
        and face_id in main_window.target_faces
    ):
        target_face = main_window.target_faces[face_id]
        if getattr(target_face, "assigned_input_faces", None) and hasattr(
            target_face, "calculate_assigned_input_embedding"
        ):
            from app.processors.models_data import arcface_mapping_model_dict

            face_params: Any = main_window.parameters.get(face_id, {})
            needed_models: set[str] = set()
            primary_m = arcface_mapping_model_dict.get(
                str(face_params.get("SwapModelSelection", ""))
            )
            if primary_m:
                needed_models.add(primary_m)
            if face_params.get("SecondarySwapperEnableToggle", False):
                sec_m = arcface_mapping_model_dict.get(
                    str(face_params.get("SecondarySwapModelSelection", ""))
                )
                if sec_m:
                    needed_models.add(sec_m)
            assigned_embs = getattr(target_face, "assigned_input_embedding", None) or {}
            if any(
                m not in assigned_embs or getattr(assigned_embs[m], "size", 0) == 0
                for m in needed_models
            ):
                target_face.calculate_assigned_input_embedding()

    # --- Trigger actions ---

    # Refresh the frame if needed
    if enable_refresh_frame:
        refresh_frame(main_window)

    # Execute the associated function if the value has changed
    # This now runs even if no face is selected, fixing the unload issue.
    if exec_function and parameter_value != old_parameter_value:
        # The first argument is always the main_window, followed by the new value
        final_exec_args: list = [main_window, parameter_value] + exec_function_args
        exec_function(*final_exec_args)


def refresh_frame(
    main_window: "MainWindow",
    synchronous: bool = False,
    *,
    debounce: bool = True,
    fit_on_complete: bool = False,
):
    # PERF-05: Skip frame refresh if a batch update or marker widget sync is in progress
    if getattr(main_window, "_batch_update_in_progress", False) or getattr(
        main_window, "_syncing_marker_widgets", False
    ):
        return
    video_processor = main_window.video_processor
    if not video_processor.processing:
        if debounce and not fit_on_complete:
            video_processor.process_current_frame(synchronous=synchronous)
        else:
            video_processor.process_current_frame(
                synchronous=synchronous,
                debounce=debounce,
                fit_on_complete=fit_on_complete,
            )


def _resolve_target_face_id(
    main_window: "MainWindow", face_id: str | None = None
) -> str | None:
    resolved_face_id = face_id or main_window.selected_target_face_id
    if resolved_face_id and resolved_face_id in main_window.target_faces:
        return resolved_face_id
    return None


def _show_target_face_parameter_message(
    main_window: "MainWindow", title: str, message: str
):
    create_and_show_messagebox(
        main_window,
        title,
        message,
        parent_widget=main_window,
    )


def copy_selected_face_parameters(
    main_window: "MainWindow", face_id: str | None = None
) -> bool:
    face_id = _resolve_target_face_id(main_window, face_id)
    if not face_id:
        _show_target_face_parameter_message(
            main_window,
            "No target face selected",
            "Select a target face before copying parameters.",
        )
        return False

    face_parameters = main_window.parameters.get(face_id)
    if not face_parameters:
        _show_target_face_parameter_message(
            main_window,
            "No parameters found",
            "The selected target face has no parameters to copy.",
        )
        return False

    main_window.copied_parameters = face_parameters.copy()
    return True


def paste_selected_face_parameters(
    main_window: "MainWindow", face_id: str | None = None
) -> bool:
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "apply copied parameters"
    ):
        return False

    face_id = _resolve_target_face_id(main_window, face_id)
    if not face_id:
        _show_target_face_parameter_message(
            main_window,
            "No target face selected",
            "Select a target face before pasting parameters.",
        )
        return False

    if not main_window.copied_parameters:
        _show_target_face_parameter_message(
            main_window,
            "No parameters found in Clipboard",
            "You need to copy parameters from any of the target face before pasting it!",
        )
        return False

    main_window.parameters[face_id] = main_window.copied_parameters.copy()
    # --- DIRTY FLAG ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        if main_window.video_processor.processing:
            main_window.video_processor.ui_state_is_dirty = True
            with main_window.video_processor.state_lock:
                if (
                    main_window.video_processor.feeder_parameters
                    and face_id in main_window.video_processor.feeder_parameters
                ):
                    import copy

                    main_window.video_processor.feeder_parameters[face_id] = (
                        copy.deepcopy(main_window.parameters[face_id])
                    )
    set_widgets_values_using_face_id_parameters(main_window, face_id=face_id)
    return True


def reset_selected_face_parameters(
    main_window: "MainWindow", face_id: str | None = None
) -> bool:
    face_id = _resolve_target_face_id(main_window, face_id)
    if not face_id:
        _show_target_face_parameter_message(
            main_window,
            "No target face selected",
            "Select a target face before resetting parameters.",
        )
        return False

    main_window.parameters[face_id] = main_window.default_parameters.copy()
    # --- DIRTY FLAG ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        if main_window.video_processor.processing:
            main_window.video_processor.ui_state_is_dirty = True
            with main_window.video_processor.state_lock:
                if (
                    main_window.video_processor.feeder_parameters
                    and face_id in main_window.video_processor.feeder_parameters
                ):
                    import copy

                    main_window.video_processor.feeder_parameters[face_id] = (
                        copy.deepcopy(main_window.parameters[face_id])
                    )
    set_widgets_values_using_face_id_parameters(main_window, face_id=face_id)
    return True


# Keep a parameter row container and its child widgets in sync when hiding/showing
# dependency-driven controls.
def set_parameter_row_visibility(current_widget, visible: bool):
    visible = visible and getattr(current_widget, "_layout_hidden", False) is not True
    if hasattr(current_widget, "row_widget") and current_widget.row_widget:
        current_widget.row_widget.setVisible(visible)
    else:
        current_widget.setVisible(visible)
    if hasattr(current_widget, "below_row_widget") and current_widget.below_row_widget:
        current_widget.below_row_widget.setVisible(visible)

    # Keep the child widgets in sync so internal widget state matches the row state.
    current_widget.setVisible(visible)
    if hasattr(current_widget, "label_widget") and current_widget.label_widget:
        current_widget.label_widget.setVisible(visible)
    if (
        hasattr(current_widget, "reset_default_button")
        and current_widget.reset_default_button
    ):
        current_widget.reset_default_button.setVisible(visible)
    if hasattr(current_widget, "line_edit") and current_widget.line_edit:
        current_widget.line_edit.setVisible(visible)


def _is_widget_layout_visible(
    main_window: "MainWindow",
    group_layout_data: dict,
    widget_name: str,
    _visited: Optional[set[str]] = None,
) -> bool:
    """Recursively evaluate whether a widget's parent selection/toggle chain allows visibility."""
    if _visited is None:
        _visited = set()
    if widget_name in _visited:
        return True
    _visited.add(widget_name)

    layout_info = group_layout_data.get(widget_name)
    if not isinstance(layout_info, dict):
        return True

    # 1. Check Selection Condition (ALL parent selections must match AND be visible)
    parent_selections = layout_info.get("parentSelection", [])
    required_values = layout_info.get("requiredSelectionValue", [])
    if isinstance(parent_selections, str):
        parent_selections = [parent_selections]
        if isinstance(required_values, (list, tuple, set)):
            required_values = [tuple(required_values)]
        else:
            required_values = [required_values]
    elif isinstance(required_values, str):
        required_values = [required_values]

    for p_sel, req_val in zip(parent_selections, required_values):
        sel_widget = main_window.parameter_widgets.get(p_sel)
        if not sel_widget:
            return False
        current_text = sel_widget.currentText()
        if isinstance(req_val, (list, tuple, set)):
            if current_text not in req_val:
                return False
        elif current_text != req_val:
            return False
        if p_sel in group_layout_data and not _is_widget_layout_visible(
            main_window, group_layout_data, p_sel, _visited
        ):
            return False

    # A setting that only some DFM models have
    model_input = layout_info.get("requiredDFMInput")
    if model_input:
        models = main_window.parameter_widgets.get("DFMModelSelection")
        if models and not main_window.dfm_model_manager.model_has_input(
            models.currentText(), model_input
        ):
            return False

    # 2. Check Toggle Condition (and recursive parent visibility)
    parent_toggles = layout_info.get("parentToggle", "")
    if parent_toggles:
        required_val = layout_info.get("requiredToggleValue", True)
        if "," in parent_toggles:
            # Legacy comma logic (iterative check)
            result = [item.strip() for item in parent_toggles.split(",")]
            parent_toggle_is_checked = False
            last_name = ""
            for required_widget_name in result:
                last_name = required_widget_name
                w = main_window.parameter_widgets.get(required_widget_name)
                if w:
                    parent_toggle_is_checked = w.isChecked()
            if required_val != parent_toggle_is_checked:
                return False
            if last_name in group_layout_data and not _is_widget_layout_visible(
                main_window, group_layout_data, last_name, _visited
            ):
                return False
        elif "|" in parent_toggles:
            result = [item.strip() for item in parent_toggles.split("|")]
            any_active = False
            for required_widget_name in result:
                w = main_window.parameter_widgets.get(required_widget_name)
                if w and w.isChecked():
                    if (
                        required_widget_name not in group_layout_data
                        or _is_widget_layout_visible(
                            main_window,
                            group_layout_data,
                            required_widget_name,
                            set(_visited),
                        )
                    ):
                        any_active = True
                        break
            if required_val != any_active:
                return False
        elif "&" in parent_toggles:
            result = [item.strip() for item in parent_toggles.split("&")]
            all_active = True
            for required_widget_name in result:
                w = main_window.parameter_widgets.get(required_widget_name)
                if w and not w.isChecked():
                    all_active = False
                    break
                if (
                    required_widget_name in group_layout_data
                    and not _is_widget_layout_visible(
                        main_window,
                        group_layout_data,
                        required_widget_name,
                        set(_visited),
                    )
                ):
                    all_active = False
                    break
            if required_val != all_active:
                return False
        else:
            t_name = parent_toggles.strip()
            w = main_window.parameter_widgets.get(t_name)
            parent_toggle_is_checked = w.isChecked() if w else False
            if required_val != parent_toggle_is_checked:
                return False
            if t_name in group_layout_data and not _is_widget_layout_visible(
                main_window, group_layout_data, t_name, _visited
            ):
                return False

    return True


def _widget_depends_on(
    group_layout_data: dict,
    widget_name: str,
    target_parent: str,
    _visited: Optional[set[str]] = None,
) -> bool:
    """Return True if target_parent appears anywhere in widget_name's parent chain."""
    if _visited is None:
        _visited = set()
    if widget_name in _visited:
        return False
    _visited.add(widget_name)

    layout_info = group_layout_data.get(widget_name)
    if not isinstance(layout_info, dict):
        return False

    parents: list[str] = []
    p_sel = layout_info.get("parentSelection", [])
    if isinstance(p_sel, str):
        parents.append(p_sel.strip())
    elif isinstance(p_sel, (list, tuple)):
        parents.extend(str(s).strip() for s in p_sel if s)
    if layout_info.get("requiredDFMInput"):
        parents.append("DFMModelSelection")

    p_tog = layout_info.get("parentToggle", "")
    if isinstance(p_tog, str) and p_tog:
        for sep in (",", "|", "&"):
            if sep in p_tog:
                parents.extend(s.strip() for s in p_tog.split(sep) if s.strip())
                break
        else:
            parents.append(p_tog.strip())

    for p in parents:
        if p == target_parent:
            return True
        if p in group_layout_data and _widget_depends_on(
            group_layout_data, p, target_parent, _visited
        ):
            return True
    return False


# Function to Hide Elements conditionally from values in LayoutData (Currently supports using Selection box and Toggle button to hide other widgets)
def show_hide_related_widgets(
    main_window: "MainWindow",
    parent_widget,
    parent_widget_name: str,
    value1=False,
    value2=False,
):
    if main_window.parameter_widgets:
        group_layout_data = parent_widget.group_layout_data  # Dictionary contaning layout data of all elements in the group of the parent_widget

        if "Selection" in parent_widget_name or "Toggle" in parent_widget_name:
            for widget_name, layout_info in group_layout_data.items():
                if not isinstance(layout_info, dict):
                    continue
                if not _widget_depends_on(
                    group_layout_data, widget_name, parent_widget_name
                ):
                    continue
                current_widget = main_window.parameter_widgets.get(widget_name)
                if current_widget is None:
                    continue
                is_visible = _is_widget_layout_visible(
                    main_window, group_layout_data, widget_name
                )
                set_parameter_row_visibility(current_widget, is_visible)

            if "Toggle" in parent_widget_name and hasattr(
                parent_widget, "start_animation"
            ):
                parent_widget.start_animation()


# @misc_helpers.benchmark
def get_pixmap_from_frame(main_window: "MainWindow", frame: np.ndarray):
    frame = np.ascontiguousarray(frame)
    height, width, channel = frame.shape
    # BUG-04: Grayscale check should be channel==1, not 2
    if channel == 1:
        # Frame in grayscale
        bytes_per_line = width
        q_img = QtGui.QImage(
            frame.data,
            width,
            height,
            bytes_per_line,
            QtGui.QImage.Format.Format_Grayscale8,
        )
    else:
        # Frame in color (BGR888 directly avoids full-frame CPU .rgbSwapped() copy)
        bytes_per_line = 3 * width
        q_img = QtGui.QImage(
            frame.data, width, height, bytes_per_line, QtGui.QImage.Format.Format_BGR888
        )
    pixmap = QtGui.QPixmap.fromImage(q_img)
    return pixmap


# QUAL-02: Inlined _update_gpu_memory_progressbar body directly; removed the redundant wrapper function
def update_gpu_memory_progressbar(main_window: "MainWindow"):
    """Refresh the VRAM bar. Safe for unit-test mocks that lack real GPU APIs."""
    models_processor = getattr(main_window, "models_processor", None)
    if models_processor is None:
        return
    get_gpu_memory = getattr(models_processor, "get_gpu_memory", None)
    if not callable(get_gpu_memory):
        return
    try:
        result = get_gpu_memory()
    except Exception:
        return
    if not result or len(result) < 2:
        return
    memory_used, memory_total = result[0], result[1]
    signal = getattr(main_window, "gpu_memory_update_signal", None)
    if signal is None:
        return
    try:
        signal.emit(memory_used, memory_total)
    except Exception:
        pass


@QtCore.Slot(int, int)
def set_gpu_memory_progressbar_value(
    main_window: "MainWindow", memory_used, memory_total
):
    memory_total = max(0, int(memory_total))
    memory_used = max(0, int(memory_used))
    last_vals = getattr(main_window, "_last_vram_progressbar_vals", None)
    if last_vals == (memory_used, memory_total):
        return
    main_window._last_vram_progressbar_vals = (memory_used, memory_total)
    display_used = min(memory_used, memory_total) if memory_total > 0 else 0
    main_window.vramProgressBar.setMaximum(max(memory_total, 1))
    main_window.vramProgressBar.setValue(display_used)
    main_window.vramProgressBar.setFormat(
        f"{round(memory_used / 1024, 2)} GB / {round(memory_total / 1024, 2)} GB (%p%)"
    )
    palette = main_window.vramProgressBar.palette()
    background_color = palette.color(QtGui.QPalette.ColorRole.Base).name()
    text_color = palette.color(QtGui.QPalette.ColorRole.Text).name()
    border_color = palette.color(QtGui.QPalette.ColorRole.Mid).name()

    base_style = f"""
        QProgressBar {{
            border: 1px solid {border_color};
            border-radius: 5px;
            text-align: center;
            background-color: {background_color};
            color: {text_color};
        }}
    """

    chunk_style_normal = """
        QProgressBar::chunk {
            background-color: #16759e;
            border-radius: 4px;
        }
    """

    chunk_style_high = """
        QProgressBar::chunk {
            background-color: #911414; /* Red */
            border-radius: 4px;
        }
    """

    is_high = memory_total > 0 and (memory_used / memory_total) > 0.85
    was_high = getattr(main_window, "_vram_high_style_active", None)
    current_style = base_style + (chunk_style_high if is_high else chunk_style_normal)
    if (
        is_high != was_high
        or getattr(main_window, "_vram_progressbar_style", None) != current_style
    ):
        main_window._vram_high_style_active = is_high
        main_window._vram_progressbar_style = current_style
        main_window.vramProgressBar.setStyleSheet(current_style)

    main_window.vramProgressBar.update()


def _is_near_black_thumbnail(frame):
    sample = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    return np.mean(gray < 24) >= 0.98 and np.mean(gray >= 48) < 0.005


def _read_network_video_thumbnail_frame(capture, rotation_angle):
    ret, frame = misc_helpers.read_frame(capture, rotation_angle)
    if not ret or frame is None:
        return False, None
    if not _is_near_black_thumbnail(frame):
        return True, frame

    for _ in range(11):
        ok, next_frame = misc_helpers.read_frame(capture, rotation_angle)
        if not ok or next_frame is None:
            break
        frame = next_frame
    return True, frame


def extract_frame_as_image(
    main_window: "MainWindow",
    media_file_path,
    file_type,
    webcam_index=False,
    webcam_backend=False,
    cache_thumbnail=True,
    scale: tuple[int, int] | None = (
        misc_helpers.DEFAULT_THUMB_MAX_WIDTH,
        misc_helpers.DEFAULT_THUMB_MAX_HEIGHT,
    ),
    return_metadata=False,
    *,
    source_stat=None,
    timing=None,
):
    """
    Extracts a frame from a media file and converts it to a QImage for thumbnails.
    Returns a thread-safe QImage to avoid GUI/GPU crashes from background workers.
    It uses the ThumbnailManager to efficiently cache and retrieve thumbnails.
    """

    # This helper function converts a numpy frame to a scaled QImage safely.
    def convert_frame_to_image(frame):
        frame = np.ascontiguousarray(frame)
        height, width, _ = frame.shape
        bytes_per_line = 3 * width

        # Format_BGR888 avoids full-frame CPU .rgbSwapped() copy on OpenCV BGR frames
        q_img = QtGui.QImage(
            frame.data, width, height, bytes_per_line, QtGui.QImage.Format.Format_BGR888
        )

        if scale is None:
            # .copy() decouples the QImage from the numpy array memory.
            return q_img.copy()
        scaled_img = q_img.scaled(
            *scale,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        # Qt's QImage.scaled() returns *this (a shallow view into frame.data) when the
        # image already matches target size (e.g. cached thumbnails); always detach!
        return scaled_img.copy() if scaled_img.size() == q_img.size() else scaled_img

    if timing is not None:
        timing["cache_hit"] = False

    # For images and videos, first check for a cached thumbnail.
    if file_type in ["image", "video"]:
        # We use the thumbnail_manager instance from the main_window.
        thumbnail_path = main_window.thumbnail_manager.find_existing_thumbnail(
            media_file_path, source_stat=source_stat
        )

        if thumbnail_path:
            if return_metadata:
                # Embedded metadata already validates the source size and mtime.
                metadata = main_window.thumbnail_manager.get_thumbnail_metadata(
                    thumbnail_path, media_file_path, source_stat=source_stat
                )
                if metadata is not None:
                    frame = misc_helpers.read_image_file(thumbnail_path)
                    if frame is not None:
                        if timing is not None:
                            timing["cache_hit"] = True
                        return convert_frame_to_image(frame), metadata
            else:
                # Series without metadata use the thumbnail file's timestamp.
                try:
                    source_mtime = (
                        source_stat.st_mtime
                        if source_stat is not None
                        else os.path.getmtime(media_file_path)
                    )
                    fresh = os.path.getmtime(thumbnail_path) >= source_mtime
                except OSError:
                    fresh = True
                if fresh:
                    frame = misc_helpers.read_image_file(thumbnail_path)
                    if frame is not None:
                        if timing is not None:
                            timing["cache_hit"] = True
                        return convert_frame_to_image(frame)

    # If no cache is found, or for webcams, generate the frame from source.
    frame = None
    metadata = None
    if file_type == "image":
        if scale is not None and Path(media_file_path).suffix.lower() in (
            ".jpg",
            ".jpeg",
        ):
            metadata = misc_helpers.probe_media_metadata(media_file_path, file_type)
            decode_bounds = (
                max(scale[0], misc_helpers.DEFAULT_THUMB_MAX_WIDTH),
                max(scale[1], misc_helpers.DEFAULT_THUMB_MAX_HEIGHT),
            )
            frame = misc_helpers.read_image_thumbnail(
                media_file_path, metadata, decode_bounds
            )
        else:
            frame = misc_helpers.read_image_file(media_file_path)
        if metadata is None and isinstance(frame, np.ndarray):
            height, width = frame.shape[:2]
            metadata = misc_helpers.MediaMetadata(
                width=int(width), height=int(height), total_frames=1
            )
    elif file_type == "video":
        # Get rotation for thumbnail
        rotation_angle = get_video_rotation(media_file_path)
        network_media = misc_helpers.is_network_media_path(media_file_path)
        from app.processors.video_utils.nv_video_codec import open_opencv_video_capture

        # Retry up to 3 times with a 500 ms backoff.  Freshly recorded output files
        # may still be held open by ffmpeg or the OS write cache when the media panel
        # first tries to open the video or read its first frame.
        import time as _time

        attempts = 1 if network_media else 3
        for _attempt in range(attempts):
            cap = open_opencv_video_capture(
                media_file_path,
                open_timeout_ms=5000 if network_media else None,
                thumbnail=network_media,
            )
            ret = False
            try:
                if cap.isOpened():
                    # Explicitly enable OpenCV's auto-rotation
                    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    frame_rate = float(cap.get(cv2.CAP_PROP_FPS))
                    bitrate_kbits = float(cap.get(cv2.CAP_PROP_BITRATE))
                    if rotation_angle in (90, 270):
                        width, height = height, width
                    metadata = misc_helpers.MediaMetadata(
                        width=max(0, width),
                        height=max(0, height),
                        total_frames=max(0, total_frames),
                        frame_rate=max(0.0, frame_rate),
                        bitrate_kbits=max(0.0, bitrate_kbits),
                    )
                    if network_media:
                        ret, frame = _read_network_video_thumbnail_frame(
                            cap, rotation_angle
                        )
                    elif total_frames > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
                        ret, frame = misc_helpers.read_frame(cap, rotation_angle)
            finally:
                misc_helpers.release_capture(cap)
            if ret:
                break  # success — exit retry loop
            if _attempt + 1 < attempts:
                _time.sleep(0.5)  # wait before retry (file may still be flushed)
    elif file_type == "webcam":
        camera = cv2.VideoCapture(webcam_index, webcam_backend)
        try:
            if camera.isOpened():
                # Pass 0 for webcam rotation
                ret, frame = misc_helpers.read_frame(camera, 0)
        finally:
            misc_helpers.release_capture(
                camera
            )  # Release camera immediately after grabbing one frame

    if isinstance(frame, np.ndarray):
        # Create a new thumbnail in the cache for next time.
        if file_type != "webcam" and cache_thumbnail:
            main_window.thumbnail_manager.create_thumbnail(
                frame, media_file_path, metadata=metadata, source_stat=source_stat
            )

        q_image = convert_frame_to_image(frame)
        if return_metadata:
            return q_image, metadata
        return q_image

    if return_metadata:
        return None, metadata
    return None  # Return None if everything failed.


# QUAL-05: Helper to set a single widget's value based on its type, extracted from duplicate code
def _set_single_widget_value(widget, value):
    if isinstance(
        widget,
        (
            widget_components.ParameterLineEdit,
            widget_components.ParameterSlider,
        ),
    ):
        try:
            int_value = int(float(value))
            widget.set_value(int_value)
        except (ValueError, TypeError):
            pass
    elif isinstance(
        widget,
        (
            widget_components.ParameterLineDecimalEdit,
            widget_components.ParameterDecimalSlider,
        ),
    ):
        try:
            float_value = float(value)
            widget.set_value(float_value)
        except (ValueError, TypeError):
            pass
    elif isinstance(widget, widget_components.ToggleButton):
        widget.set_value(bool(value))
    elif isinstance(widget, widget_components.SelectionBox):
        widget.set_value(str(value))
    else:
        widget.set_value(value)


# QUAL-06: Changed face_id default from False to None; changed (face_id is False) to (not face_id)
def set_widgets_values_using_face_id_parameters(
    main_window: "MainWindow", face_id=None, *, refresh=True
):
    if not face_id or (not main_window.parameters.get(face_id)):
        # print("Set widgets values using default parameters")
        if main_window.current_widget_parameters:
            parameters = main_window.current_widget_parameters.copy()
        else:
            parameters = main_window.default_parameters
    else:
        # print(f"Set widgets values using face_id {face_id}")
        parameters = main_window.parameters[face_id].copy()
    parameter_widgets = main_window.parameter_widgets
    # Preserve outer suppression state so nested batch operations do not override it.
    previous_batch_flag = getattr(main_window, "_batch_update_in_progress", False)
    # PERF-05: Set batch update flag to suppress per-widget refresh_frame calls during the loop
    main_window._batch_update_in_progress = True
    try:
        for parameter_name, parameter_value in parameters.items():
            widget = parameter_widgets.get(parameter_name)
            if widget:
                # temporarily disable refreshing the frame to prevent slowing due to unnecessary processing
                prev_refresh = getattr(widget, "enable_refresh_frame", True)
                widget.enable_refresh_frame = False
                try:
                    # QUAL-05: Delegate to shared helper instead of inline isinstance chain
                    _set_single_widget_value(widget, parameter_value)
                finally:
                    widget.enable_refresh_frame = prev_refresh
    finally:
        main_window._batch_update_in_progress = previous_batch_flag
        if (
            not previous_batch_flag
            and not getattr(main_window, "_syncing_marker_widgets", False)
            and getattr(main_window, "_iris_preview_dirty", False)
            and hasattr(main_window, "refresh_iris_source_preview")
        ):
            main_window._iris_preview_dirty = False
            main_window.refresh_iris_source_preview()
        # Trigger a single refresh only if this function owns the outermost batch scope.
        if refresh and not previous_batch_flag:
            refresh_frame(main_window)


def set_control_widgets_values(
    main_window: "MainWindow",
    enable_exec_func=True,
    *,
    skip_keys: frozenset[str] = frozenset(),
    skip_exec_keys: frozenset[str] = frozenset(),
):
    """
    Set the values of control widgets based on the `control` data in the `main_window`.

    Temporarily disables frame refreshing while setting values to avoid unnecessary processing.
    """
    # Get control values and parameter widgets from the main window
    control = main_window.control.copy()
    for checkbox_name, control_name in (
        ("targetVideosSubfoldersCheckBox", "TargetMediaFolderRecursiveToggle"),
        ("inputFacesSubfoldersCheckBox", "InputFacesFolderRecursiveToggle"),
    ):
        checkbox = getattr(main_window, checkbox_name, None)
        if isinstance(checkbox, QtWidgets.QCheckBox) and control_name not in skip_keys:
            with QtCore.QSignalBlocker(checkbox):
                checkbox.setChecked(bool(control.get(control_name, False)))

    parameter_widgets = main_window.parameter_widgets

    # PERF-01: Use the module-level pre-built constant instead of rebuilding the dict on every call
    all_widget_options = _get_all_control_widget_options()

    previous_batch_flag = getattr(main_window, "_batch_update_in_progress", False)
    main_window._batch_update_in_progress = True
    main_window._batch_denoiser_state_synced = False
    if not previous_batch_flag:
        main_window._batch_kv_recalc_needed = False
    try:
        # Iterate through control items and update widgets
        for control_name, control_value in control.items():
            if control_name in skip_keys:
                continue
            widget = parameter_widgets.get(control_name)

            if widget:
                # Temporarily disable frame refresh
                prev_refresh = getattr(widget, "enable_refresh_frame", True)
                widget.enable_refresh_frame = False
                try:
                    # QUAL-05: Delegate to shared helper instead of inline isinstance chain
                    _set_single_widget_value(widget, control_value)

                    if enable_exec_func and control_name not in skip_exec_keys:
                        # Execute any associated function, if defined
                        widget_definition = all_widget_options.get(
                            control_name
                        )  # Use .get() for safety
                        if widget_definition:
                            exec_function_data = widget_definition.get("exec_function")
                            if exec_function_data:
                                # The functions in control_actions.py are typically (main_window, value, *additional_args)
                                exec_args_from_layout = widget_definition.get(
                                    "exec_function_args", []
                                )
                                final_exec_args = [
                                    main_window,
                                    control_value,
                                ] + exec_args_from_layout
                                exec_function_data(*final_exec_args)
                finally:
                    # Restore previous frame refresh flag
                    widget.enable_refresh_frame = prev_refresh
    finally:
        main_window._batch_denoiser_state_synced = False
        main_window._batch_update_in_progress = previous_batch_flag
        if not previous_batch_flag:
            if getattr(main_window, "_batch_kv_recalc_needed", False):
                main_window._batch_kv_recalc_needed = False
                target_faces = getattr(main_window, "target_faces", None) or {}
                for target_face in target_faces.values():
                    if hasattr(target_face, "assigned_kv_map"):
                        target_face.assigned_kv_map = None
                    if hasattr(target_face, "_assigned_kv_average_mode"):
                        target_face._assigned_kv_average_mode = None
                    if hasattr(target_face, "_kv_state"):
                        target_face._kv_state = None
                    if hasattr(target_face, "aged_kv_map"):
                        target_face.aged_kv_map = None
                    if hasattr(target_face, "calculate_assigned_input_embedding"):
                        target_face.calculate_assigned_input_embedding()
                selected_id = getattr(main_window, "selected_target_face_id", None)
                if selected_id and selected_id in target_faces:
                    active_face = target_faces.get(selected_id)
                    if active_face is not None and hasattr(
                        active_face, "assigned_kv_map"
                    ):
                        main_window.current_kv_tensors_map = active_face.assigned_kv_map
            refresh_frame(main_window)


@QtCore.Slot(QtWidgets.QListWidget, bool)
def update_placeholder_visibility(
    main_window: "MainWindow", list_widget: QtWidgets.QListWidget, default_hide
):
    # """Update the visibility of the placeholder text."""
    # """
    #     The default_hide parameter is used to Hide the placeholder text by default.
    #     If the default_hide is False, then the visibility of the placeholder text is set using the size of the list_widget
    # """
    if default_hide:
        is_visible = False
    else:
        if hasattr(list_widget, "sortable_items") and callable(
            list_widget.sortable_items
        ):
            is_visible = len(list_widget.sortable_items()) == 0
        else:
            is_visible = list_widget.count() == 0
    placeholder_label = getattr(list_widget, "placeholder_label", None)
    if placeholder_label is not None:
        placeholder_label.setVisible(is_visible)
    if is_visible:
        list_widget.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    else:
        list_widget.setCursor(QtCore.Qt.CursorShape.ArrowCursor)


@QtCore.Slot()
def show_model_loading_dialog(main_window: "MainWindow"):
    # Debounce: Only show dialog if loading takes longer than 300ms
    if not hasattr(main_window, "_model_loading_timer"):
        main_window._model_loading_timer = QtCore.QTimer()
        main_window._model_loading_timer.setSingleShot(True)

        def show_dialog():
            if (
                not hasattr(main_window, "model_loading_dialog")
                or main_window.model_loading_dialog is None
            ):
                main_window.model_loading_dialog = widget_components.LoadingDialog()
            if not main_window.model_loading_dialog.isVisible():
                main_window.model_loading_dialog.show()
                QtWidgets.QApplication.processEvents()

        main_window._model_loading_timer.timeout.connect(show_dialog)
    # Start or restart the timer
    main_window._model_loading_timer.start(300)


@QtCore.Slot()
def hide_model_loading_dialog(main_window: "MainWindow"):
    # Stop the timer if it's running
    if hasattr(main_window, "_model_loading_timer"):
        main_window._model_loading_timer.stop()
    # Only hide if dialog exists and is visible
    if (
        hasattr(main_window, "model_loading_dialog")
        and main_window.model_loading_dialog is not None
    ):
        if main_window.model_loading_dialog.isVisible():
            main_window.model_loading_dialog.hide()
            QtWidgets.QApplication.processEvents()
