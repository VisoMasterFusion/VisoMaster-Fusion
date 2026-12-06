import copy
import json
import re
from PySide6 import QtWidgets, QtCore
from typing import TYPE_CHECKING
from functools import partial
from send2trash import send2trash

from app.ui.widgets.actions import common_actions as common_widget_actions
from app.ui.widgets.actions import video_control_actions
from app.helpers.miscellaneous import ParametersDict

_INVALID_PRESET_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_preset_name(raw_name: str) -> str:
    """Sanitize a preset filename to prevent invalid characters or path traversal."""
    cleaned = _INVALID_PRESET_CHARS_RE.sub("_", str(raw_name)).strip(" .")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    return cleaned


if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow
    from PySide6.QtWidgets import QListWidgetItem


def control_preset_toggle(main_window: "MainWindow"):
    main_window.controlPresetButton.setToolTip(
        "Apply Settings from preset: ON"
        if main_window.controlPresetButton.isChecked()
        else "Apply Settings from preset: OFF"
    )


def handle_preset_double_click(main_window: "MainWindow", item: "QListWidgetItem"):
    """Handle double click on preset item by showing confirmation dialog"""
    result = QtWidgets.QMessageBox.question(
        main_window,
        "Apply Preset",
        f"Do you want to apply preset: {item.text()}?",
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
    )

    if result == QtWidgets.QMessageBox.Yes:
        apply_selected_preset(main_window)


def rename_preset(main_window: "MainWindow", item: "QListWidgetItem"):
    """Rename the selected preset"""
    old_name = item.text()
    new_name, ok = QtWidgets.QInputDialog.getText(
        main_window, "Rename Preset", "Enter new name:", text=old_name
    )

    if ok and new_name:
        safe_new_name = _sanitize_preset_name(new_name)
        if not safe_new_name:
            QtWidgets.QMessageBox.warning(
                main_window,
                "Invalid Preset Name",
                "Preset name contains no valid filename characters.",
                QtWidgets.QMessageBox.Ok,
            )
            return
        if safe_new_name == old_name:
            return
        new_name = safe_new_name
        presets_dir = main_window.project_root_path / "presets"
        old_path = presets_dir / f"{old_name}.json"
        new_path = presets_dir / f"{new_name}.json"
        old_path_ctl = presets_dir / f"{old_name}_ctl.json"
        new_path_ctl = presets_dir / f"{new_name}_ctl.json"

        if new_path.exists():
            QtWidgets.QMessageBox.warning(
                main_window,
                "Name Exists",
                f"A preset named '{new_name}' already exists.",
                QtWidgets.QMessageBox.Ok,
            )
            return

        try:
            old_path.rename(new_path)
            if old_path_ctl.exists():
                try:
                    old_path_ctl.rename(new_path_ctl)
                except Exception as e_ctl:
                    # Rollback the main rename if the control file rename fails
                    new_path.rename(old_path)
                    raise e_ctl
            refresh_presets_list(main_window)
            common_widget_actions.create_and_show_toast_message(
                main_window,
                "Preset Renamed",
                f"Renamed preset: {old_name} to {new_name}",
            )
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                main_window,
                "Error",
                f"Failed to rename preset: {str(e)}",
                QtWidgets.QMessageBox.Ok,
            )


def delete_preset(main_window: "MainWindow", item: "QListWidgetItem"):
    """Delete the selected preset by sending it to the trash."""
    preset_name = item.text()
    presets_dir = main_window.project_root_path / "presets"
    delete_path = presets_dir / f"{preset_name}.json"
    delete_path_ctl = presets_dir / f"{preset_name}_ctl.json"

    try:
        if delete_path.exists():
            send2trash(str(delete_path))
        if delete_path_ctl.exists():
            send2trash(str(delete_path_ctl))

        print(f"[INFO] Preset: {preset_name} has been sent to the trash.")
        refresh_presets_list(main_window)

    except Exception as e:
        QtWidgets.QMessageBox.critical(
            main_window,
            "Error",
            f"Failed to delete preset: {str(e)}",
            QtWidgets.QMessageBox.Ok,
        )


def show_preset_context_menu(main_window: "MainWindow", position):
    """Show context menu for preset list items"""
    item = main_window.presetsList.itemAt(position)
    if item:
        menu = QtWidgets.QMenu()
        rename_action = menu.addAction("Rename")
        delete_action = menu.addAction("Delete")

        action = menu.exec(main_window.presetsList.viewport().mapToGlobal(position))

        if action == rename_action:
            rename_preset(main_window, item)
        elif action == delete_action:
            delete_preset(main_window, item)


def setup_preset_list_context_menu(main_window: "MainWindow"):
    """Set up the context menu for the presets list"""
    main_window.presetsList.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
    main_window.presetsList.customContextMenuRequested.connect(
        partial(show_preset_context_menu, main_window)
    )


def refresh_presets_list(main_window: "MainWindow"):
    """Refresh the presets list with all JSON files in the presets directory"""
    main_window.presetsList.clear()
    presets_dir = main_window.project_root_path / "presets"
    if not presets_dir.exists():
        presets_dir.mkdir(exist_ok=True)

    for json_file in presets_dir.glob("*.json"):
        if not json_file.name.endswith("_ctl.json"):
            main_window.presetsList.addItem(json_file.stem)


def save_current_as_preset(main_window: "MainWindow"):
    """Save current parameters as a preset JSON file"""
    preset_list = main_window.presetsList
    selected_count = len(preset_list.selectedItems()) if preset_list else 0
    preset_name_list = []
    for i in range(preset_list.count()):
        item = preset_list.item(i)
        preset_name_list.append(item.text())
    if selected_count > 1:
        QtWidgets.QMessageBox.warning(
            main_window,
            "Selection error.",
            "Select only one preset to overwrite or deselect all to create a new preset.",
            QtWidgets.QMessageBox.Ok,
        )
        return

    if selected_count == 0:
        while True:
            name, ok = QtWidgets.QInputDialog.getText(
                main_window, "Save Preset", "Enter preset name:"
            )
            if not ok or not name:
                return
            safe_name = _sanitize_preset_name(name)
            if not safe_name:
                QtWidgets.QMessageBox.warning(
                    main_window,
                    "Invalid Preset Name",
                    "Preset name contains no valid filename characters.",
                )
                continue
            name = safe_name
            if name in preset_name_list:
                ok = QtWidgets.QMessageBox.question(
                    main_window,
                    "Confirm Overwrite",
                    f"Preset: {name} already exists, overwrite ?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                )
                if ok == QtWidgets.QMessageBox.Yes:
                    ok = True
                    break
                if ok == QtWidgets.QMessageBox.No:
                    continue
            else:
                break
    else:
        selected_items = preset_list.selectedItems()
        if not selected_items:
            return
        current_item = selected_items[0]
        name = current_item.text()
        ok = QtWidgets.QMessageBox.question(
            main_window,
            "Confirm Overwrite",
            f"Are you sure you want to overwrite preset: {name}?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        )
        if ok == QtWidgets.QMessageBox.Yes:
            ok = True
        if ok == QtWidgets.QMessageBox.No:
            return

    if ok and name:
        safe_name = _sanitize_preset_name(name)
        if not safe_name:
            QtWidgets.QMessageBox.warning(
                main_window,
                "Invalid Preset Name",
                "Preset name contains no valid filename characters.",
            )
            return

        presets_dir = main_window.project_root_path / "presets"
        preset_path = presets_dir / f"{safe_name}.json"
        preset_path.parent.mkdir(exist_ok=True)
        preset_path_ctl = presets_dir / f"{safe_name}_ctl.json"
        preset_path_ctl.parent.mkdir(exist_ok=True)

        # Get current parameters but exclude input/output paths
        current_params = {}
        if main_window.selected_target_face_id:
            params = main_window.parameters[
                main_window.selected_target_face_id
            ].data.copy()
            # Remove any input/output specific settings
            params.pop("InputFolder", None)
            params.pop("OutputFolder", None)
            current_params = params
        else:
            params = main_window.current_widget_parameters.data.copy()
            params.pop("InputFolder", None)
            params.pop("OutputFolder", None)
            current_params = params
        control = main_window.control.copy()
        control.pop("OutputMediaFolder", None)
        current_ctl = control
        # Save to file
        try:
            with open(preset_path, "w", encoding="utf-8") as f:
                json.dump(current_params, f, indent=4)
            with open(preset_path_ctl, "w", encoding="utf-8") as c:
                json.dump(current_ctl, c, indent=4)
        except OSError as e:
            print(f"[ERROR] Failed to save preset '{safe_name}': {e}")
            QtWidgets.QMessageBox.critical(
                main_window, "Preset Save Error", f"Failed to save preset:\n{e}"
            )
            return
        refresh_presets_list(main_window)
        common_widget_actions.create_and_show_toast_message(
            main_window, "Preset Saved", f"Saved preset: {safe_name}"
        )


def apply_selected_preset(main_window: "MainWindow"):
    """Apply the selected preset while preserving input/output directories"""
    if video_control_actions.block_if_issue_scan_active(main_window, "apply a preset"):
        return

    current_item = main_window.presetsList.currentItem()
    if not current_item:
        return

    presets_dir = main_window.project_root_path / "presets"
    preset_name = current_item.text()
    preset_path = presets_dir / f"{preset_name}.json"
    if not preset_path.exists():
        print(f"[WARN] Preset file not found: {preset_path}")
        return

    try:
        with open(preset_path, "r", encoding="utf-8") as f:
            preset_params = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[ERROR] Failed to read preset '{preset_path}': {e}")
        return
    if not isinstance(preset_params, dict):
        print(f"[ERROR] Invalid preset file '{preset_path}': expected JSON object.")
        return

    preset_path_ctl = presets_dir / f"{preset_name}_ctl.json"
    preset_ctl = {}
    if preset_path_ctl.exists():
        try:
            with open(preset_path_ctl, "r", encoding="utf-8") as c:
                loaded_ctl = json.load(c)
            if isinstance(loaded_ctl, dict):
                preset_ctl = loaded_ctl
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARN] Failed to read control preset '{preset_path_ctl}': {e}")

    from app.ui.widgets.actions import save_load_actions

    sanitized_params = save_load_actions.sanitize_state_dictionary(
        preset_params, main_window.default_parameters.data
    )

    # Preserve current input/output directories
    if main_window.selected_target_face_id:
        face_id = main_window.selected_target_face_id
        current_params = main_window.parameters[face_id]

        input_folder = current_params.get("InputFolder")
        output_folder = current_params.get("OutputFolder")

        # Update parameters with preset while preserving paths
        new_params = sanitized_params.copy()
        if input_folder:
            new_params["InputFolder"] = input_folder
        if output_folder:
            new_params["OutputFolder"] = output_folder

        main_window.parameters[face_id] = ParametersDict(
            new_params, main_window.default_parameters.data
        )  # type: ignore
        main_window.current_widget_parameters = main_window.parameters[face_id].copy()
        common_widget_actions.set_widgets_values_using_face_id_parameters(
            main_window, face_id
        )
    else:
        # Handle case when no face is selected
        current_input = main_window.current_widget_parameters.get("InputFolder", "")
        current_output = main_window.current_widget_parameters.get("OutputFolder", "")

        new_params = sanitized_params.copy()
        if current_input:
            new_params["InputFolder"] = current_input
        if current_output:
            new_params["OutputFolder"] = current_output

        main_window.current_widget_parameters = ParametersDict(
            new_params, main_window.default_parameters.data
        )  # type: ignore

        common_widget_actions.set_widgets_values_using_face_id_parameters(
            main_window, None
        )

    if main_window.controlPresetButton.isChecked() and preset_ctl:
        swap_btn = getattr(main_window, "swapfacesButton", None)
        edit_btn = getattr(main_window, "editFacesButton", None)
        prev_swap = swap_btn.isChecked() if swap_btn is not None else None
        prev_edit = edit_btn.isChecked() if edit_btn is not None else None
        prev_provider = main_window.control.get("ProvidersPrioritySelection")

        sanitized_ctl = save_load_actions.sanitize_state_dictionary(
            preset_ctl, main_window.control
        )
        sanitized_ctl.pop("OutputMediaFolder", None)
        main_window.control.update(sanitized_ctl)
        main_window._batch_prev_provider = prev_provider
        try:
            common_widget_actions.set_control_widgets_values(main_window)
        finally:
            main_window._batch_prev_provider = None

        for btn, prev_state in ((swap_btn, prev_swap), (edit_btn, prev_edit)):
            if (
                btn is not None
                and prev_state is not None
                and btn.isChecked() != prev_state
            ):
                prev_blocked = btn.blockSignals(True)
                try:
                    btn.setChecked(prev_state)
                finally:
                    btn.blockSignals(prev_blocked)
        if hasattr(main_window, "_sync_runtime_toggle_mirrors"):
            main_window._sync_runtime_toggle_mirrors()
        try:
            from app.ui.widgets.actions import list_view_actions

            list_view_actions.set_target_folder_auto_watch(
                main_window,
                bool(main_window.control.get("AutoLoadTargetFolderToggle", False)),
            )
        except Exception:
            pass

    # Sync dirty flag and live feeder state under state_lock
    vp = getattr(main_window, "video_processor", None)
    if vp is not None:
        vp.ui_state_is_dirty = True
        state_lock = getattr(vp, "state_lock", None)
        if state_lock is not None:
            with state_lock:
                if getattr(vp, "feeder_control", None) is not None:
                    vp.feeder_control.update(main_window.control)
                if getattr(vp, "feeder_parameters", None) is not None:
                    if main_window.selected_target_face_id:
                        fid = main_window.selected_target_face_id
                        if fid in main_window.parameters:
                            vp.feeder_parameters[fid] = copy.deepcopy(
                                main_window.parameters[fid]
                            )

    # Refresh the frame to show changes
    common_widget_actions.refresh_frame(main_window)
    common_widget_actions.create_and_show_toast_message(
        main_window, "Preset Applied", f"Applied preset: {preset_name}"
    )
