"""
Tests for widget visibility, widget components, layout/control actions, and DFMModelManager.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from app.helpers.miscellaneous import DFMModelManager
from app.ui.widgets.actions import common_actions
from app.ui.widgets.actions.common_actions import show_hide_related_widgets


# =============================================================================
# show_hide_related_widgets — Toggle-parent logic (Case 2)
# =============================================================================
#
# The function signature:
#   show_hide_related_widgets(main_window, parent_widget, parent_widget_name,
#                             value1=False, value2=False)
#
# For the Toggle case ("Toggle" in parent_widget_name):
#   - For each child widget whose layout_info["parentToggle"] contains
#     parent_widget_name, the function evaluates the toggle(s) and updates
#     row/widget visibility via setVisible(...).
#
# We build a thin mock infrastructure that matches what the function reads.
# =============================================================================


def _make_toggle_setup(
    parent_name: str,
    child_name: str,
    required_toggle_value: bool,
    parent_is_checked: bool,
    has_selection_dependency: bool = False,
):
    """
    Build minimal mocks for a single parent-toggle + one dependent child widget.

    Returns (main_window, parent_widget, child_widget).
    """
    child_widget = MagicMock()
    child_widget.row_widget = MagicMock()
    child_widget.label_widget = None
    child_widget.reset_default_button = None
    child_widget.line_edit = None

    # Layout info for the child widget
    child_layout_info = {
        "parentToggle": parent_name,
        "requiredToggleValue": required_toggle_value,
    }
    if has_selection_dependency:
        child_layout_info["parentSelection"] = ""  # no selection dep for simplicity

    # group_layout_data: the full layout group dict the parent belongs to
    group_layout_data = {
        child_name: child_layout_info,
    }

    # The parent toggle widget
    parent_widget = MagicMock()
    parent_widget.isChecked.return_value = parent_is_checked
    parent_widget.group_layout_data = group_layout_data

    # main_window.parameter_widgets maps names to widget mocks
    parent_widget_mock = MagicMock()
    parent_widget_mock.isChecked.return_value = parent_is_checked

    main_window = MagicMock()
    main_window.parameter_widgets = {
        parent_name: parent_widget_mock,
        child_name: child_widget,
    }

    return main_window, parent_widget, child_widget


# ---------------------------------------------------------------------------
# WC-04: parent toggle ON, requiredToggleValue=True  → child shown
# ---------------------------------------------------------------------------


def test_toggle_on_required_true_shows_child():
    mw, parent, child = _make_toggle_setup(
        parent_name="VR180ModeEnableToggle",
        child_name="VR180EyeModeSelection",
        required_toggle_value=True,
        parent_is_checked=True,
    )
    show_hide_related_widgets(mw, parent, "VR180ModeEnableToggle")
    child.row_widget.setVisible.assert_called_once_with(True)
    child.setVisible.assert_called_once_with(True)


# ---------------------------------------------------------------------------
# WC-05: parent toggle OFF, requiredToggleValue=True  → child hidden
# ---------------------------------------------------------------------------


def test_toggle_off_required_true_hides_child():
    mw, parent, child = _make_toggle_setup(
        parent_name="VR180ModeEnableToggle",
        child_name="VR180EyeModeSelection",
        required_toggle_value=True,
        parent_is_checked=False,
    )
    show_hide_related_widgets(mw, parent, "VR180ModeEnableToggle")
    child.row_widget.setVisible.assert_called_once_with(False)
    child.setVisible.assert_called_once_with(False)


# ---------------------------------------------------------------------------
# Parent toggle OFF, requiredToggleValue=False  → child shown
# (e.g. a widget that should appear only when the parent is disabled)
# ---------------------------------------------------------------------------


def test_toggle_off_required_false_shows_child():
    mw, parent, child = _make_toggle_setup(
        parent_name="SomeFeatureToggle",
        child_name="DependentWidget",
        required_toggle_value=False,
        parent_is_checked=False,
    )
    show_hide_related_widgets(mw, parent, "SomeFeatureToggle")
    child.row_widget.setVisible.assert_called_once_with(True)
    child.setVisible.assert_called_once_with(True)


# ---------------------------------------------------------------------------
# Parent toggle ON, requiredToggleValue=False  → child hidden
# ---------------------------------------------------------------------------


def test_toggle_on_required_false_hides_child():
    mw, parent, child = _make_toggle_setup(
        parent_name="SomeFeatureToggle",
        child_name="DependentWidget",
        required_toggle_value=False,
        parent_is_checked=True,
    )
    show_hide_related_widgets(mw, parent, "SomeFeatureToggle")
    child.row_widget.setVisible.assert_called_once_with(False)
    child.setVisible.assert_called_once_with(False)


# ---------------------------------------------------------------------------
# Widget not in parameter_widgets → no show/hide call (graceful skip)
# ---------------------------------------------------------------------------


def test_toggle_updates_below_row_widget_visibility():
    mw, parent, child = _make_toggle_setup(
        parent_name="FaceReagingEnableToggle",
        child_name="FaceReagingTargetAgeSlider",
        required_toggle_value=False,
        parent_is_checked=True,
    )
    child.below_row_widget = MagicMock()

    show_hide_related_widgets(mw, parent, "FaceReagingEnableToggle")

    child.row_widget.setVisible.assert_called_once_with(False)
    child.below_row_widget.setVisible.assert_called_once_with(False)
    child.setVisible.assert_called_once_with(False)


def test_child_not_in_parameter_widgets_is_skipped():
    parent_widget = MagicMock()
    parent_widget.isChecked.return_value = True
    parent_widget.group_layout_data = {
        "MissingWidget": {
            "parentToggle": "SomeToggle",
            "requiredToggleValue": True,
        }
    }
    mw = MagicMock()
    mw.parameter_widgets = {}  # empty — child not present
    # Should not raise
    show_hide_related_widgets(mw, parent_widget, "SomeToggle")


# ---------------------------------------------------------------------------
# parameter_widgets is falsy (None / {}) → function returns early
# ---------------------------------------------------------------------------


def test_no_parameter_widgets_returns_early():
    parent = MagicMock()
    mw = MagicMock()
    mw.parameter_widgets = {}
    # Should not raise, should not call show/hide on anything
    show_hide_related_widgets(mw, parent, "SomeToggle")


# ---------------------------------------------------------------------------
# VR180 real-world scenario: VR180ModeEnableToggle ON → EyeModeSelection visible
# ---------------------------------------------------------------------------


def test_vr180_real_scenario_toggle_on():
    """
    Simulates the actual VR180EyeModeSelection / VR180ModeEnableToggle pair
    from settings_layout_data.
    """
    eye_mode_widget = MagicMock()
    eye_mode_widget.row_widget = MagicMock()
    eye_mode_widget.label_widget = None
    eye_mode_widget.reset_default_button = None
    eye_mode_widget.line_edit = None
    toggle_mock = MagicMock()
    toggle_mock.isChecked.return_value = True  # VR180 is ON

    parent_widget = MagicMock()
    parent_widget.isChecked.return_value = True
    parent_widget.group_layout_data = {
        "VR180EyeModeSelection": {
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
        # Other entries that should NOT be affected
        "AutoSwapToggle": {
            "parentToggle": "OtherToggle",
            "requiredToggleValue": True,
        },
    }

    other_widget = MagicMock()
    mw = MagicMock()
    mw.parameter_widgets = {
        "VR180ModeEnableToggle": toggle_mock,
        "VR180EyeModeSelection": eye_mode_widget,
        "AutoSwapToggle": other_widget,
    }

    show_hide_related_widgets(mw, parent_widget, "VR180ModeEnableToggle")

    eye_mode_widget.row_widget.setVisible.assert_called_once_with(True)
    eye_mode_widget.setVisible.assert_called_once_with(True)
    # The unrelated widget should not be shown (its parentToggle is "OtherToggle")
    other_widget.setVisible.assert_not_called()


def test_vr180_real_scenario_toggle_off():
    eye_mode_widget = MagicMock()
    eye_mode_widget.row_widget = MagicMock()
    eye_mode_widget.label_widget = None
    eye_mode_widget.reset_default_button = None
    eye_mode_widget.line_edit = None
    toggle_mock = MagicMock()
    toggle_mock.isChecked.return_value = False  # VR180 is OFF

    parent_widget = MagicMock()
    parent_widget.isChecked.return_value = False
    parent_widget.group_layout_data = {
        "VR180EyeModeSelection": {
            "parentToggle": "VR180ModeEnableToggle",
            "requiredToggleValue": True,
        },
    }

    mw = MagicMock()
    mw.parameter_widgets = {
        "VR180ModeEnableToggle": toggle_mock,
        "VR180EyeModeSelection": eye_mode_widget,
    }

    show_hide_related_widgets(mw, parent_widget, "VR180ModeEnableToggle")

    eye_mode_widget.row_widget.setVisible.assert_called_once_with(False)
    eye_mode_widget.setVisible.assert_called_once_with(False)


# =============================================================================
# DFMModelManager — filesystem scanning
# =============================================================================


class TestDFMModelManager:
    def test_empty_directory_gives_empty_data(self, tmp_path):
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert mgr.get_models_data() == {}
        assert mgr.get_selection_values() == []

    def test_discovers_dfm_files(self, tmp_path):
        (tmp_path / "model_a.dfm").write_bytes(b"")
        (tmp_path / "model_b.dfm").write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert "model_a.dfm" in mgr.get_models_data()
        assert "model_b.dfm" in mgr.get_models_data()

    def test_discovers_onnx_files(self, tmp_path):
        (tmp_path / "swapper.onnx").write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert "swapper.onnx" in mgr.get_models_data()

    def test_ignores_non_model_files(self, tmp_path):
        (tmp_path / "readme.txt").write_text("docs")
        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "model.dfm").write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert "readme.txt" not in mgr.get_models_data()
        assert "config.json" not in mgr.get_models_data()
        assert "model.dfm" in mgr.get_models_data()

    def test_paths_are_absolute_and_correct(self, tmp_path):
        model_file = tmp_path / "mymodel.dfm"
        model_file.write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        stored_path = mgr.get_models_data()["mymodel.dfm"]
        assert os.path.isabs(stored_path)
        assert stored_path == str(model_file)

    def test_nonexistent_directory_gives_empty_data(self, tmp_path):
        mgr = DFMModelManager(models_path=str(tmp_path / "nonexistent"))
        assert mgr.get_models_data() == {}

    def test_get_selection_values_returns_list_of_names(self, tmp_path):
        (tmp_path / "a.dfm").write_bytes(b"")
        (tmp_path / "b.onnx").write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        vals = mgr.get_selection_values()
        assert isinstance(vals, list)
        assert set(vals) == {"a.dfm", "b.onnx"}

    def test_get_default_value_returns_first_model(self, tmp_path):
        (tmp_path / "only_model.dfm").write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert mgr.get_default_value() == "only_model.dfm"

    def test_get_default_value_empty_dir_returns_empty_string(self, tmp_path):
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert mgr.get_default_value() == ""

    def test_refresh_models_clears_and_rescans(self, tmp_path):
        (tmp_path / "old.dfm").write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert "old.dfm" in mgr.get_models_data()

        # Add a new file and refresh
        (tmp_path / "new.dfm").write_bytes(b"")
        mgr.refresh_models()
        assert "new.dfm" in mgr.get_models_data()

    def test_refresh_models_removes_deleted_file(self, tmp_path):
        model_file = tmp_path / "temp.dfm"
        model_file.write_bytes(b"")
        mgr = DFMModelManager(models_path=str(tmp_path))
        assert "temp.dfm" in mgr.get_models_data()

        model_file.unlink()
        mgr.refresh_models()
        assert "temp.dfm" not in mgr.get_models_data()


# =============================================================================
# FlowLayout, Parameter widgets, TargetFaceCardButton, EventFilter & Delegate
# =============================================================================


def test_flow_layout_wraps_when_narrow_and_stays_single_row_when_wide(qapp):
    from PySide6 import QtWidgets
    from app.ui.widgets import widget_components

    host = QtWidgets.QWidget()
    layout = widget_components.FlowLayout(host, margin=0, h_spacing=6, v_spacing=4)

    btn = QtWidgets.QPushButton("Select Folder", host)
    btn.setFixedHeight(26)
    cb1 = QtWidgets.QCheckBox("Subfolders", host)
    cb2 = QtWidgets.QCheckBox("Keep Folders", host)
    combo = QtWidgets.QComboBox(host)
    combo.addItems(["Small", "Medium", "Large"])
    combo.setFixedSize(76, 24)

    widgets = [btn, cb1, cb2, combo]
    for w in widgets:
        layout.addWidget(w)

    max_child_min_w = max(w.minimumSizeHint().width() for w in widgets)
    max_child_w = max(w.sizeHint().width() for w in widgets)
    sum_widths = sum(w.sizeHint().width() for w in widgets)
    assert layout.minimumSize().width() <= max_child_min_w + 4
    assert layout.minimumSize().width() < sum_widths

    host.show()
    try:
        wide_w = (
            sum(w.sizeHint().width() for w in widgets) + 6 * (len(widgets) - 1) + 20
        )
        wide_h = layout.heightForWidth(wide_w)
        host.resize(wide_w, wide_h)
        qapp.processEvents()
        layout.activate()
        assert wide_h <= max(w.sizeHint().height() for w in widgets) + 4
        y_centers = [w.geometry().center().y() for w in widgets]
        assert max(y_centers) - min(y_centers) <= 2

        narrow_w = max(max_child_w + 10, 180)
        narrow_h = layout.heightForWidth(narrow_w)
        assert narrow_h > wide_h
        host.resize(narrow_w, narrow_h)
        qapp.processEvents()
        layout.activate()
        rects = [w.geometry() for w in widgets]
        for r in rects:
            assert r.left() >= 0
            assert r.right() < narrow_w
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                assert not rects[i].intersects(rects[j])
    finally:
        host.close()


def test_flow_layout_safely_skips_and_takes_invalidated_items(qapp):
    import shiboken6
    from PySide6 import QtCore, QtWidgets
    from app.ui.widgets import widget_components

    host = QtWidgets.QWidget()
    layout = widget_components.FlowLayout(host, margin=2, h_spacing=4, v_spacing=4)
    btn1 = QtWidgets.QPushButton("One", host)
    btn2 = QtWidgets.QPushButton("Two", host)
    layout.addWidget(btn1)
    layout.addWidget(btn2)

    stale_item = layout._item_list[0]
    shiboken6.delete(stale_item)
    assert not shiboken6.isValid(stale_item)

    assert layout.itemAt(0) is None
    assert layout.itemAt(1) is layout._item_list[1]
    assert layout.minimumSize().width() >= btn2.minimumSize().width()
    assert layout.heightForWidth(200) > 0
    layout.setGeometry(QtCore.QRect(0, 0, 200, 60))
    # takeAt on an invalidated item must safely return None without RuntimeError
    assert layout.takeAt(0) is None
    assert layout.count() == 1

    host.close()


def test_toggle_button_kv_recalc_only_triggers_for_pass_toggles_and_respects_batch(
    qapp, monkeypatch
):
    from types import SimpleNamespace
    from PySide6 import QtCore
    from app.ui.widgets import widget_components

    scheduled: list[tuple] = []
    monkeypatch.setattr(
        QtCore.QTimer,
        "singleShot",
        lambda ms, cb: scheduled.append((ms, cb)),
    )

    face_spy = SimpleNamespace(
        assigned_kv_map={"l0": "stale"},
        aged_kv_map=None,
        calculate_assigned_input_embedding=MagicMock(),
    )
    mw = SimpleNamespace(
        control={},
        parameter_widgets={},
        target_faces={"face_1": face_spy},
        selected_target_face_id="face_1",
        current_kv_tensors_map=None,
        _batch_update_in_progress=False,
        video_processor=SimpleNamespace(
            processing=False, process_current_frame=MagicMock()
        ),
    )

    for non_pass_name in (
        "DenoiserMicroGrainToggle",
        "DenoiserColorCorrectionToggle",
        "DenoiserCoarseGrainReductionToggle",
    ):
        btn = widget_components.ToggleButton(
            main_window=mw, widget_name=non_pass_name, group_layout_data={}
        )
        btn.setChecked(True)
    assert scheduled == []

    pass_btn = widget_components.ToggleButton(
        main_window=mw,
        widget_name="DenoiserAfterFirstRestorerToggle",
        group_layout_data={},
    )
    pass_btn.setChecked(True)
    assert len(scheduled) == 1
    _delay_ms, cb = scheduled[0]
    cb()
    face_spy.calculate_assigned_input_embedding.assert_called_once()

    mw._batch_update_in_progress = True
    pass_btn.setChecked(False)
    pass_btn.setChecked(True)
    assert len(scheduled) == 1


def test_batch_control_restore_deduplicates_denoiser_provider_and_kv_recalc(
    monkeypatch,
):
    from types import SimpleNamespace
    from app.ui.widgets.actions import common_actions, control_actions

    class _DummyWidget:
        def __init__(self):
            self.value = None
            self.enable_refresh_frame = True

        def set_value(self, value):
            self.value = value

        def currentText(self):
            return str(self.value or "Single Step (Fast)")

    face = SimpleNamespace(
        assigned_kv_map={"layer": "old"},
        aged_kv_map={"layer": "aged"},
        calculate_assigned_input_embedding=MagicMock(),
    )

    def _recalc_side_effect():
        face.assigned_kv_map = {"layer": "rebuilt"}

    face.calculate_assigned_input_embedding.side_effect = _recalc_side_effect

    control = {
        "UseReferenceExclusivePathToggle": True,
        "AverageKVToggle": False,
        "DenoiserUNetEnableBeforeRestorersToggle": False,
        "DenoiserAfterFirstRestorerToggle": True,
        "DenoiserAfterRestorersToggle": False,
        "ProvidersPrioritySelection": "TensorRT-Engine",
    }
    widgets = {name: _DummyWidget() for name in control}
    widgets["DenoiserModeSelectionBefore"] = _DummyWidget()
    widgets["DenoiserModeSelectionAfterFirst"] = _DummyWidget()
    widgets["DenoiserModeSelectionAfter"] = _DummyWidget()

    refresh_mock = MagicMock()
    monkeypatch.setattr(common_actions, "refresh_frame", refresh_mock)
    monkeypatch.setattr(common_actions, "update_gpu_memory_progressbar", MagicMock())
    monkeypatch.setattr(
        control_actions.platform_support,
        "available_execution_providers",
        lambda gpu_id=0: ["TensorRT-Engine", "CUDA", "CPU"],
    )
    monkeypatch.setattr(
        control_actions.platform_support,
        "default_execution_provider",
        lambda gpu_id=0: "TensorRT-Engine",
    )
    clear_gpu_mock = MagicMock()
    monkeypatch.setattr(control_actions, "clear_gpu_memory", clear_gpu_mock)

    mw = SimpleNamespace(
        control=control,
        parameter_widgets=widgets,
        target_faces={"face_1": face},
        selected_target_face_id="face_1",
        current_kv_tensors_map=None,
        models_processor=SimpleNamespace(provider_name="TensorRT-Engine"),
        video_processor=SimpleNamespace(stop_processing=MagicMock()),
        function_worker=SimpleNamespace(
            switch_providers_priority=MagicMock(),
            unload_denoiser_models=MagicMock(),
            unload_denoiser_kv_extractor=MagicMock(),
        ),
        update_denoiser_controls_visibility_for_pass=MagicMock(),
    )

    common_actions.set_control_widgets_values(mw, enable_exec_func=True)
    assert clear_gpu_mock.call_count == 0
    assert face.calculate_assigned_input_embedding.call_count == 1
    assert mw.current_kv_tensors_map == {"layer": "rebuilt"}
    assert refresh_mock.call_count == 1
    assert mw.update_denoiser_controls_visibility_for_pass.call_count == 3

    # Nested inside an outer batch scope: defers KV recalc and refresh
    face.calculate_assigned_input_embedding.reset_mock()
    refresh_mock.reset_mock()
    mw._batch_update_in_progress = True
    mw._batch_kv_recalc_needed = False
    try:
        common_actions.set_control_widgets_values(mw, enable_exec_func=True)
    finally:
        mw._batch_update_in_progress = False
    assert face.calculate_assigned_input_embedding.call_count == 0
    assert mw._batch_kv_recalc_needed is True
    assert refresh_mock.call_count == 0

    # All denoiser toggles OFF in batch: unload runs once across all 4 denoiser toggles
    mw.control["DenoiserAfterFirstRestorerToggle"] = False
    mw.function_worker.unload_denoiser_models.reset_mock()
    mw.function_worker.unload_denoiser_kv_extractor.reset_mock()
    common_actions.set_control_widgets_values(mw, enable_exec_func=True)
    assert mw.function_worker.unload_denoiser_models.call_count == 1
    assert mw.function_worker.unload_denoiser_kv_extractor.call_count == 1
    mw.control["DenoiserAfterFirstRestorerToggle"] = True

    # Interactive toggle outside batch recalculates immediately
    face.calculate_assigned_input_embedding.reset_mock()
    refresh_mock.reset_mock()
    control_actions.handle_average_kv_toggle_change(mw, True, "AverageKVToggle")
    assert mw.control["AverageKVToggle"] is True
    assert face.calculate_assigned_input_embedding.call_count == 1
    assert refresh_mock.call_count == 1


def test_layout_rejects_unknown_widget_key_and_populates_parameter_text(qapp):
    from types import SimpleNamespace
    import pytest
    from PySide6 import QtWidgets
    from app.ui.widgets.actions import layout_actions

    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *_a, **_k: None,
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    bad_layout = {
        "BadGroup": {
            "MysteryWidget": {
                "level": 1,
                "label": "Mystery",
                "default": "x",
                "help": "help",
            }
        }
    }
    with pytest.raises(
        ValueError, match="Unrecognized widget type for key: MysteryWidget"
    ):
        layout_actions.add_widgets_to_tab_layout(
            mw, bad_layout, layout_widget, "parameter"
        )

    sentinel_fn = lambda *_a: None  # noqa: E731
    text_layout = {
        "Group": {
            "SampleText": {
                "level": 1,
                "label": "Sample",
                "default": "abc",
                "width": 100,
                "help": "help",
                "exec_function": sentinel_fn,
                "exec_function_args": ["arg1"],
            }
        }
    }
    layout_actions.add_widgets_to_tab_layout(mw, text_layout, layout_widget, "control")
    widget = mw.parameter_widgets["SampleText"]
    assert widget.data_type == "control"
    assert widget.exec_function is sentinel_fn
    assert widget.exec_function_args == ["arg1"]


def test_int_slider_debounce_reads_actual_value_and_blocks_line_edit_signals(
    qapp, monkeypatch
):
    from types import SimpleNamespace
    from PySide6 import QtWidgets
    from app.ui.widgets.actions import common_actions, layout_actions

    recorded: list[tuple] = []
    monkeypatch.setattr(
        common_actions,
        "update_parameter",
        lambda _mw, name, val, **kw: recorded.append((name, val, kw)),
    )

    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *_a, **_k: None,
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    layout_data = {
        "Group": {
            "TestIntSlider": {
                "level": 1,
                "label": "Test Int",
                "min_value": "0",
                "max_value": "100",
                "default": "10",
                "step": 1,
                "help": "help",
            }
        }
    }
    layout_actions.add_widgets_to_tab_layout(
        mw, layout_data, layout_widget, "parameter"
    )
    slider = mw.parameter_widgets["TestIntSlider"]
    slider.setValue(42)
    recorded.clear()
    text_changed_calls: list[str] = []
    slider.line_edit.textChanged.connect(lambda txt: text_changed_calls.append(txt))

    slider.debounce_timer.timeout.emit()

    assert recorded == [("TestIntSlider", 42, {"enable_refresh_frame": True})]
    assert slider.line_edit.text() == "42"
    assert text_changed_calls == []


def test_parameter_sliders_value_committed_and_line_edit_4digit_width(qapp):
    from types import SimpleNamespace
    import pytest
    from app.ui.widgets import widget_components

    mw = SimpleNamespace(
        control={},
        parameter_widgets={},
        parameters={},
        selected_target_face_id=None,
        current_widget_parameters={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        video_processor=None,
    )

    slider = widget_components.ParameterSlider(
        min_value=0,
        max_value=100,
        default_value=50,
        step_size=1,
        main_window=mw,
        widget_name="TestIntSlider",
        group_layout_data={},
    )
    committed: list[int] = []
    slider.valueCommitted.connect(lambda: committed.append(slider.value()))
    slider.set_value(80)
    assert committed == []
    slider.reset_to_default_value()
    assert committed == [50]

    dec = widget_components.ParameterDecimalSlider(
        min_value=0.0,
        max_value=2.0,
        default_value=1.0,
        decimals=1,
        step_size=0.1,
        main_window=mw,
        widget_name="TestDecSlider",
        group_layout_data={},
    )
    dec_committed: list[float] = []
    dec.valueCommitted.connect(lambda: dec_committed.append(dec.value()))
    dec.set_value(1.5)
    assert dec_committed == []
    dec.reset_to_default_value()
    assert len(dec_committed) == 1
    assert dec_committed[0] == pytest.approx(1.0)

    le = widget_components.ParameterLineEdit(
        min_value=-1000, max_value=4096, default_value="0", max_length=3
    )
    assert le.maxLength() >= 5
    assert le.width() >= 44

    # Non-step-aligned max (e.g. Start Timestep slider: min=50, max=999, step=10)
    # must clamp pos_to_value / handle_slider_moved / setValue to [min, max]
    # so the 3-char line edit never receives "1000" (truncated to "100").
    t_slider = widget_components.ParameterSlider(
        min_value=50,
        max_value=999,
        default_value=900,
        step_size=10,
        main_window=mw,
        widget_name="TestStartTimestepSlider",
        group_layout_data={},
    )
    t_le = widget_components.ParameterLineEdit(
        min_value=50, max_value=999, default_value="900", max_length=3
    )
    t_slider.line_edit = t_le
    assert t_slider.pos_to_value(t_slider.width()) == 999
    assert t_slider.pos_to_value(0) == 50
    t_slider.setValue(1000)
    assert t_slider.value() == 999
    assert t_le.text() == "999"
    t_slider.setSliderPosition(999)
    t_slider.handle_slider_moved()
    assert t_slider.value() == 999
    assert t_le.text() == "999"


def test_batch_control_update_refresh_flag_and_recursive_visibility(qapp, monkeypatch):
    import threading
    from types import SimpleNamespace
    from PySide6 import QtWidgets
    from app.ui.widgets.actions import common_actions, layout_actions

    refreshes: list[bool] = []
    monkeypatch.setattr(
        common_actions, "refresh_frame", lambda _mw: refreshes.append(True)
    )

    mw = SimpleNamespace(
        parameter_widgets={},
        default_parameters={},
        control={},
        parameter_section_states={},
        register_parameter_section=lambda *_a, **_k: None,
        videoSeekSlider=MagicMock(value=MagicMock(return_value=0)),
        markers={},
        video_processor=SimpleNamespace(
            ui_state_is_dirty=False,
            state_lock=threading.Lock(),
            feeder_control={},
        ),
    )
    container = QtWidgets.QWidget()
    layout_widget = QtWidgets.QVBoxLayout(container)
    layout_data = {
        "Group": {
            "TestToggle": {
                "level": 1,
                "label": "Test Toggle",
                "default": True,
                "help": "help",
            }
        }
    }
    layout_actions.add_widgets_to_tab_layout(mw, layout_data, layout_widget, "control")
    toggle = mw.parameter_widgets["TestToggle"]
    assert toggle.default_value is True

    toggle.enable_refresh_frame = False
    refreshes.clear()
    common_actions.set_control_widgets_values(mw, enable_exec_func=False)
    assert toggle.enable_refresh_frame is False
    assert len(refreshes) == 1

    refreshes.clear()
    mw._batch_update_in_progress = True
    common_actions.set_control_widgets_values(mw, enable_exec_func=False)
    assert mw._batch_update_in_progress is True
    assert len(refreshes) == 0

    # Recursive visibility: Grandparent OFF hides Grandchild even if Parent is checked
    gp = QtWidgets.QCheckBox()
    gp.setChecked(False)
    parent = QtWidgets.QCheckBox()
    parent.setChecked(True)
    child = QtWidgets.QCheckBox()
    group = {
        "GrandparentToggle": {},
        "ParentToggle": {
            "parentToggle": "GrandparentToggle",
            "requiredToggleValue": True,
        },
        "ChildSlider": {"parentToggle": "ParentToggle", "requiredToggleValue": True},
    }
    gp.group_layout_data = group
    mw_vis = SimpleNamespace(
        parameter_widgets={
            "GrandparentToggle": gp,
            "ParentToggle": parent,
            "ChildSlider": child,
        }
    )
    common_actions.show_hide_related_widgets(mw_vis, gp, "GrandparentToggle")
    assert parent.isVisibleTo(parent.parentWidget()) is False
    assert child.isVisibleTo(child.parentWidget()) is False


def test_set_gpu_memory_progressbar_value_clamps_and_avoids_busy_bar():
    from types import SimpleNamespace
    from app.ui.widgets.actions import common_actions

    class _FakeColor:
        def __init__(self, name_val):
            self._name = name_val

        def name(self):
            return self._name

    class _FakePalette:
        def color(self, _role):
            return _FakeColor("#222222")

    class _FakeBar:
        def __init__(self):
            self.max_val = None
            self.val = None
            self.fmt = None
            self.style = None
            self.updated = False

        def setMaximum(self, v):
            self.max_val = v

        def setValue(self, v):
            self.val = v

        def setFormat(self, f):
            self.fmt = f

        def palette(self):
            return _FakePalette()

        def setStyleSheet(self, s):
            self.style = s

        def update(self):
            self.updated = True

    mw = SimpleNamespace(vramProgressBar=_FakeBar())
    common_actions.set_gpu_memory_progressbar_value(mw, 8192, 16384)
    assert mw.vramProgressBar.max_val == 16384
    assert mw.vramProgressBar.val == 8192
    assert mw.vramProgressBar.fmt == "8.0 GB / 16.0 GB (%p%)"

    common_actions.set_gpu_memory_progressbar_value(mw, 0, 0)
    assert mw.vramProgressBar.max_val == 1
    assert mw.vramProgressBar.val == 0
    assert mw.vramProgressBar.fmt == "0.0 GB / 0.0 GB (%p%)"

    common_actions.set_gpu_memory_progressbar_value(mw, 17000, 16303)
    assert mw.vramProgressBar.max_val == 16303
    assert mw.vramProgressBar.val == 16303


def test_seek_line_edit_event_filter_and_media_card_delegate(qapp, monkeypatch):
    from types import SimpleNamespace
    from PySide6 import QtCore, QtGui, QtWidgets
    from app.ui.widgets import event_filters
    from app.ui.widgets.actions import video_control_actions
    from app.ui.widgets.card_manager import CardDimensions, MediaCardDelegate

    monkeypatch.setattr(
        video_control_actions, "is_issue_scan_active", lambda _mw: False
    )

    slider = QtWidgets.QSlider()
    slider.setRange(0, 50)
    slider.setValue(12)
    mw = SimpleNamespace(
        videoSeekSlider=slider,
        video_processor=SimpleNamespace(
            max_frame_number=50, process_current_frame=MagicMock()
        ),
    )
    filt = event_filters.videoSeekSliderLineEditEventFilter(mw)
    le = QtWidgets.QLineEdit()
    enter_ev = QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier
    )

    for text, expected in [("", 12), ("abc", 12), ("-5", 0), ("999", 50), ("25", 25)]:
        le.setText(text)
        assert filt.eventFilter(le, enter_ev) is True
        assert slider.value() == expected
        assert le.text() == str(expected)

    dims = CardDimensions(
        label="M",
        icon_width=100,
        icon_height=100,
        padding_x=4,
        padding_top=4,
        text_height=20,
    )
    delegate = MediaCardDelegate(dims, MagicMock())
    small_pm = QtGui.QPixmap(32, 32)
    small_pm.fill(QtCore.Qt.GlobalColor.red)
    result = delegate._get_scaled_pixmap(small_pm, 100, 100)
    assert result is small_pm
    assert result.width() == 32 and result.height() == 32


def test_target_face_card_embedding_kps5_recalc_and_control_override():
    import threading
    from types import SimpleNamespace
    from typing import Any, cast
    import numpy as np
    import torch
    from app.helpers.miscellaneous import merge_embeddings
    from app.ui.widgets.actions import control_actions
    from app.ui.widgets.widget_components import TargetFaceCardButton

    kps_a = np.array(
        [
            [100.0, 200.0],
            [300.0, 200.0],
            [200.0, 300.0],
            [140.0, 400.0],
            [260.0, 400.0],
        ],
        dtype=np.float32,
    )
    kps_b = kps_a + 20.0
    kps_c = kps_a + 40.0
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) * 20.0
    e2 = np.array([0.99, 0.14, 0.0, 0.0], dtype=np.float32) * 20.0
    e3 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) * 20.0

    mw = SimpleNamespace(
        control={
            "EmbMergeMethodSelection": "Mean",
            "DenoiserUNetEnableBeforeRestorersToggle": False,
            "DenoiserAfterFirstRestorerToggle": False,
            "DenoiserAfterRestorersToggle": False,
            "AverageKVToggle": True,
        },
        target_faces={},
        selected_target_face_id="tf1",
        current_kv_tensors_map=None,
        function_worker=SimpleNamespace(denoiser_kv_extraction_lock=threading.RLock()),
    )

    tf = TargetFaceCardButton.__new__(TargetFaceCardButton)
    tf.main_window = mw  # type: ignore[assignment]
    tf.assigned_input_faces = {
        "f1": {"Inswapper128ArcFace": e1, "kps_5": kps_a},
        "f2": {"Inswapper128ArcFace": e2, "kps_5": kps_b},
        "f3": {"Inswapper128ArcFace": e3, "kps_5": kps_c},
    }
    tf.assigned_merged_embeddings = {}
    tf.assigned_input_embedding = {}
    tf.assigned_kv_map = None
    tf._assigned_kv_average_mode = None
    tf.kv_data_color_transferred = False
    mw.target_faces["tf1"] = tf

    tf.calculate_assigned_input_embedding()
    assert np.allclose(tf.assigned_input_embedding["kps_5"], kps_b, atol=1e-5)
    assert float(np.linalg.norm(tf.assigned_input_embedding["kps_5"])) > 100.0
    mean_emb = tf.assigned_input_embedding["Inswapper128ArcFace"].copy()

    control_actions.handle_emb_merge_method_change(
        cast(Any, mw), "Median", "EmbMergeMethodSelection"
    )
    assert mw.control["EmbMergeMethodSelection"] == "Median"
    med_emb = tf.assigned_input_embedding["Inswapper128ArcFace"].copy()
    assert np.allclose(
        med_emb, merge_embeddings([e1, e2, e3], merge_type="Median"), atol=1e-6
    )
    assert not np.allclose(med_emb, mean_emb, atol=1e-3)
    assert np.allclose(tf.assigned_input_embedding["kps_5"], kps_b, atol=1e-5)

    # control_override honors AverageKVToggle without marking UI dirty
    embed_btn = SimpleNamespace(
        kv_map_list=[
            {"l0": {"k": torch.ones((2, 2)), "v": torch.ones((2, 2))}},
            {"l0": {"k": torch.full((2, 2), 2.0), "v": torch.full((2, 2), 2.0)}},
        ],
        kv_map=None,
    )
    mw2 = SimpleNamespace(
        control={
            "EmbMergeMethodSelection": "Mean",
            "DenoiserUNetEnableBeforeRestorersToggle": False,
            "DenoiserAfterFirstRestorerToggle": False,
            "DenoiserAfterRestorersToggle": False,
            "AverageKVToggle": True,
        },
        merged_embeddings={"e1": embed_btn},
        embedding_tab_states=[],
        input_faces={},
        selected_target_face_id="f1",
        current_kv_tensors_map=None,
        models_processor=SimpleNamespace(device="cpu"),
        video_processor=SimpleNamespace(ui_state_is_dirty=False),
    )
    dummy_tf = SimpleNamespace(
        face_id="f1",
        main_window=mw2,
        assigned_input_faces={},
        assigned_merged_embeddings={"e1": {"arc": np.ones(4, dtype=np.float32)}},
        assigned_input_embedding={},
        assigned_kv_map=None,
        _assigned_kv_average_mode=None,
        kv_data_color_transferred=False,
    )
    TargetFaceCardButton.calculate_assigned_input_embedding(
        cast(Any, dummy_tf),
        control_override={
            "EmbMergeMethodSelection": "Mean",
            "DenoiserAfterFirstRestorerToggle": True,
            "AverageKVToggle": False,
        },
    )
    assert dummy_tf.assigned_kv_map is not None
    assert tuple(dummy_tf.assigned_kv_map["l0"]["k"].shape) == (2, 4)
    assert dummy_tf._assigned_kv_average_mode is False
    assert mw2.current_kv_tensors_map is dummy_tf.assigned_kv_map
    assert mw2.video_processor.ui_state_is_dirty is False


def test_control_actions_unload_and_denoiser_kv_handlers(monkeypatch):
    import threading
    from types import SimpleNamespace
    from typing import Any, cast
    from unittest.mock import patch
    import torch
    from app.ui.widgets.actions import control_actions

    unloaded: list[str] = []
    monkeypatch.setattr(
        control_actions.common_widget_actions,
        "update_gpu_memory_progressbar",
        lambda _mw: None,
    )

    mp = SimpleNamespace(
        models={
            "combo_relu3_3_relu3_1": object(),
            "YawNet": object(),
            "DEIMv2Wholebody49Head": object(),
        },
        is_model_active_in_ui=lambda _name: False,
        unload_model=lambda name: (unloaded.append(name), mp.models.pop(name, None)),
    )
    ld = SimpleNamespace(
        _cache_lock=threading.Lock(),
        active_landmark_models={"YawNet", "DEIMv2Wholebody49Head"},
    )
    fw = SimpleNamespace(
        face_landmark_detectors=ld,
        perform_recast=SimpleNamespace(model_group=["PerformRecastMotionExtractor"]),
        face_editors=SimpleNamespace(current_face_editor_type="Human-Face"),
        unload_perform_recast_models=lambda: unloaded.append("recast_group"),
        unload_face_editor_models=lambda: unloaded.append("lp_group"),
    )
    mw = SimpleNamespace(
        models_processor=mp,
        function_worker=fw,
        control={"LandmarkDetectToggle": False, "LandmarkDetectModelSelection": "203"},
        current_widget_parameters={
            "FaceExpressionEnableBothToggle": True,
            "FaceExpressionModeSelection": "Recast",
        },
        parameters={},
        selected_target_face_id=None,
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
    )

    control_actions.handle_vgg_mask_toggle_change(mw, False, "DifferencingEnableToggle")
    assert "combo_relu3_3_relu3_1" in unloaded
    control_actions.handle_yawnet_toggle_change(mw, False, "YawNetEnableToggle")
    assert "YawNet" in unloaded and "DEIMv2Wholebody49Head" in unloaded
    assert "YawNet" not in ld.active_landmark_models
    control_actions.handle_face_expression_mode_change(
        mw, "Recast", "FaceExpressionModeSelection"
    )
    assert "lp_group" in unloaded

    # Denoiser toggle OFF clears target KV maps
    tf_off = SimpleNamespace(
        assigned_kv_map={"l0": {"k": torch.ones(2)}},
        _assigned_kv_average_mode=False,
        _kv_state=({"l0": {"k": torch.ones(2)}}, False),
        aged_kv_map={"l0": {"k": torch.ones(2)}},
    )
    mw_off = SimpleNamespace(
        control={
            "DenoiserUNetEnableBeforeRestorersToggle": False,
            "DenoiserAfterFirstRestorerToggle": False,
            "DenoiserAfterRestorersToggle": False,
            "DenoiserModeSelectionBefore": "Single Step (Fast)",
            "DenoiserModeSelectionAfterFirst": "Single Step (Fast)",
            "DenoiserModeSelectionAfter": "Single Step (Fast)",
        },
        target_faces={"f1": tf_off},
        current_kv_tensors_map={"l0": {"k": torch.ones(2)}},
        models_processor=SimpleNamespace(
            device_type="cpu",
            unload_model=MagicMock(),
            face_denoiser=SimpleNamespace(unload_kv_extractor=MagicMock()),
        ),
        function_worker=SimpleNamespace(
            unload_denoiser_models=MagicMock(),
            unload_kv_extractor=MagicMock(),
            unload_denoiser_kv_extractor=MagicMock(),
        ),
        video_processor=SimpleNamespace(processing=False),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        swapfacesButton=SimpleNamespace(isChecked=lambda: False),
        parameter_widgets={},
    )
    tf_off._kv_bg_gen = 3
    with patch.object(control_actions, "common_widget_actions"):
        control_actions.handle_denoiser_state_change(
            cast(Any, mw_off), False, "DenoiserUNetEnableBeforeRestorersToggle"
        )
    assert tf_off._kv_bg_gen == 4
    assert tf_off.assigned_kv_map is None
    assert tf_off._assigned_kv_average_mode is None
    assert tf_off._kv_state is None
    assert tf_off.aged_kv_map is None
    assert mw_off.current_kv_tensors_map is None

    # Denoiser toggle ON promotes merged embedding KV without holding kv_lock on GUI thread
    lock_entered = {"n": 0}

    class _SpyLock:
        def __enter__(self):
            lock_entered["n"] += 1
            return self

        def __exit__(self, *_args):
            return False

    expected_kv = {"l0": {"k": torch.ones(2)}}
    tf_on = SimpleNamespace(
        assigned_kv_map=None,
        _assigned_kv_average_mode=None,
        assigned_input_faces={},
        assigned_merged_embeddings={"e1": {"arc": [1.0]}},
        aged_kv_map=None,
    )

    def _recalc():
        assert mw_on.control["DenoiserAfterFirstRestorerToggle"] is True
        tf_on.assigned_kv_map = expected_kv

    tf_on.calculate_assigned_input_embedding = MagicMock(side_effect=_recalc)
    mw_on = SimpleNamespace(
        control={
            "DenoiserUNetEnableBeforeRestorersToggle": False,
            "DenoiserAfterFirstRestorerToggle": False,
            "DenoiserAfterRestorersToggle": False,
            "UseReferenceExclusivePathToggle": True,
        },
        target_faces={"f1": tf_on},
        selected_target_face_id="f1",
        current_kv_tensors_map=None,
        function_worker=SimpleNamespace(
            denoiser_kv_extraction_lock=_SpyLock(),
            unload_denoiser_models=MagicMock(),
            unload_denoiser_kv_extractor=MagicMock(),
        ),
        parameter_widgets={},
    )
    with patch.object(control_actions, "common_widget_actions"):
        control_actions.handle_denoiser_state_change(
            cast(Any, mw_on), True, "DenoiserAfterFirstRestorerToggle"
        )
    assert mw_on.control["DenoiserAfterFirstRestorerToggle"] is True
    assert lock_entered["n"] == 0
    tf_on.calculate_assigned_input_embedding.assert_called_once_with()
    assert tf_on.assigned_kv_map is expected_kv
    assert mw_on.current_kv_tensors_map is expected_kv


# ---------------------------------------------------------------------------
# P1 Coverage: control_actions restorer, frame enhancer & face editor handlers
# ---------------------------------------------------------------------------


def test_control_actions_restorer_enhancer_and_face_editor_state_changes(monkeypatch):
    import threading
    from types import SimpleNamespace
    from typing import Any, cast
    from unittest.mock import MagicMock, patch
    from app.ui.widgets.actions import control_actions

    loaded: list[str] = []
    unloaded: list[str] = []
    mp = SimpleNamespace(
        load_model=lambda name: loaded.append(name),
        unload_model=lambda name: unloaded.append(name),
        models={"PerformRecastAppearanceFeatureExtractor": object()},
    )
    fr_mgr = SimpleNamespace(
        model_map={"CodeFormer": "CodeFormer", "GFPGAN-v1.4": "GFPGANv1.4"},
        _slot_lock=threading.RLock(),
        active_model_slot1=None,
        active_model_slot2="CodeFormer",
    )
    fe_enh = SimpleNamespace(
        model_map={"RealEsrgan-x2-Plus": "RealEsrganx2Plus"},
        current_enhancer_model=None,
        unload_models=MagicMock(),
    )
    face_editors = SimpleNamespace(current_face_editor_type="Human-Face")
    perform_recast = SimpleNamespace(
        model_group=("PerformRecastAppearanceFeatureExtractor",)
    )
    fw = SimpleNamespace(
        face_restorers=fr_mgr,
        frame_enhancers=fe_enh,
        face_editors=face_editors,
        perform_recast=perform_recast,
        unload_face_editor_models=MagicMock(),
        unload_perform_recast_models=MagicMock(),
    )
    mw = SimpleNamespace(
        models_processor=mp,
        function_worker=fw,
        current_widget_parameters={
            "FaceRestorerTypeSelection": "CodeFormer",
            "FaceRestorerType2Selection": "CodeFormer",
            "FaceEditorEnableToggle": False,
            "FaceExpressionEnableBothToggle": False,
            "AutoMouthExpressionEnableToggle": False,
        },
        parameters={},
        selected_target_face_id=None,
        control={"FrameEnhancerTypeSelection": "RealEsrgan-x2-Plus"},
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
    )

    with patch.object(control_actions, "common_widget_actions"):
        # Frame enhancer enable loads selected model; disable unloads via manager
        control_actions.handle_frame_enhancer_state_change(
            cast(Any, mw), True, "FrameEnhancerEnableToggle"
        )
        assert loaded == ["RealEsrganx2Plus"]
        assert fe_enh.current_enhancer_model == "RealEsrganx2Plus"

        control_actions.handle_frame_enhancer_state_change(
            cast(Any, mw), False, "FrameEnhancerEnableToggle"
        )
        fe_enh.unload_models.assert_called_once()

        # 3. Face editor toggle OFF unloads both LivePortrait & PerformRecast when all inactive
        control_actions.handle_face_editor_enable_toggle_change(
            cast(Any, mw), False, "FaceEditorEnableToggle"
        )
        fw.unload_face_editor_models.assert_called_once()
        fw.unload_perform_recast_models.assert_called_once()


# --- BGR888 pixmap, detached thumbnail QImage, and VRAM bar dedup tests ---


def test_common_actions_bgr888_pixmap_and_vram_bar_dedup():
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    frame_bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    frame_bgr[:, :, 0] = 10  # B
    frame_bgr[:, :, 1] = 120  # G
    frame_bgr[:, :, 2] = 240  # R

    pixmap = common_actions.get_pixmap_from_frame(SimpleNamespace(), frame_bgr)
    img = pixmap.toImage()
    c = img.pixelColor(4, 4)
    assert (c.red(), c.green(), c.blue()) == (240, 120, 10)

    # VRAM bar dedup
    bar = MagicMock()
    bar.palette.return_value.color.return_value.name.return_value = "#ffffff"
    mw = SimpleNamespace(vramProgressBar=bar)
    common_actions.set_gpu_memory_progressbar_value(mw, 1024, 8192)
    assert bar.setValue.call_count == 1
    common_actions.set_gpu_memory_progressbar_value(mw, 1024, 8192)
    assert bar.setValue.call_count == 1
    common_actions.set_gpu_memory_progressbar_value(mw, 2048, 8192)
    assert bar.setValue.call_count == 2


def test_extract_frame_as_image_detaches_same_size_thumbnail(tmp_path):
    """QImage.scaled returns a shallow view when target size == input size; must detach."""
    import cv2
    from PySide6 import QtWidgets

    _ = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img_path = tmp_path / "thumb.png"
    bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    bgr[:, :, 0] = 20
    bgr[:, :, 1] = 150
    bgr[:, :, 2] = 230
    cv2.imwrite(str(img_path), bgr)

    mw = SimpleNamespace(
        thumbnail_manager=SimpleNamespace(
            find_existing_thumbnail=lambda _p, **_kw: str(img_path),
            create_thumbnail=lambda _a, _p, **_kw: None,
        )
    )
    qimg = common_actions.extract_frame_as_image(
        mw, str(img_path), file_type="image", scale=(32, 32)
    )
    assert qimg is not None and not qimg.isNull()
    c = qimg.pixelColor(10, 10)
    assert (c.red(), c.green(), c.blue()) == (230, 150, 20)


def test_target_and_input_face_lazy_embedding_avoids_double_warp(tmp_path):
    import cv2
    import torch
    from app.ui.widgets import widget_components as wc

    # 1. InputFaceCardButton.ensure_embedding extracts missing model from full-res media_path + kps_5
    img_path = tmp_path / "src_face.png"
    cv2.imwrite(str(img_path), np.full((128, 128, 3), 120, dtype=np.uint8))

    rec_calls = []

    def _fake_rec(img_chw, kps, sim_type, model_name, skip_align=False):
        rec_calls.append((tuple(img_chw.shape), kps, model_name, skip_align))
        return np.full(512, 0.25, dtype=np.float32), None

    mw = SimpleNamespace(
        models_processor=SimpleNamespace(device=torch.device("cpu")),
        function_worker=SimpleNamespace(run_recognize_direct=_fake_rec),
        control={},
    )

    kps_5 = np.array(
        [[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]], dtype=np.float32
    )
    in_btn = wc.InputFaceCardButton.__new__(wc.InputFaceCardButton)
    in_btn.main_window = mw
    in_btn.face_id = "in_1"
    in_btn.media_path = str(img_path)
    in_btn.cropped_face = np.full((112, 112, 3), 120, dtype=np.uint8)
    in_btn.embedding_store = {"kps_5": kps_5}

    emb_sim = in_btn.get_embedding("SimSwapArcFace")
    assert emb_sim.shape == (512,)
    assert rec_calls[-1][0] == (3, 128, 128)
    assert rec_calls[-1][2] == "SimSwapArcFace"
    assert rec_calls[-1][3] is False

    # 2. TargetFaceCardButton.get_embedding uses loose _source_roi when present (no double warp)
    tgt_btn = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    tgt_btn.main_window = mw
    tgt_btn.face_id = "tgt_1"
    tgt_btn.cropped_face = np.full((112, 112, 3), 90, dtype=np.uint8)
    tgt_btn._source_roi = np.full((200, 200, 3), 90, dtype=np.uint8)
    tgt_btn._source_kps_5 = kps_5
    tgt_btn.embedding_store = {}

    emb_t = tgt_btn.get_embedding("GhostArcFace")
    assert emb_t.shape == (512,)
    assert rec_calls[-1][0] == (3, 200, 200)
    assert rec_calls[-1][3] is False

    # 3. Legacy TargetFaceCardButton without loose ROI uses skip_align=True on 112x112 crop
    tgt_legacy = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    tgt_legacy.main_window = mw
    tgt_legacy.face_id = "tgt_legacy"
    tgt_legacy.cropped_face = np.full((112, 112, 3), 90, dtype=np.uint8)
    tgt_legacy._source_roi = None
    tgt_legacy._source_kps_5 = None
    tgt_legacy.embedding_store = {}

    emb_leg = tgt_legacy.get_embedding("SimSwapArcFace")
    assert emb_leg.shape == (512,)
    assert rec_calls[-1][0] == (3, 112, 112)
    assert rec_calls[-1][1] is None
    assert rec_calls[-1][3] is True

    # 4. CSCS-only 112x112 crop (FFHQ alignment) must NOT skip_align for ArcFace-112 models
    mw.function_worker.run_detect = lambda *a, **kw: (None, None, None)
    tgt_cscs = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    tgt_cscs.main_window = mw
    tgt_cscs.face_id = "tgt_cscs"
    tgt_cscs.cropped_face = np.full((112, 112, 3), 90, dtype=np.uint8)
    tgt_cscs._source_roi = None
    tgt_cscs._source_kps_5 = None
    tgt_cscs.embedding_store = {"CSCSArcFace": np.ones(512, dtype=np.float32)}

    emb_cscs_to_ins = tgt_cscs.get_embedding("Inswapper128ArcFace")
    assert emb_cscs_to_ins.shape == (512,)
    assert rec_calls[-1][0] == (3, 112, 112)
    assert rec_calls[-1][1] is not None
    assert rec_calls[-1][3] is False

    # Multi-hop CSCS -> Inswapper128 -> SimSwap/Ghost must keep latched FFHQ alignment
    # (must NOT flip to skip_align=True after Inswapper128ArcFace is stored!)
    emb_cscs_to_sim = tgt_cscs.get_embedding("SimSwapArcFace")
    assert emb_cscs_to_sim.shape == (512,)
    assert rec_calls[-1][1] is not None
    assert rec_calls[-1][3] is False

    inp_cscs = wc.InputFaceCardButton.__new__(wc.InputFaceCardButton)
    inp_cscs.main_window = mw
    inp_cscs.face_id = "inp_cscs"
    inp_cscs.media_path = ""
    inp_cscs.cropped_face = np.full((112, 112, 3), 90, dtype=np.uint8)
    inp_cscs.embedding_store = {"CSCSArcFace": np.ones(512, dtype=np.float32)}

    emb_inp_cscs = inp_cscs.ensure_embedding("Inswapper128ArcFace")
    assert emb_inp_cscs.shape == (512,)
    assert rec_calls[-1][0] == (3, 112, 112)
    assert rec_calls[-1][1] is not None
    assert rec_calls[-1][3] is False

    emb_inp_cscs_hop2 = inp_cscs.ensure_embedding("GhostArcFace")
    assert emb_inp_cscs_hop2.shape == (512,)
    assert rec_calls[-1][1] is not None
    assert rec_calls[-1][3] is False

    # 5. TargetFaceCardButton passes pad_frac=0.25 on tight crop redetection, and
    #    InputFaceCardButton Path 1 delegates directly to fw.run_detect (which handles
    #    automatic 25% replicate fallback internally without duplicate wrapper retries).
    det_calls: list[tuple[tuple[int, ...], float]] = []

    def _capture_detect(img_chw, *a, **kw):
        det_calls.append((tuple(img_chw.shape), float(kw.get("pad_frac", 0.0))))
        return (
            np.array([[10.0, 10.0, 90.0, 90.0]], dtype=np.float32),
            np.array([kps_5.copy()], dtype=np.float32),
            None,
        )

    mw.function_worker.run_detect = _capture_detect
    tgt_pad = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    tgt_pad.main_window = mw
    tgt_pad.face_id = "tgt_pad"
    tgt_pad.cropped_face = np.full((112, 112, 3), 90, dtype=np.uint8)
    tgt_pad._source_frame_bgr = None
    tgt_pad._source_kps_5 = None
    tgt_pad.embedding_store = {"CSCSArcFace": np.ones(512, dtype=np.float32)}
    tgt_pad.get_embedding("Inswapper128ArcFace")
    assert det_calls[-1] == ((3, 112, 112), 0.25)

    det_calls.clear()
    img_path = tmp_path / "tight_portrait.png"
    cv2.imwrite(str(img_path), np.full((100, 100, 3), 120, dtype=np.uint8))
    inp_direct = wc.InputFaceCardButton.__new__(wc.InputFaceCardButton)
    inp_direct.main_window = mw
    inp_direct.face_id = "inp_direct"
    inp_direct.media_path = str(img_path)
    inp_direct.cropped_face = None
    inp_direct.embedding_store = {}

    emb_direct = inp_direct.ensure_embedding("Inswapper128ArcFace")
    assert emb_direct.shape == (512,)
    assert det_calls == [((3, 100, 100), 0.0)]
    assert np.allclose(inp_direct.embedding_store["kps_5"], kps_5, atol=1e-4)


def test_handle_denoiser_state_change_exclusive_default_true_and_reaging_media_path(
    tmp_path, monkeypatch
):
    """Missing UseReferenceExclusivePathToggle defaults to True (does not unload KV
    extractor), and apply_face_reaging proceeds with empty cropped_face when media_path exists."""
    import threading
    from types import SimpleNamespace
    from typing import Any, cast
    from unittest.mock import MagicMock, patch
    import cv2
    import numpy as np
    import torch
    from app.processors.models_data import FFHQ_KPS
    from app.ui.widgets.actions import control_actions

    unload_kv_spy = MagicMock()
    mw = SimpleNamespace(
        control={
            "DenoiserUNetEnableBeforeRestorersToggle": False,
            "DenoiserAfterFirstRestorerToggle": False,
            "DenoiserAfterRestorersToggle": False,
        },
        target_faces={},
        selected_target_face_id=None,
        current_kv_tensors_map=None,
        function_worker=SimpleNamespace(
            denoiser_kv_extraction_lock=threading.RLock(),
            unload_denoiser_models=MagicMock(),
            unload_denoiser_kv_extractor=unload_kv_spy,
        ),
        parameter_widgets={},
    )
    with patch.object(control_actions, "common_widget_actions"):
        control_actions.handle_denoiser_state_change(
            cast(Any, mw), True, "DenoiserUNetEnableBeforeRestorersToggle"
        )
    # Must NOT unload KV extractor when UseReferenceExclusivePathToggle is omitted
    unload_kv_spy.assert_not_called()

    # apply_face_reaging with empty cropped_face + valid media_path on disk
    img_path = tmp_path / "source_reage.png"
    cv2.imwrite(str(img_path), np.full((512, 512, 3), 130, dtype=np.uint8))

    in_btn = SimpleNamespace(
        media_path=str(img_path),
        cropped_face=np.array([], dtype=np.uint8),
        embedding_store={"kps_5": FFHQ_KPS.copy()},
    )
    tgt_btn = SimpleNamespace(
        face_id="t1",
        assigned_input_faces={"i1": {"Inswapper128ArcFace": np.ones(512)}},
        assigned_input_embedding={"Inswapper128ArcFace": np.ones(512)},
        aged_input_embedding={},
        aged_kv_map=None,
    )
    fw_reage = SimpleNamespace(
        apply_reaging=MagicMock(
            return_value=torch.full((3, 512, 512), 140, dtype=torch.uint8)
        ),
        run_detect=MagicMock(
            return_value=(
                np.array([[100.0, 100.0, 412.0, 412.0]], dtype=np.float32),
                np.array([FFHQ_KPS.copy()], dtype=np.float32),
                None,
            )
        ),
        run_recognize_direct=MagicMock(
            return_value=(np.ones(512, dtype=np.float32), None)
        ),
        denoiser_kv_extraction_lock=threading.RLock(),
    )
    mw_reage = SimpleNamespace(
        swapfacesButton=SimpleNamespace(isChecked=lambda: True),
        cur_selected_target_face_button=tgt_btn,
        parameters={
            "t1": {
                "FaceReagingEnableToggle": True,
                "FaceReagingSourceAgeSlider": 25,
                "FaceReagingTargetAgeSlider": 65,
            }
        },
        input_faces={"i1": in_btn},
        control={"DetectorModelSelection": "RetinaFace"},
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=fw_reage,
    )
    monkeypatch.setattr(
        control_actions, "_is_valid_target_face_button", lambda _b: True
    )
    with patch.object(control_actions.common_widget_actions, "refresh_frame"):
        control_actions.apply_face_reaging(cast(Any, mw_reage))
    fw_reage.apply_reaging.assert_called_once()
    assert "Inswapper128ArcFace" in tgt_btn.aged_input_embedding


def test_calculate_assigned_input_embedding_gui_thread_offloads_kv_extraction(
    tmp_path, monkeypatch
):
    """On the Qt GUI thread, calculate_assigned_input_embedding offloads uncached
    input-face K/V extraction to a daemon thread without holding denoiser_kv_extraction_lock
    during prepare_input_face_pil_512_ffhq."""
    import threading
    from types import SimpleNamespace
    from typing import Any, cast
    from PIL import Image
    import numpy as np
    import torch
    from PySide6 import QtCore, QtWidgets
    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
    from app.ui.widgets import widget_components as wc

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    gui_thread_id = threading.get_ident()
    prep_done = threading.Event()
    publish_done = threading.Event()
    prep_thread_ids: list[int] = []
    refresh_thread_ids: list[int] = []
    lock_held_during_prep: list[bool] = []

    kv_lock = threading.Lock()

    def _fake_prep(_btn, _mw=None):
        prep_thread_ids.append(threading.get_ident())
        # Verify denoiser_kv_extraction_lock is NOT held during disk decode / warp
        acquired = kv_lock.acquire(blocking=False)
        lock_held_during_prep.append(not acquired)
        if acquired:
            kv_lock.release()
        prep_done.set()
        return Image.new("RGB", (512, 512), (128, 128, 128))

    def _fake_get_kv(_pil, unload_after=False):
        return {"l0": {"k": torch.ones((1, 2)), "v": torch.ones((1, 2))}}

    def _fake_refresh(_mw):
        refresh_thread_ids.append(threading.get_ident())
        publish_done.set()

    monkeypatch.setattr(wc, "prepare_input_face_pil_512_ffhq", _fake_prep)
    monkeypatch.setattr(wc.common_widget_actions, "refresh_frame", _fake_refresh)

    img_path = tmp_path / "async_face.png"
    img_path.write_bytes(b"placeholder")
    in_btn = SimpleNamespace(
        face_id="in1",
        media_path=str(img_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={"Inswapper128ArcFace": np.ones(4, dtype=np.float32)},
    )
    mw = SimpleNamespace(
        control={
            "EmbMergeMethodSelection": "Mean",
            "DenoiserUNetEnableBeforeRestorersToggle": True,
            "AverageKVToggle": False,
        },
        input_faces={"in1": in_btn},
        merged_embeddings={},
        embedding_tab_states=[],
        selected_target_face_id="tf1",
        current_kv_tensors_map=None,
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            denoiser_kv_extraction_lock=kv_lock,
            get_kv_map_for_face=_fake_get_kv,
            unload_denoiser_kv_extractor=lambda: None,
        ),
        video_processor=SimpleNamespace(ui_state_is_dirty=False),
    )

    tf = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    tf.face_id = "tf1"
    tf.main_window = cast(Any, mw)
    tf.assigned_input_faces = {"in1": in_btn.embedding_store}
    tf.assigned_merged_embeddings = {}
    tf.assigned_input_embedding = {}
    tf.assigned_kv_map = None
    tf._assigned_kv_average_mode = None
    tf.kv_data_color_transferred = False

    tf.calculate_assigned_input_embedding()
    # Simulate a frame rendered while background extraction is still in flight
    mw.video_processor.ui_state_is_dirty = False
    assert prep_done.wait(timeout=5.0)
    # Wait for GUI-thread finalize callback to publish assigned_kv_map AND refresh_frame
    deadline = QtCore.QElapsedTimer()
    deadline.start()
    while not publish_done.is_set() and deadline.elapsed() < 5000:
        _app.processEvents()
        threading.Event().wait(0.01)

    assert publish_done.is_set()
    assert len(prep_thread_ids) == 1
    assert prep_thread_ids[0] != gui_thread_id
    assert refresh_thread_ids == [gui_thread_id]
    assert lock_held_during_prep == [False]
    assert in_btn.kv_alignment == KV_ALIGNMENT_VERSION
    assert tf.assigned_kv_map is not None
    assert mw.current_kv_tensors_map is tf.assigned_kv_map
    assert mw.video_processor.ui_state_is_dirty is True

    # allow_async_kv=False runs synchronously on GUI thread (used by batch jobs)
    in_btn.kv_map = None
    in_btn.kv_alignment = None
    tf.assigned_kv_map = None
    mw.current_kv_tensors_map = None
    prep_thread_ids.clear()
    tf.calculate_assigned_input_embedding(allow_async_kv=False)
    assert prep_thread_ids == [gui_thread_id]
    assert tf.assigned_kv_map is not None
    assert mw.current_kv_tensors_map is tf.assigned_kv_map

    # Cancelling via denoiser OFF while extraction is in flight must not re-publish KV
    from unittest.mock import patch
    from app.ui.widgets.actions import control_actions

    in_btn.kv_map = None
    in_btn.kv_alignment = None
    tf.assigned_kv_map = None
    mw.current_kv_tensors_map = None
    mw.target_faces = {"tf1": tf}
    mw.parameter_widgets = {}
    mw.function_worker.unload_denoiser_models = lambda: None
    gate = threading.Event()
    started = threading.Event()
    publish_done.clear()

    def _gated_prep(_btn, _mw=None):
        started.set()
        gate.wait(timeout=5.0)
        return Image.new("RGB", (512, 512), (128, 128, 128))

    monkeypatch.setattr(wc, "prepare_input_face_pil_512_ffhq", _gated_prep)
    tf.calculate_assigned_input_embedding()
    assert started.wait(timeout=5.0)
    with patch.object(control_actions, "common_widget_actions"):
        control_actions.handle_denoiser_state_change(
            cast(Any, mw), False, "DenoiserUNetEnableBeforeRestorersToggle"
        )
    gate.set()
    deadline.restart()
    while deadline.elapsed() < 200:
        _app.processEvents()
        threading.Event().wait(0.01)
    assert tf.assigned_kv_map is None
    assert mw.current_kv_tensors_map is None
    assert not publish_done.is_set()


def test_reuse_cached_kv_skips_unmatched_sizes_and_stats_once(tmp_path, monkeypatch):
    """Unmatched size buckets are never SHA-256 hashed and matched files are stat'd once."""
    import os
    from types import SimpleNamespace
    import torch
    from app.helpers import face_sets
    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
    from app.ui.widgets import widget_components as wc

    donor_path = tmp_path / "donor.png"
    match_path = tmp_path / "match.png"
    other_b = tmp_path / "other_b.png"
    other_c = tmp_path / "other_c.png"
    payload_100 = b"X" * 100
    donor_path.write_bytes(payload_100)
    match_path.write_bytes(payload_100)
    other_b.write_bytes(b"B" * 200)
    other_c.write_bytes(b"C" * 300)

    kv_donor = {"l0": {"k": torch.ones((1, 2)), "v": torch.ones((1, 2))}}
    donor = SimpleNamespace(
        face_id="d1",
        media_path=str(donor_path),
        kv_map=kv_donor,
        kv_alignment=KV_ALIGNMENT_VERSION,
        embedding_store={},
    )
    btn_match = SimpleNamespace(
        face_id="m1",
        media_path=str(match_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={},
    )
    btn_b = SimpleNamespace(
        face_id="m2",
        media_path=str(other_b),
        kv_map=None,
        kv_alignment=None,
        embedding_store={},
    )
    btn_c = SimpleNamespace(
        face_id="m3",
        media_path=str(other_c),
        kv_map=None,
        kv_alignment=None,
        embedding_store={},
    )
    mw = SimpleNamespace(
        input_faces={"d1": donor, "m1": btn_match, "m2": btn_b, "m3": btn_c}
    )

    hashed_paths: list[str] = []
    stat_counts: dict[str, int] = {}
    orig_sha = face_sets.file_sha256
    orig_stat = os.stat

    def _spy_sha(p):
        hashed_paths.append(str(p))
        return orig_sha(p)

    def _spy_stat(p, *a, **kw):
        key = str(p)
        stat_counts[key] = stat_counts.get(key, 0) + 1
        return orig_stat(p, *a, **kw)

    monkeypatch.setattr(face_sets, "file_sha256", _spy_sha)
    monkeypatch.setattr(wc.os, "stat", _spy_stat)

    reused = wc.reuse_cached_kv_for_input_faces(mw, [btn_match, btn_b, btn_c])
    assert reused == 1
    assert btn_match.kv_map is kv_donor
    assert btn_match.kv_alignment == KV_ALIGNMENT_VERSION
    assert btn_b.kv_map is None and btn_c.kv_map is None
    assert set(hashed_paths) == {str(donor_path), str(match_path)}
    assert stat_counts[str(donor_path)] == 1
    assert stat_counts[str(match_path)] == 1
    assert stat_counts[str(other_b)] == 1
    assert stat_counts[str(other_c)] == 1


def test_reuse_cached_kv_thread_safety_dict_mutation_and_donor_toctou(
    tmp_path, monkeypatch
):
    """reuse_cached_kv_for_input_faces retries concurrent dict mutation and snapshots
    donor state before I/O so clearing the donor mid-I/O never copies None or torn data."""
    from types import SimpleNamespace
    import torch
    from app.helpers import face_sets
    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
    from app.ui.widgets import widget_components as wc

    donor_path = tmp_path / "donor.png"
    target_path = tmp_path / "target.png"
    data = b"IDENTICAL-BYTES-FOR-TOCTOU"
    donor_path.write_bytes(data)
    target_path.write_bytes(data)

    kv_donor = {"l0": {"k": torch.full((1, 2), 3.0), "v": torch.full((1, 2), 4.0)}}
    donor = SimpleNamespace(
        face_id="d1",
        media_path=str(donor_path),
        kv_map=kv_donor,
        kv_alignment=KV_ALIGNMENT_VERSION,
        embedding_store={},
    )
    target = SimpleNamespace(
        face_id="t1",
        media_path=str(target_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={},
    )

    class _FlakyDict(dict):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.calls = 0

        def values(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("dictionary changed size during iteration")
            return super().values()

    flaky_faces = _FlakyDict(d1=donor, t1=target)
    mw = SimpleNamespace(input_faces=flaky_faces)

    orig_sha = face_sets.file_sha256

    def _toctou_sha(p):
        digest = orig_sha(p)
        # Simulate GUI thread removing/clearing the donor card mid-I/O
        donor.kv_map = None
        donor.kv_alignment = None
        return digest

    monkeypatch.setattr(face_sets, "file_sha256", _toctou_sha)

    reused = wc.reuse_cached_kv_for_input_faces(mw, [target])
    assert flaky_faces.calls == 2
    assert reused == 1
    assert target.kv_map is kv_donor
    assert target.kv_alignment == KV_ALIGNMENT_VERSION


def test_reuse_cached_kv_guards_overwritten_donor_and_mismatched_kps5(tmp_path):
    """Overwritten donor files (even same byte length) and mismatched kps_5 must not
    cause stale or misaligned K/V maps to be reused."""
    from types import SimpleNamespace
    import numpy as np
    import torch
    from app.helpers import face_sets
    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
    from app.ui.widgets import widget_components as wc

    donor_path = tmp_path / "donor.png"
    old_copy_path = tmp_path / "old_copy.png"
    new_copy_path = tmp_path / "new_copy.png"
    bytes_old = b"A" * 64
    bytes_new = b"B" * 64
    donor_path.write_bytes(bytes_old)
    old_copy_path.write_bytes(bytes_old)
    new_copy_path.write_bytes(bytes_new)

    base_kps = np.array(
        [
            [100.0, 100.0],
            [200.0, 100.0],
            [150.0, 150.0],
            [115.0, 200.0],
            [185.0, 200.0],
        ],
        dtype=np.float32,
    )
    shifted_kps = base_kps + np.array([[25.0, -15.0]], dtype=np.float32)
    close_kps = base_kps + np.array([[0.5, -0.5]], dtype=np.float32)

    kv_donor = {"l0": {"k": torch.ones((1, 2)), "v": torch.ones((1, 2))}}
    donor = SimpleNamespace(
        face_id="d1",
        media_path=str(donor_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={"kps_5": base_kps.copy()},
    )
    # Record extraction-time digest before overwriting donor_path on disk
    wc._publish_input_face_kv(
        donor,
        kv_donor,
        extracted_size=len(bytes_old),
        extracted_sha256=face_sets.file_sha256(donor_path),
    )
    # Overwrite donor file in place with DIFFERENT bytes of the EXACT SAME size
    donor_path.write_bytes(bytes_new)

    card_new_bytes = SimpleNamespace(
        face_id="c_new",
        media_path=str(new_copy_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={"kps_5": base_kps.copy()},
    )
    card_old_shifted = SimpleNamespace(
        face_id="c_shift",
        media_path=str(old_copy_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={"kps_5": shifted_kps},
    )
    card_old_close = SimpleNamespace(
        face_id="c_close",
        media_path=str(old_copy_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={"kps_5": close_kps},
    )
    mw = SimpleNamespace(
        input_faces={
            "d1": donor,
            "c_new": card_new_bytes,
            "c_shift": card_old_shifted,
            "c_close": card_old_close,
        }
    )

    reused = wc.reuse_cached_kv_for_input_faces(
        mw, [card_new_bytes, card_old_shifted, card_old_close]
    )
    assert reused == 1
    assert card_new_bytes.kv_map is None
    assert card_old_shifted.kv_map is None
    assert card_old_close.kv_map is kv_donor
    assert card_old_close.kv_alignment == KV_ALIGNMENT_VERSION


def test_calculate_assigned_input_embedding_gui_reuses_donor_off_thread(
    tmp_path, monkeypatch
):
    """On the Qt GUI thread, calculate_assigned_input_embedding with cached donors must
    run KV reuse off-thread and never invoke file_sha256 or reuse on the GUI thread."""
    import threading
    from types import SimpleNamespace
    from typing import Any, cast
    import numpy as np
    import torch
    from PySide6 import QtCore, QtWidgets
    from app.helpers import face_sets
    from app.processors.face_denoiser import KV_ALIGNMENT_VERSION
    from app.ui.widgets import widget_components as wc

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    gui_tid = threading.get_ident()

    donor_path = tmp_path / "donor.png"
    target_path = tmp_path / "copy.png"
    donor_path.write_bytes(b"same-image-bytes-1234")
    target_path.write_bytes(b"same-image-bytes-1234")

    donor_kv = {"l0": {"k": torch.full((1, 2), 6.0), "v": torch.full((1, 2), 8.0)}}
    donor_btn = SimpleNamespace(
        face_id="donor",
        media_path=str(donor_path),
        kv_map=donor_kv,
        kv_alignment=KV_ALIGNMENT_VERSION,
        embedding_store={"Inswapper128ArcFace": np.ones(4, dtype=np.float32)},
    )
    target_btn = SimpleNamespace(
        face_id="copy",
        media_path=str(target_path),
        kv_map=None,
        kv_alignment=None,
        embedding_store={"Inswapper128ArcFace": np.ones(4, dtype=np.float32)},
    )

    reuse_tids: list[int] = []
    sha_tids: list[int] = []
    extract_calls = 0
    publish_done = threading.Event()
    orig_reuse = wc.reuse_cached_kv_for_input_faces
    orig_sha = face_sets.file_sha256

    def _spy_reuse(*a, **kw):
        reuse_tids.append(threading.get_ident())
        return orig_reuse(*a, **kw)

    def _spy_sha(*a, **kw):
        sha_tids.append(threading.get_ident())
        return orig_sha(*a, **kw)

    def _fail_extract(*_a, **_kw):
        nonlocal extract_calls
        extract_calls += 1
        raise AssertionError("get_kv_map_for_face should not run when donor matches")

    monkeypatch.setattr(wc, "reuse_cached_kv_for_input_faces", _spy_reuse)
    monkeypatch.setattr(face_sets, "file_sha256", _spy_sha)
    monkeypatch.setattr(
        wc.common_widget_actions,
        "refresh_frame",
        lambda _mw: publish_done.set(),
    )

    mw = SimpleNamespace(
        control={
            "EmbMergeMethodSelection": "Mean",
            "DenoiserUNetEnableBeforeRestorersToggle": True,
            "AverageKVToggle": False,
        },
        input_faces={"donor": donor_btn, "copy": target_btn},
        merged_embeddings={},
        embedding_tab_states=[],
        selected_target_face_id="tf1",
        current_kv_tensors_map=None,
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            denoiser_kv_extraction_lock=threading.Lock(),
            get_kv_map_for_face=_fail_extract,
            unload_denoiser_kv_extractor=lambda: None,
        ),
        video_processor=SimpleNamespace(ui_state_is_dirty=False),
    )

    tf = wc.TargetFaceCardButton.__new__(wc.TargetFaceCardButton)
    tf.face_id = "tf1"
    tf.main_window = cast(Any, mw)
    tf.assigned_input_faces = {"copy": target_btn.embedding_store}
    tf.assigned_merged_embeddings = {}
    tf.assigned_input_embedding = {}
    tf.assigned_kv_map = None
    tf._assigned_kv_average_mode = None
    tf.kv_data_color_transferred = False

    tf.calculate_assigned_input_embedding()
    deadline = QtCore.QElapsedTimer()
    deadline.start()
    while not publish_done.is_set() and deadline.elapsed() < 5000:
        _app.processEvents()
        threading.Event().wait(0.01)

    assert publish_done.is_set()
    assert extract_calls == 0
    assert len(reuse_tids) == 1 and reuse_tids[0] != gui_tid
    assert len(sha_tids) >= 1 and all(tid != gui_tid for tid in sha_tids)
    assert target_btn.kv_map is donor_kv
    assert tf.assigned_kv_map is not None
