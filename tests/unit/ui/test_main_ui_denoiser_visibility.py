from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.ui.main_ui import (
    DENOISER_MODE_FULL_RESTORE,
    DENOISER_MODE_FULL_RESTORE_DPM2M,
    DENOISER_MODE_SINGLE_STEP,
    DENOISER_PASS_TOGGLES,
    MainWindow,
)


def _make_parameter_widget():
    widget = MagicMock()
    widget.row_widget = MagicMock()
    widget.label_widget = MagicMock()
    widget.reset_default_button = MagicMock()
    widget.line_edit = MagicMock()
    return widget


def test_single_step_denoiser_mode_collapses_ddim_row_wrappers():
    single_step_widget = _make_parameter_widget()
    ddim_steps_widget = _make_parameter_widget()
    start_t_widget = _make_parameter_widget()
    schedule_widget = _make_parameter_widget()
    cfg_scale_widget = _make_parameter_widget()
    main_window = SimpleNamespace(
        parameter_widgets={
            "DenoiserSingleStepTimestepSliderBefore": single_step_widget,
            "DenoiserDDIMStepsSliderBefore": ddim_steps_widget,
            "DenoiserFullRestoreStartTimestepSliderBefore": start_t_widget,
            "DenoiserScheduleSelectionBefore": schedule_widget,
            "DenoiserCFGScaleDecimalSliderBefore": cfg_scale_widget,
        }
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, "Before", DENOISER_MODE_SINGLE_STEP
    )

    single_step_widget.row_widget.setVisible.assert_called_once_with(True)
    ddim_steps_widget.row_widget.setVisible.assert_called_once_with(False)
    start_t_widget.row_widget.setVisible.assert_called_once_with(False)
    schedule_widget.row_widget.setVisible.assert_called_once_with(False)
    cfg_scale_widget.row_widget.setVisible.assert_called_once_with(False)


def test_full_restore_denoiser_mode_collapses_single_step_row_wrapper():
    single_step_widget = _make_parameter_widget()
    ddim_steps_widget = _make_parameter_widget()
    start_t_widget = _make_parameter_widget()
    schedule_widget = _make_parameter_widget()
    cfg_scale_widget = _make_parameter_widget()
    main_window = SimpleNamespace(
        parameter_widgets={
            "DenoiserSingleStepTimestepSliderAfter": single_step_widget,
            "DenoiserDDIMStepsSliderAfter": ddim_steps_widget,
            "DenoiserFullRestoreStartTimestepSliderAfter": start_t_widget,
            "DenoiserScheduleSelectionAfter": schedule_widget,
            "DenoiserCFGScaleDecimalSliderAfter": cfg_scale_widget,
        }
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, "After", DENOISER_MODE_FULL_RESTORE
    )

    single_step_widget.row_widget.setVisible.assert_called_once_with(False)
    ddim_steps_widget.row_widget.setVisible.assert_called_once_with(True)
    start_t_widget.row_widget.setVisible.assert_called_once_with(True)
    schedule_widget.row_widget.setVisible.assert_called_once_with(True)
    cfg_scale_widget.row_widget.setVisible.assert_called_once_with(True)


def test_full_restore_dpm2m_mode_shows_steps_and_cfg_and_hides_single_step():
    single_step_widget = _make_parameter_widget()
    ddim_steps_widget = _make_parameter_widget()
    start_t_widget = _make_parameter_widget()
    schedule_widget = _make_parameter_widget()
    cfg_scale_widget = _make_parameter_widget()
    main_window = SimpleNamespace(
        parameter_widgets={
            "DenoiserSingleStepTimestepSliderAfterFirst": single_step_widget,
            "DenoiserDDIMStepsSliderAfterFirst": ddim_steps_widget,
            "DenoiserFullRestoreStartTimestepSliderAfterFirst": start_t_widget,
            "DenoiserScheduleSelectionAfterFirst": schedule_widget,
            "DenoiserCFGScaleDecimalSliderAfterFirst": cfg_scale_widget,
        }
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, "AfterFirst", DENOISER_MODE_FULL_RESTORE_DPM2M
    )

    single_step_widget.row_widget.setVisible.assert_called_once_with(False)
    ddim_steps_widget.row_widget.setVisible.assert_called_once_with(True)
    start_t_widget.row_widget.setVisible.assert_called_once_with(True)
    schedule_widget.row_widget.setVisible.assert_called_once_with(True)
    cfg_scale_widget.row_widget.setVisible.assert_called_once_with(True)


@pytest.mark.parametrize("pass_suffix", ["Before", "AfterFirst", "After"])
@pytest.mark.parametrize(
    "mode", [DENOISER_MODE_SINGLE_STEP, DENOISER_MODE_FULL_RESTORE_DPM2M]
)
def test_settings_stay_hidden_while_the_pass_is_off(pass_suffix, mode):
    toggle = MagicMock()
    toggle.isChecked.return_value = False
    rows = {
        f"{name}{pass_suffix}": _make_parameter_widget()
        for name in (
            "DenoiserSingleStepTimestepSlider",
            "DenoiserDDIMStepsSlider",
            "DenoiserFullRestoreStartTimestepSlider",
            "DenoiserScheduleSelection",
            "DenoiserCFGScaleDecimalSlider",
        )
    }
    main_window = SimpleNamespace(
        parameter_widgets={DENOISER_PASS_TOGGLES[pass_suffix]: toggle, **rows}
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, pass_suffix, mode
    )

    for row in rows.values():
        row.row_widget.setVisible.assert_called_once_with(False)
