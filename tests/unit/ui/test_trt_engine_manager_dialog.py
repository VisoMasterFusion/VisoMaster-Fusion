"""Qt UI unit tests for the Models menu, clean-workspace TensorRT popup, and Engine Manager."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from app.helpers.trt_precision_preferences import (
    PRECISION_BF16,
    PRECISION_FP16,
    PRECISION_FP32,
    TrtPrecisionPreferences,
)
from app.processors.trt_engine_builder import ModelBuildResult
from app.processors.trt_model_catalog import get_default_selected_models
from app.ui.widgets.trt_engine_manager_dialog import (
    COL_LATENCY,
    COL_MODEL,
    COL_OPT_LEVEL,
    COL_PRECISION,
    COL_QUALITY,
    COL_RECOMMENDATION,
    COL_SPEEDUP,
    COL_STATUS,
    TrtEngineManagerDialog,
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_stub_main_window(tmp_path, *, provider_name: str = "TensorRT"):
    prefs = TrtPrecisionPreferences(str(tmp_path / "trt_precision_preferences.json"))

    def _fake_cache_status(model_name: str):
        pref = prefs.get_model_precision(model_name)
        bf16_ready = model_name == "GFPGANv1.4"
        fp16_ready = model_name == "AlphaFace"
        return {
            "onnx_available": model_name != "SimSwap512",
            "preferred_precision": pref,
            "fp16_whitelisted": prefs.is_model_fp16_whitelisted(model_name),
            "bf16_whitelisted": prefs.is_model_bf16_whitelisted(model_name),
            "strict_fp32": (
                not prefs.is_model_fp16_whitelisted(model_name)
                and not prefs.is_model_bf16_whitelisted(model_name)
            ),
            "fp16_engine_ready": fp16_ready,
            "bf16_engine_ready": bf16_ready,
            "fp32_engine_ready": False,
            "preferred_engine_ready": (
                (fp16_ready and pref == PRECISION_FP16)
                or (bf16_ready and pref == PRECISION_BF16)
            ),
            "fp16_cache_location": "engine-fp16" if fp16_ready else None,
            "bf16_cache_location": "engine-bf16" if bf16_ready else None,
            "fp32_cache_location": None,
        }

    mp = SimpleNamespace(
        gpu_id=0,
        provider_name=provider_name,
        precision_preferences=prefs,
        get_model_engine_cache_status=_fake_cache_status,
        get_model_opt_level=prefs.get_model_opt_level,
        get_probe_max_retries=prefs.get_probe_max_retries,
        get_base_tensorrt_cache_dir=lambda: str(tmp_path / "tensorrt-engines"),
        unload_models_with_changed_precision=MagicMock(return_value=[]),
        delete_model_engine_cache=MagicMock(return_value=True),
        _build_time_store=SimpleNamespace(expected_seconds=lambda _n: None),
        _build_cancel_event=SimpleNamespace(clear=lambda: None, set=lambda: None),
    )

    mw = SimpleNamespace(
        models_processor=mp,
        function_worker=SimpleNamespace(),
        video_processor=SimpleNamespace(processing=False),
        control={"ProvidersPrioritySelection": provider_name},
        parameter_widgets={},
    )
    return mw, prefs


def test_models_menu_is_inserted_right_before_help(qapp):
    from app.ui.widgets.actions import layout_actions

    win = QtWidgets.QMainWindow()
    win.topMenuBar = QtWidgets.QMenuBar(win)
    win.setMenuBar(win.topMenuBar)
    win.menuFile = QtWidgets.QMenu("File", win.topMenuBar)
    win.menuEdit = QtWidgets.QMenu("Edit", win.topMenuBar)
    win.menuView = QtWidgets.QMenu("View", win.topMenuBar)
    win.menuHelp = QtWidgets.QMenu("Help", win.topMenuBar)
    win.topMenuBar.addAction(win.menuFile.menuAction())
    win.topMenuBar.addAction(win.menuEdit.menuAction())
    win.topMenuBar.addAction(win.menuView.menuAction())
    win.topMenuBar.addAction(win.menuHelp.menuAction())

    # Provide all action attributes that set_up_menu_actions connects.
    for action_name in (
        "actionLoad_SavedWorkspace",
        "actionReset_to_LastWorkspace",
        "actionSave_LastWorkspace",
        "actionSave_CurrentWorkspace",
        "actionQuit_WithoutSaving",
        "actionQuit",
        "actionOpen_Videos_Folder",
        "actionOpen_Video_Files",
        "actionLoad_Source_Image_Files",
        "actionLoad_Source_Images_Folder",
        "actionOpen_Target_Media_Folder",
        "actionOpen_Input_Faces_Folder",
        "actionOpen_Output_Folder",
        "actionLoad_Embeddings",
        "actionSave_Embeddings",
        "actionSave_Embeddings_As",
        "actionView_Fullscreen_F11",
        "actionView_Help_Shortcuts",
        "actionView_Help_Presets",
    ):
        act = QtGui.QAction(action_name, win)
        setattr(win, action_name, act)
        if action_name.startswith("actionView_Help_"):
            win.menuHelp.addAction(act)

    win.last_workspace_path = "last_workspace.json"
    win.open_trt_engine_manager_dialog = MagicMock()
    win.open_trt_engines_folder = MagicMock()

    layout_actions.set_up_menu_actions(cast(Any, win))

    menu_titles = [act.text() for act in win.topMenuBar.actions()]
    assert menu_titles == ["File", "Edit", "View", "Models", "Help"]
    assert hasattr(win, "actionModels_TrtEngineManager")
    win.actionModels_TrtEngineManager.trigger()
    win.open_trt_engine_manager_dialog.assert_called_once_with(initial_setup=False)
    win.close()


def test_dialog_clean_startup_cross_gpu_precision_controls_and_dependency_autocheck(
    qapp, tmp_path, monkeypatch
):
    # Explicitly test Ampere+ GPU where BF16 is supported.
    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    mw, prefs = _make_stub_main_window(tmp_path, provider_name="TensorRT")
    dlg = TrtEngineManagerDialog(cast(Any, mw), initial_setup=True)

    # 1. Dialog starts completely clean with 0 models pre-checked; Core 3 button still works.
    assert dlg.get_selected_models() == []
    dlg.select_default_models()
    assert dlg.get_selected_models() == get_default_selected_models()
    dlg._model_items["RetinaFace"].setCheckState(
        COL_MODEL, QtCore.Qt.CheckState.Unchecked
    )
    assert "RetinaFace" not in dlg.get_selected_models()

    # 2. Checking a model with dependencies auto-checks its dependencies (still unlocked).
    dlg.clear_all_selections()
    dlg._model_items["FaceLandmarkHRFFA"].setCheckState(
        COL_MODEL, QtCore.Qt.CheckState.Checked
    )
    assert "DEIMv2Wholebody49Head" in dlg.get_selected_models()

    # 3. Cross-GPU precision whitelist enforcement:
    # - Strict-FP32 models are locked even on sm_80+ GPUs.
    for locked_name in ("GPENBFR512", "GPENBFR1024", "XSeg", "FaceLandmarkTUFA98"):
        assert locked_name not in dlg._precision_combos
        assert dlg._model_items[locked_name].text(COL_PRECISION) == "FP32 (Locked)"

    # - BF16-recommended models (FP16 unsafe, BF16 clean & faster) default to BF16 and omit FP16.
    assert "GFPGANv1.4" in dlg._precision_combos
    gfp_combo = dlg._precision_combos["GFPGANv1.4"]
    gfp_precisions = [gfp_combo.itemData(i) for i in range(gfp_combo.count())]
    assert PRECISION_FP16 not in gfp_precisions
    assert gfp_precisions == [PRECISION_BF16, PRECISION_FP32]
    assert gfp_combo.currentData() == PRECISION_BF16

    # - Dual-whitelisted models default to FP16 and offer FP16, BF16, FP32.
    assert "AlphaFace" in dlg._precision_combos
    combo = dlg._precision_combos["AlphaFace"]
    assert combo.currentData() == PRECISION_FP16
    assert [combo.itemData(i) for i in range(combo.count())] == [
        PRECISION_FP16,
        PRECISION_BF16,
        PRECISION_FP32,
    ]
    combo.setCurrentIndex(combo.findData(PRECISION_FP32))

    # - Mild-drift FP16 models (CodeFormer) default to FP32 while allowing optional FP16.
    cf_combo = dlg._precision_combos["CodeFormer"]
    assert cf_combo.currentData() == PRECISION_FP32
    assert [cf_combo.itemData(i) for i in range(cf_combo.count())] == [
        PRECISION_FP16,
        PRECISION_FP32,
    ]
    assert "FP32 Exact" in dlg._model_items["CodeFormer"].text(COL_QUALITY)
    cf_combo.setCurrentIndex(cf_combo.findData(PRECISION_FP16))
    assert "Minor Drift" in dlg._model_items["CodeFormer"].text(COL_QUALITY)
    assert "dB" not in dlg._model_items["CodeFormer"].text(COL_QUALITY)
    assert "%" in dlg._model_items["CodeFormer"].text(COL_SPEEDUP)

    # - Presets: Safe BF16 sets BF16-whitelisted models to BF16 and non-BF16 to FP32;
    #   Default (Best Safe) restores AlphaFace -> FP16, GFPGANv1.4 -> BF16, CodeFormer -> FP32.
    dlg.apply_all_bf16_precisions()
    assert dlg._precision_combos["GFPGANv1.4"].currentData() == PRECISION_BF16
    assert dlg._precision_combos["AlphaFace"].currentData() == PRECISION_BF16
    assert dlg._precision_combos["CodeFormer"].currentData() == PRECISION_FP32
    dlg.apply_default_fp16_precisions()
    assert dlg._precision_combos["AlphaFace"].currentData() == PRECISION_FP16
    assert dlg._precision_combos["GFPGANv1.4"].currentData() == PRECISION_BF16
    assert dlg._precision_combos["CodeFormer"].currentData() == PRECISION_FP32

    # Switch AlphaFace to FP32 and verify persistence alongside Opt Level & Retries.
    combo.setCurrentIndex(combo.findData(PRECISION_FP32))
    gfp_opt = dlg._opt_level_combos["GFPGANv1.4"]
    assert gfp_opt.currentData() == 5
    gfp_opt.setCurrentIndex(gfp_opt.findData(1))
    dlg.retries_spinbox.setValue(5)

    changed = dlg.save_precision_preferences(show_feedback=False)
    assert "AlphaFace" in changed
    assert prefs.get_model_precision("AlphaFace") == PRECISION_FP32
    assert prefs.get_model_opt_level("GFPGANv1.4") == 1
    assert prefs.get_probe_max_retries() == 5
    mw.models_processor.unload_models_with_changed_precision.assert_called_once()

    # Selecting GFPGANv1.4 enables Delete BF16 Cache (because stub reports bf16_ready=True).
    dlg.model_tree.setCurrentItem(dlg._model_items["GFPGANv1.4"])
    assert dlg.btn_delete_bf16_cache.isEnabled() is True
    assert dlg.btn_delete_fp16_cache.isEnabled() is False

    dlg.close()


def test_dialog_locks_bf16_only_models_to_fp32_when_bf16_not_supported(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: False,
    )
    mw, _ = _make_stub_main_window(tmp_path, provider_name="TensorRT")
    dlg = TrtEngineManagerDialog(cast(Any, mw))

    assert "GFPGANv1.4" not in dlg._precision_combos
    assert dlg._model_items["GFPGANv1.4"].text(COL_PRECISION) == "FP32 (Locked)"
    assert dlg.btn_precision_all_bf16.isEnabled() is False
    alpha_combo = dlg._precision_combos["AlphaFace"]
    assert [alpha_combo.itemData(i) for i in range(alpha_combo.count())] == [
        PRECISION_FP16,
        PRECISION_FP32,
    ]
    dlg.close()


def test_dialog_fixes_every_precision_with_the_rtx_provider(qapp, tmp_path):
    """Precisions cannot be changed or saved there, and come back with TensorRT."""
    mw, prefs = _make_stub_main_window(tmp_path, provider_name="TensorRT-RTX")
    prefs.set_precisions_batch({"Occluder": PRECISION_FP32})
    before = (tmp_path / "trt_precision_preferences.json").read_text()

    dialog = TrtEngineManagerDialog(cast(Any, mw))
    try:
        assert dialog._precision_combos == {}
        texts = {
            name: item.text(COL_PRECISION) for name, item in dialog._model_items.items()
        }
        assert all(text.endswith("(Locked)") for text in texts.values())
        assert texts["Occluder"] == "FP16 (Locked)"
        assert texts["GPENBFR512"] == "FP16 (Locked)"
        assert texts["XSeg"] == "FP32 (Locked)"
        # The TensorRT audit says nothing about a model that runs on RTX.
        swapper = dialog._model_items["Inswapper128"]
        assert swapper.text(COL_QUALITY) == "-"
        assert swapper.text(COL_RECOMMENDATION) == "Runs on RTX in FP16, fixed"
        assert dialog._model_items["RetinaFace"].text(COL_QUALITY) != "-"
        for button in (
            dialog.btn_precision_default,
            dialog.btn_precision_all_bf16,
            dialog.btn_precision_all_fp32,
            dialog.btn_reset_opt_levels,
            dialog.btn_save_preferences,
            dialog.btn_build_selected,
        ):
            assert not button.isEnabled()
        dialog._set_busy_ui_state(False)
        assert not dialog.btn_save_preferences.isEnabled()
        assert dialog.save_precision_preferences() == []
        assert (tmp_path / "trt_precision_preferences.json").read_text() == before

        def _switch(_main_window, provider):
            mw.models_processor.provider_name = provider

        with patch(
            "app.ui.widgets.actions.control_actions.change_execution_provider", _switch
        ):
            dialog._on_switch_to_tensorrt_clicked()
        combo = dialog._precision_combos["Occluder"]
        assert combo.currentData() == PRECISION_FP32
        assert dialog._model_items["Inswapper128"].text(COL_QUALITY) != "-"
        assert dialog.btn_save_preferences.isEnabled()
        assert dialog.btn_build_selected.isEnabled()
    finally:
        dialog.deleteLater()


def test_dialog_filters_and_details_follow_the_rtx_cache(qapp, tmp_path, monkeypatch):
    from app.processors.utils import trt_rtx

    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path / "rtx"))
    cache = tmp_path / "rtx" / "XSeg"
    cache.mkdir(parents=True)
    (cache / f"{trt_rtx.EP_NAME}_1_0_0").touch()
    mw, _prefs = _make_stub_main_window(tmp_path, provider_name="TensorRT-RTX")
    status = mw.models_processor.get_model_engine_cache_status

    def _with_classic_engine(model_name):  # must not count for a model on RTX
        ready = {"fp16_engine_ready": True} if model_name == "MODNet" else {}
        return status(model_name) | ready

    mw.models_processor.get_model_engine_cache_status = _with_classic_engine
    mw.models_processor.delete_rtx_caches = MagicMock(return_value=(3, 1))

    dialog = TrtEngineManagerDialog(cast(Any, mw))
    try:
        items = dialog._model_items
        dialog.select_missing_models()
        missing = set(dialog.get_selected_models())
        assert {"MODNet", "RetinaFace"} <= missing
        assert missing.isdisjoint({"XSeg", "AlphaFace"})

        dialog.only_unbuilt_checkbox.setChecked(True)
        assert items["XSeg"].isHidden() and items["AlphaFace"].isHidden()
        assert not items["MODNet"].isHidden()
        dialog.only_unbuilt_checkbox.setChecked(False)

        # Inswapper128 is strict FP32 on TensorRT, and runs in FP16 on RTX.
        dialog.only_fp16_checkbox.setChecked(True)
        assert not items["Inswapper128"].isHidden()
        assert items["XSeg"].isHidden()
        dialog.only_fp16_checkbox.setChecked(False)

        dialog._select_model_row("XSeg")
        details = dialog.details_text_label.text()
        assert "Runs on RTX in FP32, fixed" in details and "Ready" in details
        assert "Baseline" not in details
        dialog._select_model_row("MODNet")
        assert "Built on first use" in dialog.details_text_label.text()
        dialog._select_model_row("RetinaFace")
        assert "Baseline" in dialog.details_text_label.text()

        # Clearing asks first, and tells what is still in use.
        clear = mw.models_processor.delete_rtx_caches
        assert not dialog.btn_clear_rtx_cache.isHidden()
        mw.video_processor = SimpleNamespace(processing=True, stop_processing=MagicMock())
        buttons = QtWidgets.QMessageBox.StandardButton
        with patch.object(QtWidgets.QMessageBox, "question", return_value=buttons.No):
            dialog.btn_clear_rtx_cache.click()
        clear.assert_not_called()
        mw.video_processor.stop_processing.assert_not_called()
        with patch.object(QtWidgets.QMessageBox, "question", return_value=buttons.Yes):
            dialog.btn_clear_rtx_cache.click()
            assert "1 file(s) still in use" in dialog.info_status_label.text()
            clear.return_value = None
            dialog.btn_clear_rtx_cache.click()
            assert "being loaded" in dialog.info_status_label.text()
        mw.video_processor.stop_processing.assert_called()

        # Back to TensorRT: no row is selected, so the panel is empty.
        with patch(
            "app.ui.widgets.actions.control_actions.change_execution_provider",
            lambda _mw, name: setattr(mw.models_processor, "provider_name", name),
        ):
            dialog._on_switch_to_tensorrt_clicked()
        assert "Click any model row" in dialog.details_text_label.text()
    finally:
        dialog.deleteLater()


def test_rtx_buttons_are_hidden_without_rtx(qapp, tmp_path, monkeypatch):
    from app.processors.utils import trt_rtx

    monkeypatch.setattr(trt_rtx, "CACHE_ROOT", str(tmp_path / "rtx"))
    mw, _prefs = _make_stub_main_window(tmp_path)
    dialog = TrtEngineManagerDialog(cast(Any, mw))
    try:
        assert dialog.btn_clear_rtx_cache.isHidden()
        (tmp_path / "rtx").mkdir()  # left from an earlier use of the provider
        dialog._refresh_provider_banner()
        assert not dialog.btn_clear_rtx_cache.isHidden()
        assert not dialog.btn_open_rtx_folder.isHidden()
    finally:
        dialog.deleteLater()


def test_dialog_shows_failure_diagnosis_and_retry_failed_selects_only_failed(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    mw, _ = _make_stub_main_window(tmp_path, provider_name="TensorRT")
    dlg = TrtEngineManagerDialog(cast(Any, mw))
    assert dlg.btn_retry_failed.isVisible() is False

    failed_res = ModelBuildResult(
        model_name="GFPGANv1.4",
        precision=PRECISION_FP32,
        status="failed",
        elapsed_seconds=12.5,
        used_lazy_warmup=False,
        message="Failed: 0xC0000005 Access Violation",
        opt_level=5,
        failure_diagnosis="GFPGANv1.4 failed with 0xC0000005 — lower Opt Level to 1 or 0.",
    )
    built_res = ModelBuildResult(
        model_name="AlphaFace",
        precision=PRECISION_FP16,
        status="built",
        elapsed_seconds=8.0,
        used_lazy_warmup=False,
        message="Built FP16 engine (opt_level=5).",
        opt_level=5,
    )

    dlg._on_build_model_finished(1, 2, built_res)
    dlg._on_build_model_finished(2, 2, failed_res)

    assert dlg._model_items["GFPGANv1.4"].text(COL_STATUS) == "Failed — see details"
    assert "0xC0000005" in dlg._model_items["GFPGANv1.4"].toolTip(COL_STATUS)

    with patch.object(QtWidgets.QMessageBox, "information"):
        dlg._on_build_completed([built_res, failed_res])

    assert dlg.btn_retry_failed.isHidden() is False
    assert dlg.btn_retry_failed.isEnabled() is True

    dlg._on_retry_failed_clicked()
    assert dlg.get_selected_models() == ["GFPGANv1.4"]
    assert "0xC0000005" in dlg.details_text_label.text()

    dlg.close()


def test_dialog_disables_build_when_cuda_active_and_prompts_download_for_missing_onnx(
    qapp, tmp_path
):
    mw_cuda, _ = _make_stub_main_window(tmp_path, provider_name="CUDA")
    dlg_cuda = TrtEngineManagerDialog(cast(Any, mw_cuda))
    assert dlg_cuda.provider_banner.isHidden() is False
    assert dlg_cuda.btn_build_selected.isEnabled() is False
    dlg_cuda.close()

    # Under TensorRT, selecting a model with missing ONNX must prompt the user to download.
    mw_trt, _ = _make_stub_main_window(tmp_path, provider_name="TensorRT")
    dlg_trt = TrtEngineManagerDialog(cast(Any, mw_trt))
    dlg_trt.set_selected_models({"SimSwap512"})

    fake_missing = [
        {
            "model_name": "SimSwap512",
            "local_path": str(tmp_path / "simswap_512_unoff.onnx"),
            "hash": "abc",
            "url": "https://example.invalid/simswap.onnx",
        }
    ]
    with (
        patch(
            "app.ui.widgets.trt_engine_manager_dialog.get_missing_download_entries",
            return_value=fake_missing,
        ),
        patch.object(QtWidgets.QMessageBox, "exec", return_value=0) as mock_box_exec,
        patch.object(dlg_trt, "_start_engine_build") as mock_start_build,
    ):
        dlg_trt._on_build_selected_clicked()

    mock_box_exec.assert_called_once()
    mock_start_build.assert_not_called()
    dlg_trt.close()


def test_initial_workspace_setup_prompts_only_for_tensorrt(qapp):
    from app.ui.main_ui import MainWindow

    fake_mw = MagicMock(spec=MainWindow)
    fake_mw.open_trt_engine_manager_dialog = MagicMock()

    # Non-TensorRT providers must NOT show the TensorRT setup prompt.
    with patch.object(QtWidgets.QMessageBox, "exec") as mock_exec:
        MainWindow._prompt_initial_trt_engine_setup(fake_mw, "CUDA")
        MainWindow._prompt_initial_trt_engine_setup(fake_mw, "CPU")
        mock_exec.assert_not_called()

    # Selecting TensorRT must show the prompt and open the Engine Manager when accepted.
    with patch("app.ui.main_ui.QtWidgets.QMessageBox") as mock_box_cls:
        fake_box = MagicMock()
        open_btn = object()
        fake_box.addButton.side_effect = [open_btn, object()]
        fake_box.clickedButton.return_value = open_btn
        mock_box_cls.return_value = fake_box
        mock_box_cls.Icon = QtWidgets.QMessageBox.Icon
        mock_box_cls.ButtonRole = QtWidgets.QMessageBox.ButtonRole

        MainWindow._prompt_initial_trt_engine_setup(fake_mw, "TensorRT")

    fake_box.exec.assert_called_once()
    fake_mw.open_trt_engine_manager_dialog.assert_called_once_with(initial_setup=True)


def test_embedded_combos_fit_strictly_within_columns_under_app_stylesheet(
    qapp, tmp_path, monkeypatch
):
    from pathlib import Path
    import qdarktheme

    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    prev_qss = qapp.styleSheet()
    try:
        styles_path = (
            Path(__file__).resolve().parents[3]
            / "app"
            / "ui"
            / "styles"
            / "true_dark_styles.qss"
        )
        combined_qss = (
            qdarktheme.load_stylesheet(
                theme="dark", custom_colors={"primary": "#4090a3"}
            )
            + "\n"
            + styles_path.read_text(encoding="utf-8")
        )
        qapp.setStyleSheet(combined_qss)

        mw, _ = _make_stub_main_window(tmp_path, provider_name="TensorRT")
        dlg = TrtEngineManagerDialog(cast(Any, mw))
        dlg.show()
        qapp.processEvents()

        prec_combo = dlg._precision_combos["RetinaFace"]
        opt_combo = dlg._opt_level_combos["RetinaFace"]
        prec_col_x = dlg.model_tree.columnViewportPosition(COL_PRECISION)
        opt_col_x = dlg.model_tree.columnViewportPosition(COL_OPT_LEVEL)
        status_col_x = dlg.model_tree.columnViewportPosition(COL_STATUS)

        assert prec_combo.geometry().left() >= prec_col_x
        assert prec_combo.geometry().right() < opt_col_x
        assert opt_combo.geometry().left() >= opt_col_x
        assert opt_combo.geometry().right() < status_col_x

        dlg.close()
    finally:
        qapp.setStyleSheet(prev_qss)


def test_embedded_combos_ignore_wheel_and_tree_prevents_accidental_selection(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    mw, _ = _make_stub_main_window(tmp_path, provider_name="TensorRT")
    dlg = TrtEngineManagerDialog(cast(Any, mw))
    dlg.show()
    qapp.processEvents()

    # 1. Dialog opens with no row auto-selected.
    assert dlg.model_tree.selectedItems() == []
    assert dlg.model_tree.currentItem() is None

    # 2. Wheel scrolling over an embedded Opt Level combo must be ignored (value unchanged).
    opt_combo = dlg._opt_level_combos["RetinaFace"]
    assert opt_combo.currentData() == 5
    wheel_event = QtGui.QWheelEvent(
        QtCore.QPointF(10, 10),
        QtCore.QPointF(10, 10),
        QtCore.QPoint(0, 0),
        QtCore.QPoint(0, -120),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QtWidgets.QApplication.sendEvent(opt_combo, wheel_event)
    assert wheel_event.isAccepted() is False
    assert opt_combo.currentData() == 5

    # 3. Focus returning from a popup or window activation must not auto-select row 0.
    for reason in (
        QtCore.Qt.FocusReason.PopupFocusReason,
        QtCore.Qt.FocusReason.ActiveWindowFocusReason,
    ):
        focus_evt = QtGui.QFocusEvent(QtCore.QEvent.Type.FocusIn, reason)
        QtWidgets.QApplication.sendEvent(dlg.model_tree, focus_evt)
        assert dlg.model_tree.currentItem() is None
        assert dlg.model_tree.selectedItems() == []

    # 4. No hover audit tooltips on model data columns (prevents popup details on hover).
    retina_item = dlg._model_items["RetinaFace"]
    scrfd_item = dlg._model_items["SCRFD2.5g"]
    for col in (
        COL_MODEL,
        COL_SPEEDUP,
        COL_LATENCY,
        COL_QUALITY,
        COL_RECOMMENDATION,
    ):
        assert retina_item.toolTip(col) == ""
        assert scrfd_item.toolTip(col) == ""

    # 5. Hovering or left-button dragging over another row never changes selection or details.
    dlg.model_tree.setCurrentItem(retina_item)
    assert dlg.model_tree.selectedItems() == [retina_item]
    retina_details = dlg.details_text_label.text()
    assert "RetinaFace" in retina_details

    scrfd_rect = dlg.model_tree.visualItemRect(scrfd_item)
    move_pos = QtCore.QPointF(scrfd_rect.left() + 40, scrfd_rect.center().y())
    hover_event = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseMove,
        move_pos,
        move_pos,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(dlg.model_tree.viewport(), hover_event)
    assert dlg.model_tree.selectedItems() == [retina_item]
    assert dlg.details_text_label.text() == retina_details

    drag_event = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseMove,
        move_pos,
        move_pos,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(dlg.model_tree.viewport(), drag_event)
    assert dlg.model_tree.selectedItems() == [retina_item]
    assert dlg.details_text_label.text() == retina_details

    # 6. Toggling checkboxes or preset selection keeps the selected model & details intact.
    scrfd_item.setCheckState(COL_MODEL, QtCore.Qt.CheckState.Checked)
    assert dlg.model_tree.selectedItems() == [retina_item]
    assert dlg.details_text_label.text() == retina_details

    # 7. Explicitly selecting a new model row rewrites the details panel.
    dlg.model_tree.setCurrentItem(scrfd_item)
    assert dlg.model_tree.selectedItems() == [scrfd_item]
    assert "SCRFD2.5g" in dlg.details_text_label.text()
    assert dlg.details_text_label.text() != retina_details

    dlg.close()


def test_dialog_displays_env_outdated_and_migration_banners_and_actions(
    qapp, tmp_path, monkeypatch
):
    from app.helpers.trt_engine_versioning import (
        ACTION_INCOMPATIBLE,
        ACTION_MIGRATE_AND_TAG,
        ACTION_TAG_IN_PLACE,
        COMPAT_OUTDATED,
        COMPAT_UNTAGGED,
        SOURCE_LEGACY_ROOT,
        SOURCE_PRECISION_UNTAGGED,
        CacheAuditSummary,
        EngineCompatibilityResult,
        MigrationCandidate,
        MigrationReport,
        OutdatedEngineEntry,
        TrtRuntimeEnv,
    )
    from app.ui.widgets.trt_engine_manager_dialog import TrtEngineMigrationDialog

    monkeypatch.setattr(
        "app.processors.utils.platform_support.supports_trt_bf16",
        lambda _gpu_id=0: True,
    )
    cur_env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    mw, prefs = _make_stub_main_window(tmp_path, provider_name="TensorRT")

    orig_status = mw.models_processor.get_model_engine_cache_status

    def _status_with_outdated(model_name: str):
        st = orig_status(model_name)
        if model_name == "RetinaFace":
            st["fp16_engine_ready"] = False
            st["fp16_cache_location"] = "engine-fp16"
            st["fp16_compat_status"] = COMPAT_OUTDATED
            st["fp16_compat_reason"] = "TRT 10.15.0.1 → 10.16.1.11"
            st["fp16_has_any_cache"] = True
        elif model_name == "FaceParser":
            st["fp16_engine_ready"] = False
            st["fp16_cache_location"] = "legacy"
            st["fp16_compat_status"] = COMPAT_UNTAGGED
            st["fp16_compat_reason"] = (
                "Untagged engine (TRT 10.16.1.11 & sm_120 verified; ORT version unrecorded)"
            )
            st["fp16_has_any_cache"] = True
        return st

    audit = CacheAuditSummary(
        current_env=cur_env,
        compatible_count=2,
        outdated_entries=[
            OutdatedEngineEntry(
                model_name="RetinaFace",
                precision="fp16",
                location="engine-fp16",
                ctx_path=str(tmp_path / "RetinaFace_ctx.onnx"),
                engine_dir=str(tmp_path / "engine-fp16"),
                engine_files=(
                    "RetinaFace_ort1.32.0_trt10.15.0.1_1_0_fp16_sm120.engine",
                ),
                profile_files=(),
                compatibility=EngineCompatibilityResult(
                    status=COMPAT_OUTDATED,
                    reason="TRT 10.15.0.1 → 10.16.1.11",
                    found_ort="1.32.0",
                    found_trt="10.15.0.1",
                    found_sm="sm120",
                    needs_timing_cache_clear=True,
                ),
            )
        ],
        legacy_entries=[
            MigrationCandidate(
                model_name="FaceParser",
                source_kind=SOURCE_LEGACY_ROOT,
                precision="fp16",
                source_ctx_path=str(tmp_path / "FaceParser_ctx.onnx"),
                source_engine_dir=str(tmp_path / "tensorrt-engines"),
                engine_files=("FaceParser_1_0_fp16_sm120.engine",),
                profile_files=(),
                target_precision_dir=str(tmp_path / "engine-fp16"),
                compatibility=EngineCompatibilityResult(
                    status=COMPAT_UNTAGGED,
                    reason="TRT 10.16.1.11 & sm_120 verified",
                    found_trt="10.16.1.11",
                    found_sm="sm120",
                    trt_verified_from_header=True,
                ),
                action=ACTION_MIGRATE_AND_TAG,
                reason="TRT 10.16.1.11 & sm_120 verified",
            ),
            MigrationCandidate(
                model_name="Inswapper128",
                source_kind=SOURCE_LEGACY_ROOT,
                precision="fp16",
                source_ctx_path=str(tmp_path / "Inswapper128_ctx.onnx"),
                source_engine_dir=str(tmp_path / "tensorrt-engines"),
                engine_files=("Inswapper128_1_0_fp16_sm120.engine",),
                profile_files=(),
                target_precision_dir=str(tmp_path / "engine-fp16"),
                compatibility=EngineCompatibilityResult(
                    status="disallowed_precision",
                    reason="Precision FP16 is disallowed for this model",
                ),
                action=ACTION_INCOMPATIBLE,
                reason="Precision FP16 is disallowed for this model",
            ),
        ],
        untagged_in_precision_entries=[
            MigrationCandidate(
                model_name="MODNet",
                source_kind=SOURCE_PRECISION_UNTAGGED,
                precision="fp16",
                source_ctx_path=str(tmp_path / "engine-fp16" / "MODNet_ctx.onnx"),
                source_engine_dir=str(tmp_path / "engine-fp16"),
                engine_files=("MODNet_1_0_fp16_sm120.engine",),
                profile_files=(),
                target_precision_dir=str(tmp_path / "engine-fp16"),
                compatibility=EngineCompatibilityResult(
                    status=COMPAT_UNTAGGED,
                    reason="TRT 10.16.1.11 & sm_120 verified",
                    found_trt="10.16.1.11",
                    found_sm="sm120",
                    trt_verified_from_header=True,
                ),
                action=ACTION_TAG_IN_PLACE,
                reason="TRT 10.16.1.11 & sm_120 verified",
            )
        ],
    )

    mw.models_processor.get_model_engine_cache_status = _status_with_outdated
    mw.models_processor.get_trt_runtime_env = lambda: cur_env
    mw.models_processor.scan_tensorrt_engine_cache = lambda: audit
    mw.models_processor.delete_outdated_engine_caches = MagicMock(
        return_value=(1, True)
    )
    mw.models_processor.migrate_legacy_and_untagged_engines = MagicMock(
        return_value=MigrationReport(
            migrated=["FaceParser (FP16)"],
            tagged_in_place=["MODNet (FP16)"],
            deleted=["Inswapper128 (FP16)"],
        )
    )

    dlg = TrtEngineManagerDialog(cast(Any, mw))

    # 1. Runtime env shown in header
    assert "ORT 1.32.0" in dlg.runtime_env_label.text()
    assert "TRT 10.16.1.11" in dlg.runtime_env_label.text()
    assert "sm_120" in dlg.runtime_env_label.text()

    # 2. Both banners are visible
    assert dlg.outdated_banner.isHidden() is False
    assert dlg.migration_banner.isHidden() is False

    # 3. Row status badges & tooltips reflect outdated & untagged states
    assert dlg._model_items["RetinaFace"].text(COL_STATUS) == "Outdated (TRT)"
    assert "10.15.0.1" in dlg._model_items["RetinaFace"].toolTip(COL_STATUS)
    assert "Untagged" in dlg._model_items["FaceParser"].text(COL_STATUS)

    # 4. Selecting RetinaFace enables Delete FP16 Cache even though it's outdated
    dlg.model_tree.setCurrentItem(dlg._model_items["RetinaFace"])
    assert dlg.btn_delete_fp16_cache.isEnabled() is True
    assert "Outdated" in dlg.details_text_label.text()

    # 5. Select Outdated selects RetinaFace
    dlg._on_select_outdated_clicked()
    assert dlg.get_selected_models() == ["RetinaFace"]

    # 6. Delete Outdated invokes models_processor.delete_outdated_engine_caches
    with patch.object(
        QtWidgets.QMessageBox,
        "question",
        return_value=QtWidgets.QMessageBox.StandardButton.Yes,
    ):
        dlg._on_delete_outdated_clicked()
    mw.models_processor.delete_outdated_engine_caches.assert_called_once()

    # 7. TrtEngineMigrationDialog renders all 3 candidates and handles migrate_and_tag
    mig_dlg = TrtEngineMigrationDialog(audit, parent=dlg)
    assert mig_dlg.migration_tree.topLevelItemCount() == 3
    assert mig_dlg.chk_delete_incompatible.isChecked() is True
    assert mig_dlg.btn_migrate_tag.isEnabled() is True
    mig_dlg._on_migrate_clicked()
    assert mig_dlg.selected_mode == "migrate_and_tag"
    assert mig_dlg.delete_incompatible is True
    mig_dlg.close()

    dlg.close()


def test_startup_trt_compatibility_prompt_and_order_before_faces_loader(qapp, tmp_path):
    import json
    from app.helpers.trt_engine_versioning import (
        COMPAT_OUTDATED,
        CacheAuditSummary,
        EngineCompatibilityResult,
        OutdatedEngineEntry,
        TrtRuntimeEnv,
    )
    from app.ui.main_ui import MainWindow
    from app.ui.widgets.actions import save_load_actions

    cur_env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    outdated_audit = CacheAuditSummary(
        current_env=cur_env,
        outdated_entries=[
            OutdatedEngineEntry(
                model_name="RetinaFace",
                precision="fp16",
                location="engine-fp16",
                ctx_path=str(tmp_path / "RetinaFace_ctx.onnx"),
                engine_dir=str(tmp_path / "engine-fp16"),
                engine_files=(
                    "RetinaFace_ort1.31.0_trt10.16.1.11_1_0_fp16_sm120.engine",
                ),
                profile_files=(),
                compatibility=EngineCompatibilityResult(
                    status=COMPAT_OUTDATED,
                    reason="ORT 1.31.0 → 1.32.0",
                ),
            )
        ],
    )
    clean_audit = CacheAuditSummary(current_env=cur_env, compatible_count=3)

    # 1. Non-TensorRT provider skips startup audit completely
    mw_cuda = SimpleNamespace(
        _trt_startup_audit_done=False,
        models_processor=SimpleNamespace(
            provider_name="CUDA",
            scan_tensorrt_engine_cache=MagicMock(return_value=outdated_audit),
        ),
        open_trt_engine_manager_dialog=MagicMock(),
    )
    assert MainWindow._check_trt_engines_on_startup(cast(Any, mw_cuda)) is False
    mw_cuda.models_processor.scan_tensorrt_engine_cache.assert_not_called()

    # 2. Clean TensorRT cache shows no popup
    mw_clean = SimpleNamespace(
        _trt_startup_audit_done=False,
        models_processor=SimpleNamespace(
            provider_name="TensorRT",
            scan_tensorrt_engine_cache=MagicMock(return_value=clean_audit),
        ),
        open_trt_engine_manager_dialog=MagicMock(),
    )
    assert MainWindow._check_trt_engines_on_startup(cast(Any, mw_clean)) is False
    mw_clean.open_trt_engine_manager_dialog.assert_not_called()

    # 3. Outdated TensorRT cache prompts once and opens Engine Manager when accepted
    mw_outdated = SimpleNamespace(
        _trt_startup_audit_done=False,
        models_processor=SimpleNamespace(
            provider_name="TensorRT",
            scan_tensorrt_engine_cache=MagicMock(return_value=outdated_audit),
        ),
        open_trt_engine_manager_dialog=MagicMock(),
    )
    with patch("app.ui.main_ui.QtWidgets.QMessageBox") as mock_box_cls:
        fake_box = MagicMock()
        open_btn = object()
        fake_box.addButton.side_effect = [open_btn, object()]
        fake_box.clickedButton.return_value = open_btn
        mock_box_cls.return_value = fake_box
        mock_box_cls.Icon = QtWidgets.QMessageBox.Icon
        mock_box_cls.ButtonRole = QtWidgets.QMessageBox.ButtonRole

        assert MainWindow._check_trt_engines_on_startup(cast(Any, mw_outdated)) is True
        # Second call in same session is a no-op
        assert MainWindow._check_trt_engines_on_startup(cast(Any, mw_outdated)) is False

    fake_box.exec.assert_called_once()
    mw_outdated.open_trt_engine_manager_dialog.assert_called_once_with(
        initial_setup=False
    )

    # 3b. With TensorRT-RTX, only the models left on TensorRT count
    mw_outdated.models_processor.provider_name = "TensorRT-RTX"
    outdated_entry = outdated_audit.outdated_entries[0]
    for model_name, prompted in (("GFPGANv1.4", False), ("RetinaFace", True)):
        mw_outdated._trt_startup_audit_done = False
        outdated_audit.outdated_entries[0] = replace(
            outdated_entry, model_name=model_name
        )
        with patch("app.ui.main_ui.QtWidgets.QMessageBox"):
            result = MainWindow._check_trt_engines_on_startup(cast(Any, mw_outdated))
        assert result is prompted

    # 4. In load_saved_workspace(..., is_startup=True), startup check runs AFTER
    #    applying saved provider and BEFORE TargetMediaLoaderWorker/InputFacesLoaderWorker.
    events: list[str] = []
    ws_path = tmp_path / "ws.json"
    ws_path.write_text(
        json.dumps(
            {
                "control": {"ProvidersPrioritySelection": "TensorRT"},
                "target_medias_data": [],
                "input_faces_data": {},
            }
        ),
        encoding="utf-8",
    )

    class _DummyWorker:
        def __init__(self, *args, **kwargs):
            events.append(type(self).__name__)

        def run(self):
            pass

    class _DummyTargetWorker(_DummyWorker):
        thumbnail_ready = SimpleNamespace(connect=lambda *_a, **_k: None)

    class _DummyFacesWorker(_DummyWorker):
        thumbnail_ready = SimpleNamespace(connect=lambda *_a, **_k: None)

    fake_win = SimpleNamespace(
        control={"ProvidersPrioritySelection": "CUDA"},
        parameter_widgets={},
        models_processor=SimpleNamespace(provider_name="CUDA"),
        target_videos={},
        input_faces={},
        target_faces={},
        merged_embeddings={},
        video_processor=SimpleNamespace(
            media_path=None,
            processing=False,
            stop_processing=lambda: None,
        ),
        _check_trt_engines_on_startup=lambda: events.append("startup_audit"),
    )

    with (
        patch.object(
            save_load_actions.video_control_actions,
            "block_if_issue_scan_active",
            return_value=False,
        ),
        patch.object(
            save_load_actions.list_view_actions,
            "_dispose_target_media_buttons",
            lambda *_a, **_k: None,
        ),
        patch.object(
            save_load_actions.list_view_actions,
            "clear_stop_loading_input_media",
            lambda *_a, **_k: None,
        ),
        patch.object(
            save_load_actions.list_view_actions,
            "clear_stop_loading_target_media",
            lambda *_a, **_k: None,
        ),
        patch.object(
            save_load_actions.card_actions,
            "clear_input_faces",
            lambda *_a, **_k: None,
        ),
        patch.object(
            save_load_actions.card_actions,
            "clear_target_faces",
            lambda *_a, **_k: None,
        ),
        patch.object(
            save_load_actions.list_view_actions,
            "reset_embedding_tabs",
            lambda *_a, **_k: None,
        ),
        patch.object(
            save_load_actions.control_actions,
            "change_execution_provider",
            side_effect=lambda _mw, prov: events.append(f"provider:{prov}"),
        ),
        patch.object(
            save_load_actions.ui_workers,
            "TargetMediaLoaderWorker",
            _DummyTargetWorker,
        ),
        patch.object(
            save_load_actions.ui_workers,
            "InputFacesLoaderWorker",
            _DummyFacesWorker,
        ),
    ):
        try:
            save_load_actions.load_saved_workspace(
                cast(Any, fake_win), str(ws_path), is_startup=True
            )
        except Exception:
            # Remaining workspace UI hooks aren't mocked on minimal stub; we only
            # care about the ordering up through provider -> startup_audit -> workers.
            pass

    assert "provider:TensorRT" in events
    assert "startup_audit" in events
    assert "_DummyTargetWorker" in events
    assert events.index("provider:TensorRT") < events.index("startup_audit")
    assert events.index("startup_audit") < events.index("_DummyTargetWorker")
