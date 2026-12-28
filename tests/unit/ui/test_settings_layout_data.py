"""
SLD-* tests for app.ui.widgets.settings_layout_data

Data-validation tests using real application callbacks; no GPU inference.
These catch schema regressions when settings are added or changed.
"""

from __future__ import annotations

from typing import Any, cast

from app.ui import main_ui  # noqa: F401 -- initialize callbacks through application entrypoint
from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _all_widget_entries():
    """Yield (category, widget_name, widget_dict) for every entry."""
    for category, widgets in SETTINGS_LAYOUT_DATA.items():
        for widget_name, widget_dict in widgets.items():
            yield category, widget_name, widget_dict


# ---------------------------------------------------------------------------
# SLD-01: all top-level keys are strings
# ---------------------------------------------------------------------------


def test_all_category_keys_are_strings():
    for key in SETTINGS_LAYOUT_DATA.keys():
        assert isinstance(key, str), f"Category key {key!r} is not a string"


# ---------------------------------------------------------------------------
# SLD-02: every entry has 'label' and 'level'
# ---------------------------------------------------------------------------


def test_every_entry_has_label_and_level():
    for cat, name, entry in _all_widget_entries():
        assert "label" in entry, f"{cat}/{name} missing 'label'"
        assert "level" in entry, f"{cat}/{name} missing 'level'"


# ---------------------------------------------------------------------------
# SLD-03: every 'options' list is non-empty
# ---------------------------------------------------------------------------


def test_options_lists_are_non_empty():
    for cat, name, entry in _all_widget_entries():
        if "options" in entry:
            assert len(entry["options"]) > 0, f"{cat}/{name} has empty 'options'"


# ---------------------------------------------------------------------------
# SLD-04: default value is in options list when both present
# ---------------------------------------------------------------------------


def test_default_in_options_when_present():
    for cat, name, entry in _all_widget_entries():
        if "options" in entry and "default" in entry:
            assert entry["default"] in entry["options"], (
                f"{cat}/{name}: default={entry['default']!r} not in options={entry['options']}"
            )


# ---------------------------------------------------------------------------
# SLD-05: VR180EyeModeSelection has correct options
# ---------------------------------------------------------------------------


def test_vr180_eye_mode_options():
    entry = SETTINGS_LAYOUT_DATA["Swap settings"]["VR180EyeModeSelection"]
    assert entry["options"] == ["Both Eyes", "Both Eyes (TB)", "Single Eye"]


# ---------------------------------------------------------------------------
# SLD-06: VR180EyeModeSelection has correct parentToggle
# ---------------------------------------------------------------------------


def test_vr180_eye_mode_parent_toggle():
    entry = SETTINGS_LAYOUT_DATA["Swap settings"]["VR180EyeModeSelection"]
    assert entry.get("parentToggle") == "VR180ModeEnableToggle"


# ---------------------------------------------------------------------------
# SLD-07: VR180EyeModeSelection has requiredToggleValue=True
# ---------------------------------------------------------------------------


def test_vr180_eye_mode_required_toggle_value():
    entry = SETTINGS_LAYOUT_DATA["Swap settings"]["VR180EyeModeSelection"]
    assert entry.get("requiredToggleValue") is True


# ---------------------------------------------------------------------------
# SLD-08: exec_function values are callable when present
# ---------------------------------------------------------------------------


def test_exec_functions_are_callable():
    for cat, name, entry in _all_widget_entries():
        if "exec_function" in entry:
            fn = entry["exec_function"]
            assert callable(fn), f"{cat}/{name}.exec_function is not callable: {fn!r}"


# ---------------------------------------------------------------------------
# SLD-09: no duplicate widget keys across all categories
# ---------------------------------------------------------------------------


def test_no_duplicate_widget_keys():
    seen: dict[str, str] = {}
    for cat, name, _ in _all_widget_entries():
        assert name not in seen, (
            f"Duplicate widget key '{name}' found in both '{seen[name]}' and '{cat}'"
        )
        seen[name] = cat


# ---------------------------------------------------------------------------
# SLD-10: VR180ModeEnableToggle exists and precedes VR180EyeModeSelection
# ---------------------------------------------------------------------------


def test_vr180_mode_toggle_exists():
    swap = SETTINGS_LAYOUT_DATA["Swap settings"]
    assert "VR180ModeEnableToggle" in swap
    assert "VR180EyeModeSelection" in swap


def test_vr180_mode_toggle_before_eye_selection():
    keys = list(SETTINGS_LAYOUT_DATA["Swap settings"].keys())
    toggle_idx = keys.index("VR180ModeEnableToggle")
    eye_idx = keys.index("VR180EyeModeSelection")
    assert toggle_idx < eye_idx, (
        "VR180ModeEnableToggle should appear before VR180EyeModeSelection"
    )


# ---------------------------------------------------------------------------
# SLD-11: parentToggle references point to existing keys
# ---------------------------------------------------------------------------


def test_parent_toggle_references_exist():
    all_keys = set(name for _, name, _ in _all_widget_entries())
    for cat, name, entry in _all_widget_entries():
        if "parentToggle" in entry:
            parent = entry["parentToggle"]
            assert parent in all_keys, (
                f"{cat}/{name}.parentToggle='{parent}' does not exist as a widget key"
            )


def test_theatre_mode_uses_fullscreen_toggle_exists_in_video_playback_settings():
    entry = SETTINGS_LAYOUT_DATA["Video Playback Settings"][
        "TheatreModeUsesFullscreenToggle"
    ]
    assert entry["label"] == "Theatre Mode Uses Fullscreen"
    assert entry["default"] is False


def test_confirm_before_stopping_recording_toggle_exists_in_video_recording_settings():
    entry = SETTINGS_LAYOUT_DATA["Video Recording Settings"][
        "ConfirmBeforeStoppingRecordingToggle"
    ]
    assert entry["label"] == "Confirm Before Stopping Recording"
    assert entry["default"] is True


def test_trt_context_memory_sharing_toggle_exists_in_general_settings():
    entry = SETTINGS_LAYOUT_DATA["General"]["TrtContextMemorySharingToggle"]
    assert entry["label"] == "TensorRT Context Memory Sharing"
    assert entry["default"] is False
    assert callable(entry.get("exec_function"))


# ---------------------------------------------------------------------------
# SLD-16: every landmark model in the dropdown resolves to a real model
# ---------------------------------------------------------------------------


def test_landmark_dropdown_options_are_all_mapped_to_models():
    """A dropdown value with no landmark_model_mapping entry silently loads nothing
    (control_actions.handle_landmark_model_selection_change returns early), so the
    selection appears to work and then produces no landmarks."""
    from app.processors.models_data import landmark_model_mapping

    for cat, name, entry in _all_widget_entries():
        if name != "LandmarkDetectModelSelection":
            continue
        for option in entry["options"]:
            assert option in landmark_model_mapping, (
                f"{cat}/{name}: dropdown option {option!r} has no "
                f"landmark_model_mapping entry"
            )
        # The TUFA / ORFormer / HRFFA additions must be reachable from the UI.
        assert "tufa98" in entry["options"]
        assert "tufa314" in entry["options"]
        assert "orformer98" in entry["options"]
        assert "hrffa" in entry["options"]


def test_the_hrffa_head_detector_is_not_a_selectable_face_detector():
    """DEIMv2-Wholebody49 backs the 'hrffa' landmark mode, but it emits head boxes and
    no keypoints. Exposing it in DetectorModelSelection would hand the swapper
    synthesised keypoints planted inside a head-sized box."""
    for cat, name, entry in _all_widget_entries():
        if name != "DetectorModelSelection":
            continue
        assert not any("deim" in str(option).lower() for option in entry["options"]), (
            f"{cat}/{name}: the HRFFA head detector must stay internal"
        )


def test_pynv_playback_and_recording_settings_exist():
    playback = SETTINGS_LAYOUT_DATA["Video Playback Settings"]
    decode_toggle = playback["PyNvVideoCodecDecodeToggle"]
    assert decode_toggle["default"] is False
    assert callable(decode_toggle.get("exec_function"))

    recording = SETTINGS_LAYOUT_DATA["Video Recording Settings"]
    encode_toggle = recording["PyNvVideoCodecEncodeToggle"]
    assert encode_toggle["default"] is True

    codec_sel = recording["NvEncCodecSelection"]
    assert codec_sel["options"] == ["hevc", "h264", "av1"]
    assert codec_sel["default"] == "hevc"
    assert codec_sel.get("parentToggle") == "FFMpegOptionsToggle"
    assert codec_sel.get("requiredToggleValue") is True

    tuning_sel = recording["NvEncTuningSelection"]
    assert tuning_sel["options"] == [
        "high_quality",
        "low_latency",
        "ultra_low_latency",
        "lossless",
    ]
    assert tuning_sel["default"] == "high_quality"
    assert tuning_sel.get("parentToggle") == "FFMpegOptionsToggle"
    assert tuning_sel.get("requiredToggleValue") is True


def test_emb_merge_method_selection_wired_to_recalculate_handler():
    from app.ui.widgets.actions import control_actions

    entry = SETTINGS_LAYOUT_DATA["Swap settings"]["EmbMergeMethodSelection"]
    assert entry["options"] == ["Mean", "Median"]
    assert entry["default"] == "Mean"
    assert entry.get("exec_function") is control_actions.handle_emb_merge_method_change
    assert entry.get("exec_function_args") == ["EmbMergeMethodSelection"]


def test_vr_settings_layout_levels_options_and_toggle_handler():
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    from app.ui.widgets.actions import control_actions

    swap = SETTINGS_LAYOUT_DATA["Swap settings"]
    toggle = swap["VR180ModeEnableToggle"]
    assert toggle["level"] == 1
    assert toggle["exec_function"] is control_actions.handle_vr_mode_toggle_change

    for key in (
        "VR180EyeModeSelection",
        "VRProjectionSelection",
        "VRCoverageSlider",
        "VR180TileDetectionToggle",
        "VR180MaxFOVSlider",
        "VR180CropResolutionSelection",
    ):
        assert swap[key]["level"] == 2, f"{key} must have level=2"
        assert swap[key]["parentToggle"] == "VR180ModeEnableToggle"

    assert swap["VR180EyeModeSelection"]["default"] == "Both Eyes"
    assert swap["VR180CropResolutionSelection"]["options"] == [
        "Auto",
        "512",
        "768",
        "1024",
    ]
    assert swap["VR180CropResolutionSelection"]["default"] == "512"

    seq_reset = MagicMock()
    tracker_reset = MagicMock()
    main_window = SimpleNamespace(
        control={"VR180ModeEnableToggle": False},
        video_processor=SimpleNamespace(
            sequential_detector=SimpleNamespace(reset_state=seq_reset)
        ),
        function_worker=SimpleNamespace(reset_face_tracker=tracker_reset),
    )
    with patch(
        "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
    ) as mock_update_scan:
        control_actions.handle_vr_mode_toggle_change(main_window, True)
    assert main_window.control["VR180ModeEnableToggle"] is True
    seq_reset.assert_called_once()
    tracker_reset.assert_called_once()
    mock_update_scan.assert_called_once_with(main_window)


def test_swapper_layout_selection_suffix_and_color_toggles_refresh():
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    swapper_group = SWAPPER_LAYOUT_DATA["Swapper"]
    assert "FaceAlignmentInterpolationSelection" in swapper_group
    assert "FaceAlignmentInterpolation" not in swapper_group

    found = {}
    for widgets in SWAPPER_LAYOUT_DATA.values():
        if not isinstance(widgets, dict):
            continue
        for key in ("AutoColorEnableToggle", "EndingColorTransferEnableToggle"):
            if key in widgets:
                found[key] = widgets[key]
    assert set(found.keys()) == {
        "AutoColorEnableToggle",
        "EndingColorTransferEnableToggle",
    }
    for key, spec in found.items():
        assert spec.get("enable_refresh_frame", True) is True, key


def test_models_toggle_map_and_clip_enable_toggle_lifecycle(monkeypatch):
    from types import SimpleNamespace
    from app.ui.widgets.actions import common_actions, control_actions
    from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP

    assert "MouthActionDetector" in MODELS_TOGGLE_MAP
    assert any(
        t.key == "AutoMouthExpressionEnableToggle"
        for t in MODELS_TOGGLE_MAP["MouthActionDetector"]
    )
    for lp_name in (
        "LivePortraitMotionExtractor",
        "LivePortraitAppearanceFeatureExtractor",
        "LivePortraitStitching",
        "LivePortraitWarpingSpade",
    ):
        assert "FaceMakeupEnableToggle" not in {
            t.key for t in MODELS_TOGGLE_MAP[lp_name]
        }

    fp_toggles = {t.key for t in MODELS_TOGGLE_MAP["FaceParser"]}
    for required in (
        "AutoMouthExpressionEnableToggle",
        "FaceMakeupEnableToggle",
        "HairMakeupEnableToggle",
        "EyeBrowsMakeupEnableToggle",
        "LipsMakeupEnableToggle",
    ):
        assert required in fp_toggles

    loaded: list[str] = []
    unloaded_clip: list[str] = []
    monkeypatch.setattr(
        common_actions, "update_gpu_memory_progressbar", lambda _mw: None
    )
    mw_mask = SimpleNamespace(
        models_processor=SimpleNamespace(
            load_model=lambda m: loaded.append(m),
            unload_model=lambda _m: None,
            unload_clip_session=lambda: unloaded_clip.append("clip"),
            is_model_active_in_ui=lambda _m: False,
            clip_session=["dummy_clip"],
        )
    )
    control_actions.handle_face_mask_state_change(mw_mask, True, "ClipEnableToggle")
    assert loaded == []
    control_actions.handle_face_mask_state_change(mw_mask, False, "ClipEnableToggle")
    assert unloaded_clip == ["clip"]


# ---------------------------------------------------------------------------
# P1 Coverage: DENOISER_LAYOUT_DATA schema validation
# ---------------------------------------------------------------------------


def test_denoiser_layout_data_schema_consistency():
    from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA

    valid_types = {
        "ToggleButton",
        "ParameterSlider",
        "ParameterDecimalSlider",
        "SelectionBox",
        "ParameterText",
        "Separator",
    }
    assert "ReF-LDM Denoiser" in DENOISER_LAYOUT_DATA

    for _group_name, group_widgets in DENOISER_LAYOUT_DATA.items():
        all_keys = set(group_widgets.keys())
        for key, spec in group_widgets.items():
            if not isinstance(spec, dict) or spec.get("widget_type") == "Separator":
                continue
            wtype = spec.get("widget_type")
            assert wtype in valid_types, f"{key}: invalid widget_type {wtype!r}"
            assert isinstance(spec.get("label"), str) and spec["label"], (
                f"{key}: missing label"
            )
            assert "default" in spec, f"{key}: missing default"

            if wtype in ("ParameterSlider", "ParameterDecimalSlider"):
                lo = float(spec["min_value"])
                hi = float(spec["max_value"])
                df = float(spec["default"])
                assert lo <= df <= hi, f"{key}: default {df} outside [{lo}, {hi}]"

            if wtype == "SelectionBox":
                options = spec["options"]
                assert spec["default"] in options, f"{key}: default not in options"

            parent_toggle = spec.get("parentToggle")
            if isinstance(parent_toggle, str):
                assert parent_toggle in all_keys, (
                    f"{key}: unknown parentToggle {parent_toggle}"
                )
            elif isinstance(parent_toggle, list):
                for pt in parent_toggle:
                    assert pt in all_keys, f"{key}: unknown parentToggle {pt}"

        for pass_key in (
            "DenoiserUNetEnableBeforeRestorersToggle",
            "DenoiserAfterFirstRestorerToggle",
            "DenoiserAfterRestorersToggle",
            "UseReferenceExclusivePathToggle",
        ):
            assert callable(group_widgets[pass_key].get("exec_function"))


def test_detector_input_size_selection_and_bytetrack_match_help():
    from types import SimpleNamespace
    from app.ui.widgets.actions.common_actions import _is_widget_layout_visible

    detectors = SETTINGS_LAYOUT_DATA["Detectors"]
    entry = detectors["DetectorInputSizeSelection"]
    assert entry["options"] == ["512", "640"]
    assert entry["default"] == "512"
    assert entry["parentSelection"] == "DetectorModelSelection"
    assert entry["requiredSelectionValue"] == ["RetinaFace", "SCRFD"]

    for det_name, expected_visible in (
        ("RetinaFace", True),
        ("SCRFD", True),
        ("Yolov8", False),
        ("Yunet", False),
    ):
        mw = SimpleNamespace(
            parameter_widgets={
                "DetectorModelSelection": SimpleNamespace(
                    currentText=lambda v=det_name: v
                )
            }
        )
        assert (
            _is_widget_layout_visible(mw, detectors, "DetectorInputSizeSelection")
            is expected_visible
        )

    bt_match = SETTINGS_LAYOUT_DATA["Face Tracking"]["ByteTrackMatchThreshSlider"]
    assert bt_match["default"] == "80"
    help_lower = bt_match["help"].lower()
    assert "lower values require stricter" in help_lower
    assert "higher values allow looser" in help_lower


def test_occlusion_mask_controls_schema_and_faceparser_lifecycle():
    from types import SimpleNamespace
    from app.ui.widgets.actions import control_actions
    from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    face_mask_widgets = SWAPPER_LAYOUT_DATA["Masks"]
    face_parser_widgets = SWAPPER_LAYOUT_DATA["Original Face Parsers"]

    xseg_thresh = face_mask_widgets["DFLXSegThresholdSlider"]
    assert xseg_thresh["default"] == "10"
    assert xseg_thresh["min_value"] == "10"
    assert xseg_thresh["max_value"] == "90"
    assert xseg_thresh["parentToggle"] == "DFLXSegEnableToggle"

    fp_occ = face_parser_widgets["FaceParserRespectOcclusionsToggle"]
    assert fp_occ["default"] is False
    assert fp_occ["parentToggle"] == "FaceParserEnableToggle"

    sem_gate = face_mask_widgets["SemanticOcclusionGateToggle"]
    assert sem_gate["default"] is False
    assert sem_gate["parentToggle"] == "OccluderEnableToggle | DFLXSegEnableToggle"
    assert callable(sem_gate["exec_function"])

    sem_size = face_mask_widgets["SemanticOcclusionGateSizeSlider"]
    assert sem_size["default"] == "0"
    assert sem_size["min_value"] == "-20"
    assert sem_size["max_value"] == "20"
    assert sem_size["level"] == 2
    assert sem_size["parentToggle"] == "SemanticOcclusionGateToggle"

    assert face_mask_widgets["XSegMouthEnableToggle"]["level"] == 1
    for child_key in (
        "DFLXSeg2SizeSlider",
        "XSeg2BlurSlider",
        "XsegMouthParserSlider",
        "XsegUpperLipParserSlider",
        "XsegLowerLipParserSlider",
    ):
        assert face_mask_widgets[child_key]["level"] == 2

    top_level_mask_toggles = [
        k
        for k, spec in face_mask_widgets.items()
        if isinstance(spec, dict) and "Toggle" in k and spec.get("level") == 1
    ]
    assert top_level_mask_toggles == [
        "BordermaskEnableToggle",
        "ProfileAngleMaskEnableToggle",
        "OccluderEnableToggle",
        "DFLXSegEnableToggle",
        "SegGuardEnableToggle",
        "SemanticOcclusionGateToggle",
        "XSegMouthEnableToggle",
        "ClipEnableToggle",
    ]

    fp_toggle_keys = {t.key for t in MODELS_TOGGLE_MAP["FaceParser"]}
    assert "SemanticOcclusionGateToggle" in fp_toggle_keys
    assert "OccluderTonguePriorityToggle" in fp_toggle_keys
    assert "XSegMouthEnableToggle" in fp_toggle_keys
    assert "XSegExcludeInnerMouthToggle" in fp_toggle_keys
    assert "DFLXSegEnableToggle" not in fp_toggle_keys

    # Parent-aware FaceParser lifecycle check in ModelsProcessor.is_model_active_in_ui
    from app.processors.models_processor import ModelsProcessor

    def _is_fp_active(params_dict: dict) -> bool:
        mp_stub = ModelsProcessor.__new__(ModelsProcessor)
        mp_stub.main_window = cast(
            Any,
            SimpleNamespace(
                default_parameters=SimpleNamespace(data={}),
                parameters={"face_1": params_dict},
                control={},
                current_widget_parameters=params_dict,
                markers={},
            ),
        )
        return mp_stub.is_model_active_in_ui("FaceParser")

    # Plain XSeg alone must not pin FaceParser in VRAM
    assert _is_fp_active({"DFLXSegEnableToggle": True}) is False
    # Hidden child SemanticOcclusionGateToggle with both parents OFF must not pin FaceParser
    assert _is_fp_active({"SemanticOcclusionGateToggle": True}) is False
    # Active parent + child must keep FaceParser loaded
    assert (
        _is_fp_active(
            {"DFLXSegEnableToggle": True, "SemanticOcclusionGateToggle": True}
        )
        is True
    )
    assert (
        _is_fp_active(
            {"OccluderEnableToggle": True, "OccluderTonguePriorityToggle": True}
        )
        is True
    )
    assert (
        _is_fp_active(
            {"TransferTextureEnableToggle": True, "ExcludeMaskEnableToggle": True}
        )
        is True
    )

    loaded: list[str] = []
    unloaded: list[str] = []
    mw = SimpleNamespace(
        models_processor=SimpleNamespace(
            load_model=lambda m: loaded.append(m),
            unload_model=lambda m: unloaded.append(m),
            is_model_active_in_ui=lambda _m: False,
        )
    )
    control_actions.handle_face_mask_state_change(
        mw, True, "SemanticOcclusionGateToggle"
    )
    control_actions.handle_face_mask_state_change(
        mw, False, "SemanticOcclusionGateToggle"
    )
    assert loaded == ["FaceParser"]
    assert unloaded == ["FaceParser"]
