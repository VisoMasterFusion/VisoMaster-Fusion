"""
SLD-* tests for app.ui.widgets.settings_layout_data

Data-validation tests using real application callbacks; no GPU inference.
These catch schema regressions when settings are added or changed.
"""

from __future__ import annotations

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
    assert decode_toggle["default"] is True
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
