"""Schema tests for the PerformRecast "Recast" widgets in COMMON_LAYOUT_DATA.

Data validation using real application callbacks, without GPU inference.
"""

from __future__ import annotations

from app.ui import main_ui  # noqa: F401 -- initialize callbacks through application entrypoint
from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA


FACE_EXPR = COMMON_LAYOUT_DATA["Face expressions"]
RECAST_WIDGETS = [
    "RecastCropScaleDecimalSlider",
    "RecastModeSelection",
    "RecastExpressionFactorDecimalSlider",
    "RecastAnimationRegionSelection",
]


def test_recast_is_a_mode_option():
    assert "Recast" in FACE_EXPR["FaceExpressionModeSelection"]["options"]


def test_recast_widgets_exist():
    for name in RECAST_WIDGETS:
        assert name in FACE_EXPR, f"{name} missing from Face expressions"


def test_recast_widgets_gated_on_recast_selection():
    for name in RECAST_WIDGETS:
        entry = FACE_EXPR[name]
        assert entry.get("parentSelection") == "FaceExpressionModeSelection"
        assert entry.get("requiredSelectionValue") == "Recast"
        assert entry.get("parentToggle") == "FaceExpressionEnableBothToggle"
        assert entry.get("requiredToggleValue") is True


def test_recast_mode_options_and_default():
    entry = FACE_EXPR["RecastModeSelection"]
    assert entry["options"] == ["Enhancement", "Replacement", "Advanced"]
    assert entry["default"] == "Replacement"


def test_recast_region_options_and_default():
    entry = FACE_EXPR["RecastAnimationRegionSelection"]
    assert entry["options"] == ["all", "eyes", "lips"]
    assert entry["default"] == "all"


def test_recast_expression_factor_range():
    entry = FACE_EXPR["RecastExpressionFactorDecimalSlider"]
    assert float(entry["min_value"]) == 0.0
    # Range was raised to 3.0 to allow stylization/exaggeration.
    assert float(entry["max_value"]) == 3.0
    assert float(entry["default"]) == 1.0


def test_recast_crop_scale_defaults_to_safe_framing():
    # LivePortrait keeps 2.3 default gated on Simple/Advanced; Recast gets its
    # own RecastCropScaleDecimalSlider defaulting to 1.5 for likeness framing.
    lp_entry = FACE_EXPR["FaceExpressionCropScaleBothDecimalSlider"]
    assert float(lp_entry["default"]) == 2.3
    assert lp_entry.get("parentSelection") == "FaceExpressionModeSelection"
    assert lp_entry.get("requiredSelectionValue") == ["Simple", "Advanced"]
    assert (
        float(lp_entry["min_value"])
        <= float(lp_entry["default"])
        <= float(lp_entry["max_value"])
    )

    recast_entry = FACE_EXPR["RecastCropScaleDecimalSlider"]
    assert float(recast_entry["default"]) == 1.5
    assert recast_entry.get("parentSelection") == "FaceExpressionModeSelection"
    assert recast_entry.get("requiredSelectionValue") == "Recast"
    assert (
        float(recast_entry["min_value"])
        <= float(recast_entry["default"])
        <= float(recast_entry["max_value"])
    )


# The per-region driving weights are Advanced-mode multipliers scaled by the
# global Expression Strength; their defaults mirror the compose_driven_keypoints
# signature (1.0 for eyes/lips/brows, 0.20 cheeks, 0.15 jaw).
RECAST_REGION_WEIGHT_DEFAULTS = {
    "RecastEyeDrivingWeightDecimalSlider": 1.0,
    "RecastLipDrivingWeightDecimalSlider": 1.0,
    "RecastBrowsDrivingWeightDecimalSlider": 1.0,
    "RecastCheeksDrivingWeightDecimalSlider": 0.20,
    "RecastJawDrivingWeightDecimalSlider": 0.15,
}


def test_recast_region_weight_defaults_match_the_compose_signature():
    for name, expected_default in RECAST_REGION_WEIGHT_DEFAULTS.items():
        entry = FACE_EXPR[name]
        assert float(entry["default"]) == expected_default, name
        assert float(entry["min_value"]) == 0.0, name
        assert float(entry["max_value"]) == 2.0, name


def test_recast_region_weights_are_gated_on_advanced_mode():
    for name in RECAST_REGION_WEIGHT_DEFAULTS:
        entry = FACE_EXPR[name]
        assert entry["parentSelection"] == [
            "FaceExpressionModeSelection",
            "RecastModeSelection",
        ], name
        assert entry["requiredSelectionValue"] == ["Recast", "Advanced"], name


def test_recast_paste_back_feather_defaults_off():
    entry = FACE_EXPR["RecastPasteBackFeatherDecimalSlider"]
    assert float(entry["default"]) == 0.0


def test_eye_retargeting_bias_and_normalize_lips_threshold_bounds():
    bias_spec = FACE_EXPR["FaceExpressionRetargetingEyesBiasBothDecimalSlider"]
    assert float(bias_spec["default"]) == 0.0
    assert float(bias_spec["min_value"]) < 0.0 < float(bias_spec["max_value"])

    lips_spec = FACE_EXPR["FaceExpressionNormalizeLipsThresholdDecimalSlider"]
    assert lips_spec["min_value"] == "0.01"
