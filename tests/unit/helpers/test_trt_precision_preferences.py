"""Unit tests for persistent TensorRT FP16/BF16/FP32 precision preferences."""

from __future__ import annotations

import json

import pytest

from app.helpers.trt_precision_preferences import (
    DEFAULT_PROBE_MAX_RETRIES,
    DEFAULT_TRT_OPT_LEVEL,
    PRECISION_BF16,
    PRECISION_FP16,
    PRECISION_FP32,
    TrtPrecisionPreferences,
    get_allowed_precisions,
    is_model_bf16_whitelisted,
    is_model_fp16_whitelisted,
    is_model_strict_fp32,
)
from app.processors.models_data import (
    bf16_mild_drift_models,
    bf16_safe_models_list,
    fp16_mild_drift_models,
    fp16_safe_models_list,
)


def test_defaults_reflect_cross_gpu_whitelists_and_mild_drift_rules(tmp_path):
    prefs = TrtPrecisionPreferences(str(tmp_path / "prefs.json"))

    assert is_model_fp16_whitelisted("AlphaFace") is True
    assert is_model_fp16_whitelisted("GFPGANv1.4") is False
    assert is_model_bf16_whitelisted("GFPGANv1.4") is True
    assert is_model_bf16_whitelisted("Inswapper128") is True
    assert is_model_bf16_whitelisted("GPENBFR1024") is False
    assert is_model_bf16_whitelisted("MODNet") is False
    assert is_model_strict_fp32("GPENBFR1024") is True
    assert is_model_strict_fp32("XSeg") is True
    assert is_model_strict_fp32("GFPGANv1.4", bf16_supported=True) is False
    assert is_model_strict_fp32("GFPGANv1.4", bf16_supported=False) is True

    # Clean FP16-whitelisted models default to FP16; mild-drift FP16 models default to FP32.
    for model_name in fp16_safe_models_list:
        if model_name in fp16_mild_drift_models:
            assert prefs.get_model_precision(model_name) == PRECISION_FP32
            assert prefs.is_fp16_enabled(model_name) is False
        else:
            assert prefs.get_model_precision(model_name) == PRECISION_FP16
            assert prefs.is_fp16_enabled(model_name) is True

    # BF16-recommended models (FP16 unsafe, BF16 clean & faster) default to BF16 on sm_80+
    # and fall back to FP32 on pre-Ampere GPUs.
    for bf16_default in ("Inswapper128", "SimSwap512", "GFPGANv1.4", "GFPGAN1024"):
        assert prefs.get_model_precision(bf16_default) == PRECISION_BF16
        assert prefs.is_bf16_enabled(bf16_default) is True
        assert (
            TrtPrecisionPreferences.get_default_precision(
                bf16_default, bf16_supported=False
            )
            == PRECISION_FP32
        )

    # Strict-FP32 models default to FP32 and allow only FP32.
    for locked_fp32 in ("GPENBFR512", "GPENBFR1024", "XSeg", "FaceLandmarkTUFA98"):
        assert prefs.get_model_precision(locked_fp32) == PRECISION_FP32
        assert prefs.is_fp16_enabled(locked_fp32) is False
        assert prefs.is_bf16_enabled(locked_fp32) is False
        assert get_allowed_precisions(locked_fp32, bf16_supported=True) == (
            PRECISION_FP32,
        )


def test_disallowed_precisions_are_rejected_and_clamped(tmp_path):
    prefs = TrtPrecisionPreferences(str(tmp_path / "prefs.json"))

    # Strict FP32 models reject both FP16 and BF16.
    assert prefs.set_model_precision("GPENBFR1024", PRECISION_FP16) is False
    assert prefs.set_model_precision("GPENBFR1024", PRECISION_BF16) is False
    assert prefs.get_model_precision("GPENBFR1024") == PRECISION_FP32

    # BF16-only whitelisted GFPGANv1.4 defaults to BF16; setting FP16 clamps to FP32.
    assert prefs.get_model_precision("GFPGANv1.4") == PRECISION_BF16
    assert prefs.set_model_precision("GFPGANv1.4", PRECISION_FP16) is True
    assert prefs.get_model_precision("GFPGANv1.4") == PRECISION_FP32
    assert prefs.is_fp16_enabled("GFPGANv1.4") is False

    # MODNet is FP16-safe but excluded from BF16 whitelist (4090 drift); BF16 clamps to FP32.
    assert prefs.get_model_precision("MODNet") == PRECISION_FP16
    assert prefs.set_model_precision("MODNet", PRECISION_BF16) is True
    assert prefs.get_model_precision("MODNet") == PRECISION_FP32


def test_whitelisted_and_mild_drift_models_switch_and_persist_across_reloads(tmp_path):
    prefs_path = tmp_path / "prefs.json"
    prefs = TrtPrecisionPreferences(str(prefs_path))

    # Dual-whitelisted AlphaFace can switch FP16 -> FP32 -> BF16 -> FP16.
    assert prefs.set_model_precision("AlphaFace", PRECISION_FP32) is True
    assert prefs.get_model_precision("AlphaFace") == PRECISION_FP32

    # Mild-drift CodeFormer defaults to FP32, but user can opt into FP16.
    assert prefs.get_model_precision("CodeFormer") == PRECISION_FP32
    assert prefs.set_model_precision("CodeFormer", PRECISION_FP16) is True
    assert prefs.get_model_precision("CodeFormer") == PRECISION_FP16

    # Reload from disk into a fresh instance.
    reloaded = TrtPrecisionPreferences(str(prefs_path))
    assert reloaded.get_model_precision("AlphaFace") == PRECISION_FP32
    assert reloaded.get_model_precision("CodeFormer") == PRECISION_FP16
    assert reloaded.get_model_precision("FaceParser") == PRECISION_FP16

    # Switch AlphaFace back to FP16.
    assert reloaded.set_model_precision("AlphaFace", PRECISION_FP16) is True
    assert reloaded.get_model_precision("AlphaFace") == PRECISION_FP16


def test_batch_updates_all_fp32_and_reset_defaults(tmp_path):
    prefs = TrtPrecisionPreferences(str(tmp_path / "prefs.json"))

    changed = prefs.set_precisions_batch(
        {
            "AlphaFace": PRECISION_FP32,
            "FaceParser": PRECISION_FP32,
            "GPENBFR1024": PRECISION_FP16,  # ignored / clamped to FP32
            "XSeg": PRECISION_BF16,  # ignored / clamped to FP32
        }
    )
    assert set(changed) == {"AlphaFace", "FaceParser"}
    assert prefs.get_model_precision("AlphaFace") == PRECISION_FP32
    assert prefs.get_model_precision("FaceParser") == PRECISION_FP32
    assert prefs.get_model_precision("GPENBFR1024") == PRECISION_FP32
    assert prefs.get_model_precision("XSeg") == PRECISION_FP32

    all_changed = prefs.set_all_to_fp32()
    assert "SimSwap512" in all_changed
    assert "GFPGANv1.4" in all_changed
    for name in set(fp16_safe_models_list) | set(bf16_safe_models_list):
        assert prefs.get_model_precision(name) == PRECISION_FP32

    reset_changed = prefs.reset_to_whitelist_defaults()
    expected_non_fp32 = {
        name
        for name in set(fp16_safe_models_list) | set(bf16_safe_models_list)
        if TrtPrecisionPreferences.get_default_precision(name) != PRECISION_FP32
    }
    assert set(reset_changed) == expected_non_fp32
    assert prefs.get_model_precision("AlphaFace") == PRECISION_FP16
    assert prefs.get_model_precision("GFPGANv1.4") == PRECISION_BF16
    assert prefs.get_model_precision("CodeFormer") == PRECISION_FP32


def test_corrupt_or_stale_json_recovers_gracefully(tmp_path):
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    prefs = TrtPrecisionPreferences(str(corrupt_path))
    assert prefs.get_model_precision("AlphaFace") == PRECISION_FP16

    stale_path = tmp_path / "stale.json"
    stale_path.write_text(
        json.dumps(
            {
                "version": 1,
                "model_precisions": {
                    "GFPGANv1.4": "fp16",  # stale/unsafe FP16 entry must be ignored
                    "GPENBFR1024": "bf16",  # stale/unsafe BF16 entry must be ignored
                    "MODNet": "bf16",  # excluded from BF16 whitelist -> ignored
                    "AlphaFace": "fp32",
                },
            }
        ),
        encoding="utf-8",
    )
    prefs2 = TrtPrecisionPreferences(str(stale_path))
    # Ignored entries revert to their safe default rather than disallowed precision.
    assert prefs2.get_model_precision("GFPGANv1.4") == PRECISION_BF16
    assert prefs2.get_model_precision("GPENBFR1024") == PRECISION_FP32
    assert prefs2.get_model_precision("MODNet") == PRECISION_FP16
    assert prefs2.get_model_precision("AlphaFace") == PRECISION_FP32


def test_invalid_precision_raises_value_error(tmp_path):
    prefs = TrtPrecisionPreferences(str(tmp_path / "prefs.json"))
    with pytest.raises(ValueError):
        prefs.set_model_precision("AlphaFace", "int8")


def test_bf16_enforces_whitelist_while_fp16_stays_whitelisted(tmp_path):
    prefs_path = tmp_path / "prefs.json"
    prefs = TrtPrecisionPreferences(str(prefs_path))

    # BF16-whitelisted AlphaFace can switch to BF16 and persists across reload.
    assert prefs.set_model_precision("AlphaFace", PRECISION_BF16) is True
    assert prefs.is_bf16_enabled("AlphaFace") is True

    reloaded = TrtPrecisionPreferences(str(prefs_path))
    assert reloaded.get_model_precision("AlphaFace") == PRECISION_BF16
    assert reloaded.get_model_precision("GFPGANv1.4") == PRECISION_BF16

    # set_all_to_bf16 sets BF16-whitelisted models to BF16 and clamps non-BF16 models to FP32.
    changed_bf16 = reloaded.set_all_to_bf16(
        ["GFPGANv1.4", "Occluder", "AlphaFace", "MODNet", "RetinaFace", "GPENBFR1024"]
    )
    assert set(changed_bf16) == {"Occluder", "MODNet", "RetinaFace"}
    assert reloaded.get_model_precision("Occluder") == PRECISION_BF16
    assert reloaded.get_model_precision("MODNet") == PRECISION_FP32
    assert reloaded.get_model_precision("RetinaFace") == PRECISION_FP32
    assert reloaded.get_model_precision("GPENBFR1024") == PRECISION_FP32

    cleared_fp32 = reloaded.set_all_to_fp32()
    assert "GFPGANv1.4" in cleared_fp32
    assert "Occluder" in cleared_fp32
    assert reloaded.get_model_precision("GFPGANv1.4") == PRECISION_FP32
    assert reloaded.get_model_precision("Occluder") == PRECISION_FP32

    # Sanity check: bf16_mild_drift_models is a subset of bf16_safe_models_list.
    assert set(bf16_mild_drift_models).issubset(set(bf16_safe_models_list))


def test_per_model_opt_level_and_probe_max_retries_persist(tmp_path):
    prefs_path = tmp_path / "prefs.json"
    prefs = TrtPrecisionPreferences(str(prefs_path))

    assert prefs.get_model_opt_level("GFPGANv1.4") == DEFAULT_TRT_OPT_LEVEL
    assert prefs.get_probe_max_retries() == DEFAULT_PROBE_MAX_RETRIES

    assert prefs.set_model_opt_level("GFPGANv1.4", 1) is True
    assert prefs.set_model_opt_level("GFPGANv1.4", 1) is False  # unchanged
    assert prefs.set_model_opt_level("GPENBFR512", 0) is True
    assert prefs.set_probe_max_retries(5) is True
    assert prefs.set_probe_max_retries(5) is False
    assert prefs.get_probe_max_retries() == 5

    reloaded = TrtPrecisionPreferences(str(prefs_path))
    assert reloaded.get_model_opt_level("GFPGANv1.4") == 1
    assert reloaded.get_model_opt_level("GPENBFR512") == 0
    assert reloaded.get_model_opt_level("RetinaFace") == DEFAULT_TRT_OPT_LEVEL
    assert reloaded.get_probe_max_retries() == 5

    # Batch update & reset
    changed = reloaded.set_opt_levels_batch({"GFPGANv1.4": 2, "RetinaFace": 5})
    assert changed == ["GFPGANv1.4"]
    assert reloaded.get_model_opt_level("GFPGANv1.4") == 2

    reset_models = reloaded.reset_all_opt_levels()
    assert set(reset_models) == {"GFPGANv1.4", "GPENBFR512"}
    assert reloaded.get_model_opt_level("GFPGANv1.4") == DEFAULT_TRT_OPT_LEVEL

    with pytest.raises(ValueError):
        reloaded.set_model_opt_level("GFPGANv1.4", 6)
    with pytest.raises(ValueError):
        reloaded.set_model_opt_level("GFPGANv1.4", -1)
    with pytest.raises(ValueError):
        reloaded.set_probe_max_retries(0)
    with pytest.raises(ValueError):
        reloaded.set_probe_max_retries(11)


def test_schema_v1_json_loads_with_default_opt_level_and_retries(tmp_path):
    v1_path = tmp_path / "v1_prefs.json"
    v1_path.write_text(
        json.dumps({"version": 1, "model_precisions": {"AlphaFace": "fp32"}}),
        encoding="utf-8",
    )
    prefs = TrtPrecisionPreferences(str(v1_path))
    assert prefs.get_model_precision("AlphaFace") == PRECISION_FP32
    assert prefs.get_model_opt_level("AlphaFace") == DEFAULT_TRT_OPT_LEVEL
    assert prefs.get_probe_max_retries() == DEFAULT_PROBE_MAX_RETRIES
