"""Unit tests for the TensorRT model catalog and 3-precision cross-GPU audit metadata."""

from __future__ import annotations

from app.processors.models_data import models_list
from app.processors.trt_model_catalog import (
    CATEGORY_FACE_DETECTORS,
    CATEGORY_FACE_RECOGNITION,
    CATEGORY_FACE_SWAPPERS,
    SAFETY_BORDERLINE,
    SAFETY_SAFE_FASTER,
    SAFETY_UNSAFE_CORRUPT,
    expand_with_dependencies,
    get_default_selected_models,
    get_missing_download_entries,
    get_model_categories,
    get_ordered_build_plan,
    get_trt_model_catalog,
    get_trt_model_entry,
)


def test_catalog_covers_all_onnx_models_and_excludes_non_onnx():
    catalog = get_trt_model_catalog()
    catalog_names = {entry.model_name for entry in catalog}
    assert len(catalog_names) == len(catalog), "Duplicate model_name in catalog"

    onnx_models_from_data = {
        entry["model_name"]
        for entry in models_list
        if str(entry.get("local_path", "")).lower().endswith(".onnx")
    }
    non_onnx_models_from_data = {
        entry["model_name"]
        for entry in models_list
        if not str(entry.get("local_path", "")).lower().endswith(".onnx")
    }

    # Every ONNX model in models_list + bundled MouthActionDetector must be cataloged.
    assert onnx_models_from_data | {"MouthActionDetector"} == catalog_names
    assert catalog_names.isdisjoint(non_onnx_models_from_data)


def test_default_selected_models_are_core_trio():
    defaults = get_default_selected_models()
    assert defaults == ["RetinaFace", "Inswapper128ArcFace", "Inswapper128"]


def test_dependencies_and_ordered_build_plan():
    expanded = expand_with_dependencies(["AlphaFace", "FaceLandmarkHRFFA", "CSCS"])
    assert "Inswapper128ArcFace" in expanded
    assert "DEIMv2Wholebody49Head" in expanded
    assert "CSCSArcFace" in expanded
    assert "CSCSIDArcFace" in expanded

    # Upstream detectors and ArcFace must precede swappers and restorers.
    ordered = get_ordered_build_plan(
        ["GFPGANv1.4", "Inswapper128", "Inswapper128ArcFace", "RetinaFace"]
    )
    assert ordered == [
        "RetinaFace",
        "Inswapper128ArcFace",
        "Inswapper128",
        "GFPGANv1.4",
    ]
    cats = get_model_categories()
    assert cats.index(CATEGORY_FACE_DETECTORS) < cats.index(CATEGORY_FACE_RECOGNITION)
    assert cats.index(CATEGORY_FACE_RECOGNITION) < cats.index(CATEGORY_FACE_SWAPPERS)


def test_audit_metadata_spot_checks():
    gpen1024 = get_trt_model_entry("GPENBFR1024")
    assert gpen1024 is not None
    assert gpen1024.audit.nan_count == 3145728
    assert gpen1024.audit.safety_tier == SAFETY_UNSAFE_CORRUPT
    assert gpen1024.audit.bf16_safety_tier == SAFETY_UNSAFE_CORRUPT

    deim = get_trt_model_entry("DEIMv2Wholebody49Head")
    assert deim is not None
    assert deim.audit.has_nan_scores is True
    assert deim.audit.safety_tier == SAFETY_UNSAFE_CORRUPT

    gpen512 = get_trt_model_entry("GPENBFR512")
    assert gpen512 is not None
    assert gpen512.audit.safety_tier == SAFETY_UNSAFE_CORRUPT

    gfpgan = get_trt_model_entry("GFPGANv1.4")
    assert gfpgan is not None
    assert gfpgan.audit.safety_tier == SAFETY_UNSAFE_CORRUPT
    assert gfpgan.audit.bf16_safety_tier == SAFETY_SAFE_FASTER
    assert gfpgan.audit.bf16_grade == "Lossless"
    assert gfpgan.audit.bf16_loss_summary

    inswapper = get_trt_model_entry("Inswapper128")
    assert inswapper is not None
    assert inswapper.audit.bf16_safety_tier == SAFETY_SAFE_FASTER
    assert inswapper.audit.speedup_bf16_vs_fp32 is not None
    assert inswapper.audit.speedup_bf16_vs_fp32 > 1.2

    codeformer = get_trt_model_entry("CodeFormer")
    assert codeformer is not None
    assert codeformer.audit.safety_tier == SAFETY_BORDERLINE
    assert codeformer.audit.fp16_grade == "Minor Drift"

    occluder = get_trt_model_entry("Occluder")
    assert occluder is not None
    assert "BF16" in occluder.audit.recommendation

    # Every cataloged model must have populated recommendation & verified opt levels.
    for entry in get_trt_model_catalog():
        assert entry.audit.recommendation
        assert entry.audit.verified_opt_levels


def test_missing_download_entries_includes_osdface_companions(monkeypatch):
    # Pretend no model file exists on disk so we verify companion expansion.
    monkeypatch.setattr(
        "app.processors.trt_model_catalog.os.path.isfile", lambda _p: False
    )

    missing = get_missing_download_entries(["OSDFaceUNet", "MouthActionDetector"])
    missing_names = [entry["model_name"] for entry in missing]

    assert "OSDFaceUNet" in missing_names
    assert "OSDFaceUNetData" in missing_names
    assert "OSDFaceScheduler" in missing_names
    # Bundled local model has no download URL and must not be returned as downloadable.
    assert "MouthActionDetector" not in missing_names
