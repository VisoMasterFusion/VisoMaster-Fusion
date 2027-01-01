"""Focused unit tests for Google GNM Landmark Regressor (GLR-Small & GLR-Large v4.0, 729 pts)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch

from app.processors.face_detectors import FaceDetectors
from app.processors.face_landmark_detectors import FaceLandmarkDetectors
from app.processors.models_data import (
    bf16_safe_models_list,
    fp16_safe_models_list,
    landmark_model_mapping,
    landmark_point_counts,
    models_list,
    trt_rtx_models,
)
from app.processors.trt_model_catalog import get_trt_model_entry
from app.processors.utils import coreml, coreml_graph, faceutil, grouped_launch, trt_rtx

IDENTITY_IM = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

GLR_VARIANTS = (
    ("glr729_small", "FaceLandmarkGLRSmall", "glr_head_small_v4_0.onnx"),
    ("glr729_large", "FaceLandmarkGLRLarge", "glr_head_large_v4_0.onnx"),
)


def _detectors() -> FaceLandmarkDetectors:
    inst = FaceLandmarkDetectors.__new__(FaceLandmarkDetectors)
    inst.models_processor = SimpleNamespace(  # type: ignore[assignment]
        models={}, load_model=lambda name: object(), device="cpu"
    )
    inst.function_worker = SimpleNamespace()  # type: ignore[assignment]
    inst.active_landmark_models = set()
    inst._cache_lock = threading.Lock()
    inst.detector_map = {
        "glr729_small": {
            "model_name": "FaceLandmarkGLRSmall",
            "function": inst.detect_face_landmark_glr729_small,
        },
        "glr729_large": {
            "model_name": "FaceLandmarkGLRLarge",
            "function": inst.detect_face_landmark_glr729_large,
        },
    }
    return inst


def _stub_crop(inst: FaceLandmarkDetectors, calls: list) -> None:
    def fake(img, bbox, det_kpss, from_points, target_size, **kwargs):
        calls.append(
            {
                "from_points": from_points,
                "target_size": target_size,
                "scale": kwargs.get("scale"),
                "warp_mode": kwargs.get("warp_mode"),
                "fallback_roll_deg": kwargs.get("fallback_roll_deg"),
            }
        )
        return torch.zeros(3, target_size, target_size), None, IDENTITY_IM

    inst._prepare_crop = fake  # type: ignore[assignment,method-assign]


# --------------------------------------------------------------------------------
# Registry, precision safety, CUDA graphs, and CoreML defaults
# --------------------------------------------------------------------------------
@pytest.mark.parametrize(("mode", "model_name", "filename"), GLR_VARIANTS)
def test_glr_models_are_registered_with_valid_metadata(mode, model_name, filename):
    entries = [m for m in models_list if m["model_name"] == model_name]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["local_path"].endswith(filename)
    assert entry["url"].endswith(f"/{filename}")
    assert len(entry["hash"]) == 64
    assert landmark_model_mapping[mode] == model_name
    assert landmark_point_counts[mode] == 729

    cat = get_trt_model_entry(model_name)
    assert cat is not None
    assert cat.audit.trt_fp16_ms is not None


@pytest.mark.parametrize(("_mode", "model_name", "_filename"), GLR_VARIANTS)
def test_glr_provider_and_precision_lists(_mode, model_name, _filename):
    assert model_name in fp16_safe_models_list
    assert model_name not in bf16_safe_models_list
    assert trt_rtx_models[model_name] == "fp16"
    assert model_name in trt_rtx.GROUPED_MODELS
    assert model_name in grouped_launch.TENSORRT_MODELS
    # CoreML uses coreml_graph's default CPUAndGPU FP32 path (not CPU fallback).
    assert model_name not in coreml.CPU_MODELS
    assert coreml_graph.compute_units(model_name) == coreml_graph.DEFAULT_COMPUTE_UNITS


# --------------------------------------------------------------------------------
# 729 -> 5 and 729 -> 2 geometry conversions
# --------------------------------------------------------------------------------
def test_convert_729_to_5_iris_and_mean_eyes_variants():
    pts = np.zeros((729, 2), dtype=np.float32)
    pts[faceutil.LANDMARK_729_EYE_LEFT_IRIS] = (100.0, 120.0)
    pts[faceutil.LANDMARK_729_EYE_RIGHT_IRIS] = (200.0, 120.0)
    pts[faceutil.LANDMARK_729_EYE_LEFT_CORNERS] = [(85.0, 124.0), (115.0, 124.0)]
    pts[faceutil.LANDMARK_729_EYE_RIGHT_CORNERS] = [(185.0, 124.0), (215.0, 124.0)]
    pts[faceutil.LANDMARK_729_NOSE_TIP] = (150.0, 175.0)
    pts[faceutil.LANDMARK_729_LIP_LEFT] = (115.0, 220.0)
    pts[faceutil.LANDMARK_729_LIP_RIGHT] = (185.0, 220.0)
    scores = np.full(729, 0.9, dtype=np.float32)
    scores[faceutil.LANDMARK_729_NOSE_TIP] = 0.75

    kps5, sc5 = faceutil.convert_face_landmark_729_to_5(
        pts, scores, use_mean_eyes=False
    )
    assert kps5.shape == (5, 2)
    assert sc5.shape == (5,)
    np.testing.assert_allclose(kps5[0], (100.0, 120.0))
    np.testing.assert_allclose(kps5[1], (200.0, 120.0))
    np.testing.assert_allclose(kps5[2], (150.0, 175.0))
    np.testing.assert_allclose(kps5[3], (115.0, 220.0))
    np.testing.assert_allclose(kps5[4], (185.0, 220.0))
    np.testing.assert_allclose(sc5[2], 0.75)

    # Generic x_to_5 dispatch routes 729 identically
    dispatched = faceutil.convert_face_landmark_x_to_5(
        pts, pts_score=scores, use_mean_eyes=False
    )
    np.testing.assert_allclose(dispatched, kps5)

    # use_mean_eyes shifts eye corners slightly upward (toward eyebrow) via compensation
    kps5_mean, _ = faceutil.convert_face_landmark_729_to_5(
        pts, scores, use_mean_eyes=True
    )
    assert kps5_mean[0, 1] < 124.0
    assert kps5_mean[1, 1] < 124.0
    np.testing.assert_allclose(kps5_mean[0, 0], 100.0, atol=1e-4)
    np.testing.assert_allclose(kps5_mean[1, 0], 200.0, atol=1e-4)


def test_parse_pt2_from_pt729_handles_729_without_falling_back_to_101():
    pts = np.zeros((729, 2), dtype=np.float32)
    pts[faceutil.LANDMARK_729_EYE_LEFT_IRIS] = (100.0, 100.0)
    pts[faceutil.LANDMARK_729_EYE_RIGHT_IRIS] = (200.0, 100.0)
    pts[faceutil.LANDMARK_729_LIP_LEFT] = (120.0, 200.0)
    pts[faceutil.LANDMARK_729_LIP_RIGHT] = (180.0, 200.0)

    pt2_lip = faceutil.parse_pt2_from_pt_x(pts, use_lip=True)
    np.testing.assert_allclose(pt2_lip[0], (150.0, 100.0))
    np.testing.assert_allclose(pt2_lip[1], (150.0, 200.0))

    pt2_eyes = faceutil.parse_pt2_from_pt729(pts, use_lip=False)
    np.testing.assert_allclose(pt2_eyes[0], (100.0, 100.0))
    np.testing.assert_allclose(pt2_eyes[1], (200.0, 100.0))


# --------------------------------------------------------------------------------
# Detector behavior
# --------------------------------------------------------------------------------
@pytest.mark.parametrize(("mode", "model_name", "_filename"), GLR_VARIANTS)
def test_glr729_uses_448_crop_scale_1_20_and_ignores_from_points(
    mode, model_name, _filename
):
    inst = _detectors()
    calls: list = []
    _stub_crop(inst, calls)
    seen: list = []

    def fake_run(name, feed, outs):
        seen.append((name, list(feed), list(outs), tuple(feed["image"].shape)))
        return [
            np.full((1, 729, 2), 200.0, dtype=np.float32),
            np.full((1, 729, 1), 4.0, dtype=np.float32),
        ]

    inst._run_onnx_binding = fake_run  # type: ignore[method-assign]
    fn = inst.detector_map[mode]["function"]
    kps5, kps, scores = fn(
        torch.zeros(3, 512, 512),
        np.array([50, 50, 350, 350], dtype=np.float32),
        det_kpss=np.zeros((5, 2), dtype=np.float32),
        from_points=True,
    )

    assert calls == [
        {
            "from_points": False,
            "target_size": 448,
            "scale": 1.20,
            "warp_mode": None,
            "fallback_roll_deg": None,
        }
    ]
    assert seen == [
        (
            model_name,
            ["image"],
            ["landmarks_pixel", "landmarks_variances"],
            (1, 3, 448, 448),
        )
    ]
    assert kps5.shape == (5, 2)
    assert kps.shape == (729, 2)
    assert scores.shape == (729,)
    # var = 4.0 -> 1 / (1 + 4 / 144) = 0.97297
    np.testing.assert_allclose(scores, 1.0 / (1.0 + 4.0 / 144.0), atol=1e-5)


@pytest.mark.parametrize(("mode", "_model_name", "_filename"), GLR_VARIANTS)
def test_glr729_forwards_use_mean_eyes_and_handles_high_or_inf_variance(
    mode, _model_name, _filename
):
    inst = _detectors()
    _stub_crop(inst, [])

    # High / +inf variance (e.g., FP16 overflow on blank noise) maps safely to near-0
    # confidence and is cleanly rejected when LandmarkDetectScoreSlider is 0.5.
    bad_vars = np.full((1, 729, 1), 2500.0, dtype=np.float32)
    bad_vars[0, :15, 0] = np.inf
    inst._run_onnx_binding = lambda *a, **k: [  # type: ignore[method-assign]
        np.full((1, 729, 2), 200.0, dtype=np.float32),
        bad_vars,
    ]
    kps5_bad, kps_bad, scores_bad = inst.run_detect_landmark(
        torch.zeros(3, 512, 512),
        np.array([50, 50, 350, 350], dtype=np.float32),
        None,
        detect_mode=mode,
        score=0.5,
    )
    assert len(kps5_bad) == 0 and len(kps_bad) == 0 and len(scores_bad) == 0

    # Low variance (sigma = 1.5 px -> var = 2.25 -> score ~= 0.985) passes even at 0.9
    # and passes FaceDetectors.should_replace_kps5.
    inst._run_onnx_binding = lambda *a, **k: [  # type: ignore[method-assign]
        np.full((1, 729, 2), 200.0, dtype=np.float32),
        np.full((1, 729, 1), 2.25, dtype=np.float32),
    ]
    with patch(
        "app.processors.face_landmark_detectors.faceutil.convert_face_landmark_729_to_5",
        wraps=faceutil.convert_face_landmark_729_to_5,
    ) as spy:
        kps5_ok, kps_ok, scores_ok = inst.run_detect_landmark(
            torch.zeros(3, 512, 512),
            np.array([50, 50, 350, 350], dtype=np.float32),
            None,
            detect_mode=mode,
            score=0.9,
            use_mean_eyes=True,
        )
        assert spy.call_count == 1
        assert spy.call_args.kwargs.get("use_mean_eyes") is True
    assert len(kps5_ok) == 5 and len(kps_ok) == 729
    assert float(np.mean(scores_ok)) > 0.95
    assert FaceDetectors.should_replace_kps5(mode, scores_ok) is True
    assert (
        FaceDetectors.should_replace_kps5(mode, np.full(729, 0.05, dtype=np.float32))
        is False
    )


# --------------------------------------------------------------------------------
# Apple Silicon CoreML graph preparation compatibility
# --------------------------------------------------------------------------------
def test_coreml_graph_optimizes_glr_pattern_preserving_parity():
    """Verify coreml_graph.optimize_for_coreml rewrites GLR's MatMul+Add bias into
    MatMul+Sub (avoiding slow CoreML Gemm text weights) while keeping opset-20
    Gelu(tanh), opset-18 ReduceMean, Sign, Where, and Exp numerically identical."""
    rng = np.random.default_rng(7)
    w = numpy_helper.from_array(rng.normal(size=(4, 4)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.normal(size=(4,)).astype(np.float32), "b")
    axes = numpy_helper.from_array(np.array([-1], dtype=np.int64), "axes")
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), "one")
    two = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two")
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"]),
            helper.make_node("Add", ["mm", "b"], ["fc"]),
            helper.make_node("Gelu", ["fc"], ["g"], approximate="tanh"),
            helper.make_node("ReduceMean", ["g", "axes"], ["rm"], keepdims=1),
            helper.make_node("Abs", ["g"], ["ag"]),
            helper.make_node("Min", ["ag", "two"], ["mg"]),
            helper.make_node("Sign", ["g"], ["sg"]),
            helper.make_node("Sub", ["two", "mg"], ["den"]),
            helper.make_node("Div", ["sg", "den"], ["unb"]),
            helper.make_node("LessOrEqual", ["ag", "one"], ["cond"]),
            helper.make_node("Where", ["cond", "g", "unb"], ["lm"]),
            helper.make_node("Exp", ["rm"], ["var"]),
        ],
        "mini_glr_coreml",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4])],
        [
            helper.make_tensor_value_info("lm", TensorProto.FLOAT, [1, 3, 4]),
            helper.make_tensor_value_info("var", TensorProto.FLOAT, [1, 3, 1]),
        ],
        [w, b, axes, one, two],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 9
    model = onnx.shape_inference.infer_shapes(model)

    prepared = coreml_graph.optimize_for_coreml(model)
    ops = [n.op_type for n in prepared.graph.node]
    assert "Gemm" not in ops
    assert "Gelu" in ops
    # MatMul + 1D bias Add is rewritten to Sub(-bias) for fast CoreML weight loading.
    assert "Add" not in ops

    x = rng.normal(size=(1, 3, 4)).astype(np.float32)
    s_orig = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    s_prep = ort.InferenceSession(
        prepared.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    lm0, v0 = s_orig.run(None, {"x": x})
    lm1, v1 = s_prep.run(None, {"x": x})
    np.testing.assert_allclose(lm1, lm0, atol=1e-5)
    np.testing.assert_allclose(v1, v0, atol=1e-5)
