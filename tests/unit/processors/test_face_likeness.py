"""Unit tests for the single-frame Face Similarity / Likeness Meter."""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from app.processors import face_likeness as fl
from app.processors.models_data import (
    bf16_safe_models_list,
    fp16_safe_models_list,
    models_list,
    trt_rtx_models,
)
from app.processors.trt_model_catalog import (
    CATEGORY_FACE_RECOGNITION,
    SAFETY_UNAUDITED,
    get_trt_model_entry,
)
from app.processors.utils import trt_rtx


# ---------------------------------------------------------------------------
# Helpers & fake sessions
# ---------------------------------------------------------------------------


class _FakeIO:
    def __init__(self, name: str, shape: tuple[Any, ...]):
        self.name = name
        self.shape = shape


class _FakeOrtSession:
    """Deterministic fake ORT session returning embeddings keyed by image mean."""

    def __init__(
        self,
        *,
        dual_input: bool = False,
        raise_on_run: Exception | None = None,
        emb_fn=None,
    ):
        self.dual_input = dual_input
        self.raise_on_run = raise_on_run
        self.emb_fn = emb_fn
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self):
        if self.dual_input:
            return [
                _FakeIO("image", ("batch", 3, 112, 112)),
                _FakeIO("keypoints", ("batch", 5, 2)),
            ]
        return [_FakeIO("input.1", (1, 3, 112, 112))]

    def get_outputs(self):
        return [_FakeIO("embedding", ("batch", 512))]

    def run(self, output_names, feed_dict):
        self.calls.append({k: v.copy() for k, v in feed_dict.items()})
        if self.raise_on_run is not None:
            raise self.raise_on_run
        img = next(iter(feed_dict.values()))
        if self.emb_fn is not None:
            vec = np.asarray(self.emb_fn(img, feed_dict), dtype=np.float32)
        else:
            # Deterministic direction driven by channel means
            ch = img[0].mean(axis=(1, 2)).astype(np.float32)
            vec = np.zeros((512,), dtype=np.float32)
            vec[0] = ch[0] + 2.0
            vec[1] = ch[1] + 2.0
            vec[2] = ch[2] + 2.0
        return [vec.reshape(1, 512)]


class _FakeModelsProcessor:
    """Minimal ModelsProcessor double that enforces KeepModelsAliveToggle like production."""

    def __init__(
        self,
        sessions: dict[str, Any],
        *,
        preloaded: set[str] | None = None,
        keep_models_alive: bool = False,
    ):
        self._sessions = dict(sessions)
        self.models: dict[str, Any] = {
            name: (sessions[name] if preloaded and name in preloaded else None)
            for name in sessions
        }
        self.models_path: dict[str, str] = {
            name: f"/fake/{name}.onnx" for name in sessions
        }
        self.model_lock = threading.RLock()
        self.device_type = "cpu"
        self.device = "cpu"
        self.binding_device_id = 0
        self.force_unload_in_progress = False
        self.main_window = SimpleNamespace(
            control={"KeepModelsAliveToggle": keep_models_alive},
            function_worker=None,
        )
        self.load_calls: list[str] = []
        self.unload_calls: list[tuple[str, bool, bool]] = []

    @contextlib.contextmanager
    def _force_unload_scope(self):
        prev = self.force_unload_in_progress
        self.force_unload_in_progress = True
        try:
            yield
        finally:
            self.force_unload_in_progress = prev

    def load_model(self, model_name: str):
        self.load_calls.append(model_name)
        sess = self._sessions.get(model_name)
        self.models[model_name] = sess
        return sess

    def unload_model(self, model_name: str, force_immediate: bool = False):
        self.unload_calls.append(
            (model_name, bool(force_immediate), bool(self.force_unload_in_progress))
        )
        # Mirror production KeepModelsAliveToggle behavior in ModelsProcessor.unload_model
        if not self.force_unload_in_progress and self.main_window.control.get(
            "KeepModelsAliveToggle", False
        ):
            return
        self.models[model_name] = None


def _solid_crop(r: int, g: int, b: int) -> np.ndarray:
    crop = np.empty((112, 112, 3), dtype=np.uint8)
    crop[:, :, 0] = r
    crop[:, :, 1] = g
    crop[:, :, 2] = b
    return crop


def _make_basis_emb_fn():
    """Map uniform RGB crops onto clean orthogonal unit vectors."""

    def _fn(img, _feed):
        # img is normalized to [-1, 1]; recover approximate [0, 255]
        rgb = (img[0].mean(axis=(1, 2)) + 1.0) * 127.5
        vec = np.zeros(512, dtype=np.float32)
        if rgb[0] > 200 and rgb[1] < 50:  # red -> e0
            vec[0] = 1.0
        elif rgb[1] > 200 and rgb[0] < 50:  # green -> e1
            vec[1] = 1.0
        elif rgb[2] > 200 and rgb[0] < 50:  # blue -> e2
            vec[2] = 1.0
        else:  # blended -> 0.8*e0 + 0.6*e1 (unit norm)
            vec[0] = 0.8
            vec[1] = 0.6
        return vec

    return _fn


# ---------------------------------------------------------------------------
# 1. Registration, catalog, TRT-RTX & download_models.py tests
# ---------------------------------------------------------------------------


def test_adaface_models_registered_as_standard_fp32_rtx_and_in_catalog():
    from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA

    # AdaFace ViT-Base (WebFace12M) is the default independent likeness evaluator
    assert fl.resolve_likeness_model(None) == (
        fl.LIKENESS_OPTION_ADAFACE_WF12M,
        "AdaFaceViTBaseWebFace12M",
    )
    settings_spec = SETTINGS_LAYOUT_DATA["Detectors"]["FaceLikenessModelSelection"]
    assert settings_spec["default"] == fl.LIKENESS_OPTION_ADAFACE_WF12M
    assert settings_spec["options"][0] == fl.LIKENESS_OPTION_ADAFACE_WF12M

    by_name = {m["model_name"]: m for m in models_list}
    for name in ("AdaFaceViTBaseWebFace12M", "AdaFaceViTBaseWebFace4M"):
        assert name in by_name
        entry = by_name[name]
        assert not entry.get("optional")
        assert "Glat0s/CVLface-onnx/releases/download/v1.0.0/" in entry["url"]
        assert len(entry["hash"]) == 64

        # Must remain locked to FP32 (excluded from FP16 and BF16 whitelists)
        assert name not in fp16_safe_models_list
        assert name not in bf16_safe_models_list

        # Must be registered for TensorRT-RTX (FP32) + fixed batch=1 + TRT catalog
        assert trt_rtx_models.get(name) == "fp32"
        assert trt_rtx.FIXED_SIZES.get(name) == {"batch": 1}

        cat = get_trt_model_entry(name)
        assert cat is not None
        assert cat.category == CATEGORY_FACE_RECOGNITION
        assert cat.is_default_selected is False
        assert cat.audit.safety_tier == SAFETY_UNAUDITED


def test_download_models_includes_adaface_entries(monkeypatch):
    import download_models

    downloaded: list[str] = []
    monkeypatch.setattr(
        download_models,
        "download_file",
        lambda name, *args, **kwargs: downloaded.append(name) or True,
    )
    monkeypatch.setattr(
        download_models,
        "download_multipart_zip_model",
        lambda data, **kwargs: downloaded.append(data["model_name"]) or True,
    )

    rc = download_models.main()
    assert rc == 0
    assert "AdaFaceViTBaseWebFace12M" in downloaded
    assert "AdaFaceViTBaseWebFace4M" in downloaded
    assert "Inswapper128ArcFace" in downloaded


def test_missing_model_file_returns_clear_error_without_downloading(monkeypatch):
    mp = _FakeModelsProcessor({"AdaFaceViTBaseWebFace12M": None}, preloaded=set())
    monkeypatch.setattr(fl.os.path, "isfile", lambda _p: False)

    session, err = fl._get_or_load_session("AdaFaceViTBaseWebFace12M", mp, {}, {})
    assert session is None
    assert "download_models.py" in err


# ---------------------------------------------------------------------------
# 2. Preprocessing, alignment & badge/tooltip formatting tests
# ---------------------------------------------------------------------------


def test_preprocessing_and_alignment_contracts():
    # Pixel normalization range
    black = _solid_crop(0, 0, 0)
    white = _solid_crop(255, 255, 255)
    t_black = fl.preprocess_112_rgb_to_nchw_float(black)
    t_white = fl.preprocess_112_rgb_to_nchw_float(white)
    assert t_black.shape == (1, 3, 112, 112)
    assert t_black.dtype == np.float32
    assert np.allclose(t_black, -1.0, atol=1e-6)
    assert np.allclose(t_white, 1.0, atol=1e-6)

    # Alignment on CPU numpy & PyTorch tensor
    frame_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
    kps = fl.ARCFACE_REF_KPS_112.copy() + np.array([50.0, 40.0], dtype=np.float32)

    res_np = fl.align_numpy_rgb_to_112(frame_rgb, kps)
    assert res_np is not None
    crop_np, kps_norm_np = res_np
    assert crop_np.shape == (112, 112, 3) and crop_np.dtype == np.uint8
    assert kps_norm_np.shape == (5, 2)
    assert float(kps_norm_np.min()) >= 0.0 and float(kps_norm_np.max()) <= 1.0

    img_chw = torch.from_numpy(frame_rgb).permute(2, 0, 1)
    res_t = fl.align_tensor_to_112_rgb(img_chw, kps)
    assert res_t is not None
    crop_t, kps_norm_t = res_t
    assert crop_t.shape == (112, 112, 3) and crop_t.dtype == np.uint8
    assert np.allclose(kps_norm_t, fl.CANONICAL_KPS_NORM_112, atol=1e-3)


def test_flip_112_crop_and_kps_mirrors_pixels_and_swaps_lr_landmarks():
    crop = np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3)
    kps = np.array(
        [
            [0.30, 0.45],  # LE
            [0.72, 0.46],  # RE
            [0.52, 0.64],  # Nose
            [0.36, 0.82],  # LM
            [0.66, 0.81],  # RM
        ],
        dtype=np.float32,
    )
    fcrop, fkps = fl.flip_112_crop_and_kps(crop, kps)
    assert np.array_equal(fcrop[:, 0, :], crop[:, -1, :])
    # LE gets mirrored RE (1 - 0.72 = 0.28, 0.46), RE gets mirrored LE (0.70, 0.45)
    assert np.allclose(fkps[0], [0.28, 0.46], atol=1e-6)
    assert np.allclose(fkps[1], [0.70, 0.45], atol=1e-6)
    assert np.allclose(fkps[2], [0.48, 0.64], atol=1e-6)
    assert np.allclose(fkps[3], [0.34, 0.81], atol=1e-6)
    assert np.allclose(fkps[4], [0.64, 0.82], atol=1e-6)


def test_cosine_tiers_and_frame_result_formatting():
    assert fl.cosine_to_percent(-0.4) == 0.0
    assert fl.cosine_to_percent(0.0) == 0.0
    assert fl.cosine_to_percent(0.625) == pytest.approx(62.5)
    assert fl.cosine_to_percent(1.2) == 100.0

    assert fl.classify_likeness_tier(None) == "neutral"
    assert fl.classify_likeness_tier(20.0) == "low"
    assert fl.classify_likeness_tier(35.0) == "medium"
    assert fl.classify_likeness_tier(46.0) == "good"
    assert fl.classify_likeness_tier(60.0) == "high"

    assert "Low" in fl.describe_likeness_band(25.0)
    assert "Fair" in fl.describe_likeness_band(40.0)
    assert "Moderate" in fl.describe_likeness_band(50.0)
    assert "Good" in fl.describe_likeness_band(58.0)
    assert "Strong" in fl.describe_likeness_band(68.0)

    r1 = fl.FaceLikenessFaceResult(
        target_face_id="face-a",
        evaluator_label=fl.LIKENESS_OPTION_ADAFACE_WF12M,
        evaluator_model_name="AdaFaceViTBaseWebFace12M",
        source_likeness_pct=68.4,
        source_count=3,
        source_mean_pct=62.1,
        best_source_pct=74.2,
        best_source_label="front.jpg",
        worst_source_pct=51.0,
        worst_source_label="profile.jpg",
        original_retention_pct=19.5,
        swap_model_name="Inswapper128",
    )
    r2 = fl.FaceLikenessFaceResult(
        target_face_id="face-b",
        evaluator_label=fl.LIKENESS_OPTION_ADAFACE_WF12M,
        evaluator_model_name="AdaFaceViTBaseWebFace12M",
        source_likeness_pct=41.2,
        source_count=1,
        best_source_pct=41.2,
        best_source_label="other.jpg",
        original_retention_pct=33.0,
    )
    frame_res = fl.FaceLikenessFrameResult(
        frame_number=42,
        requested_evaluator_label=fl.LIKENESS_OPTION_ADAFACE_WF12M,
        requested_evaluator_model_name="AdaFaceViTBaseWebFace12M",
        faces=[r1, r2],
    )

    assert frame_res.format_badge_text("face-a") == "Likeness: 68%"
    assert frame_res.format_badge_tier("face-a") == "high"
    assert frame_res.format_badge_text("face-b") == "Likeness: 41%"
    assert frame_res.format_badge_tier("face-b") == "medium"

    tip = frame_res.format_tooltip_text("face-a")
    assert "AdaFace ViT-Base (WebFace12M)" in tip
    assert "Strong (above real-photo median)" in tip
    assert "centroid of 3 source photos" in tip
    assert "Photo avg:   62.1%" in tip
    assert "front.jpg" in tip
    assert "profile.jpg" in tip
    assert "Original Target Retention: 19.5%" in tip
    assert "All swapped faces (2):" in tip
    assert "flip-TTA" in tip


# ---------------------------------------------------------------------------
# 3. Strict VRAM unloading & multi-photo scoring tests
# ---------------------------------------------------------------------------


def test_adaface_kprpe_scores_multi_photo_and_strictly_unloads_even_with_keep_alive():
    sess = _FakeOrtSession(dual_input=True, emb_fn=_make_basis_emb_fn())
    mp = _FakeModelsProcessor(
        {"AdaFaceViTBaseWebFace12M": sess},
        preloaded=set(),
        keep_models_alive=True,  # CRITICAL: must STILL unload!
    )
    # Two source photos (red -> e0, green -> e1); swapped is blended (0.8*e0 + 0.6*e1); orig is blue (e2)
    # Note: InputFaceCardButton.cropped_face is BGR uint8!
    card1 = SimpleNamespace(
        media_path="alice_front.png",
        cropped_face=_solid_crop(0, 0, 255),  # BGR -> RGB (255, 0, 0) red -> e0
        embedding_store={},
        _crop_is_ffhq_aligned=False,
    )
    card2 = SimpleNamespace(
        media_path="alice_side.png",
        cropped_face=_solid_crop(0, 255, 0),  # BGR -> RGB (0, 255, 0) green -> e1
        embedding_store={},
        _crop_is_ffhq_aligned=False,
    )
    target_face = SimpleNamespace(
        face_id="tf-1",
        assigned_input_faces={"in-1": {}, "in-2": {}},
        assigned_merged_embeddings={},
    )
    mw = SimpleNamespace(
        models_processor=mp,
        function_worker=None,
        input_faces={"in-1": card1, "in-2": card2},
        merged_embeddings={},
        target_faces={"tf-1": target_face},
        control={"KeepModelsAliveToggle": True},
    )

    sample = fl.FaceLikenessSample(
        target_face_id="tf-1",
        swapped_crop_rgb_112=_solid_crop(120, 120, 120),  # -> 0.8*e0 + 0.6*e1
        swapped_kps_norm=fl.CANONICAL_KPS_NORM_112.copy(),
        orig_crop_rgb_112=_solid_crop(0, 0, 255),  # blue -> e2 (dot = 0)
        orig_kps_norm=fl.CANONICAL_KPS_NORM_112.copy(),
        swap_model_name="Inswapper128",
    )

    res = fl.evaluate_frame_likeness(
        [sample],
        frame_number=10,
        main_window=mw,
        control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_ADAFACE_WF12M},
    )

    assert len(res.faces) == 1
    face = res.faces[0]
    assert face.evaluator_model_name == "AdaFaceViTBaseWebFace12M"
    # Pairwise dots: dot(0.8*e0 + 0.6*e1, e0) = 80%, dot(..., e1) = 60% -> photo avg = 70%.
    # Normalized source centroid = (e0 + e1) / sqrt(2) -> dot = (0.8 + 0.6) / sqrt(2) = 98.9949%.
    expected_centroid_pct = (0.8 + 0.6) / np.sqrt(2.0) * 100.0
    assert face.source_likeness_pct == pytest.approx(expected_centroid_pct, abs=1e-3)
    assert face.source_mean_pct == pytest.approx(70.0, abs=1e-3)
    assert face.best_source_pct == pytest.approx(80.0, abs=1e-3)
    assert face.best_source_label == "alice_front.png"
    assert face.worst_source_pct == pytest.approx(60.0, abs=1e-3)
    assert face.worst_source_label == "alice_side.png"
    assert face.original_retention_pct == pytest.approx(0.0, abs=1e-3)

    # Verify keypoints input was supplied to KP-RPE model in [0, 1] for both orig & flipped TTA calls
    assert all("keypoints" in call for call in sess.calls)
    for call in sess.calls:
        kps_in = call["keypoints"]
        assert kps_in.shape == (1, 5, 2)
        assert float(kps_in.min()) >= 0.0 and float(kps_in.max()) <= 1.0

    # STRICT VRAM UNLOAD CHECK: model is None despite KeepModelsAliveToggle=True
    assert mp.models["AdaFaceViTBaseWebFace12M"] is None
    assert ("AdaFaceViTBaseWebFace12M", True, True) in mp.unload_calls

    # Second call should reuse cached TTA source embeddings on card1 & card2
    # (only 4 inference calls: swapped + flipped swapped + orig + flipped orig)
    calls_before = len(sess.calls)
    res2 = fl.evaluate_frame_likeness(
        [sample],
        frame_number=11,
        main_window=mw,
        control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_ADAFACE_WF12M},
    )
    assert res2.faces[0].source_likeness_pct == pytest.approx(
        expected_centroid_pct, abs=1e-3
    )
    assert len(sess.calls) - calls_before == 4
    assert mp.models["AdaFaceViTBaseWebFace12M"] is None


def test_adaface_unloads_in_finally_even_when_inference_raises():
    sess = _FakeOrtSession(dual_input=True, raise_on_run=RuntimeError("boom"))
    mp = _FakeModelsProcessor(
        {"AdaFaceViTBaseWebFace12M": sess}, keep_models_alive=True
    )

    card = SimpleNamespace(
        media_path="p.png",
        cropped_face=_solid_crop(0, 0, 255),
        embedding_store={},
        _crop_is_ffhq_aligned=False,
    )
    mw = SimpleNamespace(
        models_processor=mp,
        function_worker=None,
        input_faces={"in-1": card},
        merged_embeddings={},
        target_faces={
            "tf-1": SimpleNamespace(
                face_id="tf-1",
                assigned_input_faces={"in-1": {}},
                assigned_merged_embeddings={},
            )
        },
        control={"KeepModelsAliveToggle": True},
    )
    sample = fl.FaceLikenessSample(
        target_face_id="tf-1",
        swapped_crop_rgb_112=_solid_crop(120, 120, 120),
        swapped_kps_norm=fl.CANONICAL_KPS_NORM_112.copy(),
    )

    with pytest.raises(RuntimeError, match="boom"):
        fl.evaluate_frame_likeness(
            [sample],
            frame_number=1,
            main_window=mw,
            control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_ADAFACE_WF12M},
        )

    assert mp.models["AdaFaceViTBaseWebFace12M"] is None
    assert ("AdaFaceViTBaseWebFace12M", True, True) in mp.unload_calls


def test_option_a_unloads_when_newly_loaded_and_keeps_when_preloaded():
    sess = _FakeOrtSession(dual_input=False, emb_fn=_make_basis_emb_fn())

    e0 = np.zeros(512, dtype=np.float32)
    e0[0] = 1.0
    card = SimpleNamespace(
        media_path="src.png",
        cropped_face=_solid_crop(0, 0, 255),
        embedding_store={"Inswapper128ArcFace": e0},
        _crop_is_ffhq_aligned=False,
    )
    target_face = SimpleNamespace(
        face_id="tf-1",
        assigned_input_faces={"in-1": card.embedding_store},
        assigned_merged_embeddings={},
    )
    sample = fl.FaceLikenessSample(
        target_face_id="tf-1",
        swapped_crop_rgb_112=_solid_crop(120, 120, 120),  # 0.8*e0 + 0.6*e1
        swapped_kps_norm=fl.CANONICAL_KPS_NORM_112.copy(),
    )

    # Case 1: NOT preloaded (e.g. CSCS/SimSwap user) -> MUST unload after scoring
    mp_cold = _FakeModelsProcessor(
        {"Inswapper128ArcFace": sess}, preloaded=set(), keep_models_alive=True
    )
    mw_cold = SimpleNamespace(
        models_processor=mp_cold,
        function_worker=None,
        input_faces={"in-1": card},
        merged_embeddings={},
        target_faces={"tf-1": target_face},
        control={"KeepModelsAliveToggle": True},
    )
    res_cold = fl.evaluate_frame_likeness(
        [sample],
        frame_number=1,
        main_window=mw_cold,
        control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_FAST_ARCFACE},
    )
    assert res_cold.faces[0].source_likeness_pct == pytest.approx(80.0, abs=1e-3)
    assert mp_cold.models["Inswapper128ArcFace"] is None

    # Case 2: ALREADY preloaded (Inswapper user) -> MUST stay loaded
    mp_warm = _FakeModelsProcessor(
        {"Inswapper128ArcFace": sess},
        preloaded={"Inswapper128ArcFace"},
        keep_models_alive=False,
    )
    mw_warm = SimpleNamespace(
        models_processor=mp_warm,
        function_worker=None,
        input_faces={"in-1": card},
        merged_embeddings={},
        target_faces={"tf-1": target_face},
        control={"KeepModelsAliveToggle": False},
    )
    res_warm = fl.evaluate_frame_likeness(
        [sample],
        frame_number=2,
        main_window=mw_warm,
        control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_FAST_ARCFACE},
    )
    assert res_warm.faces[0].source_likeness_pct == pytest.approx(80.0, abs=1e-3)
    assert mp_warm.models["Inswapper128ArcFace"] is sess
    assert mp_warm.unload_calls == []


def test_embedding_only_card_falls_back_from_adaface_to_arcface():
    arc_sess = _FakeOrtSession(dual_input=False, emb_fn=_make_basis_emb_fn())
    ada_sess = _FakeOrtSession(dual_input=True, emb_fn=_make_basis_emb_fn())
    mp = _FakeModelsProcessor(
        {
            "Inswapper128ArcFace": arc_sess,
            "AdaFaceViTBaseWebFace12M": ada_sess,
        },
        preloaded=set(),
    )

    e0 = np.zeros(512, dtype=np.float32)
    e0[0] = 1.0
    target_face = SimpleNamespace(
        face_id="tf-emb",
        assigned_input_faces={},
        assigned_merged_embeddings={"emb-1": {"Inswapper128ArcFace": e0}},
    )
    mw = SimpleNamespace(
        models_processor=mp,
        function_worker=None,
        input_faces={},
        merged_embeddings={"emb-1": SimpleNamespace(embedding_name="SavedHero")},
        target_faces={"tf-emb": target_face},
        control={},
    )
    sample = fl.FaceLikenessSample(
        target_face_id="tf-emb",
        swapped_crop_rgb_112=_solid_crop(120, 120, 120),  # 0.8*e0 + 0.6*e1
        swapped_kps_norm=fl.CANONICAL_KPS_NORM_112.copy(),
    )

    res = fl.evaluate_frame_likeness(
        [sample],
        frame_number=5,
        main_window=mw,
        control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_ADAFACE_WF12M},
    )

    assert len(res.faces) == 1
    face = res.faces[0]
    assert face.evaluator_model_name == "Inswapper128ArcFace"
    assert face.source_likeness_pct == pytest.approx(80.0, abs=1e-3)
    assert "Fell back to Inswapper ArcFace" in face.fallback_note
    # AdaFace was never needlessly loaded; temporary Inswapper128ArcFace was unloaded
    assert "AdaFaceViTBaseWebFace12M" not in mp.load_calls
    assert mp.models["Inswapper128ArcFace"] is None


# ---------------------------------------------------------------------------
# 4. Worker gating & deduplication tests
# ---------------------------------------------------------------------------


def test_frame_worker_likeness_gating_and_dedup():
    from app.processors.workers.frame_worker import FrameWorker

    worker = FrameWorker.__new__(FrameWorker)
    worker.is_single_frame = False
    worker._likeness_samples = []
    worker._likeness_seen_face_ids = set()
    worker.local_control_state_from_feeder = {"is_face_likeness_enabled": True}
    worker.main_window = SimpleNamespace(view_face_likeness_enabled=True)

    # Pool workers (playback/recording) MUST NEVER capture likeness samples
    assert worker.is_likeness_capture_active() is False

    # Single-frame preview captures once per target_face_id (VR L/R eye deduplication)
    worker.is_single_frame = True
    assert worker.is_likeness_capture_active() is True
    assert (
        worker.is_likeness_capture_active({"is_face_likeness_enabled": False}) is False
    )

    img_chw = torch.full((3, 256, 256), 120, dtype=torch.uint8)
    kps = fl.ARCFACE_REF_KPS_112.copy() + np.array([40.0, 40.0], dtype=np.float32)

    worker.record_likeness_sample(
        "tf-1",
        img_chw,
        kps,
        orig_img_chw=img_chw,
        orig_kps_5=kps,
        swap_model_name="Inswapper128",
    )
    worker.record_likeness_sample(
        "tf-1",
        img_chw,
        kps,
        orig_img_chw=img_chw,
        orig_kps_5=kps,
        swap_model_name="Inswapper128",
    )
    assert len(worker._likeness_samples) == 1
    assert worker._likeness_samples[0].swapped_crop_rgb_112.shape == (112, 112, 3)


def test_handle_face_likeness_model_change_refreshes_only_when_enabled(monkeypatch):
    from app.ui.widgets.actions import control_actions

    refreshes: list[bool] = []
    monkeypatch.setattr(
        control_actions.common_widget_actions,
        "refresh_frame",
        lambda _mw: refreshes.append(True),
    )

    display_refreshes: list[bool] = []
    mp = _FakeModelsProcessor(
        {"AdaFaceViTBaseWebFace12M": _FakeOrtSession(dual_input=True)},
        preloaded={"AdaFaceViTBaseWebFace12M"},
        keep_models_alive=True,
    )
    mw = SimpleNamespace(
        control={"FaceLikenessModelSelection": fl.LIKENESS_OPTION_FAST_ARCFACE},
        models_processor=mp,
        video_processor=SimpleNamespace(
            processing=False, recording=False, is_processing_segments=False
        ),
        view_face_likeness_enabled=False,
        _batch_update_in_progress=False,
        refresh_face_likeness_display=lambda: display_refreshes.append(True),
    )

    control_actions.handle_face_likeness_model_change(
        mw, fl.LIKENESS_OPTION_ADAFACE_WF12M
    )
    assert mw.control["FaceLikenessModelSelection"] == fl.LIKENESS_OPTION_ADAFACE_WF12M
    assert mp.models["AdaFaceViTBaseWebFace12M"] is None
    assert len(display_refreshes) == 1
    assert refreshes == []

    # When enabled and paused -> triggers single-frame refresh
    mw.view_face_likeness_enabled = True
    control_actions.handle_face_likeness_model_change(
        mw, fl.LIKENESS_OPTION_ADAFACE_WF4M
    )
    assert len(refreshes) == 1


def test_main_window_face_likeness_badge_updates_and_stale_generation_filtering(
    monkeypatch,
):
    from app.ui import main_ui

    class _FakeBtn:
        def __init__(self):
            self.text = ""
            self.tooltip = ""
            self.style = ""
            self.checked = False

        def setText(self, val):
            self.text = val

        def setToolTip(self, val):
            self.tooltip = val

        def setStyleSheet(self, val):
            self.style = val

        def isChecked(self):
            return self.checked

        def setChecked(self, val):
            self.checked = bool(val)

        def blockSignals(self, _b):
            return False

    monkeypatch.setattr(
        main_ui.common_widget_actions,
        "update_gpu_memory_progressbar",
        lambda _mw: None,
    )

    mw = main_ui.MainWindow.__new__(main_ui.MainWindow)
    mw.faceLikenessButton = _FakeBtn()
    mw.view_face_likeness_enabled = True
    mw._face_likeness_playback_paused = False
    mw._last_face_likeness_result = None
    mw.selected_target_face_id = "tf-1"
    mw.control = {"FaceLikenessModelSelection": fl.LIKENESS_OPTION_FAST_ARCFACE}
    mw.video_processor = SimpleNamespace(
        worker_pool_manager=SimpleNamespace(active_single_frame_request_generation=5)
    )

    res_fresh = fl.FaceLikenessFrameResult(
        frame_number=12,
        requested_evaluator_label=fl.LIKENESS_OPTION_FAST_ARCFACE,
        requested_evaluator_model_name="Inswapper128ArcFace",
        faces=[
            fl.FaceLikenessFaceResult(
                target_face_id="tf-1",
                evaluator_label=fl.LIKENESS_OPTION_FAST_ARCFACE,
                evaluator_model_name="Inswapper128ArcFace",
                source_likeness_pct=71.6,
                source_count=1,
            ),
            fl.FaceLikenessFaceResult(
                target_face_id="tf-2",
                evaluator_label=fl.LIKENESS_OPTION_FAST_ARCFACE,
                evaluator_model_name="Inswapper128ArcFace",
                source_likeness_pct=31.2,
                source_count=1,
            ),
        ],
    )

    # Stale generation (4 != 5) must be ignored
    mw._on_face_likeness_updated(4, res_fresh)
    assert mw._last_face_likeness_result is None

    # Matching generation (5) updates badge to Face 1 (72%, high -> #2ecc71)
    mw._on_face_likeness_updated(5, res_fresh)
    assert mw.faceLikenessButton.text == "Likeness: 72%"
    assert "#2ecc71" in mw.faceLikenessButton.style

    # Switching selected target face updates badge immediately without re-inference
    mw.selected_target_face_id = "tf-2"
    mw.refresh_face_likeness_display()
    assert mw.faceLikenessButton.text == "Likeness: 31%"
    assert "#e05252" in mw.faceLikenessButton.style

    # Playback pause indicator
    mw.set_face_likeness_playback_paused(True)
    assert mw.faceLikenessButton.text == "Likeness: ⏸"
    mw.set_face_likeness_playback_paused(False)
    assert mw.faceLikenessButton.text == "Likeness: 31%"


# ---------------------------------------------------------------------------
# 5. Optional real-ONNX smoke test (runs locally if exported AdaFace files exist)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_name", "filename"),
    [
        ("AdaFaceViTBaseWebFace12M", "adaface_vit_base_kprpe_webface12m.onnx"),
        ("AdaFaceViTBaseWebFace4M", "adaface_vit_base_webface4m.onnx"),
    ],
)
def test_real_exported_adaface_onnx_smoke(model_name, filename):
    onnxruntime = pytest.importorskip("onnxruntime")
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "model_assets" / filename,
        repo_root.parent / "CVLface-onnx" / "onnx_export" / "output" / filename,
    ]
    model_path = next((p for p in candidates if p.is_file()), None)
    if model_path is None:
        pytest.skip(f"Optional local AdaFace ONNX not present: {filename}")

    sess = onnxruntime.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    mp_cpu = SimpleNamespace(device_type="cpu", device="cpu", binding_device_id=0)
    rng = np.random.default_rng(42)
    crop_a = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)
    crop_b = rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8)

    emb_a1 = fl.run_likeness_embedding(
        model_name, sess, crop_a, fl.CANONICAL_KPS_NORM_112, mp_cpu
    )
    emb_a2 = fl.run_likeness_embedding(
        model_name, sess, crop_a, fl.CANONICAL_KPS_NORM_112, mp_cpu
    )
    emb_b = fl.run_likeness_embedding(
        model_name, sess, crop_b, fl.CANONICAL_KPS_NORM_112, mp_cpu
    )

    assert emb_a1 is not None and emb_a1.shape == (512,)
    assert np.isfinite(emb_a1).all()
    assert float(np.linalg.norm(emb_a1)) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(emb_a1, emb_a2)) == pytest.approx(1.0, abs=1e-5)
    assert emb_b is not None
    assert fl.cosine_to_percent(float(np.dot(emb_a1, emb_a1))) == pytest.approx(100.0)
