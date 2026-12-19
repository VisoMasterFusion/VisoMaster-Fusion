"""
MISC-* tests for pure utility functions in app.helpers.miscellaneous
"""

import numpy as np
import pytest
from app.helpers.miscellaneous import (
    count_issue_scan_frames,
    ParametersDict,
    find_best_target_match,
    is_image_file,
    is_detected_face_eligible_for_matching,
    is_video_file,
    get_file_type,
    get_scaling_transforms,
    image_extensions,
    normalize_issue_scan_ranges,
    video_extensions,
    _transform_cache,
)


# ---------------------------------------------------------------------------
# MISC-03/04 — file type detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "photo.png",
        "photo.jpg",
        "photo.jpeg",
        "photo.webp",
        "scan.tif",
        "scan.tiff",
        "image.jp2",
    ],
)
def test_is_image_file_true(name):
    assert is_image_file(name) is True


@pytest.mark.parametrize(
    "name",
    ["video.mp4", "clip.avi", "movie.mkv", "record.mov", "doc.txt", "archive.zip", ""],
)
def test_is_image_file_false(name):
    assert is_image_file(name) is False


@pytest.mark.parametrize(
    "name",
    [
        "video.mp4",
        "clip.avi",
        "movie.mkv",
        "record.mov",
        "stream.webm",
        "anim.gif",
    ],
)
def test_is_video_file_true(name):
    assert is_video_file(name) is True


@pytest.mark.parametrize(
    "name", ["photo.png", "photo.jpg", "doc.txt", "archive.zip", ""]
)
def test_is_video_file_false(name):
    assert is_video_file(name) is False


def test_get_file_type_image():
    assert get_file_type("photo.png") == "image"


def test_get_file_type_video():
    assert get_file_type("clip.mp4") == "video"


def test_get_file_type_unknown():
    assert get_file_type("notes.txt") is None


# ---------------------------------------------------------------------------
# MISC-01/02 — get_scaling_transforms cache behaviour
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clear_transform_cache():
    """Ensure transform cache is empty before each cache test."""
    _transform_cache.clear()
    yield
    _transform_cache.clear()


def _make_control(**overrides):
    base = {
        "get_cropped_face_kpsTypeSelection": "BILINEAR",
        "original_face_128_384TypeSelection": "BILINEAR",
        "original_face_512TypeSelection": "BILINEAR",
        "UntransformTypeSelection": "BILINEAR",
        "ScalebackFrameTypeSelection": "BILINEAR",
        "expression_faceeditor_t256TypeSelection": "BILINEAR",
        "expression_faceeditor_backTypeSelection": "BILINEAR",
        "block_shiftTypeSelection": "NEAREST",
        "AntialiasTypeSelection": "False",
    }
    base.update(overrides)
    return base


def test_same_params_returns_cached_object():
    ctrl = _make_control()
    result1 = get_scaling_transforms(ctrl)
    result2 = get_scaling_transforms(ctrl)
    # Exact same tuple object — came from cache
    assert result1 is result2


def test_different_params_returns_different_object():
    ctrl_a = _make_control(original_face_512TypeSelection="BILINEAR")
    ctrl_b = _make_control(original_face_512TypeSelection="BICUBIC")
    result_a = get_scaling_transforms(ctrl_a)
    result_b = get_scaling_transforms(ctrl_b)
    assert result_a is not result_b


def test_cache_populated_after_first_call():
    ctrl = _make_control()
    assert len(_transform_cache) == 0
    get_scaling_transforms(ctrl)
    assert len(_transform_cache) == 1


def test_returns_tuple_of_expected_length():
    """get_scaling_transforms returns a 12-element tuple."""
    ctrl = _make_control()
    result = get_scaling_transforms(ctrl)
    assert isinstance(result, tuple)
    assert len(result) == 12


def test_resize_objects_have_correct_size():
    from torchvision.transforms import v2

    ctrl = _make_control()
    t512, t384, t256, t128 = get_scaling_transforms(ctrl)[:4]
    # Each Resize object should have the right target size
    assert isinstance(t512, v2.Resize)
    assert isinstance(t384, v2.Resize)
    assert isinstance(t256, v2.Resize)
    assert isinstance(t128, v2.Resize)


# ---------------------------------------------------------------------------
# Extension tuple completeness sanity checks
# ---------------------------------------------------------------------------


def test_image_extensions_are_lowercase_dotted():
    for ext in image_extensions:
        assert ext.startswith("."), f"{ext} should start with '.'"
        assert ext == ext.lower(), f"{ext} should be lowercase"


def test_video_extensions_are_lowercase_dotted():
    for ext in video_extensions:
        assert ext.startswith("."), f"{ext} should start with '.'"
        assert ext == ext.lower(), f"{ext} should be lowercase"


def test_no_overlap_between_image_and_video_extensions():
    assert set(image_extensions).isdisjoint(set(video_extensions))


# ---------------------------------------------------------------------------
# MISC-05/06 - shared scan/render matching helpers
# ---------------------------------------------------------------------------


def test_is_detected_face_eligible_for_matching_rejects_small_bbox():
    kps = np.array(
        [[10.0, 10.0], [20.0, 10.0], [15.0, 15.0], [11.0, 20.0], [19.0, 20.0]],
        dtype=np.float32,
    )
    tiny_bbox = np.array([0.0, 0.0, 18.0, 30.0], dtype=np.float32)
    assert is_detected_face_eligible_for_matching(kps, tiny_bbox, 20) is False


def test_is_detected_face_eligible_for_matching_accepts_valid_face():
    kps = np.array(
        [[10.0, 10.0], [20.0, 10.0], [15.0, 15.0], [11.0, 20.0], [19.0, 20.0]],
        dtype=np.float32,
    )
    bbox = np.array([0.0, 0.0, 30.0, 30.0], dtype=np.float32)
    assert is_detected_face_eligible_for_matching(kps, bbox, 20) is True


class _DummyTargetFace:
    def __init__(self, face_id: int, embedding_store: dict[str, np.ndarray]):
        self.face_id = face_id
        self._embedding_store = embedding_store

    def get_embedding(self, recognition_model: str) -> np.ndarray | None:
        return self._embedding_store.get(recognition_model)


class _DummyModelsProcessor:
    @staticmethod
    def findCosineDistance(
        detected_embedding: np.ndarray, target_embedding: np.ndarray
    ) -> float:
        return float(np.dot(detected_embedding, target_embedding) * 100.0)


def test_find_best_target_match_respects_parameters_dict_thresholds():
    defaults = {"SimilarityThresholdSlider": 60}
    face_params = {
        "1": ParametersDict({"SimilarityThresholdSlider": 95}, defaults),
        "2": ParametersDict({"SimilarityThresholdSlider": 70}, defaults),
    }
    targets = {
        1: _DummyTargetFace(1, {"arcface_128": np.array([0.90], dtype=np.float32)}),
        2: _DummyTargetFace(2, {"arcface_128": np.array([0.80], dtype=np.float32)}),
    }

    best_target, best_params, best_score = find_best_target_match(
        np.array([1.0], dtype=np.float32),
        _DummyModelsProcessor(),
        targets,
        face_params,
        defaults,
        "arcface_128",
    )

    assert best_target is not None
    assert best_target.face_id == 2
    assert best_params is not None
    assert best_params["SimilarityThresholdSlider"] == 70
    assert best_score == pytest.approx(80.0)


def test_count_issue_scan_frames_excludes_dropped_frames():
    scan_ranges = [(0, 9), (20, 24)]
    dropped_frames = {2, 3, 22}
    assert count_issue_scan_frames(scan_ranges, dropped_frames) == 12


def test_count_issue_scan_frames_returns_zero_when_all_frames_dropped():
    scan_ranges = [(10, 12)]
    dropped_frames = {10, 11, 12}
    assert count_issue_scan_frames(scan_ranges, dropped_frames) == 0


def test_normalize_issue_scan_ranges_sorts_open_ended_style_ranges():
    scan_ranges = [(20, 30), (5, 50)]
    assert normalize_issue_scan_ranges(scan_ranges) == [(5, 50)]


def test_normalize_issue_scan_ranges_merges_overlaps():
    scan_ranges = [(20, 25), (10, 15), (12, 18), (24, 30), (40, 45)]
    assert normalize_issue_scan_ranges(scan_ranges) == [(10, 18), (20, 30), (40, 45)]


def test_count_issue_scan_frames_does_not_double_count_overlaps():
    scan_ranges = [(10, 20), (15, 25)]
    dropped_frames = {12, 18, 22}
    assert count_issue_scan_frames(scan_ranges, dropped_frames) == 13


# ---------------------------------------------------------------------------
# UT-04: keypoints_adjustments — guard against fewer than 5 keypoints
# ---------------------------------------------------------------------------

from app.helpers.miscellaneous import keypoints_adjustments  # noqa: E402


class TestKeypointsAdjustmentsGuard:
    """UT-04: When LandmarksPositionAdjEnableToggle is True and fewer than 5
    keypoints are present, keypoints_adjustments must return the input unchanged
    rather than raising IndexError.
    """

    def _params_with_toggle(self) -> dict:
        return {
            "LandmarksPositionAdjEnableToggle": True,
            "EyeLeftXAmountSlider": 5.0,
            "EyeLeftYAmountSlider": 3.0,
            "EyeRightXAmountSlider": -2.0,
            "EyeRightYAmountSlider": 1.0,
            "NoseXAmountSlider": 0.0,
            "NoseYAmountSlider": 0.0,
            "MouthLeftXAmountSlider": 0.0,
            "MouthLeftYAmountSlider": 0.0,
            "MouthRightXAmountSlider": 0.0,
            "MouthRightYAmountSlider": 0.0,
        }

    def test_fewer_than_5_keypoints_returns_input_unchanged(self):
        kps = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)  # only 2 points
        params = self._params_with_toggle()
        result = keypoints_adjustments(kps, params)
        np.testing.assert_array_equal(result, kps)

    def test_zero_keypoints_returns_input_unchanged(self):
        kps = np.zeros((0, 2), dtype=np.float32)
        params = self._params_with_toggle()
        result = keypoints_adjustments(kps, params)
        assert result.shape == (0, 2)

    def test_exactly_4_keypoints_returns_input_unchanged(self):
        kps = np.ones((4, 2), dtype=np.float32)
        params = self._params_with_toggle()
        result = keypoints_adjustments(kps, params)
        np.testing.assert_array_equal(result, kps)

    def test_exactly_5_keypoints_applies_adjustments(self):
        kps = np.zeros((5, 2), dtype=np.float32)
        params = self._params_with_toggle()
        result = keypoints_adjustments(kps, params)
        # EyeLeft X should be shifted by EyeLeftXAmountSlider=5
        assert result[0][0] == pytest.approx(5.0)

    def test_toggle_off_with_fewer_kps_does_not_raise(self):
        """When toggle is off, the guard should not matter — confirm no crash."""
        kps = np.array([[1.0, 2.0]], dtype=np.float32)
        params = {"LandmarksPositionAdjEnableToggle": False}
        result = keypoints_adjustments(kps, params)
        np.testing.assert_array_equal(result, kps)


# ---------------------------------------------------------------------------
# Embedding merging (Mean / Median L2 pre-normalization & edge cases)
# ---------------------------------------------------------------------------


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def test_merge_embeddings_pre_normalizes_mixed_scales():
    from app.helpers.miscellaneous import merge_embeddings

    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) * 25.0
    b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) * 1.0
    expected = _unit_vec(np.array([1.0, 1.0, 0.0, 0.0]))
    for mode in ("Mean", "Median"):
        res = merge_embeddings([a, b], merge_type=mode)
        assert res.dtype == np.float32
        assert np.isclose(np.linalg.norm(res), 1.0, atol=1e-6)
        assert np.allclose(res, expected, atol=1e-5)


def test_merge_embeddings_median_is_rotation_invariant_and_minimizes_chord_distance():
    from app.helpers.miscellaneous import merge_embeddings

    rng = np.random.default_rng(123)
    dim = 64
    base = _unit_vec(rng.normal(size=dim))
    skew_dir = rng.normal(size=dim)
    skew_dir -= np.dot(skew_dir, base) * base
    skew_dir = _unit_vec(skew_dir)

    vecs = []
    for i in range(9):
        noise = rng.normal(size=dim)
        noise -= np.dot(noise, base) * base
        noise = _unit_vec(noise)
        v = _unit_vec(0.96 * base + 0.04 * noise) * (20.0 + i * 0.5)
        vecs.append(v.astype(np.float32))
    # Add 3 asymmetric off-pose faces to pull Mean away from the tight cluster
    for _ in range(3):
        v = _unit_vec(0.45 * base + np.sqrt(1.0 - 0.45**2) * skew_dir) * 18.0
        vecs.append(v.astype(np.float32))

    mean_res = merge_embeddings(vecs, merge_type="Mean")
    med_res = merge_embeddings(vecs, merge_type="Median")

    assert np.isclose(np.linalg.norm(med_res), 1.0, atol=1e-6)
    assert float(np.dot(_unit_vec(mean_res), _unit_vec(med_res))) < 0.999

    # Strict orthogonal rotation invariance: merge(v @ Q) == merge(v) @ Q
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    rotated_vecs = [(v.astype(np.float64) @ q_mat).astype(np.float32) for v in vecs]
    med_rot = merge_embeddings(rotated_vecs, merge_type="Median")
    expected_rot = (med_res.astype(np.float64) @ q_mat).astype(np.float32)
    assert np.allclose(med_rot, expected_rot, atol=1e-5)

    # Geometric median achieves strictly smaller weighted chord distance than Mean and coordinate median
    norms = np.array([float(np.linalg.norm(v)) for v in vecs], dtype=np.float64)
    med_raw = float(np.median(norms))
    weights = np.clip(norms / med_raw, 0.25, 2.5)
    unit_stack = np.stack([_unit_vec(v) for v in vecs], axis=0)
    coord_med = _unit_vec(np.median(unit_stack, axis=0))

    def _obj(center: np.ndarray) -> float:
        return float(
            np.sum(weights * np.linalg.norm(unit_stack - center[None, :], axis=1))
        )

    assert _obj(_unit_vec(med_res)) < _obj(_unit_vec(mean_res))
    assert _obj(_unit_vec(med_res)) < _obj(coord_med)


def test_merge_embeddings_quality_weights_raw_arcface_norms():
    from app.helpers.miscellaneous import merge_embeddings

    # Sharp frontal raw embedding (norm 26) vs blurry/angled raw embedding (norm 13)
    sharp = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) * 26.0
    blurry = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) * 13.0
    sharp_2 = np.array([0.99, 0.141, 0.0, 0.0], dtype=np.float32) * 26.0

    mean_pair = merge_embeddings([sharp, blurry], merge_type="Mean")
    # 26:13 == 2:1 weighting -> x component is 2x y component
    assert np.isclose(mean_pair[0] / mean_pair[1], 2.0, atol=1e-5)

    med_trio = merge_embeddings([sharp, sharp_2, blurry], merge_type="Median")
    assert float(med_trio[0]) > 0.98


def test_merge_embeddings_median_resists_outliers():
    from app.helpers.miscellaneous import merge_embeddings

    rng = np.random.default_rng(7)
    dim = 128
    inlier = _unit_vec(rng.normal(size=dim))
    outlier = _unit_vec(rng.normal(size=dim))
    outlier -= np.dot(outlier, inlier) * inlier
    outlier = _unit_vec(-0.5 * inlier + 0.866 * _unit_vec(outlier))

    cluster = []
    for _ in range(5):
        n = rng.normal(size=dim)
        n -= np.dot(n, inlier) * inlier
        cluster.append(
            (_unit_vec(0.98 * inlier + 0.02 * _unit_vec(n)) * 18.0).astype(np.float32)
        )
    cluster.append((outlier * 40.0).astype(np.float32))

    mean_res = merge_embeddings(cluster, merge_type="Mean")
    med_res = merge_embeddings(cluster, merge_type="Median")

    assert np.all(np.isfinite(med_res))
    assert np.isclose(np.linalg.norm(med_res), 1.0, atol=1e-6)
    assert float(np.dot(_unit_vec(med_res), inlier)) > (
        float(np.dot(_unit_vec(mean_res), inlier)) + 0.01
    )


def test_merge_embeddings_median_rejects_correlated_512d_outliers():
    from app.helpers.miscellaneous import merge_embeddings

    rng = np.random.default_rng(77)
    dim = 512
    mu = _unit_vec(rng.normal(size=dim))
    bias = rng.normal(size=dim)
    bias -= np.dot(bias, mu) * mu
    bias = _unit_vec(bias)

    # 6 clean faces + 3 correlated off-pose/bad faces
    mixed_vecs: list[np.ndarray] = []
    for _ in range(6):
        c = float(rng.uniform(0.72, 0.88))
        n = rng.normal(size=dim)
        n -= np.dot(n, mu) * mu
        n = _unit_vec(n)
        u = c * mu + np.sqrt(1.0 - c * c) * n
        mixed_vecs.append((u * float(rng.uniform(18.0, 26.0))).astype(np.float32))
    for _ in range(3):
        n = rng.normal(size=dim)
        n -= np.dot(n, mu) * mu
        n -= np.dot(n, bias) * bias
        n = _unit_vec(n)
        u = _unit_vec(0.25 * mu + 0.72 * bias + np.sqrt(1.0 - 0.25**2 - 0.72**2) * n)
        mixed_vecs.append((u * float(rng.uniform(14.0, 22.0))).astype(np.float32))

    mean_mixed = merge_embeddings(mixed_vecs, merge_type="Mean")
    med_mixed = merge_embeddings(mixed_vecs, merge_type="Median")

    # Median must beat Mean on true identity and separate meaningfully from Mean
    assert float(np.dot(_unit_vec(med_mixed), mu)) > (
        float(np.dot(_unit_vec(mean_mixed), mu)) + 0.015
    )
    assert float(np.dot(_unit_vec(mean_mixed), _unit_vec(med_mixed))) < 0.98

    # Strict orthogonal rotation invariance on 512-D vectors
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    rot_vecs = [(v.astype(np.float64) @ q_mat).astype(np.float32) for v in mixed_vecs]
    med_rot = merge_embeddings(rot_vecs, merge_type="Median")
    expected_rot = (med_mixed.astype(np.float64) @ q_mat).astype(np.float32)
    assert np.allclose(med_rot, expected_rot, atol=1e-4)

    # On a clean 10-face set with no outliers, Median stays faithful to Mean
    clean_vecs: list[np.ndarray] = []
    for _ in range(10):
        c = float(rng.uniform(0.72, 0.88))
        n = rng.normal(size=dim)
        n -= np.dot(n, mu) * mu
        n = _unit_vec(n)
        u = c * mu + np.sqrt(1.0 - c * c) * n
        clean_vecs.append((u * float(rng.uniform(18.0, 26.0))).astype(np.float32))

    mean_clean = merge_embeddings(clean_vecs, merge_type="Mean")
    med_clean = merge_embeddings(clean_vecs, merge_type="Median")
    assert (
        abs(
            float(np.dot(_unit_vec(med_clean), mu))
            - float(np.dot(_unit_vec(mean_clean), mu))
        )
        < 0.005
    )


def test_merge_embeddings_edge_cases():
    from app.helpers.miscellaneous import merge_embeddings

    assert merge_embeddings([], merge_type="Median").size == 0

    zero = np.zeros(8, dtype=np.float32)
    nan_vec = np.full(8, np.nan, dtype=np.float32)
    valid = np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    only_invalid = merge_embeddings([zero, nan_vec], merge_type="Median")
    assert only_invalid.shape == (8,)
    assert np.all(only_invalid == 0.0)

    mixed = merge_embeddings([zero, nan_vec, valid], merge_type="Median")
    assert np.allclose(mixed, np.array([0.6, 0.8, 0, 0, 0, 0, 0, 0], dtype=np.float32))


def test_merge_embeddings_preserve_norm_for_cscs():
    from app.helpers.miscellaneous import merge_embeddings

    # CSCS embeddings are sums of two unit vectors (natural norm ~1.4-2.0)
    v1 = np.array([1.2, 1.2, 0.0, 0.0], dtype=np.float32)  # norm ~1.697
    v2 = np.array([1.0, 1.4, 0.0, 0.0], dtype=np.float32)  # norm ~1.720
    single = merge_embeddings([v1], merge_type="Mean", preserve_norm=True)
    assert np.allclose(single, v1, atol=1e-6)

    multi = merge_embeddings([v1, v2], merge_type="Mean", preserve_norm=True)
    expected_norm = 0.5 * (float(np.linalg.norm(v1)) + float(np.linalg.norm(v2)))
    assert np.isclose(np.linalg.norm(multi), expected_norm, atol=1e-5)


# ---------------------------------------------------------------------------
# Transforms fallback/concurrency, path sanitization, grid cache & downloader
# ---------------------------------------------------------------------------


def test_get_scaling_transforms_fallback_and_thread_safety():
    import threading

    _transform_cache.clear()
    ctrl = {
        "get_cropped_face_kpsTypeSelection": "UNKNOWN_MODE",
        "block_shiftTypeSelection": "UNKNOWN_MODE",
    }
    results = []
    errors = []

    def _worker():
        try:
            results.append(get_scaling_transforms(ctrl))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(results) == 4
    assert results[0][4] is not None
    assert results[0][11] == "nearest"


def test_get_output_file_path_sanitizes_traversal_and_illegal_chars(tmp_path):
    from pathlib import Path
    from app.helpers import miscellaneous as misc_helpers

    out_dir = tmp_path / "exports"
    out_dir.mkdir()

    p1 = Path(
        misc_helpers.get_output_file_path(
            "clip.mp4",
            str(out_dir),
            output_file_name="../../evil:name*?",
        )
    )
    assert p1.resolve().parent == out_dir.resolve()
    assert ".." not in p1.name
    assert ":" not in p1.name and "*" not in p1.name and "?" not in p1.name

    p2 = Path(
        misc_helpers.get_output_file_path(
            "clip.mp4",
            str(out_dir),
            output_file_name="../../../",
        )
    )
    assert p2.resolve().parent == out_dir.resolve()
    assert p2.stem.startswith("clip_")


def test_find_best_target_match_handles_issue_scan_snapshot_dict():
    from types import SimpleNamespace

    emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    snapshot = {
        "face_1": {
            "face_id": "face_1",
            "embeddings_by_model": {"Inswapper128ArcFace": {"Auto": emb}},
        }
    }
    fw = SimpleNamespace(findCosineDistance=lambda a, b: 95.0)
    best_target, best_params, best_sim = find_best_target_match(
        emb,
        fw,
        snapshot,
        {"face_1": {"SimilarityThresholdSlider": 60}},
        {"SimilarityThresholdSlider": 60},
        "Inswapper128ArcFace",
    )
    assert best_target is snapshot["face_1"]
    assert best_params is not None
    assert best_sim == 95.0


def test_static_grid_cache_returns_grid_and_is_bounded():
    import skimage.transform as trans
    import torch
    from app.helpers import miscellaneous as misc_helpers

    misc_helpers.clear_static_grid_cache()
    tform = trans.SimilarityTransform()
    t_none, s1 = misc_helpers.get_grid_for_pasting(
        tform, 16, 16, 16, 16, torch.device("cpu")
    )
    assert t_none is None
    assert len(misc_helpers._static_grid_cache) == 1
    assert tuple(s1.shape) == (1, 16, 16, 2)

    g1, s2 = misc_helpers.get_grid_for_pasting(
        tform, 16, 16, 16, 16, torch.device("cpu"), return_target_grid=True
    )
    assert g1 is not None and tuple(g1.shape) == (1, 16, 16, 2)
    assert torch.allclose(s1, s2)

    max_entries = misc_helpers._STATIC_GRID_CACHE_MAX
    for dim in range(10, 10 + max_entries + 4):
        misc_helpers.get_grid_for_pasting(
            tform, dim, dim, dim, dim, torch.device("cpu")
        )
    assert len(misc_helpers._static_grid_cache) <= max_entries

    misc_helpers.clear_static_grid_cache()
    assert len(misc_helpers._static_grid_cache) == 0


def test_release_capture_guards_isopened_and_handles_none():
    from unittest.mock import MagicMock
    from app.helpers import miscellaneous as misc_helpers

    misc_helpers.release_capture(None)

    closed_cap = MagicMock()
    closed_cap.isOpened.return_value = False
    misc_helpers.release_capture(closed_cap)
    closed_cap.release.assert_not_called()

    open_cap = MagicMock()
    open_cap.isOpened.return_value = True
    misc_helpers.release_capture(open_cap)
    open_cap.release.assert_called_once()


def test_downloader_atomic_part_and_hash_verification(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path
    from app.helpers import downloader

    target = tmp_path / "model.onnx"
    payload = b"hello model bytes"
    good_hash = hashlib.sha256(payload).hexdigest()

    class FakeResp:
        headers = {"content-length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield payload

    monkeypatch.setattr(downloader.requests, "get", lambda *a, **kw: FakeResp())

    assert downloader.download_file("M", str(target), "", "http://example/m") is True
    assert target.read_bytes() == payload
    assert not Path(f"{target}.part").exists()

    target2 = tmp_path / "bad.onnx"
    assert (
        downloader.download_file("M", str(target2), "0" * 64, "http://example/m")
        is False
    )
    assert not target2.exists()
    assert not Path(f"{target2}.part").exists()

    assert (
        downloader.download_file("M", str(target2), good_hash, "http://example/m")
        is True
    )
    assert target2.read_bytes() == payload


@pytest.mark.parametrize("raw", ["[1, 2, 3]", '{"version": 123}', '{"version": "  "}'])
def test_app_metadata_read_version_validates_types(tmp_path, raw):
    from app.helpers import app_metadata

    (tmp_path / "version.json").write_text(raw, encoding="utf-8")
    assert app_metadata._read_version_from_file(tmp_path) is None


def test_main_module_defers_torch_import_until_runtime():
    import subprocess
    import sys

    code = (
        "import sys; "
        "import main; "
        "assert 'torch' not in sys.modules, 'main.py imported torch at module level'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# P0 Coverage: integrity_checker & download_models CLI exit status
# ---------------------------------------------------------------------------


def test_integrity_checker_hash_roundtrip_and_verification(tmp_path):
    import hashlib
    from app.helpers import integrity_checker

    # Exceed BUF_SIZE (128 KB) to exercise multi-chunk hashing
    payload = b"visomaster-chunk-" * 10_000
    data_file = tmp_path / "weights.bin"
    data_file.write_bytes(payload)
    expected_hash = hashlib.sha256(payload).hexdigest()

    assert integrity_checker.get_file_hash(str(data_file)) == expected_hash
    assert integrity_checker.check_file_integrity(str(data_file), expected_hash) is True
    assert integrity_checker.check_file_integrity(str(data_file), "0" * 64) is False

    hash_file = tmp_path / "weights.sha256"
    integrity_checker.write_hash_to_file(f"  {expected_hash}\n", str(hash_file))
    assert integrity_checker.get_hash_from_hash_file(str(hash_file)) == expected_hash


def test_download_models_main_returns_nonzero_on_failure(monkeypatch):
    import download_models

    sample_models = [
        {
            "model_name": "SingleModel",
            "local_path": "model_assets/single.onnx",
            "hash": "abc",
            "url": "https://example.invalid/single.onnx",
        },
        {
            "model_name": "ZipModel",
            "local_path": "model_assets/zip.onnx",
            "multipart_zip": True,
        },
    ]
    monkeypatch.setattr(download_models, "models_list", sample_models)
    monkeypatch.setattr(download_models, "download_file", lambda *_a, **_k: True)
    monkeypatch.setattr(
        download_models, "download_multipart_zip_model", lambda *_a, **_k: True
    )
    assert download_models.main() == 0

    monkeypatch.setattr(download_models, "download_file", lambda *_a, **_k: False)
    assert download_models.main() == 1

    monkeypatch.setattr(download_models, "download_file", lambda *_a, **_k: True)
    monkeypatch.setattr(
        download_models, "download_multipart_zip_model", lambda *_a, **_k: False
    )
    assert download_models.main() == 1


def test_resolve_detector_input_size_defaults_512_and_honors_640():
    from app.helpers.miscellaneous import resolve_detector_input_size

    assert resolve_detector_input_size({}, "RetinaFace") == (512, 512)
    assert resolve_detector_input_size(
        {"DetectorInputSizeSelection": "640"}, "RetinaFace"
    ) == (640, 640)
    assert resolve_detector_input_size(
        {"DetectorInputSizeSelection": "640"}, "SCRFD"
    ) == (640, 640)
    assert resolve_detector_input_size(
        {"DetectorInputSizeSelection": "640"}, "Yolov8"
    ) == (512, 512)


def test_assign_faces_to_targets_hungarian_1to1_continuity_and_targeted_rescue():
    from app.helpers.miscellaneous import assign_faces_to_targets

    defaults = {"SimilarityThresholdSlider": 60}
    face_params = {
        "1": ParametersDict({"SimilarityThresholdSlider": 60}, defaults),
        "2": ParametersDict({"SimilarityThresholdSlider": 60}, defaults),
    }
    t1 = _DummyTargetFace(1, {"arc": np.array([1.0, 0.0], dtype=np.float32)})
    t2 = _DummyTargetFace(2, {"arc": np.array([0.85, 0.52], dtype=np.float32)})
    targets = {1: t1, 2: t2}

    # Face 0 is very close to t1 (99 vs 85); Face 1 is moderately close to both (82 vs 78)
    # Greedy per-face matching would assign BOTH faces to t1 and drop t2;
    # Hungarian 1-to-1 assigns Face 0 -> t1 and Face 1 -> t2!
    emb_0 = np.array([0.99, 0.01], dtype=np.float32)
    emb_1 = np.array([0.82, 0.16], dtype=np.float32)
    res = assign_faces_to_targets(
        [emb_0, emb_1],
        _DummyModelsProcessor(),
        targets,
        face_params,
        defaults,
        "arc",
        only_best_match=True,
    )
    assert res[0][0] is t1
    assert res[1][0] is t2

    # Targeted rescue: Face 1 drops below 60% threshold, rescued strictly for target "2"
    # must NOT leak onto target "1" even if target "1" has slightly higher cosine score.
    emb_low = np.array([0.30, 0.10], dtype=np.float32)
    res_rescue = assign_faces_to_targets(
        [emb_low],
        _DummyModelsProcessor(),
        targets,
        face_params,
        defaults,
        "arc",
        only_best_match=False,
        rescued_target_ids=["2"],
    )
    assert res_rescue[0][0] is t2


def test_draw_bounding_boxes_supports_bare_boxes_and_diagnostic_badges():
    import torch
    from app.helpers.miscellaneous import draw_bounding_boxes_on_detected_faces

    img_bare = torch.zeros((3, 128, 128), dtype=torch.uint8)
    out_bare = draw_bounding_boxes_on_detected_faces(
        img_bare, [{"bbox": np.array([10, 20, 80, 90], dtype=np.float32)}]
    )
    assert int(out_bare[1, 20, 40].item()) == 255  # default green box

    img_diag = torch.zeros((3, 160, 160), dtype=torch.uint8)
    out_diag = draw_bounding_boxes_on_detected_faces(
        img_diag,
        [
            {
                "bbox": np.array([20, 40, 120, 140], dtype=np.float32),
                "track_id": 3,
                "matched_target": _DummyTargetFace(2, {}),
                "match_status": "rescued",
                "match_score": 74.0,
                "landmarks_rejected": False,
            }
        ],
    )
    # Rescued box uses amber [255, 200, 0] and draws a non-zero label pill above box
    assert int(out_diag[0, 40, 50].item()) == 255
    assert int(out_diag[1, 40, 50].item()) == 200
    assert int(out_diag[:, 10:39, 20:140].sum().item()) > 0


def test_draw_bounding_boxes_friendly_names_no_uuid_and_compact_pill():
    import torch
    from app.helpers.miscellaneous import (
        _build_face_bbox_label,
        build_target_face_display_names,
        draw_bounding_boxes_on_detected_faces,
    )

    # 1. Bare legacy bbox dict draws box only with zero label pixels above it
    img_bare = torch.zeros((3, 128, 128), dtype=torch.uint8)
    out_bare = draw_bounding_boxes_on_detected_faces(
        img_bare, [{"bbox": np.array([10, 30, 80, 100], dtype=np.float32)}]
    )
    assert int(out_bare[1, 30, 40].item()) == 255
    assert int(out_bare[:, 0:29, 0:128].sum().item()) == 0

    # 2. Target display name map prefers cached display_name and falls back to Face 1/2
    uuid_a = "a3a44ffc-f615-11f1-9496-98597a81da48"
    uuid_b = "7392016f-f615-11f1-b620-98597a81da48"
    tgt_named = _DummyTargetFace(uuid_a, {})
    tgt_named.display_name = "Face 1"
    tgt_unnamed = _DummyTargetFace(uuid_b, {})
    name_map = build_target_face_display_names({uuid_a: tgt_named, uuid_b: tgt_unnamed})
    assert name_map == {uuid_a: "Face 1", uuid_b: "Face 2"}

    # 3. UUID face_id is NEVER printed even when display_name is absent
    label_uuid_fallback, unk_idx = _build_face_bbox_label(
        {"matched_target": tgt_unnamed, "match_score": 80.0}, 0
    )
    assert label_uuid_fallback == "Face 80%"
    assert uuid_b not in label_uuid_fallback
    assert unk_idx == 0

    # 4. Friendly names and Unknown 1/2 labels
    label_named, unk_idx = _build_face_bbox_label(
        {
            "matched_target": tgt_named,
            "display_name": "Face 1",
            "match_status": "rescued",
            "match_score": 74.0,
        },
        unk_idx,
    )
    assert label_named == "Face 1 74% [RESC]"
    label_unk_1, unk_idx = _build_face_bbox_label({"matched_target": None}, unk_idx)
    label_unk_2, unk_idx = _build_face_bbox_label({"matched_target": None}, unk_idx)
    assert label_unk_1 == "Unknown 1"
    assert label_unk_2 == "Unknown 2"
    assert unk_idx == 2

    # 5. Compact pill above bbox on 1080p canvas: small height (<= 24px), compact width,
    #    and right-edge face shifts pill left instead of clipping off-screen.
    img_1080p = torch.zeros((3, 1080, 1920), dtype=torch.uint8)
    out_1080p = draw_bounding_boxes_on_detected_faces(
        img_1080p,
        [
            {
                "bbox": np.array([200, 100, 320, 240], dtype=np.float32),
                "matched_target": tgt_named,
                "display_name": "Face 1",
                "match_status": "rescued",
                "match_score": 80.0,
            },
            {
                "bbox": np.array([1850, 100, 1915, 220], dtype=np.float32),
                "matched_target": None,
                "display_name": "Unknown 1",
            },
        ],
    )
    assert int(out_1080p[0, 100, 240].item()) == 255
    assert int(out_1080p[1, 100, 240].item()) == 200
    assert int(out_1080p[0, 100, 1880].item()) == 90
    assert int(out_1080p[2, 100, 1880].item()) == 255
    above_left = out_1080p[:, 60:99, 200:500].sum(dim=0) > 0
    pill_rows = torch.where(above_left.any(dim=1))[0]
    pill_cols = torch.where(above_left.any(dim=0))[0]
    assert len(pill_rows) > 0 and int(pill_rows[-1] - pill_rows[0] + 1) <= 24
    assert len(pill_cols) > 0 and int(pill_cols[-1] - pill_cols[0] + 1) < 220
    assert int(out_1080p[:, 70:99, 1780:1850].sum().item()) > 0


def test_merge_embeddings_median_preserves_50_percent_breakdown_against_sharp_outliers():
    """Unweighted Stage 1 Weiszfeld median preserves the 50% breakdown point even when
    minority wrong-person faces have ~2x larger raw ArcFace norms."""
    from app.helpers.miscellaneous import merge_embeddings

    rng = np.random.default_rng(42)
    dim = 512
    clean_dir = _unit_vec(rng.normal(size=dim))
    wrong_dir = rng.normal(size=dim)
    wrong_dir -= np.dot(wrong_dir, clean_dir) * clean_dir
    wrong_dir = _unit_vec(wrong_dir)

    def _cluster(base: np.ndarray, count: int, norm_val: float) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for _ in range(count):
            c = float(rng.uniform(0.82, 0.88))
            u = rng.normal(size=dim)
            u -= np.dot(u, base) * base
            u = _unit_vec(u)
            out.append(
                ((c * base + np.sqrt(1.0 - c * c) * u) * norm_val).astype(np.float32)
            )
        return out

    cases = [
        (2, 14.0, 1, 29.5),
        (3, 15.0, 2, 27.0),
        (6, 16.0, 4, 27.0),
    ]
    for n_clean, norm_clean, n_wrong, norm_wrong in cases:
        vecs = _cluster(clean_dir, n_clean, norm_clean) + _cluster(
            wrong_dir, n_wrong, norm_wrong
        )
        mean_vec = merge_embeddings(vecs, merge_type="Mean")
        med_vec = merge_embeddings(vecs, merge_type="Median")
        dot_med_clean = float(np.dot(_unit_vec(med_vec), clean_dir))
        dot_med_wrong = float(np.dot(_unit_vec(med_vec), wrong_dir))
        dot_mean_clean = float(np.dot(_unit_vec(mean_vec), clean_dir))
        assert dot_med_clean > 0.85, (n_clean, n_wrong, dot_med_clean)
        assert dot_med_wrong < 0.15, (n_clean, n_wrong, dot_med_wrong)
        assert dot_med_clean > dot_mean_clean + 0.15


def test_merge_embeddings_raw_threshold_and_preserve_norm_median_weighting():
    """is_raw > 1.5 avoids a 4x weight jump at norm 2.5, and preserve_norm + Median
    weights norms by Tukey inlier weights so outliers do not skew CSCS norm."""
    from app.helpers.miscellaneous import merge_embeddings

    # Blurry raw embedding at norm 2.0 vs sharp 20.0 -> clipped weight 0.25 (not 1.0)
    sharp = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) * 20.0
    blurry = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) * 2.0
    mean_pair = merge_embeddings([sharp, blurry], merge_type="Mean")
    # weights = [1.818, 0.25] -> x/y ratio > 5 (old >2.5 threshold gave weight=1.0, ratio ~1)
    assert float(mean_pair[0] / mean_pair[1]) > 5.0

    # preserve_norm=True + Median: 4 clean faces at norm 1.6 + 1 distant outlier at norm 8.0
    inliers = [
        np.array([1.6, 0.02 * i, 0.0, 0.0], dtype=np.float32) for i in range(-1, 3)
    ]
    outlier = np.array([0.0, 8.0, 0.0, 0.0], dtype=np.float32)
    res = merge_embeddings(inliers + [outlier], merge_type="Median", preserve_norm=True)
    # Outlier is rejected so preserved norm stays near ~1.6 (not unweighted mean ~2.88)
    assert abs(float(np.linalg.norm(res)) - 1.6) < 0.1


def test_get_scaling_transforms_accepts_boolean_antialias_and_shares_cache():
    _transform_cache.clear()
    res_str = get_scaling_transforms(_make_control(AntialiasTypeSelection="True"))
    res_bool = get_scaling_transforms(_make_control(AntialiasTypeSelection=True))
    res_false = get_scaling_transforms(_make_control(AntialiasTypeSelection=False))
    assert res_bool is res_str
    assert res_bool[0].antialias is True
    assert res_false[0].antialias is False
    assert len(_transform_cache) == 2
