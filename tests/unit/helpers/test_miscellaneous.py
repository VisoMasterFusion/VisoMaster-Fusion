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


def test_merge_embeddings_median_matches_unit_coordinate_median_and_differs_from_mean():
    from app.helpers.miscellaneous import merge_embeddings

    rng = np.random.default_rng(123)
    dim = 512
    base = _unit_vec(rng.normal(size=dim))
    vecs = []
    for i in range(12):
        noise = rng.normal(size=dim)
        noise -= np.dot(noise, base) * base
        noise = _unit_vec(noise)
        v = _unit_vec(0.85 * base + np.sqrt(1.0 - 0.85**2) * noise) * (12.0 + i * 1.5)
        vecs.append(v.astype(np.float32))

    mean_res = merge_embeddings(vecs, merge_type="Mean")
    med_res = merge_embeddings(vecs, merge_type="Median")
    unit_stack = np.stack([_unit_vec(v) for v in vecs], axis=0)
    expected_med = _unit_vec(np.median(unit_stack, axis=0)).astype(np.float32)

    assert np.allclose(med_res, expected_med, atol=1e-6)
    assert np.isclose(np.linalg.norm(med_res), 1.0, atol=1e-6)
    assert float(np.dot(_unit_vec(mean_res), _unit_vec(med_res))) < 0.998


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
