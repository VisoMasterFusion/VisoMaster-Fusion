"""Unit tests for app.processors.video_utils.sequential_detector.SequentialDetector.

The per-frame detection pass (formerly VideoProcessor._run_sequential_detection)
now lives in this class, so the detector contract is exercised here directly:
the detector-control override that the issue scanner relies on, the no-target
early exit, and the temporal-smoothing pass over matched faces.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from app.helpers.miscellaneous import ParametersDict
from app.processors.video_utils.sequential_detector import SequentialDetector

FIND_BEST_MATCH_PATH = (
    "app.processors.video_utils.sequential_detector.find_best_target_match"
)


def _empty_detection():
    return (
        np.empty((0, 4), dtype=np.float32),
        np.empty((0, 5, 2), dtype=np.float32),
        np.empty((0, 68, 2), dtype=np.float32),
    )


def _make_detector(function_worker, target_faces) -> SequentialDetector:
    main_window = SimpleNamespace(
        target_faces=target_faces,
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=function_worker,
    )
    return SequentialDetector(main_window)


def _base_control(**overrides):
    control = {
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 2,
        "DetectorScoreSlider": 50,
        "LandmarkDetectToggle": False,
        "LandmarkDetectModelSelection": "68",
        "LandmarkDetectScoreSlider": 50,
        "DetectFromPointsToggle": False,
        "AutoRotationToggle": False,
        "LandmarkMeanEyesToggle": False,
        "KPSSmoothingEnableToggle": False,
    }
    control.update(overrides)
    return control


def test_run_passes_the_detector_control_override_to_the_detector():
    captured = {}

    def fake_run_detect(*_args, **kwargs):
        captured["control_override"] = kwargs.get("control_override")
        return _empty_detection()

    detector = _make_detector(
        SimpleNamespace(run_detect=fake_run_detect), {"face_1": object()}
    )
    override = {"FaceTrackingEnableToggle": True, "DetectorScoreSlider": 35}

    bboxes, kpss_5, kpss, kpss_203 = detector.run(
        np.zeros((8, 8, 3), dtype=np.uint8),
        _base_control(),
        {},
        detector_control_override=override,
    )

    assert bboxes.shape == (0, 4)
    assert kpss_5.shape == (0, 5, 2)
    assert kpss.shape == (0, 68, 2)
    assert kpss_203.shape == (0, 203, 2)
    assert captured["control_override"] == override


def test_run_skips_detection_entirely_when_there_are_no_target_faces():
    def fail_run_detect(*_args, **_kwargs):
        raise AssertionError("detection must not run without target faces")

    detector = _make_detector(SimpleNamespace(run_detect=fail_run_detect), {})
    detector._smoothed_kps = {1: np.zeros((5, 2), dtype=np.float32)}

    bboxes, kpss_5, kpss, kpss_203 = detector.run(
        np.zeros((8, 8, 3), dtype=np.uint8), _base_control(), {}
    )

    assert bboxes.shape == (0, 4)
    assert kpss_5.shape == (0, 5, 2)
    assert kpss.shape == (0, 68, 2)
    assert kpss_203.shape == (0, 203, 2)
    # The stale smoothing state is dropped along with the lost target.
    assert detector._smoothed_kps == {}


def test_run_smooths_matched_faces_and_keeps_the_dense_counts_aligned():
    bboxes = np.array(
        [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=np.float32
    )
    kpss_5 = np.array(
        [
            [[1, 1], [2, 1], [1.5, 2], [1, 3], [2, 3]],
            [[21, 21], [22, 21], [21.5, 22], [21, 23], [22, 23]],
        ],
        dtype=np.float32,
    )
    dense_68 = np.full((68, 2), 4.0, dtype=np.float32)

    function_worker = SimpleNamespace(
        run_detect=lambda *_args, **_kwargs: (bboxes.copy(), kpss_5.copy(), None),
        run_recognize_direct=lambda *_args, **_kwargs: (
            np.ones(4, dtype=np.float32),
            None,
        ),
        run_detect_landmark=lambda *_args, **_kwargs: (
            np.empty((0, 2), dtype=np.float32),
            dense_68.copy(),
            None,
        ),
        findCosineDistance=lambda _a, _b: 1.0,
    )
    detector = _make_detector(function_worker, {"face_1": SimpleNamespace()})

    printed: list[str] = []
    with (
        patch(FIND_BEST_MATCH_PATH, return_value=(object(), None, 0.9)),
        patch(
            "builtins.print",
            side_effect=lambda *args: printed.append(" ".join(map(str, args))),
        ),
    ):
        out_bboxes, out_kpss_5, out_kpss, out_kpss_203 = detector.run(
            np.zeros((64, 64, 3), dtype=np.uint8),
            _base_control(
                LandmarkDetectToggle=True,
                KPSSmoothingEnableToggle=True,
                KPSEmaAlphaSlider=35,
            ),
            {},
            frame_number=34,
        )

    assert out_bboxes.shape == (2, 4)
    assert out_kpss_5.shape == (2, 5, 2)
    # One dense entry is produced per matched face, so the smoothing pass never
    # hits the count-mismatch guard.
    assert out_kpss.shape == (2, 68, 2)
    assert out_kpss_203.shape == (0, 203, 2)
    assert set(detector._smoothed_kps) == {"tid_-1", "tid_-2"}
    assert not [line for line in printed if "Dense KPS" in line]


def test_run_handles_manual_rotation_sequentially_and_resets_on_angle_change():
    seen_shapes: list[tuple[int, ...]] = []
    reset_calls: list[int] = []
    bbox = np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32)
    kps_5 = np.array(
        [[[15, 15], [35, 15], [25, 25], [18, 34], [32, 34]]], dtype=np.float32
    )

    def _run_detect(img, *_a, **_k):
        seen_shapes.append(tuple(img.shape))
        return bbox.copy(), kps_5.copy(), None

    fw = SimpleNamespace(
        run_detect=_run_detect,
        run_recognize_direct=lambda *_a, **_k: (np.ones(4, dtype=np.float32), None),
        run_detect_landmark=lambda *_a, **_k: (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            None,
        ),
        findCosineDistance=lambda _a, _b: 95.0,
        reset_face_tracker=lambda: reset_calls.append(1),
    )
    detector = _make_detector(fw, {"1": SimpleNamespace()})
    # Non-square 48x80 frame: 90 deg rotation swaps H and W to (3, 80, 48).
    frame = np.zeros((48, 80, 3), dtype=np.uint8)
    with patch(FIND_BEST_MATCH_PATH, return_value=(object(), None, 95.0)):
        b0, k0, _, _ = detector.run(
            frame_rgb=frame,
            local_control_for_worker=_base_control(
                ManualRotationEnableToggle=True,
                ManualRotationAngleSlider=90,
                KPSSmoothingEnableToggle=True,
            ),
            frame_number=0,
        )
        assert b0 is not None and b0.shape == (1, 4)
        assert k0 is not None and k0.shape == (1, 5, 2)
        assert seen_shapes[-1] == (3, 80, 48)
        assert len(detector._smoothed_kps) == 1

        # Changing rotation angle must reset sequential state and rotate to 180 deg (3, 48, 80).
        b1, _, _, _ = detector.run(
            frame_rgb=frame,
            local_control_for_worker=_base_control(
                ManualRotationEnableToggle=True,
                ManualRotationAngleSlider=180,
                KPSSmoothingEnableToggle=True,
            ),
            frame_number=1,
        )
        assert b1 is not None and b1.shape == (1, 4)
        assert seen_shapes[-1] == (3, 48, 80)
        assert len(reset_calls) == 1


def test_run_ema_handles_dense_shape_mismatch_and_all_zero_203_kps():
    """Shape mismatch in cached dense kps (68 -> 106) and all-zero 203-pt arrays must not crash."""
    bbox = np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32)
    kps_5 = np.array(
        [[[15, 15], [35, 15], [25, 25], [18, 34], [32, 34]]], dtype=np.float32
    )
    dense_106 = np.full((106, 2), 20.0, dtype=np.float32)
    zeros_203 = np.zeros((203, 2), dtype=np.float32)

    def _fake_landmark(*_args, detect_mode="106", **_kwargs):
        if detect_mode == "203":
            return np.empty((0, 2), dtype=np.float32), zeros_203.copy(), None
        return np.empty((0, 2), dtype=np.float32), dense_106.copy(), None

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (bbox.copy(), kps_5.copy(), None),
        run_recognize_direct=lambda *_a, **_k: (np.ones(4, dtype=np.float32), None),
        run_detect_landmark=_fake_landmark,
        findCosineDistance=lambda _a, _b: 95.0,
    )
    detector = _make_detector(fw, {"face_1": SimpleNamespace()})
    # Seed cached 68-pt dense kps on local track tid_-1 before current frame produces 106-pt kps.
    detector._smoothed_kps["tid_-1"] = kps_5[0].copy()
    detector._smoothed_dense_kps["tid_-1"] = np.ones((68, 2), dtype=np.float32)

    with patch(
        FIND_BEST_MATCH_PATH,
        return_value=(object(), {"FaceExpressionEnableBothToggle": True}, 95.0),
    ):
        out_bboxes, out_kps5, out_dense, out_203 = detector.run(
            np.zeros((64, 64, 3), dtype=np.uint8),
            _base_control(
                LandmarkDetectToggle=True,
                LandmarkDetectModelSelection="106",
                KPSSmoothingEnableToggle=True,
                KPSEmaAlphaSlider=50,
            ),
            {},
            frame_number=1,
        )

    assert out_bboxes.shape == (1, 4)
    assert out_kps5.shape == (1, 5, 2)
    assert out_dense.shape == (1, 106, 2)
    assert detector._smoothed_dense_kps["tid_-1"].shape == (106, 2)
    assert "tid_-1" not in detector._smoothed_dense_kps_203


def test_smooth_vr_crop_landmarks_ema_isolation_and_reset():
    mw = SimpleNamespace(
        function_worker=SimpleNamespace(reset_face_tracker=lambda: None)
    )
    det = SequentialDetector(mw)

    kps_1 = np.full((5, 2), 100.0, dtype=np.float32)
    kps_2 = np.full((5, 2), 200.0, dtype=np.float32)

    np.testing.assert_allclose(
        det.smooth_vr_crop_landmarks("L", -90.0, 5.0, kps_1, alpha=0.25), kps_1
    )
    np.testing.assert_allclose(
        det.smooth_vr_crop_landmarks("L", -88.0, 6.0, kps_2, alpha=0.25),
        np.full((5, 2), 125.0, dtype=np.float32),
    )
    np.testing.assert_allclose(
        det.smooth_vr_crop_landmarks("R", -88.0, 6.0, kps_2, alpha=0.25), kps_2
    )
    kps_203 = np.full((203, 2), 50.0, dtype=np.float32)
    np.testing.assert_allclose(
        det.smooth_vr_crop_landmarks("L", -88.0, 6.0, kps_203, alpha=0.5), kps_203
    )
    np.testing.assert_allclose(
        det.smooth_vr_crop_landmarks(
            "L", -40.0, 30.0, kps_2, alpha=0.25, max_ang_dist=10.0
        ),
        kps_2,
    )
    zeros = np.zeros((5, 2), dtype=np.float32)
    np.testing.assert_array_equal(
        det.smooth_vr_crop_landmarks("L", -88.0, 6.0, zeros, alpha=0.5), zeros
    )
    nan_kps = np.full((5, 2), np.nan, dtype=np.float32)
    assert np.isnan(
        det.smooth_vr_crop_landmarks("L", -88.0, 6.0, nan_kps, alpha=0.5)
    ).all()

    assert len(det._vr_kps_ema) > 0
    det.reset_state()
    assert det._vr_kps_ema == {}


def test_smooth_vr_crop_landmarks_thread_safe():
    import threading

    mw = SimpleNamespace(
        function_worker=SimpleNamespace(reset_face_tracker=lambda: None)
    )
    det = SequentialDetector(mw)
    errors: list[Exception] = []

    def _worker(eye: str):
        try:
            for i in range(50):
                kps = np.full((5, 2), float(100 + i), dtype=np.float32)
                res = det.smooth_vr_crop_landmarks(eye, -90.0, 0.0, kps, alpha=0.3)
                assert res.shape == (5, 2)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(e,)) for e in ("L", "R", "L", "R")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []


def test_smooth_vr_crop_landmarks_skips_same_frame_claimed_tracks():
    sd = SequentialDetector(main_window=SimpleNamespace(control={}))
    t1 = np.array([[10.0, 10.0], [20.0, 10.0]], dtype=np.float32)
    t2 = np.array([[12.0, 10.0], [22.0, 10.0]], dtype=np.float32)
    sd.smooth_vr_crop_landmarks("L", 0.0, 0.0, t1, alpha=0.5, frame_number=1)
    sd.smooth_vr_crop_landmarks("L", 1.0, 0.0, t2, alpha=0.5, frame_number=1)
    assert len([k for k in sd._vr_kps_ema if k[0] == "L"]) == 2


def test_vr_kps_ema_spherical_invariance_seam_wrap_and_frame_order():
    mw = SimpleNamespace(
        function_worker=SimpleNamespace(reset_face_tracker=lambda: None)
    )
    det = SequentialDetector(mw)

    kps_frame0 = np.array(
        [[200, 200], [312, 200], [256, 260], [215, 320], [297, 320]], dtype=np.float32
    )
    world_rays = SequentialDetector._crop_kps_to_world_rays(
        kps_frame0, fov_deg=60.0, crop_size=512, rot_theta_deg=0.0, phi_deg=0.0
    )
    assert world_rays is not None
    kps_frame1_exact = SequentialDetector._world_rays_to_crop_kps(
        world_rays, fov_deg=70.0, crop_size=768, rot_theta_deg=3.0, phi_deg=2.0
    )
    assert kps_frame1_exact is not None

    out0 = det.smooth_vr_crop_landmarks(
        "L",
        -90.0,
        0.0,
        kps_frame0,
        alpha=0.35,
        frame_number=10,
        fov=60.0,
        crop_size=512,
        rot_theta=0.0,
    )
    np.testing.assert_allclose(out0, kps_frame0, atol=1e-4)

    out1 = det.smooth_vr_crop_landmarks(
        "L",
        -87.0,
        2.0,
        kps_frame1_exact,
        alpha=0.35,
        frame_number=11,
        fov=70.0,
        crop_size=768,
        rot_theta=3.0,
    )
    np.testing.assert_allclose(out1, kps_frame1_exact, atol=1e-2)

    noise_kps = kps_frame1_exact + 50.0
    out_late = det.smooth_vr_crop_landmarks(
        "L",
        -87.0,
        2.0,
        noise_kps,
        alpha=0.35,
        frame_number=9,
        fov=70.0,
        crop_size=768,
        rot_theta=3.0,
    )
    np.testing.assert_allclose(out_late, noise_kps)
    out12 = det.smooth_vr_crop_landmarks(
        "L",
        -87.0,
        2.0,
        kps_frame1_exact,
        alpha=0.35,
        frame_number=12,
        fov=70.0,
        crop_size=768,
        rot_theta=3.0,
    )
    np.testing.assert_allclose(out12, kps_frame1_exact, atol=1e-2)

    det.reset_state()
    a = np.full((5, 2), 100.0, dtype=np.float32)
    b = np.full((5, 2), 200.0, dtype=np.float32)
    det.smooth_vr_crop_landmarks("single", 179.0, 0.0, a, alpha=0.25)
    out_seam = det.smooth_vr_crop_landmarks("single", -179.0, 0.0, b, alpha=0.25)
    np.testing.assert_allclose(out_seam, np.full((5, 2), 125.0, dtype=np.float32))


# --- SequentialDetector single rotation matrix & uint8 GPU downscale tests ---


def test_sequential_detector_single_rotation_and_uint8_downscale():
    mw = SimpleNamespace(
        function_worker=MagicMock(),
        models_processor=SimpleNamespace(device="cpu"),
        target_faces={},
        control={},
        parameters={},
        default_parameters=ParametersDict({}, {}),
    )
    det = SequentialDetector(mw)
    kps_1 = np.array(
        [[180, 200], [330, 200], [256, 270], [200, 350], [310, 350]], dtype=np.float32
    )
    kps_2 = kps_1 + 2.0

    # Prime track on frame 1
    det.smooth_vr_crop_landmarks(
        "left",
        -90.0,
        5.0,
        kps_1,
        alpha=0.5,
        frame_number=1,
        fov=60.0,
        crop_size=512,
        rot_theta=-90.0,
    )
    # Frame 2 computes rotation matrix ONCE (shared by forward + inverse projection)
    with patch.object(
        SequentialDetector,
        "_vr_rotation_matrix",
        wraps=SequentialDetector._vr_rotation_matrix,
    ) as spy_rot:
        out = det.smooth_vr_crop_landmarks(
            "left",
            -90.0,
            5.0,
            kps_2,
            alpha=0.5,
            frame_number=2,
            fov=60.0,
            crop_size=512,
            rot_theta=-90.0,
        )
        assert spy_rot.call_count == 1
        assert out.shape == (5, 2)
        assert np.all(np.isfinite(out))

    # uint8 GPU downscale uses v2.functional.resize directly (no full-frame float cast)
    mw.function_worker.run_detect.return_value = (
        np.empty((0, 5), dtype=np.float32),
        np.empty((0, 5, 2), dtype=np.float32),
        [],
    )
    big_uint8 = torch.randint(0, 256, (3, 1024, 1024), dtype=torch.uint8)
    with patch(
        "app.processors.video_utils.sequential_detector.F.interpolate",
        side_effect=AssertionError("F.interpolate should not run for uint8 tensor!"),
    ):
        det.run(
            frame_rgb=None,
            local_control_for_worker={
                "DetectorModelSelection": "RetinaFace",
                "DetectorScoreSlider": 50,
                "ShowAllDetectedFacesBBoxToggle": True,
            },
            frame_tensor=big_uint8,
        )
    assert mw.function_worker.run_detect.call_count == 1
    passed_tensor = mw.function_worker.run_detect.call_args.args[0]
    assert passed_tensor.dtype == torch.uint8
    assert max(passed_tensor.shape[1], passed_tensor.shape[2]) <= 640


def test_sequential_detector_respects_landmark_score_gate():
    bbox = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
    orig_kps5 = np.array(
        [[[20.0, 20.0], [40.0, 20.0], [30.0, 30.0], [22.0, 40.0], [38.0, 40.0]]],
        dtype=np.float32,
    )
    # 1. Wildly drifted refined kps_5 (shifted +25px outside bbox) must be rejected
    drifted_lm5 = orig_kps5[0] + 25.0
    dense_68 = np.full((68, 2), 25.0, dtype=np.float32)

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            bbox.copy(),
            orig_kps5.copy(),
            None,
            np.array([0.95], dtype=np.float32),
        ),
        run_recognize_direct=lambda *_a, **_k: (np.ones(4, dtype=np.float32), None),
        run_detect_landmark=lambda *_a, **_k: (
            drifted_lm5.copy(),
            dense_68.copy(),
            np.array([0.99], dtype=np.float32),
        ),
        findCosineDistance=lambda _a, _b: 95.0,
    )
    det = _make_detector(fw, {"face_1": SimpleNamespace()})
    with patch(FIND_BEST_MATCH_PATH, return_value=(object(), None, 95.0)):
        _, out_kps5, _, _ = det.run(
            np.zeros((64, 64, 3), dtype=np.uint8),
            _base_control(LandmarkDetectToggle=True, LandmarkDetectModelSelection="68"),
            {},
            frame_number=0,
        )
    np.testing.assert_allclose(out_kps5[0], orig_kps5[0])
    assert det._last_frame_face_metadata[0]["landmarks_rejected"] is True

    # 2. Good heatmap landmarks at 0.70 score (< 0.95 detector score) MUST be accepted
    good_lm5 = orig_kps5[0] + 1.5
    fw_good = SimpleNamespace(
        run_detect=fw.run_detect,
        run_recognize_direct=fw.run_recognize_direct,
        run_detect_landmark=lambda *_a, **_k: (
            good_lm5.copy(),
            dense_68.copy(),
            np.array([0.70], dtype=np.float32),
        ),
        findCosineDistance=fw.findCosineDistance,
    )
    det2 = _make_detector(fw_good, {"face_1": SimpleNamespace()})
    with patch(FIND_BEST_MATCH_PATH, return_value=(object(), None, 95.0)):
        _, out_kps5_good, _, _ = det2.run(
            np.zeros((64, 64, 3), dtype=np.uint8),
            _base_control(LandmarkDetectToggle=True, LandmarkDetectModelSelection="68"),
            {},
            frame_number=0,
        )
    np.testing.assert_allclose(out_kps5_good[0], good_lm5)


def test_sequential_detector_post_landmark_retry_and_track_keyed_ema_isolation():
    class _Target:
        def __init__(self, face_id, emb):
            self.face_id = face_id
            self._emb = emb

        def get_embedding(self, _model):
            return self._emb

    emb_t1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_t2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    emb_bad = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    t1 = _Target("1", emb_t1)
    t2 = _Target("2", emb_t2)

    bbox_a = np.array([10.0, 10.0, 90.0, 90.0], dtype=np.float32)
    bbox_b = np.array([120.0, 10.0, 200.0, 90.0], dtype=np.float32)
    kps_a_coarse = np.array(
        [[30.0, 35.0], [70.0, 35.0], [50.0, 50.0], [35.0, 70.0], [65.0, 70.0]],
        dtype=np.float32,
    )
    kps_a_refined = kps_a_coarse + np.array([2.0, 0.0], dtype=np.float32)
    kps_b = kps_a_coarse + np.array([110.0, 0.0], dtype=np.float32)

    # Frame 0: Face A has coarse kps that fails ArcFace (emb_bad), then refined kps succeeds (emb_t1)!
    # Frame 1: Detector returns [B, A] in SWAPPED order -> track-keyed EMA must NOT blend A and B!
    frames = [
        (np.stack([bbox_a, bbox_b]), np.stack([kps_a_coarse, kps_b])),
        (np.stack([bbox_b, bbox_a]), np.stack([kps_b + 1.0, kps_a_refined + 1.0])),
    ]
    call_idx = {"n": 0}

    def _run_detect(*_a, **_k):
        b, k = frames[call_idx["n"]]
        call_idx["n"] += 1
        return b.copy(), k.copy(), None, np.array([0.95, 0.94], dtype=np.float32)

    def _run_rec(_img, kps, *_a, **_k):
        cx = float(np.mean(kps[:, 0]))
        if cx < 100.0:
            # Coarse kps_a (cx==50) fails; refined kps_a (cx>=52) matches t1!
            return (emb_t1.copy() if cx >= 51.5 else emb_bad.copy()), None
        return emb_t2.copy(), None

    def _run_lm(_img, bbox, _kps, **_k):
        if float(bbox[0]) < 100.0:
            return (
                kps_a_refined.copy(),
                np.tile(kps_a_refined[2], (68, 1)),
                np.full(5, 0.8, dtype=np.float32),
            )
        return (
            kps_b.copy(),
            np.tile(kps_b[2], (68, 1)),
            np.full(5, 0.8, dtype=np.float32),
        )

    fw = SimpleNamespace(
        run_detect=_run_detect,
        run_recognize_direct=_run_rec,
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1, "2": t2})
    ctrl = _base_control(
        LandmarkDetectToggle=True,
        LandmarkDetectModelSelection="68",
        KPSSmoothingEnableToggle=True,
        KPSEmaAlphaSlider=35,
    )
    frame = np.zeros((256, 256, 3), dtype=np.uint8)

    # Frame 0: Post-landmark retry rescues Face A -> both targets matched
    b0, k0, _, _ = det.run(frame, ctrl, {}, frame_number=0)
    assert len(b0) == 2
    assert det._last_frame_face_metadata[0]["locked_target_id"] == "1"
    assert det._last_frame_face_metadata[1]["locked_target_id"] == "2"

    # Snapshot / restore round-trip
    snap = det.snapshot_tracking_state()

    # Frame 1 (swapped order [B, A]): Face B stays near x~160, Face A stays near x~52 (NO midpoint x~106!)
    b1, k1, _, _ = det.run(frame, ctrl, {}, frame_number=1)
    assert len(b1) == 2
    assert float(np.mean(k1[0][:, 0])) > 145.0
    assert float(np.mean(k1[1][:, 0])) < 65.0

    det.reset_state()
    assert len(det._track_identity_memory) == 0
    det.restore_tracking_state(snap)
    assert len(det._track_identity_memory) == 2


def test_vr_kps_ema_out_of_order_uses_chronological_predecessor():
    """Late frame 11 arriving after frame 10 and frame 12 must smooth against frame 10 without corrupting head frame 12."""
    mw = SimpleNamespace(
        function_worker=SimpleNamespace(reset_face_tracker=lambda: None)
    )
    det = SequentialDetector(mw)

    kps_10 = np.full((5, 2), 100.0, dtype=np.float32)
    kps_12 = np.full((5, 2), 120.0, dtype=np.float32)
    kps_11 = np.full((5, 2), 140.0, dtype=np.float32)
    kps_13 = np.full((5, 2), 120.0, dtype=np.float32)

    out_10 = det.smooth_vr_crop_landmarks(
        "L", -90.0, 0.0, kps_10, alpha=0.5, frame_number=10
    )
    np.testing.assert_allclose(out_10, kps_10)

    out_12 = det.smooth_vr_crop_landmarks(
        "L", -90.0, 0.0, kps_12, alpha=0.5, frame_number=12
    )
    # 0.5 * 120 + 0.5 * 100 = 110
    np.testing.assert_allclose(out_12, np.full((5, 2), 110.0, dtype=np.float32))

    # Frame 11 arrives late (after 12): must blend against predecessor frame 10 (100.0), not raw 140.0!
    out_11 = det.smooth_vr_crop_landmarks(
        "L", -90.0, 0.0, kps_11, alpha=0.5, frame_number=11
    )
    np.testing.assert_allclose(out_11, np.full((5, 2), 120.0, dtype=np.float32))

    # Frame 13 must still advance from untouched head frame 12 (110.0), giving 0.5*120 + 0.5*110 = 115.0.
    out_13 = det.smooth_vr_crop_landmarks(
        "L", -90.0, 0.0, kps_13, alpha=0.5, frame_number=13
    )
    np.testing.assert_allclose(out_13, np.full((5, 2), 115.0, dtype=np.float32))


def test_missed_frame_ttl_and_smoothing_config_switch():
    """Tracks survive brief <=5-frame drops via TTL, evict after >5 misses, and clear on model switch."""
    bbox = np.array([[10.0, 10.0, 60.0, 60.0]], dtype=np.float32)
    kps_a = np.array(
        [[[20, 20], [50, 20], [35, 35], [25, 48], [45, 48]]], dtype=np.float32
    )
    kps_b = kps_a + 2.0
    state = {"empty": False, "kps": kps_a}

    def _run_detect(*_a, **_k):
        if state["empty"]:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                None,
                np.empty((0,), dtype=np.float32),
                [],
            )
        return (
            bbox.copy(),
            state["kps"].copy(),
            None,
            np.array([0.95], dtype=np.float32),
            [7],
        )

    fw = SimpleNamespace(
        run_detect=_run_detect,
        run_recognize_direct=lambda *_a, **_k: (np.ones(4, dtype=np.float32), None),
        run_detect_landmark=lambda *_a, **_k: (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            None,
        ),
        findCosineDistance=lambda _a, _b: 95.0,
    )
    det = _make_detector(fw, {"face_1": SimpleNamespace()})
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    ctrl = _base_control(
        LandmarkDetectToggle=False,
        KPSSmoothingEnableToggle=True,
        KPSEmaAlphaSlider=50,
    )

    with patch(FIND_BEST_MATCH_PATH, return_value=(object(), None, 95.0)):
        # Frame 0: seed tid_7
        det.run(frame, ctrl, {}, frame_number=0)
        assert "tid_7" in det._smoothed_kps

        # Frames 1..2: 2 missed frames -> tid_7 MUST survive inside TTL (5)
        state["empty"] = True
        det.run(frame, ctrl, {}, frame_number=1)
        det.run(frame, ctrl, {}, frame_number=2)
        assert "tid_7" in det._smoothed_kps

        # Frame 3: face returns with kps_b -> smoothed between kps_a and kps_b (not snapped to raw kps_b)
        state["empty"] = False
        state["kps"] = kps_b
        _, out_k5, _, _ = det.run(frame, ctrl, {}, frame_number=3)
        assert float(out_k5[0, 0, 0]) < float(kps_b[0, 0, 0])

        # Frames 4..9: 6 consecutive misses (> TTL=5) -> tid_7 evicted
        state["empty"] = True
        for fn in range(4, 10):
            det.run(frame, ctrl, {}, frame_number=fn)
        assert "tid_7" not in det._smoothed_kps

        # Re-seed tid_7, then switch landmark mode -> smoothing cache resets immediately
        state["empty"] = False
        det.run(frame, ctrl, {}, frame_number=10)
        assert "tid_7" in det._smoothed_kps
        ctrl_switched = dict(ctrl)
        ctrl_switched["LandmarkDetectToggle"] = True
        ctrl_switched["LandmarkDetectModelSelection"] = "hrffa"
        state["empty"] = True
        det.run(frame, ctrl_switched, {}, frame_number=11)
        assert len(det._smoothed_kps) == 0


def test_step3_orders_standard_before_203_and_filters_per_face_requires_203():
    """Step 3 runs standard landmarks FIRST, then per-face 203 SECOND seeded from refined kps_5;
    Target A (IrisColor) runs 203, Target B (FaceEditor-only) skips 203."""
    box_a = np.array([10.0, 10.0, 90.0, 90.0], dtype=np.float32)
    box_b = np.array([130.0, 10.0, 210.0, 90.0], dtype=np.float32)
    kps_a_raw = np.array(
        [[30, 35], [70, 35], [50, 52], [35, 72], [65, 72]], dtype=np.float32
    )
    kps_a_ref = kps_a_raw + 2.5
    kps_b_raw = kps_a_raw + np.array([120.0, 0.0], dtype=np.float32)
    lmk_68 = np.full((68, 2), 50.0, dtype=np.float32)
    lmk_203 = np.full((203, 2), 52.0, dtype=np.float32)

    emb_t1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_t2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb_t1)
    t2 = SimpleNamespace(face_id="2", get_embedding=lambda _m: emb_t2)

    call_log: list[tuple[str, float, float]] = []

    def _run_lm(_img, bbox, det_kps, detect_mode="68", **_k):
        call_log.append((str(detect_mode), float(bbox[0]), float(det_kps[0, 0])))
        if detect_mode == "203":
            return kps_a_ref.copy(), lmk_203.copy(), []
        if float(bbox[0]) < 100.0:
            return kps_a_ref.copy(), lmk_68.copy(), np.full(68, 0.9, dtype=np.float32)
        return kps_b_raw.copy(), lmk_68.copy(), np.full(68, 0.9, dtype=np.float32)

    def _run_rec(_img, kps, *_a, **_k):
        return (emb_t1.copy() if float(kps[0, 0]) < 100.0 else emb_t2.copy()), None

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            np.stack([box_a, box_b]),
            np.stack([kps_a_raw, kps_b_raw]),
            None,
            np.array([0.95, 0.95], dtype=np.float32),
            [11, 12],
        ),
        run_recognize_direct=_run_rec,
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1, "2": t2})
    params = {
        "1": {"FaceExpressionEnableBothToggle": True},
        "2": {
            "IrisColorEnableToggle": True,
            "FaceEditorEnableToggle": True,
            "AutoMouthExpressionEnableToggle": True,
            "AutoMouthRestoreModeSelection": "Face Parser Only",
        },
    }
    ctrl = _base_control(
        LandmarkDetectToggle=True,
        LandmarkDetectModelSelection="68",
        KPSSmoothingEnableToggle=False,
    )
    _b, _k5, _ka, out_203 = det.run(
        np.zeros((256, 256, 3), dtype=np.uint8),
        ctrl,
        params,
        is_master_edit_active=True,
        frame_number=0,
    )
    # Face A (Expression) ran "68" first, then "203" seeded with refined x=32.5 (NOT raw 30.0)!
    # Face B (IrisColor + FaceEditor + Face Parser Only) ran "68" only and skipped pre-swap "203".
    assert call_log == [
        ("68", 10.0, 30.0),
        ("203", 10.0, 32.5),
        ("68", 130.0, 150.0),
    ]
    assert out_203.shape == (2, 203, 2)
    assert np.allclose(out_203[0], lmk_203)
    assert np.all(out_203[1] == 0.0)


def test_ema_expression_responsive_203_and_translated_fallback():
    """203 EMA uses higher alpha on eye/lip indices than rigid contour, and translates prev_203 on failure."""
    bbox = np.array([[20.0, 20.0, 120.0, 120.0]], dtype=np.float32)
    k5_0 = np.array(
        [[[45, 50], [95, 50], [70, 70], [50, 95], [90, 95]]], dtype=np.float32
    )
    k5_1 = k5_0 + np.array([[[2.0, 0.0]]], dtype=np.float32)
    k5_2 = k5_1 + np.array([[[4.0, 2.0]]], dtype=np.float32)

    lm203_0 = np.full((203, 2), 60.0, dtype=np.float32)
    lm203_1 = np.full((203, 2), 70.0, dtype=np.float32)
    lm203_fail = np.zeros((203, 2), dtype=np.float32)
    seq = {"step": 0}

    def _run_detect(*_a, **_k):
        k5 = [k5_0, k5_1, k5_2][seq["step"]]
        return bbox.copy(), k5.copy(), None, np.array([0.95], dtype=np.float32), [5]

    def _run_lm(*_a, **_k):
        l203 = [lm203_0, lm203_1, lm203_fail][seq["step"]]
        return np.empty((0, 2), dtype=np.float32), l203.copy(), []

    fw = SimpleNamespace(
        run_detect=_run_detect,
        run_recognize_direct=lambda *_a, **_k: (np.ones(4, dtype=np.float32), None),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda _a, _b: 95.0,
    )
    det = _make_detector(fw, {"1": SimpleNamespace(face_id="1")})
    ctrl = _base_control(
        LandmarkDetectToggle=False,
        KPSSmoothingEnableToggle=True,
        KPSEmaAlphaSlider=20,
    )
    params = {"1": {"FaceExpressionEnableBothToggle": True}}
    frame = np.zeros((256, 256, 3), dtype=np.uint8)

    with patch(
        FIND_BEST_MATCH_PATH,
        return_value=(SimpleNamespace(face_id="1"), params["1"], 95.0),
    ):
        seq["step"] = 0
        det.run(frame, ctrl, params, frame_number=0)

        seq["step"] = 1
        _, _, _, out203_1 = det.run(frame, ctrl, params, frame_number=1)
        # Eye/lip point (idx 6) responds much faster than rigid contour point (idx 150)
        assert float(out203_1[0, 6, 0]) > float(out203_1[0, 150, 0]) + 2.0

        # Frame 2: 203 fails (returns zeros), kps_5 moves by (+4, +2) -> prev_203 translates instead of staying frozen!
        prev_eye_x = float(out203_1[0, 6, 0])
        seq["step"] = 2
        _, _, _, out203_2 = det.run(frame, ctrl, params, frame_number=2)
        assert float(out203_2[0, 6, 0]) > prev_eye_x + 0.5


def test_run_bundle_returns_typed_frame_detections_and_stateless_preserves_state():
    """run_bundle returns FrameDetections with head_bboxes/embeddings/metadata, and
    stateless=True leaves ByteTrack, EMA smoothing, and identity memory untouched."""
    from app.processors.video_utils.sequential_detector import FrameDetections

    bbox = np.array([[20.0, 20.0, 120.0, 120.0]], dtype=np.float32)
    k5 = np.array(
        [[[45, 50], [95, 50], [70, 70], [50, 95], [90, 95]]], dtype=np.float32
    )
    head_box = np.array([[10.0, 10.0, 130.0, 140.0, 0.95]], dtype=np.float32)
    lm68 = np.full((68, 2), 65.0, dtype=np.float32)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb)

    bypass_flags: list[bool] = []

    def _run_detect(*_a, **kw):
        bypass_flags.append(bool(kw.get("bypass_bytetrack", False)))
        return bbox.copy(), k5.copy(), None, np.array([0.95], dtype=np.float32), [42]

    fw = SimpleNamespace(
        run_detect=_run_detect,
        run_recognize_direct=lambda *_a, **_k: (emb.copy(), None),
        run_detect_head_bboxes=lambda _img: head_box.copy(),
        run_detect_landmark=lambda *_a, **_k: (k5[0].copy(), lm68.copy(), []),
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1})
    ctrl = _base_control(
        LandmarkDetectToggle=True,
        LandmarkDetectModelSelection="hrffa",
        KPSSmoothingEnableToggle=True,
        KPSEmaAlphaSlider=35,
    )
    frame = np.zeros((256, 256, 3), dtype=np.uint8)

    # 1. Sequential call populates typed FrameDetections & updates state
    bundle_seq = det.run_bundle(frame, ctrl, {}, frame_number=0)
    assert isinstance(bundle_seq, FrameDetections)
    assert bypass_flags[-1] is False
    assert bundle_seq.bboxes is not None and bundle_seq.bboxes.shape == (1, 4)
    assert bundle_seq.head_bboxes is not None and np.allclose(
        bundle_seq.head_bboxes, head_box
    )
    assert bundle_seq.embeddings is not None and len(bundle_seq.embeddings[1]) == 1
    assert len(bundle_seq.face_metadata) == 1
    assert "tid_42" in det._smoothed_kps
    saved_smoothed = {k: v.copy() for k, v in det._smoothed_kps.items()}
    saved_mem_keys = set(det._track_identity_memory.keys())
    saved_last_meta = list(det._last_frame_face_metadata)

    # 2. Stateless call uses bypass_bytetrack=True and leaves ALL temporal state untouched!
    ctrl_other = dict(ctrl)
    ctrl_other["ManualRotationEnableToggle"] = True
    ctrl_other["ManualRotationAngleSlider"] = 90
    bundle_stateless = det.run_bundle(
        frame,
        ctrl_other,
        {},
        frame_number=99,
        stateless=True,
        skip_manual_rotation=True,
    )
    assert isinstance(bundle_stateless, FrameDetections)
    assert bypass_flags[-1] is True
    assert bundle_stateless.bboxes is not None and bundle_stateless.bboxes.shape == (
        1,
        4,
    )
    assert bundle_stateless.head_bboxes is not None
    assert bundle_stateless.face_metadata[0]["track_id"] is None
    assert set(det._smoothed_kps.keys()) == set(saved_smoothed.keys())
    for k, v in saved_smoothed.items():
        assert np.allclose(det._smoothed_kps[k], v)
    assert set(det._track_identity_memory.keys()) == saved_mem_keys
    assert det._last_frame_face_metadata == saved_last_meta


def test_default_params_203_not_discarded_and_mode_203_runs_once():
    """default_params requiring 203 is preserved (not silently dropped), and default
    landmark_mode='203' with from_points=False does NOT run FaceLandmark203 twice."""
    bbox = np.array([[20.0, 20.0, 120.0, 120.0]], dtype=np.float32)
    k5 = np.array(
        [[[45, 50], [95, 50], [70, 70], [50, 95], [90, 95]]], dtype=np.float32
    )
    lmk_203 = np.full((203, 2), 66.0, dtype=np.float32)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb)

    lm_calls: list[tuple[str, bool]] = []

    def _run_lm(_img, _bbox, _kps, detect_mode="203", from_points=False, **_k):
        lm_calls.append((str(detect_mode), bool(from_points)))
        return k5[0].copy(), lmk_203.copy(), []

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            bbox.copy(),
            k5.copy(),
            None,
            np.array([0.95], dtype=np.float32),
            [1],
        ),
        run_recognize_direct=lambda *_a, **_k: (emb.copy(), None),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1})
    det.main_window.default_parameters = SimpleNamespace(
        data={
            "SimilarityThresholdSlider": 50,
            "FaceExpressionEnableBothToggle": True,
        }
    )
    ctrl = _base_control(
        LandmarkDetectToggle=True,
        LandmarkDetectModelSelection="203",
        DetectFromPointsToggle=False,
        KPSSmoothingEnableToggle=False,
    )
    # Empty local_params_for_worker -> falls back to default_params requiring 203
    bundle = det.run_bundle(
        np.zeros((256, 256, 3), dtype=np.uint8), ctrl, {}, frame_number=0
    )
    assert bundle is not None
    assert bundle.kpss_203 is not None and bundle.kpss_203.shape == (1, 203, 2)
    assert np.allclose(bundle.kpss_203[0], lmk_203)
    # Step 3a already produced valid 203 landmarks -> Step 3b MUST reuse them (1 call, not 2!)
    assert lm_calls == [("203", False)]


def test_reset_state_is_thread_safe_during_active_run_bundle():
    """Calling reset_state() from GUI thread while run_bundle() is executing defers
    clearing safely without blocking or causing dict-changed-size RuntimeError."""
    import threading

    entered_detect = threading.Event()
    allow_finish = threading.Event()
    tracker_resets: list[int] = []

    bbox = np.array([[20.0, 20.0, 120.0, 120.0]], dtype=np.float32)
    k5 = np.array(
        [[[45, 50], [95, 50], [70, 70], [50, 95], [90, 95]]], dtype=np.float32
    )
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb)

    def _blocking_detect(*_a, **_k):
        entered_detect.set()
        allow_finish.wait(timeout=3.0)
        return bbox.copy(), k5.copy(), None, np.array([0.95], dtype=np.float32), [9]

    fw = SimpleNamespace(
        run_detect=_blocking_detect,
        run_recognize_direct=lambda *_a, **_k: (emb.copy(), None),
        run_detect_landmark=lambda *_a, **_k: (k5[0].copy(), k5[0].copy(), []),
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
        reset_face_tracker=lambda: tracker_resets.append(1),
    )
    det = _make_detector(fw, {"1": t1})
    det._smoothed_kps["tid_9"] = k5[0].copy()
    ctrl = _base_control(LandmarkDetectToggle=False, KPSSmoothingEnableToggle=True)

    errors: list[Exception] = []

    def _run_feeder():
        try:
            det.run_bundle(
                np.zeros((256, 256, 3), dtype=np.uint8), ctrl, {}, frame_number=0
            )
        except Exception as exc:
            errors.append(exc)

    th = threading.Thread(target=_run_feeder)
    th.start()
    assert entered_detect.wait(timeout=2.0)

    # GUI-thread reset while run_bundle is in flight must return immediately and defer clear
    det.reset_state()
    assert det._pending_reset.is_set()
    assert "tid_9" in det._smoothed_kps  # not mutated mid-flight!

    allow_finish.set()
    th.join(timeout=3.0)
    assert errors == []
    # Deferred reset applied cleanly on run_bundle completion
    assert not det._pending_reset.is_set()
    assert det._smoothed_kps == {}
    assert len(tracker_resets) == 1


def test_snapshot_restore_tracking_state_defaults_and_preserves_extra_fields():
    fw = SimpleNamespace(reset_face_tracker=lambda: None)
    det = _make_detector(fw, {})
    det.restore_tracking_state({})
    assert det._next_local_track_id == -1

    det._smoothed_track_missed["tid_1"] = 3
    det._last_rotation_key = (True, 90)
    det._last_smoothing_config = ("RetinaFace", True, "203", False, False)
    det._last_frame_head_bboxes = np.array(
        [[1.0, 2.0, 3.0, 4.0, 0.9]], dtype=np.float32
    )
    snap = det.snapshot_tracking_state()

    det.reset_state()
    assert det._last_rotation_key is None
    assert det._smoothed_track_missed == {}

    det.restore_tracking_state(snap)
    assert det._smoothed_track_missed == {"tid_1": 3}
    assert det._last_rotation_key == (True, 90)
    assert det._last_smoothing_config == ("RetinaFace", True, "203", False, False)
    assert det._last_frame_head_bboxes is not None
    assert np.allclose(det._last_frame_head_bboxes, [[1.0, 2.0, 3.0, 4.0, 0.9]])


def test_show_bboxes_in_playback_and_all_detected_neighbor_preservation():
    """show_bboxes=True preserves unmatched faces in playback without polluting temporal
    memory or running heavy Step 3 landmarks, and all_detected_* carries all faces."""
    box_a = np.array([10.0, 10.0, 90.0, 90.0], dtype=np.float32)
    box_b = np.array([100.0, 10.0, 180.0, 90.0], dtype=np.float32)
    k5_a = np.array(
        [[30, 35], [70, 35], [50, 52], [35, 72], [65, 72]], dtype=np.float32
    )
    k5_b = k5_a + np.array([90.0, 0.0], dtype=np.float32)
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb_a)

    lm_boxes_seen: list[float] = []

    def _run_lm(_img, bbox, _kps, **_k):
        lm_boxes_seen.append(float(bbox[0]))
        return (
            k5_a.copy(),
            np.full((68, 2), 50.0, dtype=np.float32),
            np.full(68, 0.9, dtype=np.float32),
        )

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            np.stack([box_a, box_b]),
            np.stack([k5_a, k5_b]),
            None,
            np.array([0.95, 0.95], dtype=np.float32),
            [11, 12],
        ),
        run_recognize_direct=lambda _img, kps, *_a, **_k: (
            (emb_a.copy() if float(kps[0, 0]) < 80.0 else emb_b.copy()),
            None,
        ),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1})
    frame = np.zeros((256, 256, 3), dtype=np.uint8)

    # 1. show_bboxes=False: filtered output has only target A, but all_detected_* has BOTH A and B
    ctrl_no_box = _base_control(
        LandmarkDetectToggle=False, ShowAllDetectedFacesBBoxToggle=False
    )
    b1 = det.run_bundle(frame, ctrl_no_box, {}, frame_number=0)
    assert b1 is not None
    assert b1.bboxes is not None and b1.bboxes.shape == (1, 4)
    assert b1.all_detected_bboxes is not None and b1.all_detected_bboxes.shape == (2, 4)
    assert b1.all_detected_kpss_5 is not None and b1.all_detected_kpss_5.shape == (
        2,
        5,
        2,
    )

    # 2. show_bboxes=True in playback: includes unmatched B for overlay, but does NOT add B
    # to _temporal_memory or _track_identity_memory and skips Step 3 heavy landmarks for B.
    det.reset_state()
    lm_boxes_seen.clear()
    ctrl_box = _base_control(
        LandmarkDetectToggle=True,
        LandmarkDetectModelSelection="68",
        ShowAllDetectedFacesBBoxToggle=True,
    )
    b2 = det.run_bundle(frame, ctrl_box, {}, frame_number=1)
    assert b2 is not None
    assert b2.bboxes is not None and b2.bboxes.shape == (2, 4)
    assert [m["match_status"] for m in b2.face_metadata] == ["matched", "unmatched"]
    # Face A (10.0) ran Step 3 dense landmarks; unmatched Face B (100.0) only ran Step 2 retry
    # and was skipped in Step 3 (its dense kpss stays 5-pt fallback, while Face A got 68-pt).
    assert lm_boxes_seen.count(10.0) == 1
    assert (
        b2.kpss is not None
        and b2.kpss[0].shape == (68, 2)
        and b2.kpss[1].shape == (5, 2)
    )
    assert len(det._temporal_memory) == 1
    assert set(det._track_identity_memory.keys()) == {11}


def test_rotate_frame_manual_rot90_matches_cv2_rotate_and_vr_helpers():
    import torch

    img_np = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    img_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
    for ang in (90, 180, 270):
        rot_np, _ = SequentialDetector._rotate_frame_manual(img_np, None, ang)
        rot_np_dropped, rot_t = SequentialDetector._rotate_frame_manual(
            img_np, img_t, ang
        )
        assert rot_np is not None and rot_t is not None
        # M9b: when frame_tensor is supplied, unrotated frame_rgb is dropped (None)
        assert rot_np_dropped is None
        assert np.array_equal(rot_np, rot_t.permute(1, 2, 0).numpy())

    # Out-of-order two-face VR EMA isolation + late-frame history seed + M5 203 expr boost
    det = SequentialDetector(SimpleNamespace(control={}))
    k1 = np.full((5, 2), 100.0, dtype=np.float32)
    k2 = np.full((5, 2), 150.0, dtype=np.float32)
    det.smooth_vr_crop_landmarks("L", 0.0, 0.0, k1, alpha=0.5, frame_number=10)
    det.smooth_vr_crop_landmarks("L", 0.0, 0.0, k1 + 2.0, alpha=0.5, frame_number=12)
    # Late frame 11 for track 1 -> recorded in history
    det.smooth_vr_crop_landmarks("L", 0.0, 0.0, k1 + 1.0, alpha=0.5, frame_number=11)
    # Second face at frame 11 near track 1 must NOT collide with track 1's history[11]
    det.smooth_vr_crop_landmarks("L", 1.0, 0.0, k2, alpha=0.5, frame_number=11)
    assert len([k for k in det._vr_kps_ema if k[0] == "L"]) == 2

    # Late frame older than all history seeds history for subsequent late frames
    det_late = SequentialDetector(SimpleNamespace(control={}))
    det_late.smooth_vr_crop_landmarks("L", 0.0, 0.0, k1, alpha=0.5, frame_number=20)
    det_late.smooth_vr_crop_landmarks(
        "L", 0.0, 0.0, k1 + 4.0, alpha=0.5, frame_number=18
    )
    out_19 = det_late.smooth_vr_crop_landmarks(
        "L", 0.0, 0.0, k1 + 8.0, alpha=0.5, frame_number=19
    )
    assert abs(float(out_19[0, 0]) - 106.0) < 1e-3

    # M5: VR 203-pt EMA boosts expression indices faster than rigid contour indices
    det_203 = SequentialDetector(SimpleNamespace(control={}))
    k203_0 = np.full((203, 2), 100.0, dtype=np.float32)
    k203_1 = np.full((203, 2), 110.0, dtype=np.float32)
    det_203.smooth_vr_crop_landmarks(
        "L", 0.0, 0.0, k203_0, alpha=0.35, frame_number=1, identity_key="face_1"
    )
    out_203 = det_203.smooth_vr_crop_landmarks(
        "L", 0.0, 0.0, k203_1, alpha=0.35, frame_number=2, identity_key="face_1"
    )
    assert float(out_203[10, 0]) > float(out_203[150, 0]) + 2.0


def test_step4_ema_drops_unrequested_203_and_caps_consecutive_203_misses():
    """HIGH-3: Disabling 203 on Face A while Face B keeps 203 must emit zeros for Face A
    (never fabricating/translating a stale mesh), and consecutive 203 misses on a face that
    requests 203 must cap rigid translation at _MAX_203_MISS_FRAMES before resetting to zeros."""
    box_a = np.array([10.0, 10.0, 90.0, 90.0], dtype=np.float32)
    box_b = np.array([130.0, 10.0, 210.0, 90.0], dtype=np.float32)
    k5_a = np.array(
        [[30, 35], [70, 35], [50, 52], [35, 72], [65, 72]], dtype=np.float32
    )
    k5_b = k5_a + np.array([120.0, 0.0], dtype=np.float32)
    lmk_203_a = np.full((203, 2), 45.0, dtype=np.float32)
    lmk_203_b = np.full((203, 2), 165.0, dtype=np.float32)
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb_a)
    t2 = SimpleNamespace(face_id="2", get_embedding=lambda _m: emb_b)

    state = {"shift": 0.0, "miss_b": False}

    def _run_lm(_img, bbox, _kps, detect_mode="203", **_k):
        if detect_mode == "203":
            if float(bbox[0]) < 100.0:
                return k5_a + state["shift"], lmk_203_a + state["shift"], []
            if state["miss_b"]:
                return [], [], []
            return k5_b + state["shift"], lmk_203_b + state["shift"], []
        return [], [], []

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            np.stack([box_a + state["shift"], box_b + state["shift"]]),
            np.stack([k5_a + state["shift"], k5_b + state["shift"]]),
            None,
            np.array([0.95, 0.95], dtype=np.float32),
            [11, 12],
        ),
        run_recognize_direct=lambda _img, kps, *_a, **_k: (
            (emb_a.copy() if float(kps[0, 0]) < 100.0 else emb_b.copy()),
            None,
        ),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1, "2": t2})
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    ctrl = _base_control(
        LandmarkDetectToggle=False,
        KPSSmoothingEnableToggle=True,
        KPSEmaAlphaSlider=50,
    )

    # Frame 0: Both A and B have 203 enabled
    params_both = {
        "1": {"FaceExpressionEnableBothToggle": True},
        "2": {"FaceExpressionEnableBothToggle": True},
    }
    b0 = det.run_bundle(frame, ctrl, params_both, frame_number=0)
    assert (
        b0 is not None
        and not np.all(b0.kpss_203[0] == 0)
        and not np.all(b0.kpss_203[1] == 0)
    )

    # Frame 1: Face A disables 203 while Face B keeps it -> Face A must be ALL ZEROS
    state["shift"] = 2.0
    params_b_only = {
        "1": {"FaceExpressionEnableBothToggle": False},
        "2": {"FaceExpressionEnableBothToggle": True},
    }
    b1 = det.run_bundle(frame, ctrl, params_b_only, frame_number=1)
    assert b1 is not None
    assert np.all(b1.kpss_203[0] == 0)
    assert "tid_11" not in det._smoothed_dense_kps_203
    assert not np.all(b1.kpss_203[1] == 0)

    # Frames 2..5: Face B misses 203 consecutively -> translates up to _MAX_203_MISS_FRAMES (3),
    # then resets to zeros on miss #4 so downstream falls back cleanly instead of drifting.
    state["miss_b"] = True
    for miss_idx in range(1, SequentialDetector._MAX_203_MISS_FRAMES + 1):
        state["shift"] += 1.0
        bm = det.run_bundle(frame, ctrl, params_b_only, frame_number=1 + miss_idx)
        assert bm is not None and not np.all(bm.kpss_203[1] == 0)

    state["shift"] += 1.0
    b_over = det.run_bundle(
        frame,
        ctrl,
        params_b_only,
        frame_number=2 + SequentialDetector._MAX_203_MISS_FRAMES,
    )
    assert b_over is not None
    assert np.all(b_over.kpss_203[1] == 0)
    assert "tid_12" not in det._smoothed_dense_kps_203


def test_cpu_roi_hrffa_passes_empty_heads_when_head_unassigned_and_m9a_params():
    """HIGH-4 & M9a: CPU-ROI / preuploaded_roi hrffa passes empty (0,5) head_bboxes
    (never None) when DEIMv2 already ran with no head assigned; and face_requires_203
    respects default_params when local_params_for_worker is None or int-keyed."""
    box = np.array([20.0, 20.0, 100.0, 100.0], dtype=np.float32)
    k5 = np.array([[40, 45], [80, 45], [60, 62], [45, 82], [75, 82]], dtype=np.float32)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb)

    seen_heads: list = []
    seen_hrffa_shapes: list[tuple[int, ...]] = []
    seen_203_calls = {"n": 0}

    def _run_lm(img, _bbox, _kps, detect_mode="hrffa", head_bboxes=None, **_k):
        if detect_mode == "hrffa":
            seen_heads.append(head_bboxes)
            seen_hrffa_shapes.append(tuple(img.shape))
            return k5.copy(), np.full((68, 2), 50.0, dtype=np.float32), []
        if detect_mode == "203":
            seen_203_calls["n"] += 1
            return k5.copy(), np.full((203, 2), 50.0, dtype=np.float32), []
        return [], [], []

    # Distant head box (in 640x640 det space) so assign_head_bboxes_to_faces assigns None
    distant_head = np.array([[500.0, 500.0, 600.0, 600.0, 0.9]], dtype=np.float32)
    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            np.stack([box]),
            np.stack([k5]),
            None,
            np.array([0.95], dtype=np.float32),
            [11],
        ),
        run_detect_head_bboxes=lambda *_a, **_k: distant_head.copy(),
        run_recognize_direct=lambda *_a, **_k: (emb.copy(), None),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1})
    det.main_window.default_parameters = SimpleNamespace(
        data={"FaceExpressionEnableBothToggle": True, "SimilarityThresholdSlider": 50}
    )
    # 720x720 (> target_det_side == 640) ensures use_cpu_roi_detection == True!
    frame = np.zeros((720, 720, 3), dtype=np.uint8)
    ctrl = _base_control(
        LandmarkDetectToggle=True,
        LandmarkDetectModelSelection="hrffa",
    )

    # Case 1 (preuploaded_roi branch): local_params_for_worker=None with default_params
    # requiring 203 triggers shared ROI upload -> preuploaded_roi hrffa + 203 extraction.
    bundle = det.run_bundle(frame, ctrl, None, frame_number=0)
    assert bundle is not None
    assert len(seen_heads) == 1
    assert isinstance(seen_heads[0], np.ndarray) and seen_heads[0].shape == (0, 5)
    assert seen_hrffa_shapes[0][1] < 720 and seen_hrffa_shapes[0][2] < 720
    assert seen_203_calls["n"] == 1

    # Case 2 (direct use_cpu_roi_detection branch, preuploaded_roi=None): 203 disabled
    seen_heads.clear()
    seen_hrffa_shapes.clear()
    seen_203_calls["n"] = 0
    det.main_window.default_parameters = SimpleNamespace(
        data={"SimilarityThresholdSlider": 50}
    )
    bundle_no_203 = det.run_bundle(
        frame, ctrl, {"1": {"FaceExpressionEnableBothToggle": False}}, frame_number=1
    )
    assert bundle_no_203 is not None
    assert len(seen_heads) == 1
    assert isinstance(seen_heads[0], np.ndarray) and seen_heads[0].shape == (0, 5)
    assert seen_hrffa_shapes[0][1] < 720 and seen_hrffa_shapes[0][2] < 720
    assert seen_203_calls["n"] == 0

    # Case 3: int-keyed local_params_for_worker with string face_id="1"
    seen_203_calls["n"] = 0
    bundle2 = det.run_bundle(
        frame, ctrl, {1: {"FaceExpressionEnableBothToggle": True}}, frame_number=2
    )
    assert bundle2 is not None
    assert seen_203_calls["n"] == 1


def test_m9a_parameters_dict_preserved_and_unconfigured_face_no_203_bleed():
    """M9a edge cases: ParametersDict._default_parameters is never stripped (whether
    default_params is empty or non-empty), and an unconfigured face (fp_i=None) with
    empty default_params does not bleed another face's requires_203."""
    box_a = np.array([20.0, 20.0, 90.0, 90.0], dtype=np.float32)
    box_b = np.array([150.0, 20.0, 220.0, 90.0], dtype=np.float32)
    k5_a = np.array(
        [[35, 40], [75, 40], [55, 55], [40, 72], [70, 72]], dtype=np.float32
    )
    k5_b = k5_a + np.array([130.0, 0.0], dtype=np.float32)
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb_a)
    t2 = SimpleNamespace(face_id="2", get_embedding=lambda _m: emb_b)

    seen_203_calls = {"n": 0}

    def _run_lm(_img, _bbox, _kps, detect_mode="203", **_k):
        if detect_mode == "203":
            seen_203_calls["n"] += 1
            return k5_a.copy(), np.full((203, 2), 42.0, dtype=np.float32), []
        return [], [], []

    fw = SimpleNamespace(
        run_detect=lambda *_a, **_k: (
            np.stack([box_a, box_b]),
            np.stack([k5_a, k5_b]),
            None,
            np.array([0.95, 0.95], dtype=np.float32),
            [11, 12],
        ),
        run_recognize_direct=lambda _img, kps, *_a, **_k: (
            (emb_a.copy() if float(kps[0, 0]) < 100.0 else emb_b.copy()),
            None,
        ),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )

    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    ctrl = _base_control(LandmarkDetectToggle=False)

    def _fake_match(emb, *_a, **_k):
        if float(emb[0]) > 0.5:
            return t1, {}, 95.0
        return t2, {}, 95.0

    # 1. ParametersDict with key ONLY in _default_parameters + empty default_params ->
    #    must preserve _default_parameters, AND unconfigured face "2" must NOT bleed 203!
    det = _make_detector(fw, {"1": t1, "2": t2})
    det.main_window.default_parameters = ParametersDict({}, {})
    pd_f1 = ParametersDict({}, {"FaceExpressionEnableBothToggle": True})
    with patch(FIND_BEST_MATCH_PATH, side_effect=_fake_match):
        b1 = det.run_bundle(frame, ctrl, {"1": pd_f1}, frame_number=0)
    assert b1 is not None
    assert seen_203_calls["n"] == 1
    assert not np.all(b1.kpss_203[0] == 0)
    assert np.all(b1.kpss_203[1] == 0)

    # 2. Same ParametersDict with NON-EMPTY default_params (missing the 203 key) ->
    #    must STILL preserve fp_i._default_parameters!
    seen_203_calls["n"] = 0
    det.main_window.default_parameters = ParametersDict(
        {"SimilarityThresholdSlider": 50}, {"SimilarityThresholdSlider": 50}
    )
    b2 = det.run_bundle(frame, ctrl, {"1": pd_f1}, frame_number=1)
    assert b2 is not None
    assert seen_203_calls["n"] == 1
    assert not np.all(b2.kpss_203[0] == 0)
    assert np.all(b2.kpss_203[1] == 0)


def test_dense_kps_203_misses_cleared_on_all_exit_paths_and_snapshotted():
    """HIGH-3 cleanup: _dense_kps_203_misses is snapshotted/restored for offline scans
    and cleared/popped on smoothing-config change, zero-face TTL expiry, and no-target exit."""
    box = np.array([20.0, 20.0, 100.0, 100.0], dtype=np.float32)
    k5 = np.array([[40, 45], [80, 45], [60, 62], [45, 82], [75, 82]], dtype=np.float32)
    lmk_203 = np.full((203, 2), 60.0, dtype=np.float32)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    t1 = SimpleNamespace(face_id="1", get_embedding=lambda _m: emb)

    state = {"empty": False, "miss_203": False}

    def _run_det(*_a, **_k):
        if state["empty"]:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                None,
                np.empty((0,), dtype=np.float32),
                [],
            )
        return (
            np.stack([box]),
            np.stack([k5]),
            None,
            np.array([0.95], dtype=np.float32),
            [11],
        )

    def _run_lm(_img, _bbox, _kps, detect_mode="203", **_k):
        if detect_mode == "203":
            if state["miss_203"]:
                return [], [], []
            return k5.copy(), lmk_203.copy(), []
        return k5.copy(), np.full((68, 2), 50.0, dtype=np.float32), []

    fw = SimpleNamespace(
        run_detect=_run_det,
        run_recognize_direct=lambda *_a, **_k: (emb.copy(), None),
        run_detect_landmark=_run_lm,
        findCosineDistance=lambda a, b: float(np.dot(a, b) * 100.0),
    )
    det = _make_detector(fw, {"1": t1})
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    params = {"1": {"FaceExpressionEnableBothToggle": True}}
    ctrl = _base_control(
        LandmarkDetectToggle=False,
        LandmarkDetectModelSelection="68",
        KPSSmoothingEnableToggle=True,
        KPSEmaAlphaSlider=50,
    )

    def _seed_miss(start_frame: int) -> None:
        state["empty"] = False
        state["miss_203"] = False
        det.run_bundle(frame, ctrl, params, frame_number=start_frame)
        state["miss_203"] = True
        det.run_bundle(frame, ctrl, params, frame_number=start_frame + 1)
        assert det._dense_kps_203_misses.get("tid_11") == 1

    # 1. snapshot_tracking_state / restore_tracking_state preserves _dense_kps_203_misses
    _seed_miss(0)
    snap = det.snapshot_tracking_state()
    det._dense_kps_203_misses["tid_11"] = 99
    det.restore_tracking_state(snap)
    assert det._dense_kps_203_misses == {"tid_11": 1}

    # 2. Smoothing-config change clears _dense_kps_203_misses (L1020)
    ctrl_changed = dict(ctrl, LandmarkDetectModelSelection="98")
    state["miss_203"] = False
    det.run_bundle(frame, ctrl_changed, params, frame_number=2)
    assert det._dense_kps_203_misses.get("tid_11") == 0
    # Verify clearing even when subsequent frame has no faces
    det.reset_state()
    _seed_miss(10)
    state["empty"] = True
    det.run_bundle(frame, ctrl_changed, params, frame_number=12)
    assert det._dense_kps_203_misses == {}

    # 3. Zero-face TTL expiry pops expired track from _dense_kps_203_misses (L2030)
    det.reset_state()
    _seed_miss(20)
    state["empty"] = True
    for step in range(SequentialDetector._KPS_TRACK_TTL + 1):
        det.run_bundle(frame, ctrl, params, frame_number=22 + step)
    assert "tid_11" not in det._dense_kps_203_misses
    assert "tid_11" not in det._smoothed_dense_kps_203

    # 4. No-target strict early exit clears _dense_kps_203_misses (L995)
    det.reset_state()
    _seed_miss(40)
    det.run_bundle(frame, ctrl, params, frame_number=42, target_faces_override={})
    assert det._dense_kps_203_misses == {}
    assert det._smoothed_dense_kps_203 == {}
