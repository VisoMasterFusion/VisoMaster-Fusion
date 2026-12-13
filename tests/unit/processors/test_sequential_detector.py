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
    assert set(detector._smoothed_kps) == {"tid_1", "tid_2"}
    assert not [line for line in printed if "Dense KPS" in line]


def test_run_bypasses_when_manual_rotation_enabled():
    detector = _make_detector(SimpleNamespace(), {"1": object()})
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    result = detector.run(
        frame_rgb=frame,
        local_control_for_worker={"ManualRotationEnableToggle": True},
        frame_number=0,
    )
    assert result == (None, None, None, None)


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
    # Seed cached 68-pt dense kps on track tid_1 before current frame produces 106-pt kps.
    detector._smoothed_kps["tid_1"] = kps_5[0].copy()
    detector._smoothed_dense_kps["tid_1"] = np.ones((68, 2), dtype=np.float32)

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
    assert detector._smoothed_dense_kps["tid_1"].shape == (106, 2)
    assert "tid_1" not in detector._smoothed_dense_kps_203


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
