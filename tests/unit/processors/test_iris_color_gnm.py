"""Iris Color with the eyes found by Google's GNM landmarks (729 points)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.helpers.landmark_lines import LANDMARK_LINES
from app.processors import iris_color

CENTERS = ((180.0, 210.0), (332.0, 210.0))
RING = 13.0


def _glr_points(lid_ry: float = 16.0, iris_dx: float = 0.0) -> np.ndarray:
    points = np.zeros((729, 2), dtype=np.float32)
    for (cx, cy), (iris_ids, upper_ids, lower_ids) in zip(
        CENTERS, iris_color.GLR_EYES, strict=True
    ):
        ring = np.linspace(0.0, 2.0 * np.pi, len(iris_ids), endpoint=False)
        points[list(iris_ids)] = np.stack(
            (cx + iris_dx + RING * np.cos(ring), cy + RING * np.sin(ring)), axis=1
        )
        for lid_ids, side in ((upper_ids, -1.0), (lower_ids, 1.0)):
            lid = np.linspace(np.pi, 0.0, len(lid_ids))
            points[list(lid_ids)] = np.stack(
                (cx + 34.0 * np.cos(lid), cy + side * lid_ry * np.sin(lid)), axis=1
            )
    return points


def _sigmas(left: float = 0.8, right: float = 0.8) -> np.ndarray:
    sigmas = np.full(729, 0.8, dtype=np.float32)
    for value, (iris_ids, *_lids) in zip((left, right), iris_color.GLR_EYES):
        sigmas[list(iris_ids)] = value
    return sigmas


def _worker(glr, points_478=None):
    calls: list[str] = []

    class _FakeFLD:
        def detect_face_landmark_478_aligned(self, _rgb_256):
            calls.append("478")
            return points_478

        def detect_face_landmark_glr729_aligned(self, rgb_512):
            calls.append("gnm")
            assert tuple(rgb_512.shape) == (3, 512, 512)
            return glr

    worker = SimpleNamespace(
        function_worker=SimpleNamespace(face_landmark_detectors=_FakeFLD())
    )
    return worker, calls


def _params(**extra):
    return {
        **iris_color.DEFAULTS,
        "IrisColorEnableToggle": True,
        "IrisColorSelection": iris_color.RGB,
        "IrisColorRedSlider": 0,
        "IrisColorGreenSlider": 200,
        "IrisColorBlueSlider": 0,
        "IrisColorStrengthSlider": 100,
        "IrisColorAutoFitToggle": False,
        "IrisColorAutoToneToggle": False,
        "IrisColorGNMToggle": True,
        **extra,
    }


def _face() -> torch.Tensor:
    return torch.full((3, 512, 512), 110.0)


def _painted(before: torch.Tensor, after: torch.Tensor) -> list[float]:
    change = (after - before).abs().sum(0)
    return [
        float(change[int(cy) - 20 : int(cy) + 20, int(cx) - 40 : int(cx) + 40].sum())
        for cx, cy in CENTERS
    ]


def test_button_is_off_by_default_and_follows_iris_color():
    option = iris_color.build_layout_section()["IrisColorGNMToggle"]
    assert option["default"] is False
    assert option["parentToggle"] == "IrisColorEnableToggle"


def test_eye_points_are_the_eyelid_and_iris_outlines_of_the_model():
    lines = {frozenset(line) for line in LANDMARK_LINES[729]}
    for iris_ids, upper_ids, lower_ids in iris_color.GLR_EYES:
        assert (upper_ids[0], upper_ids[-1]) == (lower_ids[0], lower_ids[-1])
        lids = (*upper_ids, *lower_ids[-2:0:-1])
        assert len(set(lids)) == len(lids) == 18
        for ring in (lids, iris_ids):
            closed = zip(ring, (*ring[1:], ring[0]), strict=True)
            assert all(frozenset(line) in lines for line in closed)


def test_points_are_written_in_the_478_layout():
    points = iris_color.glr_to_478(_glr_points(iris_dx=6.0))
    for (cx, cy), (index, ids) in zip(CENTERS, iris_color.EYES, strict=True):
        radius = RING * iris_color.GLR_IRIS_SCALE
        np.testing.assert_allclose(points[index], (cx + 6.0, cy), atol=0.05)
        np.testing.assert_allclose(
            points[index + 1 : index + 5],
            [
                (cx + 6.0 + radius, cy),
                (cx + 6.0, cy - radius),
                (cx + 6.0 - radius, cy),
                (cx + 6.0, cy + radius),
            ],
            atol=0.05,
        )
        lid = points[list(ids)]
        np.testing.assert_allclose(lid[0], (cx - 34.0, cy), atol=0.6)
        np.testing.assert_allclose(lid[8], (cx + 34.0, cy), atol=0.6)
        # Upper lid first, then the lower lid, both close to the real opening.
        assert (lid[1:8, 1] < cy).all() and (lid[9:, 1] > cy).all()
        assert lid[4, 1] == pytest.approx(cy - 16.0, abs=0.6)
        assert lid[12, 1] == pytest.approx(cy + 16.0, abs=0.6)
        geometry = iris_color._validate_eye_geometry(points, index, ids)
        assert geometry is not None


def test_points_follow_a_tilted_head():
    turn = np.deg2rad(25.0)
    rotation = np.array(
        [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]], np.float32
    )
    straight = iris_color.glr_to_478(_glr_points())
    tilted = iris_color.glr_to_478((_glr_points() - 256.0) @ rotation.T + 256.0)
    used = [
        i for index, ids in iris_color.EYES for i in (*ids, *range(index, index + 5))
    ]
    expected = (straight[used] - 256.0) @ rotation.T + 256.0
    np.testing.assert_allclose(tilted[used], expected, atol=0.1)


def test_eyelids_keep_their_shape_when_the_eye_looks_down():
    """The upper lid can go lower than the line between the two corners."""
    points = _glr_points()
    for (cx, cy), (_iris, upper_ids, lower_ids) in zip(CENTERS, iris_color.GLR_EYES):
        for lid_ids, depth in ((upper_ids, 2.0), (lower_ids, 9.0)):
            lid = np.linspace(np.pi, 0.0, len(lid_ids))
            points[list(lid_ids)] = np.stack(
                (cx + 34.0 * np.cos(lid), cy + depth * np.sin(lid)), axis=1
            )
    written = iris_color.glr_to_478(points)
    for (_cx, cy), (_index, ids) in zip(CENTERS, iris_color.EYES):
        lid = written[list(ids)]
        assert lid[4, 1] == pytest.approx(cy + 2.0, abs=0.1)
        assert lid[12, 1] == pytest.approx(cy + 9.0, abs=0.1)
        assert (lid[9:, 1] > lid[7:0:-1, 1]).all()


def test_points_that_are_not_numbers_skip_the_eye():
    points = _glr_points()
    points[iris_color.GLR_EYES[0][1][0]] = np.nan
    worker, _calls = _worker((points, _sigmas()))
    face = _face()
    first, second = _painted(face, iris_color.apply(face, _params(), worker))
    assert first == 0.0 and second > 100.0


def test_no_gradient_is_kept():
    worker, calls = _worker((_glr_points(), _sigmas()))
    face = _face().requires_grad_()
    out = iris_color.apply(face, _params(), worker)
    assert calls == ["gnm"]
    assert not out.requires_grad
    assert min(_painted(face.detach(), out)) > 100.0


@pytest.mark.parametrize("auto_fit", [False, True])
def test_gnm_replaces_the_478_model(auto_fit):
    worker, calls = _worker((_glr_points(), _sigmas()))
    face = _face()
    out = iris_color.apply(face, _params(IrisColorAutoFitToggle=auto_fit), worker)
    assert calls == ["gnm"]
    assert min(_painted(face, out)) > 100.0


def test_button_off_never_calls_gnm():
    points = iris_color.glr_to_478(_glr_points())
    worker, calls = _worker((_glr_points(), _sigmas()), points)
    iris_color.apply(_face(), _params(IrisColorGNMToggle=False), worker)
    assert calls == ["478"]


def test_478_takes_over_when_gnm_gives_nothing():
    points = iris_color.glr_to_478(_glr_points())
    worker, calls = _worker(None, points)
    face = _face()
    out = iris_color.apply(face, _params(), worker)
    assert calls == ["gnm", "478"]
    assert min(_painted(face, out)) > 100.0


def test_color_fades_out_with_the_doubt_of_each_eye():
    face = _face()

    def paint(left, right):
        worker, _calls = _worker((_glr_points(), _sigmas(left, right)))
        return _painted(face, iris_color.apply(face, _params(), worker))

    sure, _ = paint(0.8, 0.8)
    half, other = paint(68.0 * 0.0425, 0.8)
    hidden, still_there = paint(8.0, 0.8)
    assert hidden == 0.0
    assert 0.25 * sure < half < 0.75 * sure
    assert other > 100.0 and still_there > 100.0


def test_both_eyes_hidden_leave_the_face_untouched_without_the_478_model():
    worker, calls = _worker((_glr_points(), _sigmas(9.0, 9.0)))
    face = _face()
    out = iris_color.apply(face, _params(IrisColorAutoFitToggle=True), worker)
    assert calls == ["gnm"]
    assert torch.equal(out, face)


def test_narrow_eyes_stay_colored_only_with_gnm():
    points = iris_color.glr_to_478(_glr_points(lid_ry=3.2))
    index, ids = iris_color.EYES[0]
    assert iris_color._validate_eye_geometry(points, index, ids) is None
    assert (
        iris_color._validate_eye_geometry(points, index, ids, iris_color._OPENING_GLR)
        is not None
    )


def test_model_is_kept_loaded_while_the_button_is_on():
    from app.processors.models_processor import ModelsProcessor

    def active(**params):
        mp = ModelsProcessor.__new__(ModelsProcessor)
        mp.main_window = SimpleNamespace(
            control={"LandmarkDetectToggle": False},
            parameters={"t1": params},
            default_parameters=SimpleNamespace(data={}),
            target_faces={},
        )
        return mp.is_model_active_in_ui("FaceLandmarkGLRSmall")

    assert active(IrisColorEnableToggle=True, IrisColorGNMToggle=True) is True
    assert active(IrisColorEnableToggle=True, IrisColorGNMToggle=False) is False
    assert active(IrisColorEnableToggle=False, IrisColorGNMToggle=True) is False


def test_aligned_call_gives_points_and_doubt_in_face_pixels():
    from app.processors.face_landmark_detectors import FaceLandmarkDetectors

    seen = {}

    def run(model_name, inputs, _outputs):
        seen["model"], seen["image"] = model_name, inputs["image"]
        return [
            np.full((1, 729, 2), 224.0, np.float32),
            np.full((1, 729, 1), 4.0, np.float32),
        ]

    detectors = FaceLandmarkDetectors.__new__(FaceLandmarkDetectors)
    detectors.models_processor = SimpleNamespace(device="cpu")
    detectors._run_onnx_binding = run
    points, sigmas = detectors.detect_face_landmark_glr729_aligned(
        torch.full((3, 512, 512), 255, dtype=torch.uint8)
    )
    assert seen["model"] == "FaceLandmarkGLRSmall"
    assert tuple(seen["image"].shape) == (1, 3, 448, 448)
    assert float(seen["image"].max()) == pytest.approx(1.0)
    np.testing.assert_allclose(points, 256.0)
    np.testing.assert_allclose(sigmas, 2.0 * 512.0 / 448.0, rtol=1e-5)
    assert points.shape == (729, 2) and sigmas.shape == (729,)

    # The model needs whole pixel values to give a correct doubt.
    detectors.detect_face_landmark_glr729_aligned(torch.rand(3, 512, 512) * 255.0)
    pixels = seen["image"] * 255.0
    assert torch.allclose(pixels, pixels.round(), atol=1e-3)

    detectors._run_onnx_binding = lambda *_a: []
    assert detectors.detect_face_landmark_glr729_aligned(_face()) is None
