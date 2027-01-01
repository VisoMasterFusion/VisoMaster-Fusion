import numpy as np
import pytest
import torch

from app.helpers.landmark_lines import (
    DOT_COLOR_RGB,
    LANDMARK_LINES,
    LINE_COLOR_RGB,
    paint_landmark_lines,
)
from app.helpers.miscellaneous import paint_landmarks_on_image


def _grid_face(size: float = 400.0, offset: float = 40.0) -> np.ndarray:
    """729 points on a 27 x 27 grid."""
    axis = np.linspace(0.0, size, 27)
    return np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2) + offset


def _item(points) -> list:
    return [{"kps": points, "color": (0, 255, 255)}]


def test_glr_lines_are_complete_and_valid():
    lines = LANDMARK_LINES[729]
    assert lines.shape == (637, 2)
    assert lines.min() >= 0 and lines.max() < 729
    assert (lines[:, 0] != lines[:, 1]).all()
    assert len({tuple(sorted(pair)) for pair in lines.tolist()}) == 637


def test_729_points_get_lines_and_dots_without_touching_the_input():
    points = np.full((729, 2), np.nan, np.float32)
    a, b = LANDMARK_LINES[729][0]
    points[a], points[b] = (20, 50), (80, 50)
    img = torch.zeros((100, 100, 3), dtype=torch.uint8)

    out = paint_landmarks_on_image(img, _item(points))

    assert int(img.sum()) == 0
    # Smoothed edges: close to the full colour, not always exactly it.
    for x, color in ((50, LINE_COLOR_RGB), (20, DOT_COLOR_RGB), (80, DOT_COLOR_RGB)):
        assert out[50, x].tolist() == pytest.approx(color, abs=40)
    assert int(out[:45].sum()) == 0 and int(out[55:].sum()) == 0


@pytest.mark.parametrize("offset", [-200.0, 300.0, 5000.0, -5000.0])
def test_faces_partly_or_fully_outside_the_picture(offset):
    img = torch.zeros((480, 640, 3), dtype=torch.uint8)
    out = paint_landmarks_on_image(img, _item(_grid_face(offset=offset)))
    assert out.shape == img.shape
    assert bool(out.any()) == (abs(offset) < 1000)


def test_points_that_are_all_invalid_draw_nothing():
    img = torch.full((64, 64, 3), 7, dtype=torch.uint8)
    paint_landmark_lines(img, np.full((729, 2), np.inf, np.float32))
    assert bool((img == 7).all())


def test_float_and_permuted_pictures_are_supported():
    chw = torch.zeros((3, 480, 480), dtype=torch.float32)
    out = paint_landmarks_on_image(chw.permute(1, 2, 0), _item(_grid_face()))
    assert out.dtype == torch.float32 and out.shape == (480, 480, 3)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 255.0
    as_bytes = paint_landmarks_on_image(
        chw.to(torch.uint8).permute(1, 2, 0), _item(_grid_face())
    )
    assert torch.equal(out.round().to(torch.uint8), as_bytes)


@pytest.mark.parametrize("count", [5, 68, 98, 203, 314, 478])
def test_other_models_keep_their_plain_dots(count):
    points = np.random.default_rng(count).uniform(-5, 205, (count, 2))
    img = torch.zeros((200, 200, 3), dtype=torch.uint8)
    expected = img.clone()
    for x, y in points.astype(int).tolist():
        y0, y1, x0, x1 = max(0, y - 1), min(200, y + 2), max(0, x - 1), min(200, x + 2)
        if y0 < y1 and x0 < x1:
            expected[y0:y1, x0:x1] = torch.tensor((0, 255, 255), dtype=torch.uint8)
    assert torch.equal(paint_landmarks_on_image(img, _item(points)), expected)
