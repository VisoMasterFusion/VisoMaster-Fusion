from types import SimpleNamespace

import numpy as np
import torch

from app.processors import iris_color


def _make_synthetic_478_points(open_eye: bool = True) -> np.ndarray:
    """Build a synthetic (478, 2) 512x512 face mesh with realistic left/right eyes."""
    pts = np.zeros((478, 2), dtype=np.float32)

    def _populate_eye(iris_idx: int, lid_ids: tuple[int, ...], cx: float, cy: float):
        rx, ry = 14.0, 14.0
        pts[iris_idx] = [cx, cy]
        pts[iris_idx + 1] = [cx + rx, cy]
        pts[iris_idx + 2] = [cx, cy - ry]
        pts[iris_idx + 3] = [cx - rx, cy]
        pts[iris_idx + 4] = [cx, cy + ry]

        # 16 eyelid contour points ordered around the eye opening.
        lid_rx = 34.0
        lid_ry = 16.0 if open_eye else 1.5
        angles = np.linspace(np.pi, -np.pi, len(lid_ids), endpoint=False)
        for pt_id, ang in zip(lid_ids, angles):
            pts[pt_id] = [cx + lid_rx * np.cos(ang), cy - lid_ry * np.sin(ang)]

    _populate_eye(iris_color.EYES[0][0], iris_color.EYES[0][1], 180.0, 210.0)
    _populate_eye(iris_color.EYES[1][0], iris_color.EYES[1][1], 332.0, 210.0)
    return pts


def test_layout_section_placed_right_after_swapper():
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    keys = list(SWAPPER_LAYOUT_DATA.keys())
    assert "Swapper" in keys
    assert "Iris Color" in keys
    assert keys.index("Iris Color") == keys.index("Swapper") + 1
    section = SWAPPER_LAYOUT_DATA["Iris Color"]
    assert section["IrisColorEnableToggle"]["default"] is False
    assert iris_color.SOURCE in section["IrisColorSelection"]["options"]
    assert iris_color.HUE in section["IrisColorSelection"]["options"]
    assert iris_color.RGB in section["IrisColorSelection"]["options"]


def test_selected_color_modes():
    assert iris_color.selected_color({"IrisColorSelection": "Blue"}) == (
        67.0,
        126.0,
        184.0,
    )
    assert iris_color.selected_color(
        {
            "IrisColorSelection": iris_color.SOURCE,
            "_iris_sample_rgb": (0.8, 1.0, 1.4),
        }
    ) == (0.8, 1.0, 1.4)
    assert iris_color.selected_color(
        {
            "IrisColorSelection": iris_color.RGB,
            "IrisColorRedSlider": 0,
            "IrisColorGreenSlider": 0,
            "IrisColorBlueSlider": 0,
        }
    ) == (1.0, 1.0, 1.0)
    hue_rgb = iris_color.selected_color(
        {
            "IrisColorSelection": iris_color.HUE,
            "IrisColorHueSlider": 210,
            "IrisColorSaturationSlider": 100,
        }
    )
    assert hue_rgb is not None
    assert hue_rgb[2] > hue_rgb[0]


def test_eye_mask_open_vs_closed_and_pupil_protection():
    open_pts = _make_synthetic_478_points(open_eye=True)
    open_regions = iris_color.regions(open_pts, scale=0.98)
    assert len(open_regions) == 2

    x0, y0, mask = open_regions[0]
    # Center of the iris (pupil) should be protected (near 0), ring should be active (>0.5).
    cx = int(round(180.0)) - x0
    cy = int(round(210.0)) - y0
    assert mask[cy, cx] < 0.05
    assert mask[cy, cx + 8] > 0.5

    closed_pts = _make_synthetic_478_points(open_eye=False)
    assert iris_color.regions(closed_pts, scale=0.98) == []


def test_tint_shifts_iris_color_and_preserves_pupil_and_glint():
    pts = _make_synthetic_478_points(open_eye=True)
    regs = iris_color.regions(pts, scale=0.98)

    # Neutral mid-grey 512x512 RGB image with dark pupil and bright catchlight.
    rgb = torch.full((3, 512, 512), 110, dtype=torch.uint8)
    rgb[:, 208:213, 178:183] = 5  # dark pupil
    rgb[:, 209:212, 187:190] = 250  # bright specular catchlight

    out = iris_color.tint(
        rgb, regs, iris_color.PALETTE["Blue"], strength=90, lift=6, detail=20
    )
    assert out.shape == rgb.shape
    assert out.dtype == rgb.dtype

    # Inside the iris ring, blue channel should now clearly exceed red channel.
    ring_px = out[:, 210, 188].tolist()
    # (Pick a non-catchlight iris pixel at x=172, y=210)
    iris_px = out[:, 210, 172].tolist()
    assert iris_px[2] > iris_px[0] + 20

    # Pupil and catchlight should remain untouched / preserved.
    assert out[:, 210, 180].tolist() == [5, 5, 5]
    assert out[:, 210, 188].tolist() == [250, 250, 250]
    assert ring_px == [250, 250, 250]

    # Preview mode should render cyan tint inside the iris ring.
    prev = iris_color.tint(
        rgb, regs, iris_color.PALETTE["Blue"], strength=90, lift=0, preview=True
    )
    prev_px = prev[:, 210, 172].tolist()
    assert prev_px[1] > prev_px[0] and prev_px[2] > prev_px[0]

    # Strength=0 is a no-op returning the same tensor.
    noop = iris_color.tint(
        rgb, regs, iris_color.PALETTE["Blue"], strength=0, lift=0
    )
    assert noop is rgb


def test_apply_uses_gpu_landmark_detector_and_prepare_parameters_does_not_mutate():
    pts = _make_synthetic_478_points(open_eye=True)
    calls = []

    class FakeLandmarkDetectors:
        def detect_face_landmark_478_aligned(self, tensor_256):
            calls.append(tuple(tensor_256.shape))
            return pts

    worker = SimpleNamespace(
        is_single_frame=False,
        video_processor=SimpleNamespace(recording=False),
        function_worker=SimpleNamespace(
            face_landmark_detectors=FakeLandmarkDetectors()
        ),
        main_window=SimpleNamespace(input_faces={}),
    )

    rgb = torch.full((3, 512, 512), 110, dtype=torch.uint8)
    params = dict(iris_color.DEFAULTS)
    params["IrisColorEnableToggle"] = True
    params["IrisColorSelection"] = "Green"

    out = iris_color.apply(rgb, params, worker)
    assert calls == [(1, 3, 256, 256)]
    green_px = out[:, 210, 172].tolist()
    assert green_px[1] > green_px[0] and green_px[1] > green_px[2]

    # prepare_parameters must not mutate input dict.
    original = dict(iris_color.DEFAULTS)
    original["IrisColorEnableToggle"] = True
    original["IrisColorSelection"] = iris_color.SOURCE
    target = SimpleNamespace(assigned_input_faces={})
    prepared = iris_color.prepare_parameters(original, target, worker)
    assert "_iris_sample_rgb" not in original
    assert prepared is original


def test_source_color_samples_cropped_face_and_caches():
    iris_color.clear_sample_cache()
    pts = _make_synthetic_478_points(open_eye=True)
    detect_calls = []

    class FakeLandmarkDetectors:
        def detect_face_landmark_478_aligned(self, tensor_256):
            detect_calls.append(1)
            return pts

    # BGR cropped face with blue-ish irises (in BGR, B=180, G=120, R=60).
    crop_bgr = np.full((256, 256, 3), (180, 120, 60), dtype=np.uint8)
    card = SimpleNamespace(
        media_path="",
        embedding_store={},
        cropped_face=crop_bgr,
    )
    worker = SimpleNamespace(
        function_worker=SimpleNamespace(
            face_landmark_detectors=FakeLandmarkDetectors()
        ),
        main_window=SimpleNamespace(input_faces={"face1": card}),
    )
    target = SimpleNamespace(assigned_input_faces={"face1": object()})

    c1 = iris_color.source_color(worker, target)
    c2 = iris_color.source_color(worker, target)
    assert c1 is not None
    assert c1 == c2
    assert len(detect_calls) == 1
    # In RGB, blue channel (index 2) should dominate red (index 0).
    assert c1[2] > c1[0]
