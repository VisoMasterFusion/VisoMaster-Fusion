from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.processors import iris_color


def _make_synthetic_478_points(
    open_eye: bool = True,
    *,
    iris_rx: float = 14.0,
    iris_ry: float = 14.0,
    lid_rx: float = 34.0,
    lid_ry: float | None = None,
    center_offset: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Build a synthetic (478, 2) 512x512 MediaPipe face mesh with realistic left/right eyes."""
    pts = np.zeros((478, 2), dtype=np.float32)
    eff_lid_ry = (16.0 if open_eye else 1.5) if lid_ry is None else float(lid_ry)

    def _populate_eye(iris_idx: int, lid_ids: tuple[int, ...], cx: float, cy: float):
        icx = cx + center_offset[0]
        icy = cy + center_offset[1]
        pts[iris_idx] = [icx, icy]
        pts[iris_idx + 1] = [icx + iris_rx, icy]
        pts[iris_idx + 2] = [icx, icy - iris_ry]
        pts[iris_idx + 3] = [icx - iris_rx, icy]
        pts[iris_idx + 4] = [icx, icy + iris_ry]
        angles = np.linspace(np.pi, -np.pi, len(lid_ids), endpoint=False)
        for pt_id, ang in zip(lid_ids, angles):
            pts[pt_id] = [cx + lid_rx * np.cos(ang), cy - eff_lid_ry * np.sin(ang)]

    _populate_eye(iris_color.EYES[0][0], iris_color.EYES[0][1], 180.0, 210.0)
    _populate_eye(iris_color.EYES[1][0], iris_color.EYES[1][1], 332.0, 210.0)
    return pts


def _fake_478_fld(pts_fn):
    """Build a minimal FaceLandmarkDetectors stub returning 478-pt landmarks via detect_face_landmark_478_aligned."""

    class _FakeFLD:
        def detect_face_landmark_478_aligned(self, rgb_256_nchw):
            return pts_fn(rgb_256_nchw) if callable(pts_fn) else pts_fn

    return _FakeFLD()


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
    ) == (0.0, 0.0, 0.0)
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
    cx = round(180.0) - x0
    cy = round(210.0) - y0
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
    noop = iris_color.tint(rgb, regs, iris_color.PALETTE["Blue"], strength=0, lift=0)
    assert noop is rgb


def test_apply_uses_gpu_landmark_detector_and_prepare_parameters_does_not_mutate():
    pts = _make_synthetic_478_points(open_eye=True)
    calls = []

    def _on_detect(tensor_256):
        calls.append((tuple(tensor_256.shape), tensor_256.dtype))
        return pts

    worker = SimpleNamespace(
        is_single_frame=False,
        video_processor=SimpleNamespace(recording=False),
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(_on_detect)
        ),
        main_window=SimpleNamespace(input_faces={}),
    )

    rgb = torch.full((3, 512, 512), 110, dtype=torch.uint8)
    params = dict(iris_color.DEFAULTS)
    params["IrisColorEnableToggle"] = True
    params["IrisColorSelection"] = "Green"

    # 1. When precomputed kps_478_crop is provided, apply() performs ZERO detector calls!
    out_reused = iris_color.apply(rgb, params, worker, kps_478_crop=pts)
    assert calls == []
    green_reused = out_reused[:, 210, 172].tolist()
    assert green_reused[1] > green_reused[0] and green_reused[1] > green_reused[2]

    # 2. When kps_478_crop is absent, apply() falls back to FaceLandmark478 on 256x256 float32 NCHW crop.
    out = iris_color.apply(rgb, params, worker)
    assert calls == [((1, 3, 256, 256), torch.float32)]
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

    def _on_detect(_tensor):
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
            face_landmark_detectors=_fake_478_fld(_on_detect)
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


def _make_realistic_eye_image(
    *,
    cx_left: float = 180.0,
    cy_left: float = 210.0,
    cx_right: float = 332.0,
    cy_right: float = 210.0,
    r_iris: float = 14.0,
    r_pupil: float = 4.5,
    skin_rgb: tuple[int, int, int] = (195, 148, 122),
    sclera_rgb: tuple[int, int, int] = (228, 226, 222),
    iris_rgb: tuple[int, int, int] = (118, 80, 56),
    inner_iris_rgb: tuple[int, int, int] | None = None,
    upper_shadow: bool = False,
    catchlight_rgb: tuple[int, int, int] | None = (248, 248, 248),
) -> np.ndarray:
    """Build a synthetic 512x512 RGB face crop with realistic skin, sclera, iris, pupil, and glint."""
    img = np.empty((512, 512, 3), dtype=np.uint8)
    img[:, :] = skin_rgb
    yy, xx = np.ogrid[:512, :512]

    for cx, cy in ((cx_left, cy_left), (cx_right, cy_right)):
        lid_inside = ((xx - cx) / 34.0) ** 2 + ((yy - cy) / 16.0) ** 2 <= 1.0
        img[lid_inside] = sclera_rgb

        dist = np.hypot(xx - cx, yy - cy)
        iris_inside = lid_inside & (dist <= r_iris)
        img[iris_inside] = iris_rgb

        if inner_iris_rgb is not None:
            inner_inside = lid_inside & (dist <= r_iris * 0.54)
            img[inner_inside] = inner_iris_rgb

        if upper_shadow:
            shadow_band = iris_inside & (yy < cy - 2.0)
            img[shadow_band] = np.clip(
                img[shadow_band].astype(np.float32) * 0.55, 0, 255
            ).astype(np.uint8)

        pupil_inside = lid_inside & (dist <= r_pupil)
        img[pupil_inside] = (10, 10, 10)

        if catchlight_rgb is not None:
            glint = ((xx - (cx + 6.0)) ** 2 + (yy - (cy - 3.0)) ** 2) <= 2.2**2
            img[glint] = catchlight_rgb

    return img


def test_auto_controls_placed_underneath_existing_options():
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

    section = SWAPPER_LAYOUT_DATA["Iris Color"]
    keys = list(section.keys())
    existing_tail = keys.index("IrisColorPreviewToggle")

    assert keys.index("IrisColorAutoFitToggle") > existing_tail
    assert keys.index("IrisColorAutoToneToggle") > existing_tail
    assert keys.index("IrisColorLightingMatchSlider") > existing_tail

    assert section["IrisColorAutoFitToggle"]["default"] is True
    assert section["IrisColorAutoToneToggle"]["default"] is True
    assert section["IrisColorLightingMatchSlider"]["default"] == "80"


def test_auto_fit_snaps_offset_and_oversized_iris_and_adapts_pupil():
    true_img = _make_realistic_eye_image(r_iris=14.0, r_pupil=4.0)
    # Feed 478 landmarks with intentionally shifted iris (+3.0, +1.5) and oversized
    # neural iris rim (18.0 vs true r_iris=14.0).
    bad_pts = _make_synthetic_478_points(
        open_eye=True, iris_rx=18.0, iris_ry=18.0, center_offset=(3.0, 1.5)
    )

    manual_eyes = iris_color.analyze_eyes(None, bad_pts, scale=1.0, auto_fit=False)
    auto_eyes = iris_color.analyze_eyes(true_img, bad_pts, scale=1.0, auto_fit=True)
    assert len(manual_eyes) == 2 and len(auto_eyes) == 2

    m0, a0 = manual_eyes[0], auto_eyes[0]
    manual_center_err = float(np.hypot(m0.cx - 180.0, m0.cy - 210.0))
    auto_center_err = float(np.hypot(a0.cx - 180.0, a0.cy - 210.0))
    assert auto_center_err < manual_center_err * 0.65

    manual_r_err = abs(m0.rx - 14.0)
    auto_r_err = abs(a0.rx - 14.0)
    assert auto_r_err < manual_r_err * 0.65

    # Sclera pixel at (x=196, y=210) is 16 px from true center (outside r_iris=14)
    # and should be strongly suppressed by auto_fit compared to oversized manual mask.
    sx_m, sy_m = 196 - m0.x0, 210 - m0.y0
    sx_a, sy_a = 196 - a0.x0, 210 - a0.y0
    assert a0.alpha[sy_a, sx_a] < m0.alpha[sy_m, sx_m] * 0.5

    # Bright light-blue iris with lightness close to sclera must still be found via chroma contrast!
    light_blue_img = _make_realistic_eye_image(
        r_iris=13.5,
        r_pupil=4.0,
        sclera_rgb=(215, 215, 212),
        iris_rgb=(125, 185, 232),
    )
    lb_eyes = iris_color.analyze_eyes(light_blue_img, bad_pts, scale=1.0, auto_fit=True)
    assert len(lb_eyes) == 2
    assert float(np.hypot(lb_eyes[0].cx - 180.0, lb_eyes[0].cy - 210.0)) < 2.2
    assert abs(lb_eyes[0].rx - 13.5) < 2.0

    # Pupil adaptation: dilated pupil should yield larger pupil_r_ratio than constricted.
    pts_true = _make_synthetic_478_points(open_eye=True)
    constricted_img = _make_realistic_eye_image(r_iris=14.0, r_pupil=3.5)
    dilated_img = _make_realistic_eye_image(r_iris=14.0, r_pupil=7.0)
    c_eyes = iris_color.analyze_eyes(
        constricted_img, pts_true, scale=1.0, auto_fit=True
    )
    d_eyes = iris_color.analyze_eyes(dilated_img, pts_true, scale=1.0, auto_fit=True)
    assert d_eyes[0].pupil_r_ratio > c_eyes[0].pupil_r_ratio + 0.12

    # Off-center pupil (e.g. slight oblique gaze) is protected around its true dark centroid.
    oblique_img = _make_realistic_eye_image(r_iris=14.0, r_pupil=0.0)
    yy, xx = np.ogrid[:512, :512]
    for cx_e in (180.0, 332.0):
        shifted_pupil = ((xx - (cx_e + 2.0)) ** 2 + (yy - 210.0) ** 2) <= 4.5**2
        oblique_img[shifted_pupil] = (8, 8, 8)
    ob_eyes = iris_color.analyze_eyes(oblique_img, pts_true, scale=1.0, auto_fit=True)
    assert len(ob_eyes) == 2
    px_off = int(round(182.0)) - ob_eyes[0].x0
    py_off = int(round(210.0)) - ob_eyes[0].y0
    assert ob_eyes[0].alpha[py_off, px_off] < 0.08


def test_color_corrector_adapts_to_scene_lighting_and_preserves_shadows_and_dim_catchlight():
    pts = _make_synthetic_478_points(open_eye=True)
    warm_img = _make_realistic_eye_image(
        sclera_rgb=(238, 194, 140),
        iris_rgb=(118, 92, 72),
        upper_shadow=True,
    )
    cool_img = _make_realistic_eye_image(
        sclera_rgb=(188, 214, 240),
        iris_rgb=(118, 92, 72),
        upper_shadow=True,
    )

    warm_eyes = iris_color.analyze_eyes(warm_img, pts, scale=1.0, auto_fit=True)
    cool_eyes = iris_color.analyze_eyes(cool_img, pts, scale=1.0, auto_fit=True)

    warm_t = torch.from_numpy(warm_img).permute(2, 0, 1).contiguous()
    cool_t = torch.from_numpy(cool_img).permute(2, 0, 1).contiguous()

    warm_out = iris_color.tint(
        warm_t,
        warm_eyes,
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=0,
        auto_tone=True,
        lighting_match=90,
    )
    cool_out = iris_color.tint(
        cool_t,
        cool_eyes,
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=0,
        auto_tone=True,
        lighting_match=90,
    )
    warm_px = warm_out[:, 214, 173].float()
    cool_px = cool_out[:, 214, 173].float()
    assert (
        float(warm_px[0] / warm_px[2].clamp_min(1.0))
        > float(cool_px[0] / cool_px[2].clamp_min(1.0)) + 0.12
    )

    # Upper-lid shadow stays darker than lit lower iris even with positive lift.
    warm_lifted = iris_color.tint(
        warm_t,
        warm_eyes,
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=18,
        auto_tone=True,
        lighting_match=80,
    )
    top_luma = float(warm_lifted[:, 203, 180].float().mean())
    bot_luma = float(warm_lifted[:, 216, 180].float().mean())
    assert top_luma < bot_luma - 15.0

    # With lighting_match=0, warm and cool scenes produce matching chroma on identical iris pixels.
    warm_unadapt = iris_color.tint(
        warm_t,
        warm_eyes,
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=0,
        auto_tone=False,
        lighting_match=0,
    )
    cool_unadapt = iris_color.tint(
        cool_t,
        cool_eyes,
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=0,
        auto_tone=False,
        lighting_match=0,
    )
    assert torch.allclose(
        warm_unadapt[:, 214, 173].float(),
        cool_unadapt[:, 214, 173].float(),
        atol=4.0,
    )

    # Dim-room catchlight (luma ~175 on a dim ~48 iris) should remain bright & near-neutral.
    dim_img = _make_realistic_eye_image(
        skin_rgb=(95, 72, 60),
        sclera_rgb=(140, 138, 135),
        iris_rgb=(50, 40, 34),
        catchlight_rgb=(176, 174, 172),
    )
    dim_eyes = iris_color.analyze_eyes(dim_img, pts, scale=1.0, auto_fit=True)
    dim_t = torch.from_numpy(dim_img).permute(2, 0, 1).contiguous()
    dim_out = iris_color.tint(
        dim_t,
        dim_eyes,
        iris_color.PALETTE["Blue"],
        strength=95,
        lift=10,
        auto_tone=True,
        lighting_match=80,
    )
    glint_px = dim_out[:, 207, 186].tolist()
    assert min(glint_px) > 155 and abs(glint_px[2] - glint_px[0]) < 22


def test_sclera_wb_profile_2zone_thumbnail_and_embedding_aggregation():
    import base64

    iris_color.clear_sample_cache()
    pts = _make_synthetic_478_points(open_eye=True)

    # Warm-lit photo with amber inner collarette and green-blue outer stroma.
    warm_photo = _make_realistic_eye_image(
        sclera_rgb=(236, 198, 152),
        iris_rgb=(82, 130, 120),
        inner_iris_rgb=(156, 118, 66),
    )
    prof = iris_color.sample_photo_profile(
        warm_photo, lambda _t: pts, include_thumbnail=True, source_label="studio"
    )
    assert prof is not None
    assert prof["sclera_wb_applied"] is True
    assert 0.14 <= prof["lightness_ratio"] <= 0.86

    # Valid PNG thumbnail encoded in base64.
    raw_png = base64.b64decode(prof["thumbnail_png_b64"])
    assert raw_png.startswith(b"\x89PNG")

    # Inner ring should be warmer (higher R - B) than outer ring.
    in_r, _in_g, in_b = prof["inner_rgb"]
    out_r, _out_g, out_b = prof["outer_rgb"]
    assert (in_r - in_b) > (out_r - out_b) + 15.0

    # Merged embedding without assigned_input_faces should resolve via resolve_target_iris_profile.
    embed_btn = SimpleNamespace(
        embedding_name="Alice",
        iris_profile=prof,
    )
    worker = SimpleNamespace(
        function_worker=SimpleNamespace(face_landmark_detectors=_fake_478_fld(pts)),
        main_window=SimpleNamespace(
            input_faces={},
            merged_embeddings={},
            embedding_tab_states=[{"embeddings": {"emb1": embed_btn}}],
        ),
    )
    target = SimpleNamespace(
        assigned_input_faces={},
        assigned_merged_embeddings={"emb1": {}},
    )
    cached, needs_async = iris_color.peek_cached_target_iris_profile(worker, target)
    assert cached is not None
    assert needs_async is False
    assert "Alice" in cached["source_label"]

    resolved_rgb = iris_color.source_color(worker, target)
    assert resolved_rgb is not None
    params = dict(iris_color.DEFAULTS)
    params["IrisColorEnableToggle"] = True
    params["IrisColorSelection"] = iris_color.SOURCE
    prepared = iris_color.prepare_parameters(params, target, worker)
    assert "_iris_profile" in prepared
    assert "_iris_sample_rgb" in prepared

    # Sanitizer rejects corrupt payloads & non-PNG thumbnails safely.
    assert iris_color.sanitize_profile("bad") is None
    assert iris_color.sanitize_profile({"rgb": [1, 2]}) is None
    cleaned = iris_color.sanitize_profile(
        {"rgb": [300, -5, 100], "thumbnail_png_b64": "not-a-png!!!"}
    )
    assert cleaned is not None
    assert cleaned["rgb"] == [255.0, 0.0, 100.0]
    assert cleaned["thumbnail_png_b64"] == ""


def test_pipeline_order_runs_iris_before_post_artefacts():
    from pathlib import Path

    pipeline_path = (
        Path(__file__).resolve().parents[3]
        / "app"
        / "processors"
        / "workers"
        / "frame_worker_pipeline.py"
    )
    text = pipeline_path.read_text(encoding="utf-8")
    idx_autocolor = text.index('parameters.get("EndingColorTransferEnableToggle"')
    idx_t512 = text.index("if swap.shape[-1] != 512:", idx_autocolor)
    idx_iris = text.index("swap = iris_color.apply(")
    idx_jpeg = text.index(
        'if parameters["JPEGCompressionEnableToggle"]:', idx_autocolor
    )
    idx_block = text.index('if parameters["BlockShiftEnableToggle"]:', idx_autocolor)
    idx_noise = text.index(
        'if parameters["ColorNoiseDecimalSlider"] > 0:', idx_autocolor
    )

    assert idx_autocolor < idx_t512 < idx_iris < idx_jpeg < idx_block < idx_noise


def test_iris_preview_widget_and_embedding_signature_compat():
    from PySide6 import QtWidgets

    from app.ui.main_ui import _IrisSourcePreviewWidget
    from app.ui.widgets.actions import list_view_actions
    from app.ui.widgets.actions.job_manager_actions import JobProcessor

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    pts = _make_synthetic_478_points(open_eye=True)
    img = _make_realistic_eye_image(
        iris_rgb=(72, 130, 185), inner_iris_rgb=(150, 125, 70)
    )
    prof = iris_color.sample_photo_profile(
        img, lambda _t: pts, include_thumbnail=True, source_label="2 input faces"
    )
    assert prof is not None

    widget = _IrisSourcePreviewWidget()
    widget.set_profile(prof)
    assert "Input Iris: #" in widget.color_label.text()
    assert "2 input faces" in widget.source_label.text()
    assert not widget.thumb_label.pixmap().isNull()
    assert not widget.swatch_label.pixmap().isNull()

    widget.set_profile(None, placeholder_hint="No source")
    assert widget.color_label.text() == "Input Iris: Not sampled"
    assert widget.source_label.text() == "No source"
    widget.deleteLater()

    # Legacy embedding signature (without iris_profile) must remain stable and differ when iris_profile is added.
    legacy = {
        "embedding_name": "A",
        "embedding_store": {"m": [1.0, 2.0]},
        "kv_map": None,
    }
    with_iris = {**legacy, "iris_profile": prof}
    sig_legacy = JobProcessor._embedding_signature(legacy)
    sig_with_iris = JobProcessor._embedding_signature(with_iris)
    assert sig_legacy != sig_with_iris

    # Verify _place_restored_embedding preserves iris_profile across tab moves.
    old_list = QtWidgets.QListWidget()
    new_list = QtWidgets.QListWidget()
    mw = SimpleNamespace(
        inputEmbeddingsList=old_list,
        merged_embeddings={},
        embedding_tab_states=[],
        control={},
    )
    list_view_actions.create_and_add_embed_button_to_list(
        mw, "Alice", {"Inswapper128ArcFace": np.ones(4, dtype=np.float32)}, "eid-1"
    )
    orig_btn = mw.merged_embeddings["eid-1"]
    orig_btn.iris_profile = prof
    target_state = {"list_widget": new_list, "embeddings": {}}
    list_view_actions._place_restored_embedding(mw, target_state, "eid-1", orig_btn)
    restored_btn = target_state["embeddings"]["eid-1"]
    assert restored_btn.iris_profile == prof
    old_list.deleteLater()
    new_list.deleteLater()


def test_auto_tone_does_not_overbrighten_dark_video_eyes():
    pts = _make_synthetic_478_points(open_eye=True)
    dark_video_img = _make_realistic_eye_image(
        skin_rgb=(155, 118, 98),
        sclera_rgb=(175, 172, 168),
        iris_rgb=(48, 36, 28),
        upper_shadow=True,
    )
    dark_eyes = iris_color.analyze_eyes(dark_video_img, pts, scale=1.0, auto_fit=True)
    dark_t = torch.from_numpy(dark_video_img).permute(2, 0, 1).contiguous()

    # 1. Preset "Blue" at default lift=6: auto_tone=True stays closely matched in brightness to auto_tone=False.
    out_auto = iris_color.tint(
        dark_t,
        dark_eyes,
        iris_color.PALETTE["Blue"],
        strength=85,
        lift=6,
        auto_tone=True,
        lighting_match=80,
    )
    out_manual = iris_color.tint(
        dark_t,
        dark_eyes,
        iris_color.PALETTE["Blue"],
        strength=85,
        lift=6,
        auto_tone=False,
        lighting_match=80,
    )
    auto_luma = float(out_auto[:, 214, 173].float().mean())
    manual_luma = float(out_manual[:, 214, 173].float().mean())
    assert abs(auto_luma - manual_luma) < 8.0

    # 2. Sampled bright studio blue input face onto a dark video eye must remain grounded (not glowing).
    studio_img = _make_realistic_eye_image(
        sclera_rgb=(220, 220, 220),
        iris_rgb=(95, 145, 195),
    )
    bright_prof = iris_color.sample_photo_profile(
        studio_img, lambda _t: pts, include_thumbnail=False
    )
    assert bright_prof is not None
    out_sampled = iris_color.tint(
        dark_t,
        dark_eyes,
        tuple(bright_prof["rgb"]),
        strength=85,
        lift=6,
        auto_tone=True,
        lighting_match=80,
        iris_profile=bright_prof,
    )
    sampled_lit_luma = float(out_sampled[:, 214, 173].float().mean())
    sampled_shadow_luma = float(out_sampled[:, 203, 180].float().mean())
    assert sampled_lit_luma < 68.0
    assert sampled_shadow_luma < sampled_lit_luma - 10.0

    # 3. With unmeasured sclera (sclera_confidence == 0), auto_tone must not inflate brightness.
    no_sclera_eyes = iris_color.analyze_eyes(None, pts, scale=1.0, auto_fit=False)
    out_no_sclera = iris_color.tint(
        dark_t,
        no_sclera_eyes,
        tuple(bright_prof["rgb"]),
        strength=85,
        lift=0,
        auto_tone=True,
        lighting_match=80,
        iris_profile=bright_prof,
    )
    orig_luma = float(dark_t[:, 214, 173].float().mean())
    no_sclera_luma = float(out_no_sclera[:, 214, 173].float().mean())
    assert abs(no_sclera_luma - orig_luma) < 8.0


def test_parameters_dict_copy_and_deepcopy_with_temporal_state_and_profile():
    import copy

    from app.helpers.miscellaneous import ParametersDict

    iris_color.clear_sample_cache()
    pts = _make_synthetic_478_points(open_eye=True)
    img = _make_realistic_eye_image(iris_rgb=(72, 130, 185))
    prof = iris_color.sample_photo_profile(
        img, lambda _t: pts, include_thumbnail=True, source_label="studio"
    )
    assert prof is not None and prof["thumbnail_png_b64"]

    embed_btn = SimpleNamespace(embedding_name="Alice", iris_profile=prof)
    worker = SimpleNamespace(
        function_worker=SimpleNamespace(face_landmark_detectors=_fake_478_fld(pts)),
        main_window=SimpleNamespace(
            input_faces={},
            merged_embeddings={"emb1": embed_btn},
            embedding_tab_states=[],
        ),
    )
    state = iris_color.IrisTemporalState()
    target = SimpleNamespace(
        assigned_input_faces={},
        assigned_merged_embeddings={"emb1": {}},
        iris_color_state=state,
    )
    params = ParametersDict(
        {
            **iris_color.DEFAULTS,
            "IrisColorEnableToggle": True,
            "IrisColorSelection": iris_color.SOURCE,
        },
        iris_color.DEFAULTS,
    )

    prepared = iris_color.prepare_parameters(params, target, worker)
    assert isinstance(prepared, ParametersDict)
    assert prepared["_iris_temporal_state"] is state
    assert isinstance(prepared["_iris_profile"], dict)
    assert prepared["_iris_profile"]["thumbnail_png_b64"] == ""

    # Must not raise TypeError: cannot pickle '_thread.lock' object
    copied = prepared.copy()
    deep_copied = copy.deepcopy(prepared)
    assert copied["_iris_temporal_state"] is state
    assert deep_copied["_iris_temporal_state"] is state
    assert copied["_iris_profile"] is prepared["_iris_profile"]
    assert deep_copied["_iris_profile"] is prepared["_iris_profile"]


def test_temporal_state_paused_bypass_vr_reuse_and_resets():
    pts = _make_synthetic_478_points(open_eye=True)
    warm_img = _make_realistic_eye_image(
        sclera_rgb=(242, 190, 132), iris_rgb=(110, 88, 68)
    )
    cool_img = _make_realistic_eye_image(
        sclera_rgb=(176, 212, 245), iris_rgb=(110, 88, 68)
    )
    state = iris_color.IrisTemporalState()

    # 1. Warm playback frame populates EMA.
    warm_eyes = iris_color.analyze_eyes(
        warm_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=10,
    )
    assert len(warm_eyes) == 2
    assert 0 in state.sclera_wb and 0 in state.radius_ratio
    saved_wb_0 = state.sclera_wb[0].copy()
    saved_r_0 = state.radius_ratio[0]

    # 2. Paused single-frame (update_temporal=False, reuse_temporal=False) on cool scene
    #    must completely ignore stale warm EMA (identical to temporal_state=None).
    cool_paused = iris_color.analyze_eyes(
        cool_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=False,
        reuse_temporal=False,
    )
    cool_fresh = iris_color.analyze_eyes(
        cool_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=None,
    )
    assert np.allclose(cool_paused[0].sclera_lin_rgb, cool_fresh[0].sclera_lin_rgb)
    assert cool_paused[0].rx == cool_fresh[0].rx
    assert np.allclose(state.sclera_wb[0], saved_wb_0)

    # 3. VR 2nd eye (reuse_temporal=True, update_temporal=False) reuses 1st eye EMA
    #    without double-ticking / mutating state.
    vr_eye2 = iris_color.analyze_eyes(
        cool_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=False,
        reuse_temporal=True,
    )
    assert np.allclose(state.sclera_wb[0], saved_wb_0)
    assert state.radius_ratio[0] == saved_r_0
    # Reused WB stays warm (R > B) matching eye 1 rather than cool_img's raw B > R.
    assert vr_eye2[0].sclera_lin_rgb[0] > vr_eye2[0].sclera_lin_rgb[2]

    # 4. Frame discontinuity (>12 frame jump) resets EMA automatically.
    jumped = iris_color.analyze_eyes(
        cool_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=500,
    )
    assert jumped[0].sclera_lin_rgb[2] > jumped[0].sclera_lin_rgb[0]

    # 5. reset_temporal_states clears all target faces' states.
    mw = SimpleNamespace(target_faces={"t1": SimpleNamespace(iris_color_state=state)})
    iris_color.reset_temporal_states(mw)
    assert state.sclera_wb == {}
    assert state.radius_ratio == {}
    assert state.pupil_ratio == {}
    assert state.last_frame_number is None


def test_iris_temporal_state_ignores_out_of_order_late_frames():
    """Lagging worker frames (e.g. frame 10 arriving after frame 20) must not wipe or regress EMA."""
    pts = _make_synthetic_478_points(open_eye=True)
    warm_img = _make_realistic_eye_image(
        sclera_rgb=(242, 190, 132), iris_rgb=(110, 88, 68)
    )
    cool_img = _make_realistic_eye_image(
        sclera_rgb=(176, 212, 245), iris_rgb=(110, 88, 68)
    )
    state = iris_color.IrisTemporalState()

    iris_color.analyze_eyes(
        warm_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=20,
    )
    saved_wb = state.sclera_wb[0].copy()
    saved_r = state.radius_ratio[0]
    assert state.last_frame_number == 20

    # Lagging worker frame 10 (10 frames behind, within 32-frame worker lag window)
    iris_color.analyze_eyes(
        cool_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=10,
    )
    assert state.last_frame_number == 20
    assert state.radius_ratio[0] == saved_r
    assert np.allclose(state.sclera_wb[0], saved_wb)

    # Next forward frame 21 advances smoothly from frame 20's preserved state
    iris_color.analyze_eyes(
        warm_img,
        pts,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=21,
    )
    assert state.last_frame_number == 21


def test_custom_rgb_dark_continuity_and_custom_hue_warm_lighting():
    # Custom RGB dark values (0..3) must be smooth/monotonic with no neon-255 jump.
    l0 = iris_color._color_tuple_to_linear_np((0.0, 0.0, 0.0))
    l1 = iris_color._color_tuple_to_linear_np((0.0, 0.0, 1.0))
    l2 = iris_color._color_tuple_to_linear_np((0.0, 0.0, 2.0))
    l3 = iris_color._color_tuple_to_linear_np((0.0, 0.0, 3.0))
    assert np.allclose(l0, [0.0, 0.0, 0.0])
    assert 0.0 < l1[2] < l2[2] < l3[2] < 0.01

    pts = _make_synthetic_478_points(open_eye=True)
    regs = iris_color.regions(pts, scale=0.98)
    rgb = torch.full((3, 512, 512), 110, dtype=torch.uint8)
    out_2 = iris_color.tint(rgb, regs, (0.0, 0.0, 2.0), strength=90, lift=0)
    out_3 = iris_color.tint(rgb, regs, (0.0, 0.0, 3.0), strength=90, lift=0)
    out_255 = iris_color.tint(rgb, regs, (0.0, 0.0, 255.0), strength=90, lift=0)
    px_2 = out_2[:, 210, 172].float()
    px_3 = out_3[:, 210, 172].float()
    px_255 = out_255[:, 210, 172].float()
    assert torch.allclose(px_2, px_3, atol=4.0)
    assert float(px_2[2] - px_2[0]) < float(px_255[2] - px_255[0]) * 0.4

    # Custom Hue Sat=0% (white/grey) under strong warm scene lighting must stay warm neutral
    # (R > G > B), NOT clip R and shift greenish-yellow (G >= R).
    warm_img = _make_realistic_eye_image(
        sclera_rgb=(245, 190, 130),
        iris_rgb=(110, 95, 85),
    )
    warm_eyes = iris_color.analyze_eyes(warm_img, pts, scale=1.0, auto_fit=True)
    warm_t = torch.from_numpy(warm_img).permute(2, 0, 1).contiguous()
    grey_hue_rgb = iris_color.selected_color(
        {
            "IrisColorSelection": iris_color.HUE,
            "IrisColorHueSlider": 0,
            "IrisColorSaturationSlider": 0,
        }
    )
    assert grey_hue_rgb == (255.0, 255.0, 255.0)
    out_warm_grey = iris_color.tint(
        warm_t,
        warm_eyes,
        grey_hue_rgb,
        strength=100,
        lift=0,
        auto_tone=True,
        lighting_match=100,
    )
    px = out_warm_grey[:, 214, 173].float().tolist()
    assert px[0] > px[1] > px[2]


def test_sample_cache_transient_failure_kps5_thumbnail_upgrade_and_single_flight():
    import threading
    import time

    iris_color.clear_sample_cache()
    pts = _make_synthetic_478_points(open_eye=True)
    crop_bgr = np.full((256, 256, 3), (180, 120, 60), dtype=np.uint8)
    card = SimpleNamespace(
        face_id="f1",
        media_path="",
        embedding_store={},
        cropped_face=crop_bgr,
    )

    # 1. Transient failure (face_landmark_detectors is None) must NOT poison cache.
    worker_no_det = SimpleNamespace(
        function_worker=SimpleNamespace(face_landmark_detectors=None),
        main_window=SimpleNamespace(input_faces={"f1": card}),
    )
    target = SimpleNamespace(assigned_input_faces={"f1": object()})
    assert iris_color.resolve_target_iris_profile(worker_no_det, target) is None

    # Now detector becomes available -> must succeed.
    calls = []

    def _slow_detect(_t):
        calls.append(1)
        time.sleep(0.05)
        return pts

    worker_ok = SimpleNamespace(
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(_slow_detect)
        ),
        main_window=SimpleNamespace(input_faces={"f1": card}),
    )

    # 2. Single-flight: 4 concurrent threads on cold cache trigger only 1 detector call.
    results: list[object] = []

    def _run():
        results.append(
            iris_color.resolve_target_iris_profile(
                worker_ok, target, include_thumbnail=False
            )
        )

    threads = [threading.Thread(target=_run) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(calls) == 1
    assert all(isinstance(r, dict) for r in results)
    assert results[0]["thumbnail_png_b64"] == ""  # type: ignore[index]

    # 3. Requesting include_thumbnail=True upgrades cache entry instead of staying empty.
    upgraded = iris_color.resolve_target_iris_profile(
        worker_ok, target, include_thumbnail=True
    )
    assert upgraded is not None
    assert upgraded["thumbnail_png_b64"] != ""
    assert len(calls) == 2

    # 4. Lazily populating kps_5 changes cache key and triggers re-sampling.
    card.embedding_store["kps_5"] = np.array(
        [
            [100.0, 120.0],
            [200.0, 120.0],
            [150.0, 170.0],
            [120.0, 210.0],
            [180.0, 210.0],
        ],
        dtype=np.float32,
    )
    resampled = iris_color.resolve_target_iris_profile(
        worker_ok, target, include_thumbnail=True
    )
    assert resampled is not None
    assert len(calls) == 3


def test_malformed_landmarks_handled_safely():
    assert iris_color.regions(np.zeros((10, 2), dtype=np.float32)) == []
    assert iris_color.regions(np.zeros((478,), dtype=np.float32)) == []
    assert iris_color.analyze_eyes(None, np.zeros((10, 2), dtype=np.float32)) == []

    pts_nan = _make_synthetic_478_points(open_eye=True)
    # Put NaN into a non-corner lid vertex of both eyes.
    pts_nan[iris_color.EYES[0][1][4]] = [np.nan, 200.0]
    pts_nan[iris_color.EYES[1][1][4]] = [np.inf, 200.0]
    assert iris_color.regions(pts_nan) == []
    assert iris_color.analyze_eyes(None, pts_nan) == []


def test_refresh_iris_source_preview_gating_and_batch_guard():
    from PySide6 import QtWidgets

    from app.ui.main_ui import MainWindow, _IrisSourcePreviewWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    iris_color.clear_sample_cache()
    preview = _IrisSourcePreviewWidget()
    crop_bgr = np.full((256, 256, 3), (180, 120, 60), dtype=np.uint8)
    card = SimpleNamespace(
        face_id="f1", media_path="", embedding_store={}, cropped_face=crop_bgr
    )
    target = SimpleNamespace(
        assigned_input_faces={"f1": {}},
        assigned_merged_embeddings={},
    )
    detect_calls = []

    class FakeToggle:
        def __init__(self, checked: bool):
            self._checked = checked

        def isChecked(self) -> bool:
            return self._checked

    class FakeCombo:
        def __init__(self, text: str):
            self._text = text

        def currentText(self) -> str:
            return self._text

    toggle = FakeToggle(False)
    combo = FakeCombo(iris_color.SOURCE)
    fake_mw = SimpleNamespace(
        _iris_preview_widget=preview,
        _iris_preview_gen=0,
        _iris_preview_dirty=False,
        _iris_set_swatch_fn=None,
        _batch_update_in_progress=False,
        _syncing_marker_widgets=False,
        cur_selected_target_face_button=target,
        input_faces={"f1": card},
        merged_embeddings={},
        embedding_tab_states=[],
        parameter_widgets={
            "IrisColorEnableToggle": toggle,
            "IrisColorSelection": combo,
        },
        video_processor=SimpleNamespace(recording=False),
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(
                lambda _t: (detect_calls.append(1), None)[1]
            )
        ),
    )

    # 1. Disabled toggle + SOURCE selection must NOT launch background analysis (or -> and fix).
    MainWindow.refresh_iris_source_preview(fake_mw)  # type: ignore[arg-type]
    assert fake_mw._iris_preview_gen == 0
    assert detect_calls == []

    # 2. Enabled toggle + static preset "Blue" must NOT launch background analysis.
    toggle._checked = True
    combo._text = "Blue"
    MainWindow.refresh_iris_source_preview(fake_mw)  # type: ignore[arg-type]
    assert fake_mw._iris_preview_gen == 0
    assert detect_calls == []

    # 3. Batch update in progress defers refresh and marks dirty without launching thread.
    combo._text = iris_color.SOURCE
    fake_mw._batch_update_in_progress = True
    MainWindow.refresh_iris_source_preview(fake_mw)  # type: ignore[arg-type]
    assert fake_mw._iris_preview_dirty is True
    assert fake_mw._iris_preview_gen == 0
    assert detect_calls == []

    preview.deleteLater()


def test_prepare_parameters_transient_failure_and_negative_ttl_recovery():
    iris_color.clear_sample_cache()
    open_pts = _make_synthetic_478_points(open_eye=True)
    closed_pts = _make_synthetic_478_points(open_eye=False)
    crop_bgr = np.full((256, 256, 3), (180, 120, 60), dtype=np.uint8)
    card = SimpleNamespace(
        face_id="f1",
        media_path="",
        embedding_store={},
        cropped_face=crop_bgr,
    )
    params = {
        **iris_color.DEFAULTS,
        "IrisColorEnableToggle": True,
        "IrisColorSelection": iris_color.SOURCE,
    }

    # 1. Transient failure (face_landmark_detectors is None) must NOT cache None on target.
    target = SimpleNamespace(assigned_input_faces={"f1": object()})
    worker_no_det = SimpleNamespace(
        function_worker=SimpleNamespace(face_landmark_detectors=None),
        main_window=SimpleNamespace(input_faces={"f1": card}),
    )
    p_fail = iris_color.prepare_parameters(params, target, worker_no_det)
    assert "_iris_profile" not in p_fail
    assert getattr(target, "_iris_runtime_cache", None) is None

    # Restoring the detector immediately succeeds on the next call.
    worker_ok = SimpleNamespace(
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(open_pts)
        ),
        main_window=SimpleNamespace(input_faces={"f1": card}),
    )
    p_ok = iris_color.prepare_parameters(params, target, worker_ok)
    assert "_iris_profile" in p_ok
    assert "_iris_sample_rgb" in p_ok
    assert getattr(target, "_iris_runtime_cache", None) is not None

    # 2. Genuine no-eye detection uses _samples 30s negative TTL without permanent target None cache.
    iris_color.clear_sample_cache()
    target_neg = SimpleNamespace(assigned_input_faces={"f1": object()})
    neg_calls: list[int] = []
    state = {"pts": closed_pts}

    def _switch_detect(_t):
        neg_calls.append(1)
        return state["pts"]

    worker_sw = SimpleNamespace(
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(_switch_detect)
        ),
        main_window=SimpleNamespace(input_faces={"f1": card}),
    )
    assert "_iris_profile" not in iris_color.prepare_parameters(
        params, target_neg, worker_sw
    )
    assert getattr(target_neg, "_iris_runtime_cache", None) is None
    assert len(neg_calls) == 1

    # Second call within TTL hits _samples negative cache (0 extra detector calls).
    assert "_iris_profile" not in iris_color.prepare_parameters(
        params, target_neg, worker_sw
    )
    assert getattr(target_neg, "_iris_runtime_cache", None) is None
    assert len(neg_calls) == 1

    # Once negative TTL expires and eyes open, prepare_parameters recovers.
    with iris_color._SOURCE_LOCK:
        for entry in iris_color._samples.values():
            entry.cached_at -= iris_color._NEGATIVE_CACHE_TTL_SEC + 5.0
    state["pts"] = open_pts
    p_rec = iris_color.prepare_parameters(params, target_neg, worker_sw)
    assert "_iris_profile" in p_rec
    assert len(neg_calls) == 2


def test_prepare_parameters_mid_flight_reassignment_does_not_poison_cache():
    iris_color.clear_sample_cache()
    pts = _make_synthetic_478_points(open_eye=True)
    # Face A: strong blue (BGR: B=200, G=110, R=50 -> RGB: R=50, G=110, B=200)
    card_a = SimpleNamespace(
        face_id="faceA",
        media_path="",
        embedding_store={},
        cropped_face=np.full((256, 256, 3), (200, 110, 50), dtype=np.uint8),
    )
    # Face B: strong green (BGR: B=60, G=185, R=65 -> RGB: R=65, G=185, B=60)
    card_b = SimpleNamespace(
        face_id="faceB",
        media_path="",
        embedding_store={},
        cropped_face=np.full((256, 256, 3), (60, 185, 65), dtype=np.uint8),
    )
    target = SimpleNamespace(assigned_input_faces={"faceA": object()})
    switched = {"done": False}

    def _reassign_detect(_t):
        if not switched["done"]:
            switched["done"] = True
            # Simulate user switching target from Face A to Face B mid-inference.
            target.assigned_input_faces = {"faceB": object()}
        return pts

    worker = SimpleNamespace(
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(_reassign_detect)
        ),
        main_window=SimpleNamespace(input_faces={"faceA": card_a, "faceB": card_b}),
    )
    params = {
        **iris_color.DEFAULTS,
        "IrisColorEnableToggle": True,
        "IrisColorSelection": iris_color.SOURCE,
    }

    iris_color.prepare_parameters(params, target, worker)
    # Must NOT have cached (sig_B, profile_A) on target.
    assert getattr(target, "_iris_runtime_cache", None) is None

    # Subsequent frame for Face B resolves Face B's green profile and caches it.
    p_b = iris_color.prepare_parameters(params, target, worker)
    assert "_iris_sample_rgb" in p_b
    r_b, g_b, b_b = p_b["_iris_sample_rgb"]
    assert g_b > b_b + 40.0 and g_b > r_b + 40.0
    assert getattr(target, "_iris_runtime_cache", None) is not None


def test_has_thumbnail_empty_encode_does_not_loop_cache_misses(monkeypatch):
    iris_color.clear_sample_cache()
    pts = _make_synthetic_478_points(open_eye=True)
    monkeypatch.setattr(iris_color, "_encode_eye_thumbnail_b64", lambda _img, _eye: "")

    calls: list[int] = []

    def _counting_detect(_t):
        calls.append(1)
        return pts

    card = SimpleNamespace(
        face_id="f1",
        media_path="",
        embedding_store={},
        cropped_face=np.full((256, 256, 3), (180, 120, 60), dtype=np.uint8),
    )
    worker = SimpleNamespace(
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(_counting_detect)
        ),
        main_window=SimpleNamespace(input_faces={"f1": card}),
    )
    target = SimpleNamespace(assigned_input_faces={"f1": object()})

    # 1. Non-thumbnail lookup populates cache with has_thumbnail=False.
    p0 = iris_color.resolve_target_iris_profile(worker, target, include_thumbnail=False)
    assert p0 is not None
    assert p0["thumbnail_png_b64"] == ""
    assert len(calls) == 1

    # 2. First include_thumbnail=True upgrades cache once (even though thumbnail encodes as "").
    p1 = iris_color.resolve_target_iris_profile(worker, target, include_thumbnail=True)
    assert p1 is not None
    assert p1["thumbnail_png_b64"] == ""
    assert len(calls) == 2

    # 3. Repeated include_thumbnail=True and peek_cached_target_iris_profile must HIT cache.
    p2 = iris_color.resolve_target_iris_profile(worker, target, include_thumbnail=True)
    assert p2 is not None
    assert len(calls) == 2

    cached, needs_async = iris_color.peek_cached_target_iris_profile(worker, target)
    assert cached is not None
    assert needs_async is False
    assert len(calls) == 2


def test_tint_bfloat16_and_out_of_bounds_eye_regions():
    pts = _make_synthetic_478_points(open_eye=True)
    regs = iris_color.regions(pts, scale=0.98)

    # 1. Direct tint() on torch.bfloat16 tensor.
    rgb_bf16 = torch.full((3, 512, 512), 110.0, dtype=torch.bfloat16)
    out_bf16 = iris_color.tint(
        rgb_bf16, regs, iris_color.PALETTE["Blue"], strength=90, lift=6
    )
    assert out_bf16.dtype == torch.bfloat16
    px = out_bf16[:, 210, 172].float().tolist()
    assert px[2] > px[0] + 15.0

    # 2. apply() with auto_fit=False on torch.bfloat16 tensor.
    worker = SimpleNamespace(
        is_single_frame=True,
        video_processor=SimpleNamespace(recording=False),
        function_worker=SimpleNamespace(face_landmark_detectors=_fake_478_fld(pts)),
        main_window=SimpleNamespace(input_faces={}),
    )
    params = {
        **iris_color.DEFAULTS,
        "IrisColorEnableToggle": True,
        "IrisColorSelection": "Green",
        "IrisColorAutoFitToggle": False,
    }
    out_apply = iris_color.apply(rgb_bf16, params, worker)
    assert out_apply.dtype == torch.bfloat16
    g_px = out_apply[:, 210, 172].float().tolist()
    assert g_px[1] > g_px[0] and g_px[1] > g_px[2]

    # 3. Out-of-bounds EyeRegion / tuple coordinates are clamped cleanly without crashing.
    small = torch.full((3, 64, 64), 110, dtype=torch.uint8)
    alpha_24 = np.ones((24, 24), dtype=np.float32)

    # Partially negative coords.
    out_neg = iris_color.tint(
        small, [(-8, -6, alpha_24)], iris_color.PALETTE["Blue"], strength=90, lift=0
    )
    assert out_neg[:, 0, 0].tolist()[2] > out_neg[:, 0, 0].tolist()[0] + 15
    assert out_neg[:, 60, 60].tolist() == [110, 110, 110]

    # Partially exceeding right/bottom edge.
    out_pos = iris_color.tint(
        small, [(52, 50, alpha_24)], iris_color.PALETTE["Blue"], strength=90, lift=0
    )
    assert out_pos[:, 63, 63].tolist()[2] > out_pos[:, 63, 63].tolist()[0] + 15
    assert out_pos[:, 0, 0].tolist() == [110, 110, 110]

    # Completely out-of-bounds regions return input tensor unchanged.
    alpha_10 = np.ones((10, 10), dtype=np.float32)
    out_oob = iris_color.tint(
        small,
        [(-40, -40, alpha_10), (100, 100, alpha_10)],
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=0,
    )
    assert out_oob is small

    # Mix of completely OOB region + valid in-bounds region.
    out_mix = iris_color.tint(
        small,
        [(-40, -40, alpha_10), (20, 20, np.ones((12, 12), dtype=np.float32))],
        iris_color.PALETTE["Blue"],
        strength=90,
        lift=0,
    )
    assert out_mix[:, 25, 25].tolist()[2] > out_mix[:, 25, 25].tolist()[0] + 15


def test_clear_sample_cache_called_on_input_faces_clear(monkeypatch):
    from app.ui.widgets.actions import card_actions, list_view_actions

    pts = _make_synthetic_478_points(open_eye=True)
    crop_bgr = np.full((256, 256, 3), (180, 120, 60), dtype=np.uint8)

    def _populate_cache():
        iris_color.clear_sample_cache()
        card = SimpleNamespace(
            face_id="f1",
            media_path="",
            embedding_store={},
            cropped_face=crop_bgr,
        )
        worker = SimpleNamespace(
            function_worker=SimpleNamespace(face_landmark_detectors=_fake_478_fld(pts)),
            main_window=SimpleNamespace(input_faces={"f1": card}),
        )
        target = SimpleNamespace(assigned_input_faces={"f1": object()})
        prof = iris_color.resolve_target_iris_profile(worker, target)
        assert prof is not None
        assert len(iris_color._samples) == 1

    monkeypatch.setattr(
        "app.ui.widgets.actions.video_control_actions.block_if_issue_scan_active",
        lambda *_args, **_kwargs: False,
    )

    # 1. card_actions.clear_input_faces clears iris sample cache.
    _populate_cache()
    monkeypatch.setattr(
        card_actions.common_widget_actions,
        "refresh_frame",
        lambda **_kwargs: None,
    )
    dummy_card = SimpleNamespace(
        embedding_store={},
        cropped_face=crop_bgr,
        kv_map=None,
        deleteLater=lambda: None,
    )
    mw_card = SimpleNamespace(
        inputFacesList=SimpleNamespace(clear=lambda: None),
        input_faces={"f1": dummy_card},
        target_faces={},
        video_processor=SimpleNamespace(ui_state_is_dirty=False),
    )
    card_actions.clear_input_faces(mw_card)  # type: ignore[arg-type]
    assert len(iris_color._samples) == 0

    # 2. list_view_actions.clear_all_input_faces clears iris sample cache.
    _populate_cache()
    monkeypatch.setattr(
        list_view_actions.common_widget_actions,
        "refresh_frame",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "app.ui.widgets.actions.input_faces_list_actions.update_input_faces_folder_button_tooltip",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "app.ui.widgets.actions.input_faces_list_actions.refresh_input_faces_dimension_slider_bounds",
        lambda *_args, **_kwargs: None,
    )
    dummy_btn = SimpleNamespace(
        face_id="f1",
        kv_map=None,
        cropped_face=crop_bgr,
        embedding_store={},
        remove_kv_data_file=lambda: None,
        _remove_face_from_lists=lambda: None,
        deleteLater=lambda: None,
    )
    mw_list = SimpleNamespace(
        control={"SkipClearConfirmationToggle": True},
        input_faces={"f1": dummy_btn},
        target_faces={},
        inputFacesList=SimpleNamespace(clear=lambda: None, count=lambda: 1),
        inputFacesPathLineEdit=SimpleNamespace(
            setText=lambda _v: None, setToolTip=lambda _v: None
        ),
        last_input_media_folder_path="E:/faces",
        placeholder_update_signal=SimpleNamespace(emit=lambda *_a: None),
        input_faces_loader_worker=None,
    )
    assert list_view_actions.clear_all_input_faces(mw_list) is True  # type: ignore[arg-type]
    assert len(iris_color._samples) == 0


def test_models_processor_maps_iris_color_to_478_not_203():
    from app.processors.models_processor import ModelsProcessor

    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.main_window = SimpleNamespace(
        control={
            "LandmarkDetectToggle": False,
            "LandmarkDetectModelSelection": "68",
            "VR180ModeEnableToggle": False,
        },
        parameters={"t1": {"IrisColorEnableToggle": True}},
        default_parameters=SimpleNamespace(data={}),
        target_faces={},
    )
    assert mp.is_model_active_in_ui("FaceLandmark478") is True
    assert mp.is_model_active_in_ui("FaceLandmark203") is False


def test_detect_478_aligned_device_normalization_and_temporal_pupil_ema():
    from app.processors.face_landmark_detectors import FaceLandmarkDetectors

    pts_512 = _make_synthetic_478_points(open_eye=True)
    pts_256_3d = np.zeros((478, 3), dtype=np.float32)
    pts_256_3d[:, :2] = pts_512 * 0.5
    bound_outputs: list[str] = []

    score_box = {"val": 2.5}

    class _FakeIOBinding:
        def bind_input(self, **_kw):
            pass

        def bind_output(self, name, *_a, **_kw):
            bound_outputs.append(name)

        def copy_outputs_to_cpu(self):
            return [
                pts_256_3d.reshape(1, 1, 1, 1434),
                np.array([score_box["val"]], dtype=np.float32),
            ]

    class _FakeSession:
        def io_binding(self):
            return _FakeIOBinding()

    fld = FaceLandmarkDetectors.__new__(FaceLandmarkDetectors)
    fld.models_processor = SimpleNamespace(
        device=torch.device("cpu"),
        device_type="cpu",
        binding_device_id=0,
        models={"FaceLandmark478": _FakeSession()},
        load_model=lambda _n: _FakeSession(),
        check_and_clear_pending_build=lambda _n: False,
    )
    fld.function_worker = SimpleNamespace(
        run_ort_with_iobinding=lambda _m, _iob, **_kw: None
    )

    inp = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
    out = fld.detect_face_landmark_478_aligned(inp)
    assert out is not None and out.shape == (478, 2)
    assert bound_outputs == ["Identity", "Identity_1"]
    np.testing.assert_allclose(out[468], pts_512[468], atol=1e-3)

    # Low score (< 1.5) returns None
    score_box["val"] = 0.8
    assert fld.detect_face_landmark_478_aligned(inp) is None

    # Verify temporal pupil_ratio EMA smooths frame-to-frame pupil jitter on both eyes
    state = iris_color.IrisTemporalState()
    img_small_p = _make_realistic_eye_image(r_iris=14.0, r_pupil=4.0)
    img_med_p = _make_realistic_eye_image(r_iris=14.0, r_pupil=5.2)
    e1 = iris_color.analyze_eyes(
        img_small_p,
        pts_512,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=1,
    )
    e2_raw = iris_color.analyze_eyes(
        img_med_p, pts_512, scale=1.0, auto_fit=True, temporal_state=None
    )
    e2_ema = iris_color.analyze_eyes(
        img_med_p,
        pts_512,
        scale=1.0,
        auto_fit=True,
        temporal_state=state,
        update_temporal=True,
        frame_number=2,
    )
    assert 0 in state.pupil_ratio and 1 in state.pupil_ratio
    assert e1[0].pupil_r_ratio < e2_ema[0].pupil_r_ratio < e2_raw[0].pupil_r_ratio
    assert e1[1].pupil_r_ratio < e2_ema[1].pupil_r_ratio < e2_raw[1].pupil_r_ratio


def test_478_bounds_validation_fallback_and_pale_iris_warm_sclera_contrast():
    """HIGH-1 & M4: _is_valid_478_points rejects out-of-[0,512] points, apply() falls
    back to _detect_from_worker when passed 478 yields empty eyes, and pale/gray iris
    against warm sclera preserves positive luminance contrast step."""
    good_pts = _make_synthetic_478_points(open_eye=True)
    assert iris_color._is_valid_478_points(good_pts) is not None

    oob_pts = good_pts.copy()
    oob_pts[468] = [-10.0, 210.0]
    assert iris_color._is_valid_478_points(oob_pts) is None

    # Closed-eye precomputed 478 passes bounds check, yields empty analyze_eyes,
    # and apply() must fall back to _detect_from_worker returning open-eye points.
    closed_pts = _make_synthetic_478_points(open_eye=False)
    detect_calls = []

    def _on_detect(_tensor_256):
        detect_calls.append(1)
        return good_pts

    worker = SimpleNamespace(
        is_single_frame=False,
        video_processor=SimpleNamespace(recording=False),
        function_worker=SimpleNamespace(
            face_landmark_detectors=_fake_478_fld(_on_detect)
        ),
        main_window=SimpleNamespace(input_faces={}),
    )
    rgb = torch.full((3, 512, 512), 110, dtype=torch.uint8)
    params = dict(iris_color.DEFAULTS)
    params["IrisColorEnableToggle"] = True
    params["IrisColorSelection"] = "Green"
    out = iris_color.apply(rgb, params, worker, kps_478_crop=closed_pts)
    assert len(detect_calls) == 1
    px = out[:, 210, 172].tolist()
    assert px[1] > px[0] and px[1] > px[2]

    # M4: Pale/gray iris (low chroma, darker) shifted by +4px vs warm/bloodshot sclera
    # (higher chroma, brighter) must still snap toward the true shifted iris center.
    img = np.full((512, 512, 3), (235, 175, 155), dtype=np.uint8)  # warm pinkish sclera
    yy, xx = np.ogrid[:512, :512]
    for cx, cy in ((184.0, 210.0), (336.0, 210.0)):
        dist = np.hypot(xx - cx, yy - cy)
        img[dist <= 14.0] = (115, 115, 118)  # pale gray iris (C ~ 0.005)
        img[dist <= 4.5] = (20, 20, 22)
    regs = iris_color.analyze_eyes(img, good_pts, scale=1.0, auto_fit=True)
    assert len(regs) == 2
    assert regs[0].cx > 181.5 and regs[1].cx > 333.5


@pytest.mark.parametrize(
    "selected_detector",
    [
        "RetinaFace",
        "SCRFD",
        "Yolov8",
        "Yunet",
        "Yolov11 VR180",
        "Yolov12 VR180",
    ],
)
def test_analyze_image_file_profile_uses_retinaface_and_auto_rotation(
    tmp_path, selected_detector
):
    import cv2

    img_path = tmp_path / f"iris_ref_{selected_detector.replace(' ', '_')}.png"
    assert cv2.imwrite(str(img_path), np.full((128, 128, 3), 120, dtype=np.uint8))

    detect_calls: list[dict] = []

    def _fake_run_detect(_img, detect_mode, **kwargs):
        detect_calls.append({"detect_mode": detect_mode, **kwargs})
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            None,
        )

    worker = SimpleNamespace(
        face_landmark_detectors=_fake_478_fld(lambda _t: None),
        run_detect=_fake_run_detect,
        models_processor=SimpleNamespace(device=torch.device("cpu")),
    )
    iris_color.analyze_image_file_profile(
        str(img_path),
        worker,
        control={
            "DetectorModelSelection": selected_detector,
            "AutoRotationToggle": True,
        },
    )
    assert len(detect_calls) == 1
    assert detect_calls[0]["detect_mode"] == "RetinaFace"
    assert detect_calls[0]["rotation_angles"] == [0, 90, 180, 270]
    assert detect_calls[0]["bypass_bytetrack"] is True
