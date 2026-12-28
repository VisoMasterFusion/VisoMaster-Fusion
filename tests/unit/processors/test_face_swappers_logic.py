"""Unit tests for FaceSwappers and DFMModel inference guards and output binding."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.processors.face_swappers import FaceSwappers
from app.processors.utils.dfm_model import DFMModel
from app.processors.utils.faceutil import FaceAlignmentError


def test_cscs_rejects_degenerate_landmarks_before_affine():
    template = np.array([[0, 0], [1, 0], [0.5, 0.5], [0, 1], [1, 1]], dtype=np.float32)
    swapper = SimpleNamespace(models_processor=SimpleNamespace(FFHQ_kps=template))
    with pytest.raises(FaceAlignmentError):
        FaceSwappers.preprocess_image_cscs(swapper, None, np.zeros_like(template))


def test_run_inswapper_copies_result_back_to_non_contiguous_output():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {"Inswapper128": MagicMock()}
    mp.check_and_clear_pending_build.return_value = False
    fs = FaceSwappers(mp, MagicMock())

    written: list[int] = []

    def fake_run(_model_name, _model, io_binding):
        out_call = io_binding.bind_output.call_args.kwargs
        ptr = out_call["buffer_ptr"]
        arr = (ctypes.c_float * (3 * 128 * 128)).from_address(ptr)
        arr[0] = 42.0
        written.append(ptr)

    fs._run_model_with_lazy_build_check = fake_run  # type: ignore[method-assign]
    non_contig = torch.zeros((1, 3, 128, 128), dtype=torch.float32).transpose(2, 3)
    assert not non_contig.is_contiguous()
    fs.run_inswapper(
        torch.zeros((1, 3, 128, 128), dtype=torch.float32),
        torch.zeros((1, 512), dtype=torch.float32),
        non_contig,
    )
    assert len(written) == 1
    assert float(non_contig[0, 0, 0, 0]) == 42.0


def test_recognize_dark_uint8_not_scaled_by_255():
    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    sess = MagicMock()
    sess.get_inputs.return_value = [SimpleNamespace(name="input")]
    sess.get_outputs.return_value = [SimpleNamespace(name="output")]
    mp.models = {"Inswapper128ArcFace": sess}
    mp.check_and_clear_pending_build.return_value = False
    fw = MagicMock()
    fs = FaceSwappers(mp, fw)

    captured: list[float] = []

    def fake_iobind(_s, io_b):
        ptr = io_b.bind_input.call_args.kwargs["buffer_ptr"]
        captured.append(ctypes.c_float.from_address(ptr).value)

    fw.run_ort_with_iobinding.side_effect = fake_iobind
    dark_u8 = torch.ones((3, 128, 128), dtype=torch.uint8)
    kps = np.array([[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]], dtype=np.float32)
    fs.recognize("Inswapper128ArcFace", dark_u8, kps, "Original")
    # (1.0 - 127.5) / 127.5 ~= -0.992, NOT (255.0 - 127.5) / 127.5 == +1.0
    assert captured and captured[0] < -0.9


def test_swapper_zero_norm_latent_and_missing_session_zeroes_output():
    mp = MagicMock()
    mp.models = {}
    mp.load_model.return_value = None
    mp.device = torch.device("cpu")
    mp.device_type = "cpu"
    mp.emap = np.eye(512, dtype=np.float32)
    swappers = FaceSwappers(mp, MagicMock())

    # Zero-norm embedding must never produce NaN
    emap_res = swappers._calc_emap_latent(np.zeros(512, dtype=np.float32))
    assert emap_res is None or np.all(np.isfinite(emap_res))
    sim_res = swappers.calc_swapper_latent_simswap512(np.zeros(512, dtype=np.float32))
    assert sim_res is None or np.all(np.isfinite(sim_res))

    # Missing model session must zero out pre-allocated output tensor
    out = torch.full((1, 3, 128, 128), 99.0, dtype=torch.float32)
    swappers.run_inswapper(torch.zeros((1, 3, 128, 128)), torch.zeros((1, 512)), out)
    assert float(out.abs().max().item()) == 0.0

    out_cscs = torch.full((1, 3, 256, 256), 42.0, dtype=torch.float32)
    swappers.run_swapper_cscs(
        torch.zeros((1, 3, 256, 256)), torch.zeros((1, 512)), out_cscs
    )
    assert float(out_cscs.abs().max().item()) == 0.0


def test_dfm_rct_computes_stats_only_on_valid_mask():
    dfm = object.__new__(DFMModel)
    img = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    img[:, :, :8, :] = 180
    like = torch.zeros((1, 16, 16, 3), dtype=torch.uint8)
    like[:, :, :8, :] = 180
    mask = torch.zeros((1, 16, 16, 1), dtype=torch.float32)
    mask[:, :, :8, :] = 1.0

    out = dfm.rct(img, like, mask=mask, like_mask=mask, mask_cutoff=0.5)
    assert out.shape == (1, 16, 16, 3)
    assert abs(float(out[0, 4, 4, 0]) - 180.0) < 5.0


def test_dfm_model_dynamic_output_binding_avoids_1x1_placeholder():
    model = DFMModel.__new__(DFMModel)
    model._model_type = 1
    model._face_input = SimpleNamespace(name="in_face:0", type="tensor(float)")
    model._morph_input, model._setting_inputs = None, {}
    model._output_order = [0, 1, 2]
    model._input_height = 8
    model._input_width = 8
    model.device = "cpu"
    model.device_type = "cpu"
    model.syncvec = torch.empty((1, 1), dtype=torch.float32)
    model.onnx_to_torch_dtype = {"tensor(float)": torch.float32}
    model.onnx_to_numpy_dtype = {"tensor(float)": np.float32}

    fake_outputs = [
        SimpleNamespace(
            name="out_face:0", shape=[1, "H", "W", 3], type="tensor(float)"
        ),
        SimpleNamespace(
            name="out_celeb_mask:0", shape=[1, None, None, 1], type="tensor(float)"
        ),
        SimpleNamespace(
            name="out_face_mask:0", shape=[1, "H", "W", 1], type="tensor(float)"
        ),
    ]

    bind_output_calls: list[dict] = []

    class FakeIOBinding:
        def bind_input(self, **kwargs):
            pass

        def bind_output(self, **kwargs):
            bind_output_calls.append(kwargs)

        def synchronize_outputs(self):
            pass

        def copy_outputs_to_cpu(self):
            return [
                np.full((1, 8, 8, 3), 0.5, dtype=np.float32),
                np.ones((1, 8, 8, 1), dtype=np.float32),
                np.ones((1, 8, 8, 1), dtype=np.float32),
            ]

    fake_sess = MagicMock()
    fake_sess.get_outputs.return_value = fake_outputs
    fake_sess.io_binding.return_value = FakeIOBinding()
    model._sess = fake_sess

    img = torch.zeros((16, 16, 3), dtype=torch.uint8)
    out_face, out_celeb_mask, out_face_mask = model.convert(img, morph_factor=0.5)

    assert len(bind_output_calls) == 3
    for call_kwargs in bind_output_calls:
        assert "buffer_ptr" not in call_kwargs
        assert "shape" not in call_kwargs
    assert out_face.shape == (8, 8, 3)
    assert out_celeb_mask.shape == (8, 8, 1)
    assert out_face_mask.shape == (8, 8, 1)


# ---------------------------------------------------------------------------
# P1 Coverage: run_recognize_direct, latent projections & _manage_model LRU
# ---------------------------------------------------------------------------


def test_run_recognize_direct_switches_models_and_handles_load_failure():
    import threading

    unloaded: list[str] = []
    mp = SimpleNamespace(
        model_lock=threading.RLock(),
        models={},
        unload_model=lambda name: unloaded.append(name),
        load_model=lambda _name: None,
    )
    fs = FaceSwappers.__new__(FaceSwappers)
    fs.models_processor = mp
    fs.current_arcface_model = "CSCSArcFace"

    emb, cropped = fs.run_recognize_direct(
        torch.zeros((3, 128, 128), dtype=torch.uint8),
        np.zeros((5, 2), dtype=np.float32),
        arcface_model="Inswapper128ArcFace",
    )
    assert emb is None and cropped is None
    assert fs.current_arcface_model == "Inswapper128ArcFace"
    assert unloaded == ["CSCSArcFace", "CSCSIDArcFace"]


def test_swapper_latent_calculations_and_fallback_paths():
    fs = FaceSwappers.__new__(FaceSwappers)
    fs.models_processor = SimpleNamespace(models_path={})
    fs.emap = None

    vec = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)

    # Ghost & CSCS reshape directly to (1, N)
    np.testing.assert_allclose(fs.calc_swapper_latent_ghost(vec), vec.reshape(1, -1))
    np.testing.assert_allclose(fs.calc_swapper_latent_cscs(vec), vec.reshape(1, -1))

    # When emap cannot be loaded: both Inswapper and ISS return None (no raw ArcFace fallback)
    fs._ensure_emap = lambda **_kw: False
    assert fs.calc_inswapper_latent(vec) is None
    assert fs.calc_swapper_latent_iss(vec, version="A") is None

    # When emap is loaded: both Inswapper and ISS project through emap and L2-normalize
    fs.models_processor.emap = np.eye(4, dtype=np.float32)
    fs._ensure_emap = lambda **_kw: True
    inswapper_lat = fs.calc_inswapper_latent(vec)
    iss_lat = fs.calc_swapper_latent_iss(vec, version="B")
    assert inswapper_lat is not None and inswapper_lat.shape == (1, 4)
    np.testing.assert_allclose(
        inswapper_lat, np.array([[0.6, 0.8, 0.0, 0.0]], dtype=np.float32), atol=1e-6
    )
    np.testing.assert_allclose(iss_lat, inswapper_lat, atol=1e-6)


def test_face_swappers_manage_model_lru_eviction_and_dfm_guard():
    import threading
    from collections import OrderedDict

    unloaded_models: list[str] = []
    unloaded_dfms: list[str] = []
    mp = SimpleNamespace(
        model_lock=threading.RLock(),
        dfm_models={"active.dfm": object(), "idle.dfm": object()},
        is_model_active_in_ui=lambda name: name == "active.dfm",
        unload_model=lambda name: unloaded_models.append(name),
        unload_dfm_model=lambda name: unloaded_dfms.append(name),
    )
    fs = FaceSwappers.__new__(FaceSwappers)
    fs.models_processor = mp
    fs._MAX_ACTIVE_SWAPPERS = 2
    fs._active_swapper_models = OrderedDict(
        [("DeepFaceLive (DFM)", True), ("Inswapper128", True)]
    )

    # Touching an existing model moves it to MRU without evicting anything
    fs._manage_model("Inswapper128")
    assert list(fs._active_swapper_models.keys()) == [
        "DeepFaceLive (DFM)",
        "Inswapper128",
    ]
    assert unloaded_models == [] and unloaded_dfms == []

    # Introducing a 3rd model evicts oldest ("DeepFaceLive (DFM)"), unloading only idle DFM
    fs._manage_model("SimSwap512")
    assert unloaded_dfms == ["idle.dfm"]
    assert unloaded_models == []
    assert "DeepFaceLive (DFM)" not in fs._active_swapper_models

    # Registering SimSwap512 and introducing GhostFacev1 evicts Inswapper128
    fs._active_swapper_models["SimSwap512"] = True
    fs._manage_model("GhostFacev1")
    assert unloaded_models == ["Inswapper128"]


def test_recognize_alignment_yaw_only_and_skip_align():
    from unittest.mock import patch

    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    sess = MagicMock()
    sess.get_inputs.return_value = [SimpleNamespace(name="input")]
    sess.get_outputs.return_value = [SimpleNamespace(name="output")]
    mp.models = {"Inswapper128ArcFace": sess}
    mp.check_and_clear_pending_build.return_value = False
    fw = MagicMock()
    fs = FaceSwappers(mp, fw)

    seen_modes: list[str] = []

    def _spy_warp(img, kps, image_size=112, mode="arcface112", **_kw):
        seen_modes.append(mode)
        return torch.zeros((3, 112, 112), dtype=torch.uint8), np.eye(
            2, 3, dtype=np.float32
        )

    img = torch.zeros((3, 128, 128), dtype=torch.uint8)
    # High pitch (open mouth / looking down) with 0 yaw must stay on canonical arcface112
    high_pitch_kps = np.array(
        [[40, 50], [80, 50], [60, 56], [45, 105], [75, 105]], dtype=np.float32
    )
    # Extreme yaw (>45 deg) switches to 5-template arcfacemap
    extreme_yaw_kps = np.array(
        [[40, 50], [80, 50], [76, 70], [45, 90], [75, 90]], dtype=np.float32
    )

    with patch(
        "app.processors.face_swappers.faceutil.warp_face_by_face_landmark_5",
        side_effect=_spy_warp,
    ):
        fs.recognize("Inswapper128ArcFace", img, high_pitch_kps, similarity_type="Auto")
        fs.recognize(
            "Inswapper128ArcFace", img, extreme_yaw_kps, similarity_type="Auto"
        )
        fs.recognize(
            "Inswapper128ArcFace", img, extreme_yaw_kps, similarity_type="Opal"
        )
        fs.recognize(
            "Inswapper128ArcFace", img, high_pitch_kps, similarity_type="Optimal"
        )
        # skip_align=True must not call warp_face_by_face_landmark_5 at all
        fs.recognize(
            "Inswapper128ArcFace",
            torch.zeros((3, 112, 112), dtype=torch.uint8),
            None,
            skip_align=True,
        )

    assert seen_modes == ["arcface112", "arcfacemap", "arcface112", "arcfacemap"]


def test_dfm_fp16_to_uint8_and_to_ufloat32():
    dfm = object.__new__(DFMModel)
    fp16_img = torch.full((4, 4, 3), 0.5, dtype=torch.float16)
    u8 = dfm.to_uint8(fp16_img)
    assert u8.dtype == torch.uint8
    assert int(u8[0, 0, 0].item()) == 128

    fp16_tanh = torch.full((4, 4, 3), 0.0, dtype=torch.float16)
    f32 = dfm.to_ufloat32(fp16_tanh, from_tanh=True)
    assert f32.dtype == torch.float32
    assert abs(float(f32[0, 0, 0].item()) - 0.5) < 1e-4


def test_cscs_preprocess_uses_bilinear_and_antialiased_resize():
    from unittest.mock import patch
    from torchvision.transforms import v2

    mp = MagicMock()
    mp.FFHQ_kps = np.array(
        [
            [192.98, 239.95],
            [318.90, 240.19],
            [256.63, 314.02],
            [201.26, 371.41],
            [313.09, 371.15],
        ],
        dtype=np.float32,
    )
    fs = FaceSwappers(mp, MagicMock())
    assert fs.resize_112.antialias is True

    captured_interp = []
    orig_affine = v2.functional.affine

    def _spy_affine(*args, **kwargs):
        captured_interp.append(kwargs.get("interpolation"))
        return orig_affine(*args, **kwargs)

    with patch.object(v2.functional, "affine", side_effect=_spy_affine):
        fs.preprocess_image_cscs(
            torch.zeros((3, 512, 512), dtype=torch.uint8), mp.FFHQ_kps.copy()
        )
    assert captured_interp == [v2.InterpolationMode.BILINEAR]
