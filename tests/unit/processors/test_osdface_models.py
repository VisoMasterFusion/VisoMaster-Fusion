from pathlib import Path
import hashlib
import zipfile

from app.helpers import multipart_zip_downloader
from app.processors.face_restorers import FaceRestorers
from app.processors.models_data import fp16_safe_models_list, models_list
from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def test_osdface_assets_are_registered():
    entries = {item["model_name"]: item for item in models_list}

    expected = {
        "OSDFacePromptEncoder": (
            "osdface/prompt_encoder.onnx",
            "83187cb142963151ff8abb7454e119e0a7e248e17c03c8deaa9a14bd6ba8f2a9",
            "prompt_encoder.onnx",
        ),
        "OSDFaceVAEEncoder": (
            "osdface/vae_encoder.onnx",
            "95f6d278737a864b02f99e51ac8cd00bdfb6c0b515b6d157470689fe0257dfa7",
            "vae_encoder.onnx",
        ),
        "OSDFaceUNet": (
            "osdface/unet.onnx",
            "b14bdaa36274da7f80f1a628aecbf7a9029239dad6223918432a16430e15c9e4",
            "unet.onnx",
        ),
        "OSDFaceUNetData": (
            "osdface/unet.onnx.data",
            "89a8ed18e13a5254874d567f6fc3607363af0103b249679951f167b6580bcc2c",
            "unet.onnx.data",
        ),
        "OSDFaceVAEDecoder": (
            "osdface/vae_decoder.onnx",
            "d3ac89733f86e445b3d106e801860455cb5f44f289c12cc4673c0dfccff4e051",
            "vae_decoder.onnx",
        ),
        "OSDFaceScheduler": (
            "osdface/scheduler.json",
            "fa7586cae137df656b274b2fdbfb551e95bc9fe42334354007c2ba13db6fd0c7",
            "scheduler.json",
        ),
    }

    for model_name, (local_suffix, sha256, asset_name) in expected.items():
        assert (
            entries[model_name]["local_path"].replace("\\", "/").endswith(local_suffix)
        )
        assert entries[model_name]["hash"] == sha256
        if model_name == "OSDFaceUNetData":
            assert "url" not in entries[model_name]
        else:
            assert entries[model_name]["url"] == (
                f"https://github.com/Glat0s/OSDFace-onnx/releases/download/v0.0.1/{asset_name}"
            )


def test_osdface_unet_external_data_sidecar_is_registered():
    entries = {item["model_name"]: item for item in models_list}

    assert "external_data" not in entries["OSDFaceUNet"]
    assert (
        entries["OSDFaceUNetData"]["local_path"]
        .replace("\\", "/")
        .endswith("osdface/unet.onnx.data")
    )
    assert entries["OSDFaceUNetData"]["hash"] == (
        "89a8ed18e13a5254874d567f6fc3607363af0103b249679951f167b6580bcc2c"
    )
    multipart_zip = entries["OSDFaceUNetData"]["multipart_zip"]
    assert multipart_zip["member"] == "unet.onnx.data"
    assert multipart_zip["hash"] == (
        "ced4b8a667a54f92b1ac149f8f5006c7b7eb4770d8301f82aaea34ec281b51cf"
    )
    assert [part["model_name"] for part in multipart_zip["parts"]] == [
        "OSDFaceUNetDataZip001",
        "OSDFaceUNetDataZip002",
    ]
    assert [part["hash"] for part in multipart_zip["parts"]] == [
        "e23d1a35c93ede05d00a78359381b5804368b7951596244a502dd92856e9eea3",
        "7a404682246d84ed3d5f0e3ab8b24f062bc3d723c79e701bcec440473fb4b9d1",
    ]


def test_osdface_is_exposed_as_face_restorer():
    from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA

    all_widgets = {
        key: spec
        for section in COMMON_LAYOUT_DATA.values()
        if isinstance(section, dict)
        for key, spec in section.items()
        if isinstance(spec, dict)
    }
    assert "OSDFaceTimestepSlider" in all_widgets
    assert "OSDFaceLatentStrengthDecimalSlider" in all_widgets
    assert "OSDFaceTimestep2Slider" in all_widgets
    assert "OSDFaceLatentStrength2DecimalSlider" in all_widgets
    assert (
        all_widgets["OSDFaceTimestepSlider"].get("requiredSelectionValue") == "OSDFace"
    )
    assert "OSDFacePromptEncoder" in MODELS_TOGGLE_MAP
    assert "OSDFacePromptEncoder" not in fp16_safe_models_list
    assert "OSDFaceVAEEncoder" in fp16_safe_models_list
    assert "OSDFaceUNet" in fp16_safe_models_list
    assert "OSDFaceVAEDecoder" in fp16_safe_models_list
    assert FaceRestorers.osdface_model_names == (
        "OSDFacePromptEncoder",
        "OSDFaceVAEEncoder",
        "OSDFaceUNet",
        "OSDFaceVAEDecoder",
    )


def test_multipart_zip_helper_reconstructs_and_extracts_model(tmp_path, monkeypatch):
    source_model = tmp_path / "unet.onnx.data"
    source_model.write_bytes(b"osdface model sidecar")

    archive_path = tmp_path / "unet.onnx.data.zip"
    with zipfile.ZipFile(archive_path, "w", allowZip64=True) as zf:
        zf.write(source_model, arcname="unet.onnx.data")

    archive_bytes = archive_path.read_bytes()
    part_1 = tmp_path / "unet.onnx.data.zip.001"
    part_2 = tmp_path / "unet.onnx.data.zip.002"
    midpoint = len(archive_bytes) // 2
    part_1.write_bytes(archive_bytes[:midpoint])
    part_2.write_bytes(archive_bytes[midpoint:])
    source_model.unlink()

    def fake_download_file(*args, **kwargs):
        return True

    monkeypatch.setattr(multipart_zip_downloader, "download_file", fake_download_file)

    model_data = {
        "model_name": "OSDFaceUNetData",
        "local_path": str(source_model),
        "hash": hashlib.sha256(b"osdface model sidecar").hexdigest(),
        "multipart_zip": {
            "member": "unet.onnx.data",
            "hash": _sha256(archive_path),
            "parts": [
                {
                    "model_name": "OSDFaceUNetDataZip001",
                    "local_path": str(part_1),
                    "hash": _sha256(part_1),
                    "url": "https://example.invalid/001",
                },
                {
                    "model_name": "OSDFaceUNetDataZip002",
                    "local_path": str(part_2),
                    "hash": _sha256(part_2),
                    "url": "https://example.invalid/002",
                },
            ],
        },
    }

    assert multipart_zip_downloader.download_multipart_zip_model(model_data)
    assert source_model.read_bytes() == b"osdface model sidecar"


def test_multipart_zip_always_enforces_part_hash_check_and_unlinks_parts(
    tmp_path, monkeypatch
):
    from unittest.mock import patch

    # Even when skip_hash_check=True is requested, multipart parts must pass skip_hash_check=False
    seen_flags: list[bool] = []

    def fake_dl(_name, _path, _h, _url, skip_hash_check=False):
        seen_flags.append(skip_hash_check)
        return False

    monkeypatch.setattr(multipart_zip_downloader, "download_file", fake_dl)
    multipart_zip_downloader.download_multipart_zip_model(
        {
            "model_name": "BigModel",
            "local_path": str(tmp_path / "big.onnx"),
            "hash": "abc",
            "multipart_zip": {
                "parts": [
                    {
                        "model_name": "p1",
                        "local_path": str(tmp_path / "p1.zip"),
                        "hash": "abc",
                        "url": "http://example/p1",
                    }
                ]
            },
        },
        skip_hash_check=True,
    )
    assert seen_flags == [False]

    # Verified extraction unlinks split .zip.001 / .zip.002 parts
    zip_buf_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_buf_path, "w") as zf:
        zf.writestr("model.onnx", b"fake-onnx-bytes")
    raw = zip_buf_path.read_bytes()
    mid = len(raw) // 2
    p1 = tmp_path / "model.onnx.zip.001"
    p2 = tmp_path / "model.onnx.zip.002"
    p1.write_bytes(raw[:mid])
    p2.write_bytes(raw[mid:])
    zip_buf_path.unlink()

    target = tmp_path / "model.onnx"
    model_data = {
        "model_name": "TestModel",
        "local_path": str(target),
        "hash": "ignored",
        "multipart_zip": {
            "member": "model.onnx",
            "parts": [
                {"model_name": "p1", "local_path": str(p1), "hash": "h1", "url": "u1"},
                {"model_name": "p2", "local_path": str(p2), "hash": "h2", "url": "u2"},
            ],
        },
    }
    with (
        patch.object(multipart_zip_downloader, "download_file", return_value=True),
        patch.object(
            multipart_zip_downloader, "check_file_integrity", return_value=True
        ),
    ):
        assert multipart_zip_downloader.download_multipart_zip_model(model_data) is True

    assert target.read_bytes() == b"fake-onnx-bytes"
    assert not p1.exists()
    assert not p2.exists()


def test_face_restorers_missing_session_alpha_schedule_and_256_resize():
    from unittest.mock import MagicMock
    import torch

    mp = MagicMock()
    mp.device = "cpu"
    mp.device_type = "cpu"
    mp.binding_device_id = 0
    mp.models = {}
    mp.main_window.control = {}
    mp.main_window.fixed_unet_model_name = "UNet"
    mp.is_model_active_in_ui.return_value = False
    fr = FaceRestorers(mp, MagicMock())

    assert (
        fr.run_ref_ldm_unet(
            torch.zeros((1, 16, 8, 8)),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.bool),
            torch.zeros((1,), dtype=torch.bool),
            None,
            torch.empty((1, 8, 8, 8)),
        )
        is False
    )

    fr._osdface_alphas_cumprod = (0.9, 0.5, 0.1)
    assert fr._get_osdface_alpha(0) == (0, 0.9)
    assert fr._get_osdface_alpha(2) == (2, 0.1)

    seen_shapes: list[tuple[int, ...]] = []

    def fake_gfpgan(temp, outpred):
        seen_shapes.append(tuple(temp.shape))
        outpred.fill_(0.0)
        return True

    fr.run_GFPGAN = fake_gfpgan  # type: ignore[method-assign]
    inp = torch.full((3, 256, 256), 128, dtype=torch.uint8)
    out = fr.apply_facerestorer(inp, "Original", "GFPGAN-v1.4", 100.0, 0.5, 0.5)
    assert seen_shapes == [(1, 3, 512, 512)]
    assert out.shape == (3, 256, 256)


def test_face_restorers_osdface_rolls_back_loaded_stages_on_failure():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import pytest
    import torch

    unloaded: list[tuple[str, bool]] = []
    loaded_models: dict = {}

    def _load_model(name):
        if name == "OSDFaceUNet":
            return None
        sess = MagicMock()
        sess.io_binding.return_value = MagicMock()
        loaded_models[name] = sess
        return sess

    def _unload_model(name, force_immediate=False):
        unloaded.append((name, bool(force_immediate)))
        loaded_models.pop(name, None)

    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        models=loaded_models,
        load_model=_load_model,
        unload_model=_unload_model,
        check_and_clear_pending_build=lambda _n: False,
    )
    fw = SimpleNamespace(run_ort_with_iobinding=lambda _s, _io: None)
    fr = FaceRestorers(mp, fw)  # type: ignore[arg-type]
    fr._get_osdface_alpha = lambda _t: (399, 0.5)  # type: ignore[method-assign]

    ok = fr.run_OSDFace(torch.zeros((1, 3, 512, 512)), torch.empty((1, 3, 512, 512)))
    assert ok is False
    assert ("OSDFacePromptEncoder", True) in unloaded
    assert ("OSDFaceVAEEncoder", True) in unloaded
    assert loaded_models == {}

    # Mid-run exception must also roll back newly loaded stages immediately
    unloaded.clear()
    call_count = {"n": 0}

    def _boom_run(_s, _io):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("stage 2 inference failed")

    fr_exc = FaceRestorers(mp, SimpleNamespace(run_ort_with_iobinding=_boom_run))  # type: ignore[arg-type]
    fr_exc._get_osdface_alpha = lambda _t: (399, 0.5)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="stage 2 inference failed"):
        fr_exc.run_OSDFace(torch.zeros((1, 3, 512, 512)), torch.empty((1, 3, 512, 512)))
    assert ("OSDFacePromptEncoder", True) in unloaded
    assert ("OSDFaceVAEEncoder", True) in unloaded
    assert loaded_models == {}


def test_vqfr_and_restoreformer_bind_only_final_output():
    from types import SimpleNamespace
    import torch

    bound_outputs: list[str] = []

    class _FakeIOB:
        def bind_input(self, **kwargs):
            pass

        def bind_output(self, *args, **kwargs):
            name = kwargs.get("name", args[0] if args else "")
            bound_outputs.append(name)

    fake_sess = SimpleNamespace(io_binding=lambda: _FakeIOB())
    mp = SimpleNamespace(
        device=torch.device("cpu"),
        device_type="cpu",
        binding_device_id=0,
        models={"VQFRv2": fake_sess, "RestoreFormerPlusPlus": fake_sess},
        load_model=lambda _n: fake_sess,
        check_and_clear_pending_build=lambda _n: False,
    )
    fw = SimpleNamespace(run_ort_with_iobinding=lambda _s, _io: None)
    fr = FaceRestorers(mp, fw)  # type: ignore[arg-type]

    img = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    out = torch.zeros((1, 3, 512, 512), dtype=torch.float32)

    bound_outputs.clear()
    assert fr.run_VQFR_v2(img, out, fidelity_ratio_value=0.5) is True
    assert bound_outputs == ["main_dec"]

    bound_outputs.clear()
    assert fr.run_RestoreFormerPlusPlus(img, out) is True
    assert bound_outputs == ["2359"]


def test_face_denoiser_wrappers_return_bool_and_abort_on_vae_encoder_failure():
    import threading
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import torch

    from app.processors.face_denoiser import FaceDenoiser
    from app.processors.workers.function_worker import FunctionWorker

    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        model_lock=threading.RLock(),
        models={},
        main_window=SimpleNamespace(fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV"),
        check_and_clear_pending_build=lambda _n: False,
    )
    fw = FunctionWorker.__new__(FunctionWorker)
    fw.mp = mp  # type: ignore[assignment]
    fw.face_denoiser = SimpleNamespace(ensure_denoiser_models_loaded=lambda: None)  # type: ignore[assignment]
    fw.face_restorers = FaceRestorers(mp, fw)  # type: ignore[arg-type]

    assert (
        fw.run_ref_ldm_unet(
            torch.zeros((1, 16, 8, 8)),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.bool),
            torch.zeros((1,), dtype=torch.bool),
            None,
            torch.empty((1, 8, 8, 8)),
        )
        is False
    )
    assert (
        fw.run_vae_encoder(
            torch.zeros((1, 3, 64, 64)),
            torch.empty((1, 8, 8, 8)),
        )
        is False
    )
    assert (
        fw.run_vae_decoder(
            torch.zeros((1, 8, 8, 8)),
            torch.empty((1, 3, 64, 64)),
        )
        is False
    )

    mp.models = {
        "RefLDM_UNET_EXTERNAL_KV": object(),
        "RefLDMVAEEncoder": object(),
        "RefLDMVAEDecoder": object(),
    }
    denoiser = FaceDenoiser(mp, fw)  # type: ignore[arg-type]
    denoiser.ensure_denoiser_models_loaded = MagicMock()  # type: ignore[method-assign]
    fw.run_vae_encoder = MagicMock(return_value=False)  # type: ignore[method-assign]
    inp = torch.full((3, 512, 512), 77, dtype=torch.uint8)
    out = denoiser.apply_denoiser_unet(
        image_cxhxw_uint8=inp,
        reference_kv_map=None,
        use_reference_exclusive_path=False,
    )
    assert out is inp


def test_face_denoiser_exclusive_reference_path_gates_kv_injection():
    import threading
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import torch

    from app.processors.face_denoiser import FaceDenoiser

    mw = SimpleNamespace(fixed_unet_model_name="RefLDM_UNET_EXTERNAL_KV")
    mp = SimpleNamespace(
        main_window=mw,
        device="cpu",
        model_lock=threading.RLock(),
        models={
            "RefLDM_UNET_EXTERNAL_KV": object(),
            "RefLDMVAEEncoder": object(),
            "RefLDMVAEDecoder": object(),
        },
        load_model=MagicMock(),
    )

    unet_calls: list[dict] = []

    def _run_vae_enc(_inp, out):
        out.zero_()
        return True

    def _run_unet(
        x_noisy_plus_lq_latent,
        timesteps_tensor,
        is_ref_flag_tensor,
        use_reference_exclusive_path_globally_tensor,
        kv_tensor_map,
        output_unet_tensor,
    ):
        unet_calls.append(
            {
                "kv_is_none": kv_tensor_map is None,
                "excl_flag": bool(use_reference_exclusive_path_globally_tensor.item()),
            }
        )
        output_unet_tensor.zero_()
        return True

    def _run_vae_dec(_lat, out):
        out.zero_()
        return True

    fw = SimpleNamespace(
        run_vae_encoder=_run_vae_enc,
        run_ref_ldm_unet=_run_unet,
        run_vae_decoder=_run_vae_dec,
    )
    denoiser = FaceDenoiser(mp, fw)  # type: ignore[arg-type]
    inp = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    kv_map = {
        "input_blocks.4.1.attention": {
            "k": torch.ones((10, 32, 1024), dtype=torch.float32),
            "v": torch.ones((10, 32, 1024), dtype=torch.float32),
        }
    }

    unet_calls.clear()
    denoiser.apply_denoiser_unet(
        inp,
        reference_kv_map=kv_map,
        use_reference_exclusive_path=False,
        denoiser_mode="Single Step (Fast)",
        denoiser_single_step_t=5,
        enable_color_correction=False,
    )
    assert unet_calls == [{"kv_is_none": True, "excl_flag": False}]

    unet_calls.clear()
    denoiser.apply_denoiser_unet(
        inp,
        reference_kv_map=kv_map,
        use_reference_exclusive_path=True,
        denoiser_mode="Single Step (Fast)",
        denoiser_single_step_t=5,
        enable_color_correction=False,
    )
    assert unet_calls == [{"kv_is_none": False, "excl_flag": True}]

    unet_calls.clear()
    denoiser.apply_denoiser_unet(
        inp,
        reference_kv_map=kv_map,
        use_reference_exclusive_path=False,
        denoiser_mode="Full Restore (DDIM)",
        denoiser_ddim_steps=2,
        denoiser_cfg_scale=2.0,
        enable_color_correction=False,
    )
    assert len(unet_calls) == 2
    assert all(c["kv_is_none"] and not c["excl_flag"] for c in unet_calls)

    unet_calls.clear()
    denoiser.apply_denoiser_unet(
        inp,
        reference_kv_map=kv_map,
        use_reference_exclusive_path=True,
        denoiser_mode="Full Restore (DDIM)",
        denoiser_ddim_steps=2,
        denoiser_cfg_scale=2.0,
        enable_color_correction=False,
    )
    assert unet_calls == [
        {"kv_is_none": False, "excl_flag": True},
        {"kv_is_none": True, "excl_flag": False},
        {"kv_is_none": False, "excl_flag": True},
        {"kv_is_none": True, "excl_flag": False},
    ]


def test_kv_extractor_normalize_image_consistent_without_mutating_caller():
    from PIL import Image
    import pytest
    import torch

    from app.processors.utils.ref_ldm_kv_embedding import KVExtractor

    pil_img = Image.new("RGB", (512, 512), (255, 128, 0))
    t_u8 = (
        torch.tensor([255, 128, 0], dtype=torch.uint8)
        .view(3, 1, 1)
        .expand(3, 512, 512)
        .clone()
    )
    t_f01 = t_u8.float() / 255.0
    t_f01_orig = t_f01.clone()

    out_pil = KVExtractor._normalize_image(pil_img)
    out_u8 = KVExtractor._normalize_image(t_u8)
    out_f01 = KVExtractor._normalize_image(t_f01)

    torch.testing.assert_close(t_f01, t_f01_orig)
    torch.testing.assert_close(out_f01, out_pil, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_u8, out_pil, atol=1e-4, rtol=1e-4)
    assert pytest.approx(float(out_f01[0, 0, 0, 0]), abs=1e-4) == 1.0
    assert pytest.approx(float(out_f01[0, 2, 0, 0]), abs=1e-4) == -1.0


# ---------------------------------------------------------------------------
# P1 Coverage: FaceDenoiser schedules & FaceRestorers resizing / slot tracking
# ---------------------------------------------------------------------------


def test_face_denoiser_beta_schedule_and_ddim_timesteps():
    import numpy as np
    import pytest
    from app.processors.face_denoiser import FaceDenoiser

    for sched in ("linear", "cosine", "sqrt_linear", "sqrt"):
        betas = FaceDenoiser.make_beta_schedule(sched, 50)
        assert betas.shape == (50,)
        assert np.all(np.isfinite(betas))
        assert np.all(betas >= 0.0) and np.all(betas <= 1.0)

    t_unif = FaceDenoiser.make_ddim_timesteps("uniform", 10, 1000, verbose=False)
    assert len(t_unif) == 10
    assert np.all(np.diff(t_unif) > 0)

    t_trail = FaceDenoiser.make_ddim_timesteps(
        "uniform_trailing", 10, 1000, verbose=False
    )
    assert len(t_trail) == 10
    assert np.all((t_trail >= 0) & (t_trail < 1000))

    t_quad = FaceDenoiser.make_ddim_timesteps("quad", 10, 1000, verbose=False)
    assert len(t_quad) == 10

    with pytest.raises(NotImplementedError):
        FaceDenoiser.make_ddim_timesteps("unknown_method", 10, 1000, verbose=False)


def test_face_restorers_active_slot_tracking_and_gpen_codeformer_resizing():
    import threading
    from types import SimpleNamespace
    import pytest
    import torch

    unloaded: list[str] = []
    mp = SimpleNamespace(
        device="cpu",
        device_type="cpu",
        binding_device_id=0,
        model_lock=threading.RLock(),
        models={},
        main_window=SimpleNamespace(control={}),
        is_model_active_in_ui=lambda _name: False,
        unload_model=lambda name: unloaded.append(name),
    )
    fw = SimpleNamespace()
    fr = FaceRestorers(mp, fw)  # type: ignore[arg-type]

    # Slot 1 and Slot 2 share CodeFormer -> switching Slot 1 must NOT unload CodeFormer
    fr._set_active_model(1, "CodeFormer")
    fr._set_active_model(2, "CodeFormer")
    fr._set_active_model(1, "GPEN-256")
    assert unloaded == []
    assert fr.active_model_slot1 == "GPEN-256"
    assert fr.active_model_slot2 == "CodeFormer"

    # Switching Slot 2 away from CodeFormer now unloads CodeFormer
    fr._set_active_model(2, "GPEN-512")
    assert unloaded == ["CodeFormer"]

    # Auxiliary slot 3 tracks independently and can be released; slots < 3 raise ValueError
    fr._set_active_model(3, "GFPGAN-v1.4")
    assert fr._active_extra_slots == {3: "GFPGAN-v1.4"}
    fr.release_extra_slot(3)
    assert fr._active_extra_slots == {}
    assert "GFPGANv1.4" in unloaded
    with pytest.raises(ValueError):
        fr.release_extra_slot(1)

    # Verify GPEN-256 resizes input to 256x256 and CodeFormer passes 512x512 + fidelity
    seen_shapes: list[tuple[str, tuple[int, ...]]] = []

    def fake_gpen256(inp, out):
        seen_shapes.append(("GPEN-256", tuple(inp.shape)))
        out.copy_(inp)
        return True

    def fake_codeformer(inp, out, w):
        seen_shapes.append(("CodeFormer", tuple(inp.shape)))
        assert w == pytest.approx(0.65)
        out.copy_(inp)
        return True

    fr.run_GPEN_256 = fake_gpen256  # type: ignore[method-assign]
    fr.run_codeformer = fake_codeformer  # type: ignore[method-assign]

    face = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    out_gpen = fr.apply_facerestorer(
        face, "Original", "GPEN-256", 100.0, 0.5, 0.5, slot_id=1
    )
    out_cf = fr.apply_facerestorer(
        face, "Original", "CodeFormer", 100.0, 0.65, 0.5, slot_id=1
    )
    assert ("GPEN-256", (1, 3, 256, 256)) in seen_shapes
    assert ("CodeFormer", (1, 3, 512, 512)) in seen_shapes
    assert tuple(out_gpen.shape) == (3, 512, 512)
    assert tuple(out_cf.shape) == (3, 512, 512)


def test_facerestorer_gpen256_antialias_and_hybrid_reference_alignment():
    from unittest.mock import MagicMock, patch
    import numpy as np
    import pytest
    import torch
    from torchvision.transforms import v2
    from app.processors.face_restorers import FaceRestorers

    mp = MagicMock()
    mp.device = torch.device("cpu")
    mp.device_type = "cpu"
    mp.binding_device_id = 0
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
    mp.arcface_dst = mp.FFHQ_kps / 4.0
    fw = MagicMock()
    fw.run_detect.return_value = (
        np.array([[10, 10, 500, 500]], dtype=np.float32),
        np.array([mp.FFHQ_kps], dtype=np.float32),
        None,
    )
    fr = FaceRestorers(mp, fw)
    fr.run_GPEN_256 = lambda _inp, out: (out.zero_(), True)[1]  # type: ignore[method-assign]
    fr._set_active_model = lambda *_a, **_kw: None  # type: ignore[method-assign]

    aa_flags: list[bool | None] = []
    orig_resize = v2.functional.resize

    def _spy_resize(*args, **kwargs):
        if len(args) >= 2 and args[1] == [256, 256]:
            aa_flags.append(kwargs.get("antialias"))
        return orig_resize(*args, **kwargs)

    face = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    with patch.object(v2.functional, "resize", side_effect=_spy_resize):
        # redetect_reference=False -> keeps fast target_kps without calling run_detect
        fr.apply_facerestorer(
            face,
            "Reference",
            "GPEN-256",
            100.0,
            0.5,
            50.0,
            target_kps=mp.FFHQ_kps,
            redetect_reference=False,
        )
        assert fw.run_detect.call_count == 0
        # redetect_reference=True -> re-detects 5-pt landmarks with normalized score (0.5)
        fr.apply_facerestorer(
            face,
            "Reference",
            "GPEN-256",
            100.0,
            0.5,
            50.0,
            target_kps=mp.FFHQ_kps,
            redetect_reference=True,
        )
        assert fw.run_detect.call_count == 1
        assert fw.run_detect.call_args.kwargs["score"] == pytest.approx(0.5)
        assert fw.run_detect.call_args.kwargs["detect_mode"] == "RetinaFace"

    assert aa_flags == [True, True]


def test_reference_redetect_reuses_selected_detector_and_skips_vr180_ping_pong():
    """Reference redetection must reuse the active 5-pt detector and avoid VR180 ping-pong."""
    from unittest.mock import MagicMock

    import numpy as np
    import torch

    from app.processors.face_restorers import FaceRestorers

    mp = MagicMock()
    mp.device = torch.device("cpu")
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
    mp.arcface_dst = mp.FFHQ_kps / 4.0
    mp.main_window.control = {
        "DetectorModelSelection": "Yolov8",
        "DetectorInputSizeSelection": "640",
    }

    fw = MagicMock()
    fw.run_detect.return_value = (
        np.array([[10, 10, 500, 500]], dtype=np.float32),
        np.array([mp.FFHQ_kps], dtype=np.float32),
        None,
    )
    fr = FaceRestorers(mp, fw)
    fr.run_GPEN_256 = lambda _inp, out: (out.zero_(), True)[1]  # type: ignore[method-assign]
    fr._set_active_model = lambda *_a, **_kw: None  # type: ignore[method-assign]

    face = torch.full((3, 512, 512), 128, dtype=torch.uint8)

    # Active 5-pt detector (Yolov8) is reused directly instead of switching to RetinaFace
    fr.apply_facerestorer(
        face,
        "Reference",
        "GPEN-256",
        100.0,
        0.5,
        50.0,
        target_kps=mp.FFHQ_kps,
        redetect_reference=True,
    )
    assert fw.run_detect.call_count == 1
    assert fw.run_detect.call_args.kwargs["detect_mode"] == "Yolov8"
    assert fw.run_detect.call_args.kwargs["input_size"] == (512, 512)

    # SCRFD respects DetectorInputSizeSelection (640)
    fw.run_detect.reset_mock()
    mp.main_window.control["DetectorModelSelection"] = "SCRFD"
    fr.apply_facerestorer(
        face,
        "Reference",
        "GPEN-256",
        100.0,
        0.5,
        50.0,
        target_kps=mp.FFHQ_kps,
        redetect_reference=True,
    )
    assert fw.run_detect.call_count == 1
    assert fw.run_detect.call_args.kwargs["detect_mode"] == "SCRFD"
    assert fw.run_detect.call_args.kwargs["input_size"] == (640, 640)

    # Bbox-only VR180 detector keeps target_kps instead of ping-ponging to RetinaFace
    fw.run_detect.reset_mock()
    mp.main_window.control["DetectorModelSelection"] = "Yolov12 VR180"
    fr.apply_facerestorer(
        face,
        "Reference",
        "GPEN-256",
        100.0,
        0.5,
        50.0,
        target_kps=mp.FFHQ_kps,
        redetect_reference=True,
    )
    assert fw.run_detect.call_count == 0

    # If target_kps is missing even under VR180 detector, fall back to RetinaFace
    fr.apply_facerestorer(
        face,
        "Reference",
        "GPEN-256",
        100.0,
        0.5,
        50.0,
        target_kps=None,
        redetect_reference=True,
    )
    assert fw.run_detect.call_count == 1
    assert fw.run_detect.call_args.kwargs["detect_mode"] == "RetinaFace"


def test_swapper_template_selection_and_restorer_blend_dst_sync():
    """Inswapper128/InStyleSwapper256 use centered inswapper128 template; SimSwap512 keeps arcface128; Blend honors blend_dst."""
    from unittest.mock import MagicMock, patch

    import numpy as np
    import torch

    from app.processors.face_restorers import FaceRestorers
    from app.processors.models_data import ARCFACE_DST, FFHQ_KPS
    from app.processors.utils import faceutil
    from app.processors.workers.frame_worker import FrameWorker

    worker = FrameWorker.__new__(FrameWorker)
    worker.models_processor = MagicMock()
    worker.models_processor.FFHQ_kps = FFHQ_KPS.copy()

    kps = faceutil.arcface_src[0].copy() * 4.0 + np.array(
        [200.0, 200.0], dtype=np.float32
    )

    tf_ins = worker.get_face_similarity_tform("Inswapper128", kps)
    tf_iss = worker.get_face_similarity_tform("InStyleSwapper256 Version A", kps)
    tf_dfm = worker.get_face_similarity_tform("DeepFaceLive (DFM)", kps)
    tf_sim = worker.get_face_similarity_tform("SimSwap512", kps)

    # Inswapper128, InStyleSwapper256, and DFM share the exact same 0.8877x centered crop
    assert np.allclose(tf_ins.params, tf_iss.params, atol=1e-5)
    assert np.allclose(tf_ins.params, tf_dfm.params, atol=1e-5)
    assert np.isclose(tf_ins.scale, 0.8877, atol=1e-3)
    # SimSwap512 stays on canonical 1.00x arcface128
    assert np.isclose(tf_sim.scale, 1.0000, atol=1e-3)

    # Canonical templates for Blend mode match each swapper
    tpl_ins = worker.get_swapper_canonical_template("Inswapper128")
    tpl_sim = worker.get_swapper_canonical_template("SimSwap512")
    tpl_cscs = worker.get_swapper_canonical_template("CSCS")
    assert np.allclose(
        tpl_ins,
        np.squeeze(faceutil.get_arcface_template(image_size=512, mode="inswapper128")),
    )
    assert np.allclose(
        tpl_sim,
        np.squeeze(faceutil.get_arcface_template(image_size=512, mode="arcface128")),
    )
    assert np.allclose(tpl_cscs, FFHQ_KPS)

    # Verify FaceRestorers Blend mode consumes supplied blend_dst instead of hardcoded arcface_dst*4+32
    mp = MagicMock()
    mp.device = torch.device("cpu")
    mp.FFHQ_kps = FFHQ_KPS.copy()
    mp.arcface_dst = ARCFACE_DST.copy()
    fr = FaceRestorers(mp, MagicMock())
    fr.run_GPEN_256 = lambda _inp, out: (out.zero_(), True)[1]  # type: ignore[method-assign]
    fr._set_active_model = lambda *_a, **_kw: None  # type: ignore[method-assign]

    captured_dsts: list[np.ndarray] = []
    from skimage import transform as trans

    orig_from_estimate = trans.SimilarityTransform.from_estimate

    def _spy_from_estimate(src_pts, dst_pts, *args, **kwargs):
        captured_dsts.append(np.asarray(src_pts, dtype=np.float32).copy())
        return orig_from_estimate(src_pts, dst_pts, *args, **kwargs)

    face = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    with patch.object(
        trans.SimilarityTransform, "from_estimate", side_effect=_spy_from_estimate
    ):
        fr.apply_facerestorer(
            face,
            "Blend",
            "GPEN-256",
            100.0,
            0.5,
            50.0,
            blend_dst=tpl_ins,
        )
        fr.apply_facerestorer(
            face,
            "Blend",
            "GPEN-256",
            100.0,
            0.5,
            50.0,
            blend_dst=None,
        )

    assert len(captured_dsts) == 2
    assert np.allclose(captured_dsts[0], tpl_ins, atol=1e-4)
    expected_default = ARCFACE_DST.copy() * 4.0
    expected_default[:, 0] += 32.0
    assert np.allclose(captured_dsts[1], expected_default, atol=1e-4)

    # Pose-aware swappers (AlphaFace / GhostFace) must attach the selected profile template
    # dst[pose_idx] onto tform._swapper_template_dst instead of hardcoding frontal dst[2]
    left_profile_kps = faceutil.src1.copy() * 4.0 + np.array(
        [100.0, 100.0], dtype=np.float32
    )
    tf_af_prof = worker.get_face_similarity_tform("AlphaFace", left_profile_kps)
    expected_af_src1 = faceutil.src1.copy() * 4.0
    expected_af_src1[:, 0] += 32.0
    assert np.allclose(tf_af_prof._swapper_template_dst, expected_af_src1, atol=1e-3)

    tf_gh_prof = worker.get_face_similarity_tform("GhostFace-v3", left_profile_kps)
    expected_gh_src1 = faceutil.src1.copy() * (512.0 / 112.0)
    assert np.allclose(tf_gh_prof._swapper_template_dst, expected_gh_src1, atol=1e-3)

    # Identity Blend alignment (CSCS: blend_dst == FFHQ_KPS on 512x512 crop) must skip
    # both forward and inverse affine warps completely
    import kornia.geometry.transform as kgm

    with (
        patch.object(
            faceutil, "warp_affine_fast", wraps=faceutil.warp_affine_fast
        ) as spy_fast,
        patch.object(kgm, "warp_affine", wraps=kgm.warp_affine) as spy_warp,
    ):
        fr.apply_facerestorer(
            face,
            "Blend",
            "GPEN-256",
            100.0,
            0.5,
            50.0,
            blend_dst=FFHQ_KPS.copy(),
        )
        assert spy_fast.call_count == 0
        assert spy_warp.call_count == 0


def test_apply_facerestorer_ffhq_warps_avoid_black_borders():
    """Forward and inverse FFHQ warps in FaceRestorers must use border padding and a
    2px-inset validity mask so OSDFace/restorers never see or emit black strips."""
    from unittest.mock import MagicMock

    import numpy as np
    import torch

    from app.processors.models_data import ARCFACE_DST, FFHQ_KPS
    from app.processors.utils import faceutil

    mp = MagicMock()
    mp.device = torch.device("cpu")
    mp.FFHQ_kps = FFHQ_KPS.copy()
    mp.arcface_dst = ARCFACE_DST.copy()
    fr = FaceRestorers(mp, MagicMock())
    fr._set_active_model = lambda *_a, **_kw: None  # type: ignore[method-assign]

    seen_inputs: list[torch.Tensor] = []

    def _passthrough_osdface(inp, out, **_kw):
        seen_inputs.append(inp.clone())
        out.copy_(inp)
        return True

    fr.run_OSDFace = _passthrough_osdface  # type: ignore[method-assign]

    uniform_face = torch.full((3, 512, 512), 160, dtype=torch.uint8)
    for mode in ("inswapper128", "arcface128"):
        seen_inputs.clear()
        tpl = np.squeeze(faceutil.get_arcface_template(image_size=512, mode=mode))
        out = fr.apply_facerestorer(
            uniform_face,
            "Blend",
            "OSDFace",
            100.0,
            0.5,
            50.0,
            blend_dst=tpl,
        )
        assert len(seen_inputs) == 1
        # Uniform 160 in [-1, 1] is ~+0.255; zero-padded black strips would drop to -1.0
        assert float(seen_inputs[0].min().item()) > 0.15, mode
        # Inverse warp + validity mask composite must contain no black bottom/side edges
        assert float(out.min().item()) >= 150.0, mode


def test_apply_facerestorer_valid_mask_is_feathered_without_hard_seam():
    """FaceRestorers inverse-warp blend uses a smooth feathered valid_mask so there
    is no hard 1-2 px step when the FFHQ boundary falls inside the crop (e.g. AlphaFace)."""
    from unittest.mock import MagicMock

    import torch

    from app.processors.models_data import ARCFACE_DST, FFHQ_KPS
    from app.processors.utils import faceutil

    mp = MagicMock()
    mp.device = torch.device("cpu")
    mp.FFHQ_kps = FFHQ_KPS.copy()
    mp.arcface_dst = ARCFACE_DST.copy()
    fr = FaceRestorers(mp, MagicMock())
    fr._set_active_model = lambda *_a, **_kw: None  # type: ignore[method-assign]

    # Constant restored output brighter than original input so the transition band is measurable
    def _bright_osdface(_inp, out, **_kw):
        out.fill_(0.6)  # ~204 in [0, 255]
        return True

    fr.run_OSDFace = _bright_osdface  # type: ignore[method-assign]

    orig = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    af_frontal = faceutil.src3.copy() * 4.0
    af_frontal[:, 0] += 32.0
    out = fr.apply_facerestorer(
        orig,
        "Blend",
        "OSDFace",
        100.0,
        0.5,
        50.0,
        blend_dst=af_frontal,
    )
    # Bottom edge (outside FFHQ valid box) blends back to original 100
    assert abs(float(out[0, 510, 256].item()) - 100.0) < 1.0
    # Center interior receives full restored ~204
    assert abs(float(out[0, 256, 256].item()) - 204.0) < 2.0
    # Transition along the bottom seam is smoothly feathered (max 1-px step < 30 out of 104)
    col = out[0, 460:512, 256].float()
    assert float(torch.abs(col[1:] - col[:-1]).max().item()) < 30.0
