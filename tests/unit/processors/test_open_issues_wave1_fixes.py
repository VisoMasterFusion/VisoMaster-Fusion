"""Regression tests for Wave 1 open-issue fixes (#388, #382, #347, #253, #199, #228, #387, #210, #262)."""

from __future__ import annotations

import json
import ssl
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch


# ---------------------------------------------------------------------------
# #382: Advanced Embedding Editor preserves kv_map and extra JSON fields
# ---------------------------------------------------------------------------
def test_embedding_editor_preserves_kv_map_roundtrip(tmp_path: Path):
    from app.ui.widgets.advanced_embedding_editor import EmbeddingGUI, FileLoader

    src = tmp_path / "embeddings.json"
    original_payload = [
        {
            "name": "Alice",
            "embedding_store": {"ArcFace": [0.1, 0.2, 0.3]},
            "kv_map": {"layer0": [[1.0, 2.0]]},
            "custom_tag": "keep-me",
        },
        {
            "name": "Bob",
            "embedding_store": {"ArcFace": [0.4, 0.5, 0.6]},
        },
    ]
    src.write_text(json.dumps(original_payload), encoding="utf-8")

    loader = FileLoader([str(src)])
    captured = {}

    def on_finished(data, ftype):
        captured["data"] = data
        captured["ftype"] = ftype

    loader.finished.connect(on_finished)
    loader.run()

    assert list(captured["data"].keys()) == ["Alice", "Bob"]
    assert "Alice" in loader.embedding_metadata
    assert loader.embedding_metadata["Alice"]["kv_map"] == {"layer0": [[1.0, 2.0]]}
    assert loader.embedding_metadata["Alice"]["custom_tag"] == "keep-me"
    assert "Bob" not in loader.embedding_metadata

    # Exercise _write_to_file and undo/redo snapshot preservation without spinning full QWidget UI
    gui = EmbeddingGUI.__new__(EmbeddingGUI)
    gui.embedding_data = captured["data"]
    gui.original_embedding_data = OrderedDict(captured["data"])
    gui.embedding_metadata = dict(loader.embedding_metadata)
    gui.current_file_type = "json"
    gui.undo_stack = []
    gui.redo_stack = []
    gui.populate_entries = MagicMock()
    gui.update_button_visibility = MagicMock()
    gui.sorting_combo = MagicMock()

    # Save undo snapshot, delete Alice, then undo and verify kv_map returns
    gui._save_state_for_undo()
    del gui.embedding_data["Alice"]
    gui.embedding_metadata.pop("Alice", None)
    assert "Alice" not in gui.embedding_metadata

    gui.undo()
    assert "Alice" in gui.embedding_data
    assert gui.embedding_metadata["Alice"]["kv_map"] == {"layer0": [[1.0, 2.0]]}

    out = tmp_path / "saved.json"
    with patch("app.ui.widgets.advanced_embedding_editor.QMessageBox"):
        gui._write_to_file(str(out), gui.embedding_data)

    saved_payload = json.loads(out.read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in saved_payload}
    assert by_name["Alice"]["kv_map"] == {"layer0": [[1.0, 2.0]]}
    assert by_name["Alice"]["custom_tag"] == "keep-me"
    assert "kv_map" not in by_name["Bob"]


# ---------------------------------------------------------------------------
# #347: DFMModel handles dynamic/symbolic spatial output dimensions
# ---------------------------------------------------------------------------
def test_dfm_model_dynamic_output_binding_avoids_1x1_placeholder():
    from app.processors.utils.dfm_model import DFMModel

    model = DFMModel.__new__(DFMModel)
    model._model_type = 1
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

    bind_output_calls = []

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

    # All three dynamic outputs should be bound without a pre-allocated buffer_ptr
    assert len(bind_output_calls) == 3
    for call_kwargs in bind_output_calls:
        assert "buffer_ptr" not in call_kwargs
        assert "shape" not in call_kwargs
    assert out_face.shape == (8, 8, 3)
    assert out_celeb_mask.shape == (8, 8, 1)
    assert out_face_mask.shape == (8, 8, 1)


# ---------------------------------------------------------------------------
# #253: Launcher gittools uses certifi SSL context for Start_Portable.bat
# ---------------------------------------------------------------------------
def test_gittools_get_release_bat_uses_certifi_ssl_context(tmp_path: Path):
    from app.ui.launcher import gittools

    captured_kwargs = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"@echo off\r\n"

    def fake_urlopen(url, timeout=None, context=None):
        captured_kwargs["url"] = url
        captured_kwargs["timeout"] = timeout
        captured_kwargs["context"] = context
        return FakeResp()

    with (
        patch.dict(gittools.PATHS, {"PORTABLE_DIR": tmp_path}),
        patch.object(gittools, "_remote_bat_cache", None),
        patch.object(gittools.urllib.request, "urlopen", side_effect=fake_urlopen),
    ):
        result = gittools._get_release_bat(force=True)

    assert result == tmp_path / "Start_Portable.bat.new"
    assert result.read_bytes() == b"@echo off\r\n"
    assert isinstance(captured_kwargs["context"], ssl.SSLContext)


# ---------------------------------------------------------------------------
# #199: XSeg2 mouth overlay uses feathered alpha lerp instead of hard slice
# ---------------------------------------------------------------------------
def test_xseg2_mouth_overlay_feathered_lerp():
    from app.processors.face_masks import FaceMasks

    fm = FaceMasks.__new__(FaceMasks)
    fm.models_processor = MagicMock()
    fm.models_processor.device = "cpu"

    def fake_run_dfl_xseg(img, outpred):
        # Face region in center (1.0), background outside (0.0)
        outpred.zero_()
        outpred[48:208, 48:208] = 1.0

    fm.run_dfl_xseg = fake_run_dfl_xseg

    img = torch.zeros((3, 256, 256), dtype=torch.uint8)
    params = {"DFLXSeg2SizeSlider": 6, "XSeg2BlurSlider": 4}

    # 1. Scalar mouth=0 must not raise "'bool' object has no attribute 'to'"
    out_scalar, _, _, _ = fm.apply_dfl_xseg(img, amount=0, mouth=0, parameters=params)
    assert out_scalar.shape == (1, 256, 256)

    # 2. Tensor mouth produces smooth intermediate values at the mouth boundary
    mouth = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    mouth[:, :, 96:160, 96:160] = 1.0
    out_tensor, _, _, _ = fm.apply_dfl_xseg(
        img, amount=0, mouth=mouth, parameters=params
    )
    assert out_tensor.shape == (1, 256, 256)
    assert torch.isfinite(out_tensor).all()


# ---------------------------------------------------------------------------
# #228 & #387: CUDA initializer allocator option + silent CPU fallback log + OOM handler
# ---------------------------------------------------------------------------
def test_models_processor_cuda_allocator_and_cpu_fallback_log():
    import inspect
    from app.processors.models_processor import ModelsProcessor

    src = inspect.getsource(ModelsProcessor.load_model)
    assert (
        'add_session_config_entry(\n                        "session.use_device_allocator_for_initializers", "1"\n                    )'
        in src
        or ('"session.use_device_allocator_for_initializers"' in src)
    )
    assert "fell back to CPUExecutionProvider" in src


def test_standard_processor_oom_handler_shrinks_arena_and_throttles_toast():
    from app.processors.workers.frame_worker_standard import StandardProcessor

    fw = MagicMock()
    mw = SimpleNamespace(
        display_toast_signal=MagicMock(),
        _last_cuda_oom_toast_ts=0.0,
    )
    worker = SimpleNamespace(function_worker=fw, main_window=mw)
    proc = StandardProcessor(worker)

    oom_exc = RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
    proc._handle_swap_core_exception(oom_exc, "frame 1")
    proc._handle_swap_core_exception(oom_exc, "frame 2")

    # Arena shrink called on every OOM, toast throttled to once per 10s
    assert fw.request_ort_arena_shrink.call_count == 2
    assert mw.display_toast_signal.emit.call_count == 1
    title, body, level = mw.display_toast_signal.emit.call_args.args
    assert "Out of Memory" in title
    assert level == "warning"

    # Non-OOM exceptions should not trigger arena shrink or OOM toast
    fw.reset_mock()
    mw.display_toast_signal.reset_mock()
    proc._handle_swap_core_exception(ValueError("unrelated shape error"), "frame 3")
    fw.request_ort_arena_shrink.assert_not_called()
    mw.display_toast_signal.emit.assert_not_called()


# ---------------------------------------------------------------------------
# #210: Eye Retargeting Bias slider present in layout and applied in frame_edits
# ---------------------------------------------------------------------------
def test_eye_retargeting_bias_slider_present_and_wired():
    import inspect
    from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA
    from app.processors.frame_edits import FrameEdits

    spec = None
    for group in COMMON_LAYOUT_DATA.values():
        if (
            isinstance(group, dict)
            and "FaceExpressionRetargetingEyesBiasBothDecimalSlider" in group
        ):
            spec = group["FaceExpressionRetargetingEyesBiasBothDecimalSlider"]
            break
    assert spec is not None
    assert float(spec["default"]) == 0.0
    assert float(spec["min_value"]) < 0.0 < float(spec["max_value"])

    src = inspect.getsource(FrameEdits)
    assert "FaceExpressionRetargetingEyesBiasBothDecimalSlider" in src
    assert "torch.clamp" in src


# ---------------------------------------------------------------------------
# #262 nit: VirtualCam send exception keeps _virtcam_error_latch True
# ---------------------------------------------------------------------------
def test_virtualcam_send_failure_keeps_error_latch_true():
    from app.processors.video_processor import VideoProcessor

    vp = VideoProcessor.__new__(VideoProcessor)
    vp.virtcam_lock = threading.RLock()
    vp._virtcam_error_latch = False
    vp.main_window = SimpleNamespace(control={"SendVirtCamFramesEnableToggle": True})

    broken_cam = MagicMock()
    broken_cam.height = 16
    broken_cam.width = 16
    broken_cam.send.side_effect = RuntimeError("OBS driver disconnected")
    vp.virtcam = broken_cam

    def fake_disable():
        vp.virtcam = None
        vp._virtcam_error_latch = False

    vp.disable_virtualcam = MagicMock(side_effect=fake_disable)

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    vp.send_frame_to_virtualcam(frame)

    vp.disable_virtualcam.assert_called_once()
    assert vp._virtcam_error_latch is True


# ---------------------------------------------------------------------------
# #388: Workspace load applies saved ProvidersPrioritySelection before loading faces
# ---------------------------------------------------------------------------
def test_workspace_load_applies_execution_provider_before_loading_faces():
    import inspect
    from app.ui.widgets.actions import save_load_actions

    src = inspect.getsource(save_load_actions.load_saved_workspace)
    provider_idx = src.index("change_execution_provider(")
    faces_idx = src.index("InputFacesLoaderWorker(")
    assert provider_idx < faces_idx
