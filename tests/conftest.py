"""
Shared pytest fixtures for VisoMaster-Fusion test suite.
All GPU tests are skipped by default; use -m gpu to run them explicitly.
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

# ---------------------------------------------------------------------------
# Make sure the project root is on sys.path so `app.*` imports resolve even
# when pytest is invoked from the project root without installing the package.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIXTURE_IMAGES = PROJECT_ROOT / "tests" / "fixtures" / "images"

# ---------------------------------------------------------------------------
# Suite-wide guard: prevent any test from mutating live engines or model assets
# ---------------------------------------------------------------------------
_PROTECTED_WORKSPACE_DIRS: tuple[Path, ...] = (
    PROJECT_ROOT / "tensorrt-engines",
    PROJECT_ROOT / "model_assets",
)
_PROTECTED_WORKSPACE_DIRS_NORM: tuple[str, ...] = tuple(
    os.path.normcase(os.path.abspath(str(p))) for p in _PROTECTED_WORKSPACE_DIRS
)


def _assert_not_protected_workspace_path(path: Any, op_name: str) -> None:
    if path is None or isinstance(path, int):
        return
    try:
        raw = os.fsdecode(path)
    except TypeError:
        return
    if not raw:
        return
    resolved = os.path.normcase(os.path.abspath(raw))
    for protected in _PROTECTED_WORKSPACE_DIRS_NORM:
        if resolved == protected or resolved.startswith(protected + os.sep):
            raise AssertionError(
                f"Test attempted {op_name} on live workspace path '{raw}' "
                f"(inside '{protected}'). Use tmp_path instead of mutating "
                "real tensorrt-engines/ or model_assets/."
            )


@pytest.fixture(scope="session", autouse=True)
def _guard_live_models_and_engines():
    """Fail fast if any test attempts to delete/rename/replace live workspace assets."""
    orig_os_remove = os.remove
    orig_os_unlink = os.unlink
    orig_os_rmdir = os.rmdir
    orig_os_rename = os.rename
    orig_os_replace = os.replace
    orig_shutil_rmtree = shutil.rmtree
    orig_path_unlink = Path.unlink
    orig_path_rmdir = Path.rmdir
    orig_path_rename = Path.rename
    orig_path_replace = Path.replace

    def _guarded_os_remove(path: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("dir_fd") is None:
            _assert_not_protected_workspace_path(path, "os.remove")
        return orig_os_remove(path, *args, **kwargs)

    def _guarded_os_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("dir_fd") is None:
            _assert_not_protected_workspace_path(path, "os.unlink")
        return orig_os_unlink(path, *args, **kwargs)

    def _guarded_os_rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("dir_fd") is None:
            _assert_not_protected_workspace_path(path, "os.rmdir")
        return orig_os_rmdir(path, *args, **kwargs)

    def _guarded_os_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("src_dir_fd") is None:
            _assert_not_protected_workspace_path(src, "os.rename")
        if kwargs.get("dst_dir_fd") is None:
            _assert_not_protected_workspace_path(dst, "os.rename")
        return orig_os_rename(src, dst, *args, **kwargs)

    def _guarded_os_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("src_dir_fd") is None:
            _assert_not_protected_workspace_path(src, "os.replace")
        if kwargs.get("dst_dir_fd") is None:
            _assert_not_protected_workspace_path(dst, "os.replace")
        return orig_os_replace(src, dst, *args, **kwargs)

    def _guarded_shutil_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        _assert_not_protected_workspace_path(path, "shutil.rmtree")
        return orig_shutil_rmtree(path, *args, **kwargs)

    def _guarded_path_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        _assert_not_protected_workspace_path(self, "Path.unlink")
        return orig_path_unlink(self, *args, **kwargs)

    def _guarded_path_rmdir(self: Path) -> None:
        _assert_not_protected_workspace_path(self, "Path.rmdir")
        return orig_path_rmdir(self)

    def _guarded_path_rename(self: Path, target: Any) -> Path:
        _assert_not_protected_workspace_path(self, "Path.rename")
        _assert_not_protected_workspace_path(target, "Path.rename")
        return orig_path_rename(self, target)

    def _guarded_path_replace(self: Path, target: Any) -> Path:
        _assert_not_protected_workspace_path(self, "Path.replace")
        _assert_not_protected_workspace_path(target, "Path.replace")
        return orig_path_replace(self, target)

    os.remove = _guarded_os_remove
    os.unlink = _guarded_os_unlink
    os.rmdir = _guarded_os_rmdir
    os.rename = _guarded_os_rename
    os.replace = _guarded_os_replace
    shutil.rmtree = _guarded_shutil_rmtree
    Path.unlink = _guarded_path_unlink  # type: ignore[method-assign]
    Path.rmdir = _guarded_path_rmdir  # type: ignore[method-assign]
    Path.rename = _guarded_path_rename  # type: ignore[method-assign]
    Path.replace = _guarded_path_replace  # type: ignore[method-assign]
    try:
        yield
    finally:
        os.remove = orig_os_remove
        os.unlink = orig_os_unlink
        os.rmdir = orig_os_rmdir
        os.rename = orig_os_rename
        os.replace = orig_os_replace
        shutil.rmtree = orig_shutil_rmtree
        Path.unlink = orig_path_unlink  # type: ignore[method-assign]
        Path.rmdir = orig_path_rmdir  # type: ignore[method-assign]
        Path.rename = orig_path_rename  # type: ignore[method-assign]
        Path.replace = orig_path_replace  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Synthetic image fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def face_rgb_np() -> np.ndarray:
    """512×512 synthetic face image as HWC uint8 RGB numpy array."""
    import cv2

    path = FIXTURE_IMAGES / "face_512.png"
    img_bgr = cv2.imread(str(path))
    assert img_bgr is not None, (
        f"Fixture image not found: {path}. Run tests/fixtures/generate_fixtures.py first."
    )
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="session")
def equirect_np() -> np.ndarray:
    """360×720 equirectangular image as HWC uint8 RGB numpy array."""
    import cv2

    path = FIXTURE_IMAGES / "equirect_360_720.png"
    img_bgr = cv2.imread(str(path))
    assert img_bgr is not None, (
        f"Fixture image not found: {path}. Run tests/fixtures/generate_fixtures.py first."
    )
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="session")
def equirect_half_np() -> np.ndarray:
    """180×360 single-eye equirectangular image as HWC uint8 RGB numpy array."""
    import cv2

    path = FIXTURE_IMAGES / "equirect_180_360.png"
    img_bgr = cv2.imread(str(path))
    assert img_bgr is not None, (
        f"Fixture image not found: {path}. Run tests/fixtures/generate_fixtures.py first."
    )
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


@pytest.fixture
def blank_rgb_np() -> np.ndarray:
    """256×256 blank uint8 RGB numpy array."""
    return np.zeros((256, 256, 3), dtype=np.uint8)


@pytest.fixture
def small_equirect_np() -> np.ndarray:
    """Small 90×180 equirectangular for fast unit tests (no fixture file needed)."""
    img = np.zeros((90, 180, 3), dtype=np.uint8)
    img[:, :, 0] = np.tile(np.linspace(0, 255, 180, dtype=np.uint8), (90, 1))
    img[:, :, 2] = np.tile(np.linspace(0, 255, 90, dtype=np.uint8)[:, None], (1, 180))
    return img


# ---------------------------------------------------------------------------
# CPU device fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def cpu_device() -> torch.device:
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Mock ModelsProcessor
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_models_processor(cpu_device):
    mp = MagicMock()
    mp.device = cpu_device
    mp.model_lock = threading.Lock()
    # Sensible defaults for commonly called methods
    mp.run_detect.return_value = (np.empty((0, 5), dtype=np.float32), None, None)
    mp.get_face_swapper_model.return_value = MagicMock()
    return mp


# ---------------------------------------------------------------------------
# Mock MainWindow
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_main_window(mock_models_processor):
    mw = MagicMock()
    mw.models_processor = mock_models_processor
    mw.video_processor = MagicMock()
    mw.control = {}
    mw.parameters = {}
    return mw


# ---------------------------------------------------------------------------
# Minimal control dict (safe defaults — all toggle-gated features off)
# ---------------------------------------------------------------------------


@pytest.fixture
def base_control() -> dict:
    return {
        "VR180ModeEnableToggle": False,
        "VR180EyeModeSelection": "Both Eyes",
        "DetectorModelSelection": "RetinaFace",
        "MaxFacesToDetectSlider": 10,
        "DetectorScoreSlider": 50,
        "LandmarkDetectModelSelection": "2dfan4",
        "LandmarkDetectScoreSlider": 50,
        "LandmarkMeanEyesToggle": False,
        "BordermaskEnableToggle": False,
        # Interpolation defaults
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


# ---------------------------------------------------------------------------
# Shared Qt application & test-isolation helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def qapp():
    """Shared offscreen QApplication instance for Qt widget tests."""
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


@pytest.fixture(autouse=True)
def _flush_qt_objects_on_main_thread():
    """Drain Qt events and collect cyclic Qt widgets on the GUI thread after each test.

    Without this, cyclic QListView/QWidget objects with active 0 ms QBasicTimers can
    linger until Python's cyclic GC runs on a background thread (e.g. QThread worker
    or tqdm monitor), where QBasicTimer::stop() refuses to unregister cross-thread
    timers and leaves a dangling pointer in QEventDispatcherWin32::timerDict.
    """
    yield
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.processEvents()
        gc.collect()
        app.processEvents()


class DummySignal:
    """Minimal Qt-like signal double recording emit calls and invoking callbacks."""

    def __init__(self) -> None:
        self._callbacks: list[Any] = []
        self.calls: list[tuple[Any, ...]] = []

    def connect(self, callback: Any) -> None:
        self._callbacks.append(callback)

    def disconnect(self, callback: Any = None) -> None:
        if callback is None:
            self._callbacks.clear()
        elif callback in self._callbacks:
            self._callbacks.remove(callback)

    def emit(self, *args: Any) -> None:
        self.calls.append(args)
        for callback in list(self._callbacks):
            callback(*args)


@contextmanager
def scoped_module_stubs(stubs: dict[str, Any], reload_targets: tuple[str, ...] = ()):
    """Temporarily inject sys.modules stubs and restore modules + parent attrs on exit."""
    tracked = [*stubs.keys(), *reload_targets]
    saved_modules = {name: sys.modules.get(name) for name in tracked}
    saved_attrs: dict[tuple[str, str], tuple[bool, Any]] = {}
    for module_name in tracked:
        parent_name, _, attr_name = module_name.rpartition(".")
        if not parent_name:
            continue
        parent = sys.modules.get(parent_name)
        had_attr = parent is not None and hasattr(parent, attr_name)
        saved_attrs[(parent_name, attr_name)] = (
            had_attr,
            getattr(parent, attr_name) if had_attr else None,
        )

    try:
        for name, mod in stubs.items():
            sys.modules[name] = mod
        for name, mod in stubs.items():
            parent_name, _, attr_name = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and attr_name:
                setattr(parent, attr_name, mod)
        for target in reload_targets:
            sys.modules.pop(target, None)
        yield
    finally:
        for name, original in saved_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
        for (parent_name, attr_name), (had_attr, original_attr) in saved_attrs.items():
            parent = sys.modules.get(parent_name)
            if parent is None:
                continue
            if had_attr:
                setattr(parent, attr_name, original_attr)
            elif hasattr(parent, attr_name):
                delattr(parent, attr_name)
