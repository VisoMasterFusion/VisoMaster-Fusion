"""
Tests for the pure serialization/conversion logic in save_load_actions.py.

Targets:
  - convert_parameters_to_supported_type()  — ParametersDict ↔ dict
  - convert_markers_to_supported_type()     — nested marker type conversion
  - Embedding numpy↔list round-trip         — simulated as used in save/load

All PySide6, widget, and UI imports are stubbed so this runs without Qt.
"""

from __future__ import annotations

import importlib
import sys
import json
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from app.ui import main_ui  # initialize real modules before isolated imports
from app.ui.widgets.actions import list_view_actions as real_list_view_actions

# ---------------------------------------------------------------------------
# Stub every heavy import before the module is loaded
# ---------------------------------------------------------------------------


def _stub(name: str) -> MagicMock:
    m = MagicMock()
    m.__name__ = name
    m.__spec__ = None
    return m


_STUBS = [
    # Qt — not installed in test env
    "PySide6",
    "PySide6.QtWidgets",
    "PySide6.QtCore",
    "PySide6.QtGui",
    # Widget components have heavy Qt deps — stub the leaf, not the parent package
    "app.ui.widgets.widget_components",
    "app.ui.widgets.ui_workers",
    # Stub each leaf action module individually so Python can still resolve
    # the real `app.ui.widgets.actions` package and find sibling submodules.
    "app.ui.widgets.actions.common_actions",
    "app.ui.widgets.actions.card_actions",
    "app.ui.widgets.actions.list_view_actions",
    "app.ui.widgets.actions.video_control_actions",
    "app.ui.widgets.actions.layout_actions",
    "app.ui.widgets.actions.filter_actions",
]


def _load_save_load_actions_module():
    parent_attributes = {}
    for name in _STUBS + ["app.ui.widgets.actions.save_load_actions"]:
        if "." not in name:
            continue
        parent_name, attribute = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            parent_attributes[(parent, attribute)] = getattr(parent, attribute, None)
    original_modules = {stub_name: sys.modules.get(stub_name) for stub_name in _STUBS}
    original_save_load_actions = sys.modules.pop(
        "app.ui.widgets.actions.save_load_actions", None
    )
    try:
        for stub_name in _STUBS:
            sys.modules[stub_name] = _stub(stub_name)

        widget_components_stub = sys.modules["app.ui.widgets.widget_components"]
        list_stub = sys.modules["app.ui.widgets.actions.list_view_actions"]
        list_stub.get_all_merged_embeddings = (
            real_list_view_actions.get_all_merged_embeddings
        )
        list_stub.get_embedding_tabs_state = (
            real_list_view_actions.get_embedding_tabs_state
        )
        setattr(
            widget_components_stub,
            "TargetMediaCardButton",
            type("TargetMediaCardButton", (), {}),
        )

        module = importlib.import_module("app.ui.widgets.actions.save_load_actions")
        # Explicit attributes survive monkeypatch teardown across tests, including
        # pytest versions that inspect an object's dictionary before patching.
        module.QtWidgets.QMessageBox = MagicMock()
        module.QtWidgets.QFileDialog = MagicMock()
    finally:
        for stub_name, original_module in original_modules.items():
            if original_module is None:
                sys.modules.pop(stub_name, None)
            else:
                sys.modules[stub_name] = original_module

        if original_save_load_actions is not None:
            sys.modules["app.ui.widgets.actions.save_load_actions"] = (
                original_save_load_actions
            )
        else:
            sys.modules.pop("app.ui.widgets.actions.save_load_actions", None)

    # These tests validate serialization/window-state behavior, not Qt UI display.
    for (parent, attribute), original in parent_attributes.items():
        if original is None:
            if hasattr(parent, attribute):
                delattr(parent, attribute)
        else:
            setattr(parent, attribute, original)
    module.common_widget_actions.create_and_show_toast_message = MagicMock()
    module.common_widget_actions.create_and_show_messagebox = MagicMock()
    return module


# Provide the real ParametersDict through misc_helpers
from app.helpers.miscellaneous import ParametersDict  # noqa: E402

# Now import the module under test
save_load_actions = _load_save_load_actions_module()
_apply_workspace_window_state = save_load_actions._apply_workspace_window_state
convert_parameters_to_supported_type = (
    save_load_actions.convert_parameters_to_supported_type
)
convert_markers_to_supported_type = save_load_actions.convert_markers_to_supported_type
save_current_workspace = save_load_actions.save_current_workspace


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_params_data() -> dict:
    return {"brightness": 1.0, "contrast": 0.8, "sharpness": 0.5}


@pytest.fixture
def mock_main_window(default_params_data):
    mw = MagicMock()
    mw.default_parameters = ParametersDict(default_params_data, default_params_data)
    return mw


@pytest.fixture
def sample_params_dict(default_params_data) -> ParametersDict:
    return ParametersDict({"brightness": 1.5, "contrast": 0.9}, default_params_data)


@pytest.fixture
def sample_plain_dict() -> dict:
    return {"brightness": 1.5, "contrast": 0.9}


def test_load_save_actions_module_restores_stubbed_sys_modules():
    sentinel = object()
    original_common_actions = sys.modules.get("app.ui.widgets.actions.common_actions")
    sys.modules["app.ui.widgets.actions.common_actions"] = sentinel
    try:
        _load_save_load_actions_module()
        assert sys.modules["app.ui.widgets.actions.common_actions"] is sentinel
    finally:
        if original_common_actions is None:
            sys.modules.pop("app.ui.widgets.actions.common_actions", None)
        else:
            sys.modules["app.ui.widgets.actions.common_actions"] = (
                original_common_actions
            )


# ---------------------------------------------------------------------------
# convert_parameters_to_supported_type — ParametersDict → dict
# ---------------------------------------------------------------------------


def test_convert_parameters_dict_to_dict(mock_main_window, sample_params_dict):
    result = convert_parameters_to_supported_type(
        mock_main_window, sample_params_dict, dict
    )
    assert isinstance(result, dict)
    assert not isinstance(result, ParametersDict)
    assert result["brightness"] == 1.5


def test_convert_parameters_dict_to_dict_returns_underlying_data(
    mock_main_window, sample_params_dict
):
    """Returned dict should contain the values stored in .data, not the defaults."""
    result = convert_parameters_to_supported_type(
        mock_main_window, sample_params_dict, dict
    )
    # Only keys explicitly set in sample_params_dict — not the full defaults
    assert set(result.keys()) == {"brightness", "contrast"}


def test_convert_plain_dict_to_dict_passthrough(mock_main_window, sample_plain_dict):
    """A plain dict passed with convert_type=dict is returned as-is."""
    result = convert_parameters_to_supported_type(
        mock_main_window, sample_plain_dict, dict
    )
    assert isinstance(result, dict)
    assert result is sample_plain_dict  # exact same object


# ---------------------------------------------------------------------------
# convert_parameters_to_supported_type — dict → ParametersDict
# ---------------------------------------------------------------------------


def test_convert_dict_to_parameters_dict(
    mock_main_window, sample_plain_dict, default_params_data
):
    result = convert_parameters_to_supported_type(
        mock_main_window, sample_plain_dict, ParametersDict
    )
    assert isinstance(result, ParametersDict)
    assert result["brightness"] == 1.5


def test_convert_dict_to_parameters_dict_uses_defaults(
    mock_main_window, default_params_data
):
    """Missing keys should fall back to default_parameters."""
    result = convert_parameters_to_supported_type(mock_main_window, {}, ParametersDict)
    assert isinstance(result, ParametersDict)
    assert result["brightness"] == default_params_data["brightness"]


def test_convert_parameters_dict_to_parameters_dict_passthrough(
    mock_main_window, sample_params_dict
):
    """A ParametersDict passed with convert_type=ParametersDict is returned unchanged."""
    result = convert_parameters_to_supported_type(
        mock_main_window, sample_params_dict, ParametersDict
    )
    assert isinstance(result, ParametersDict)
    assert result is sample_params_dict


# ---------------------------------------------------------------------------
# Round-trip: ParametersDict → dict → ParametersDict
# ---------------------------------------------------------------------------


def test_round_trip_parameters_dict(
    mock_main_window, sample_params_dict, default_params_data
):
    as_dict = convert_parameters_to_supported_type(
        mock_main_window, sample_params_dict, dict
    )
    restored = convert_parameters_to_supported_type(
        mock_main_window, as_dict, ParametersDict
    )
    assert isinstance(restored, ParametersDict)
    assert restored["brightness"] == sample_params_dict["brightness"]
    assert restored["contrast"] == sample_params_dict["contrast"]


def test_round_trip_is_json_serializable(mock_main_window, sample_params_dict):
    """The dict form must be JSON-serializable (no custom objects)."""
    as_dict = convert_parameters_to_supported_type(
        mock_main_window, sample_params_dict, dict
    )
    json_str = json.dumps(as_dict)
    recovered = json.loads(json_str)
    assert recovered["brightness"] == sample_params_dict["brightness"]


# ---------------------------------------------------------------------------
# convert_markers_to_supported_type — nested conversion
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_markers(sample_params_dict, default_params_data):
    """Markers dict mimicking the real structure: {frame: {parameters: {face_id: PD}, control: {}}}"""
    return {
        100: {
            "parameters": {
                "face_1": ParametersDict({"brightness": 2.0}, default_params_data),
                "face_2": ParametersDict({"contrast": 0.3}, default_params_data),
            },
            "control": {"VR180ModeEnableToggle": False},
        },
        200: {
            "parameters": {
                "face_1": ParametersDict({"sharpness": 0.7}, default_params_data),
            },
            "control": {},
        },
    }


def test_sanitize_markers_restores_missing_control_dict(mock_main_window):
    from app.ui.widgets.actions.save_load_actions import sanitize_markers_dictionary

    markers = sanitize_markers_dictionary(
        mock_main_window, {1: {"parameters": {}}, 2: {"control": None}}
    )
    assert markers[1]["control"] == markers[2]["control"] == {}


def test_convert_markers_to_dict(mock_main_window, sample_markers):
    result = convert_markers_to_supported_type(mock_main_window, sample_markers, dict)
    for frame_id, marker_data in result.items():
        for face_id, params in marker_data["parameters"].items():
            assert isinstance(params, dict), (
                f"Frame {frame_id}, face {face_id} should be dict"
            )
            assert not isinstance(params, ParametersDict)


def test_convert_markers_to_parameters_dict(mock_main_window, sample_markers):
    # First convert to dict form, then back to ParametersDict
    as_dict_form = convert_markers_to_supported_type(
        mock_main_window, copy.deepcopy(sample_markers), dict
    )
    # Replace ParametersDict values with plain dicts (simulate loaded JSON)
    result = convert_markers_to_supported_type(
        mock_main_window, as_dict_form, ParametersDict
    )
    for frame_id, marker_data in result.items():
        for face_id, params in marker_data["parameters"].items():
            assert isinstance(params, ParametersDict), (
                f"Frame {frame_id}, face {face_id} should be ParametersDict"
            )


def test_convert_markers_mutates_in_place(mock_main_window, sample_markers):
    """convert_markers_to_supported_type converts in-place (no deep copy).
    The caller is responsible for passing a copy if the original must be preserved."""
    original_type = type(sample_markers[100]["parameters"]["face_1"])
    assert original_type is ParametersDict  # precondition
    convert_markers_to_supported_type(mock_main_window, sample_markers, dict)
    # After conversion the nested value is now a plain dict
    assert type(sample_markers[100]["parameters"]["face_1"]) is dict


def test_convert_markers_preserves_control_dict(mock_main_window, sample_markers):
    """The 'control' sub-dict inside each marker must be preserved intact."""
    result = convert_markers_to_supported_type(
        mock_main_window, copy.deepcopy(sample_markers), dict
    )
    assert result[100]["control"]["VR180ModeEnableToggle"] is False


# ---------------------------------------------------------------------------
# Embedding numpy ↔ list round-trip (pattern used in save/load)
# ---------------------------------------------------------------------------


def test_embedding_numpy_to_list_and_back():
    """numpy arrays must survive JSON serialization via .tolist() / np.array()."""
    original = np.random.randn(512).astype(np.float32)
    as_list = original.tolist()

    json_str = json.dumps({"embedding": as_list})
    recovered_list = json.loads(json_str)["embedding"]
    recovered_array = np.array(recovered_list, dtype=np.float32)

    assert np.allclose(original, recovered_array, atol=1e-6)


def test_embedding_store_round_trip():
    """A full embedding_store dict (model→array) survives a JSON round-trip."""
    store = {
        "arcface_w600k_r50": np.random.randn(512).astype(np.float32),
        "arcface_simswap": np.random.randn(512).astype(np.float32),
    }
    serialized = {model: emb.tolist() for model, emb in store.items()}
    json_str = json.dumps(serialized)
    restored = {model: np.array(v) for model, v in json.loads(json_str).items()}

    for model, original_emb in store.items():
        assert np.allclose(original_emb, restored[model], atol=1e-6)


def test_embedding_preserves_shape():
    original = np.random.randn(4, 128).astype(np.float32)
    restored = np.array(json.loads(json.dumps(original.tolist())))
    assert restored.shape == original.shape


def _make_embedding_main_window(tmp_path: Path):
    mw = SimpleNamespace()
    mw.merged_embeddings = {}
    mw.loaded_embedding_filename = ""
    mw.project_root_path = tmp_path
    return mw


def _make_embedding_button(*, name="Embedding 1", kv_map=None):
    return SimpleNamespace(
        embedding_name=name,
        embedding_store={"arcface": np.array([1.0, 2.0], dtype=np.float32)},
        kv_map=kv_map,
    )


def test_save_embeddings_to_file_cancelled_confirmation_skips_writes(
    tmp_path, monkeypatch
):
    target_file = tmp_path / "embeddings.json"
    target_file.write_text("original")
    main_window = _make_embedding_main_window(tmp_path)
    main_window.loaded_embedding_filename = str(target_file)
    main_window.merged_embeddings = {
        "embed_1": _make_embedding_button(kv_map={"cache": "value"})
    }

    save_load_actions.common_widget_actions.create_and_show_toast_message.reset_mock()
    save_load_actions.common_widget_actions.create_and_show_messagebox.reset_mock()

    question_mock = MagicMock(return_value=0)
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=0, question=question_mock),
    )
    get_save_file_name = MagicMock(return_value=(str(tmp_path / "unused.json"), ""))
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QFileDialog",
        SimpleNamespace(getSaveFileName=get_save_file_name),
    )
    torch_save = MagicMock()
    monkeypatch.setattr(save_load_actions.torch, "save", torch_save)

    save_load_actions.save_embeddings_to_file(main_window)

    question_mock.assert_called_once()
    get_save_file_name.assert_not_called()
    torch_save.assert_not_called()
    assert target_file.read_text() == "original"
    assert main_window.loaded_embedding_filename == str(target_file)
    save_load_actions.common_widget_actions.create_and_show_toast_message.assert_not_called()
    save_load_actions.common_widget_actions.create_and_show_messagebox.assert_not_called()


def test_save_embeddings_to_file_confirmed_confirmation_writes_file(
    tmp_path, monkeypatch
):
    target_file = tmp_path / "embeddings.json"
    target_file.write_text("original")
    main_window = _make_embedding_main_window(tmp_path)
    main_window.loaded_embedding_filename = str(target_file)
    main_window.merged_embeddings = {"embed_1": _make_embedding_button()}

    save_load_actions.common_widget_actions.create_and_show_toast_message.reset_mock()
    save_load_actions.common_widget_actions.create_and_show_messagebox.reset_mock()

    question_mock = MagicMock(return_value=1)
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=0, question=question_mock),
    )
    get_save_file_name = MagicMock(return_value=(str(tmp_path / "unused.json"), ""))
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QFileDialog",
        SimpleNamespace(getSaveFileName=get_save_file_name),
    )
    torch_save = MagicMock()
    monkeypatch.setattr(save_load_actions.torch, "save", torch_save)

    save_load_actions.save_embeddings_to_file(main_window)

    question_mock.assert_called_once()
    get_save_file_name.assert_not_called()
    torch_save.assert_not_called()
    written = json.loads(target_file.read_text())
    assert written == [
        {
            "name": "Embedding 1",
            "embedding_store": {"arcface": [1.0, 2.0]},
            "kv_map": None,
        }
    ]
    assert main_window.loaded_embedding_filename == str(target_file)
    save_load_actions.common_widget_actions.create_and_show_toast_message.assert_called_once()
    save_load_actions.common_widget_actions.create_and_show_messagebox.assert_not_called()


def test_save_embeddings_to_file_save_as_skips_confirmation(tmp_path, monkeypatch):
    existing_file = tmp_path / "embeddings.json"
    existing_file.write_text("original")
    save_as_file = tmp_path / "save_as.json"
    main_window = _make_embedding_main_window(tmp_path)
    main_window.loaded_embedding_filename = str(existing_file)
    main_window.merged_embeddings = {"embed_1": _make_embedding_button()}

    save_load_actions.common_widget_actions.create_and_show_toast_message.reset_mock()
    save_load_actions.common_widget_actions.create_and_show_messagebox.reset_mock()

    question_mock = MagicMock(return_value=1)
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=0, question=question_mock),
    )
    get_save_file_name = MagicMock(return_value=(str(save_as_file), ""))
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QFileDialog",
        SimpleNamespace(getSaveFileName=get_save_file_name),
    )
    torch_save = MagicMock()
    monkeypatch.setattr(save_load_actions.torch, "save", torch_save)

    save_load_actions.save_embeddings_to_file(main_window, save_as=True)

    question_mock.assert_not_called()
    get_save_file_name.assert_called_once()
    assert json.loads(save_as_file.read_text()) == [
        {
            "name": "Embedding 1",
            "embedding_store": {"arcface": [1.0, 2.0]},
            "kv_map": None,
        }
    ]
    assert main_window.loaded_embedding_filename == str(save_as_file)
    save_load_actions.common_widget_actions.create_and_show_toast_message.assert_called_once()
    save_load_actions.common_widget_actions.create_and_show_messagebox.assert_not_called()


def test_save_embeddings_to_file_with_no_embeddings_shows_existing_messagebox(
    tmp_path, monkeypatch
):
    main_window = _make_embedding_main_window(tmp_path)

    save_load_actions.common_widget_actions.create_and_show_toast_message.reset_mock()
    save_load_actions.common_widget_actions.create_and_show_messagebox.reset_mock()

    question_mock = MagicMock(return_value=1)
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=0, question=question_mock),
    )
    get_save_file_name = MagicMock(return_value=(str(tmp_path / "unused.json"), ""))
    monkeypatch.setattr(
        save_load_actions.QtWidgets,
        "QFileDialog",
        SimpleNamespace(getSaveFileName=get_save_file_name),
    )

    save_load_actions.save_embeddings_to_file(main_window)

    save_load_actions.common_widget_actions.create_and_show_messagebox.assert_called_once()
    save_load_actions.common_widget_actions.create_and_show_toast_message.assert_not_called()
    question_mock.assert_not_called()
    get_save_file_name.assert_not_called()


class _FakeGeometry:
    def __init__(self, x: int, y: int, width: int, height: int):
        self._x = x
        self._y = y
        self._width = width
        self._height = height

    def x(self):
        return self._x

    def y(self):
        return self._y

    def width(self):
        return self._width

    def height(self):
        return self._height


class _FakeByteArray:
    def __init__(self, value: str):
        self._value = value

    def toBase64(self):
        return self

    def data(self):
        return self._value.encode("utf-8")


class _FakeTabWidget:
    def __init__(self):
        self._tabs = ["Face Swap", "Settings"]

    def currentIndex(self):
        return 0

    def count(self):
        return len(self._tabs)

    def tabText(self, index: int):
        return self._tabs[index]


class _SignalAwareCheckBox:
    def __init__(self, checked: bool = False, callbacks=None):
        self._checked = checked
        self._callbacks = callbacks or []
        self._signals_blocked = False

    def blockSignals(self, blocked: bool):
        previous_state = self._signals_blocked
        self._signals_blocked = blocked
        return previous_state

    def setChecked(self, checked: bool):
        changed = self._checked != checked
        self._checked = checked
        if changed and not self._signals_blocked:
            for callback in self._callbacks:
                callback()

    def isChecked(self):
        return self._checked


class _NoOpSignal:
    def connect(self, *_args, **_kwargs):
        return None


class _NoOpLoaderWorker:
    def __init__(self, *args, **kwargs):
        self.thumbnail_ready = _NoOpSignal()
        self.finished = _NoOpSignal()

    def run(self):
        return None


def _make_workspace_main_window(
    tmp_path: Path,
    *,
    is_theatre_mode: bool,
    is_full_screen: bool,
    is_maximized: bool,
    geometry: _FakeGeometry | None = None,
    normal_geometry: _FakeGeometry | None = None,
    saved_window_state: str = "live-window-state",
    was_custom_fullscreen: bool = False,
    was_maximized: bool = False,
    fullscreen_restore_geometry: _FakeGeometry | None = None,
    theatre_forced_fullscreen: bool = False,
):
    default_params_data = {"brightness": 1.0, "contrast": 0.8}
    geometry = geometry or _FakeGeometry(10, 20, 1280, 720)
    normal_geometry = normal_geometry or _FakeGeometry(100, 200, 900, 600)

    mw = SimpleNamespace()
    mw.default_parameters = ParametersDict(default_params_data, default_params_data)
    mw.is_theatre_mode = is_theatre_mode
    mw.is_full_screen = is_full_screen
    mw._was_custom_fullscreen = was_custom_fullscreen
    mw._theatre_forced_fullscreen = theatre_forced_fullscreen
    mw._was_maximized = was_maximized
    mw._was_normal_geometry = normal_geometry
    mw._fullscreen_restore_was_maximized = False
    mw._fullscreen_restore_geometry = fullscreen_restore_geometry
    mw._saved_window_state = _FakeByteArray(saved_window_state)
    mw.control = {
        "TheatreModeUsesFullscreenToggle": False,
        "ConfirmBeforeStoppingRecordingToggle": True,
    }
    mw.target_videos = {}
    mw.input_faces = {}
    mw.target_faces = {}
    mw.merged_embeddings = {}
    mw.markers = {}
    mw.issue_frames_by_face = {}
    mw.dropped_frames = set()
    mw.job_marker_pairs = []
    mw.last_target_media_folder_path = ""
    mw.last_input_media_folder_path = ""
    mw.loaded_embedding_filename = ""
    mw.current_widget_parameters = ParametersDict({}, default_params_data)
    mw.tabWidget = _FakeTabWidget()
    mw.selected_video_button = False
    mw.panel_visibility_state = {
        "target_media": True,
        "input_faces": True,
        "jobs": True,
        "faces": True,
        "parameters": True,
    }
    mw.targetVideosFilterImagesCheckBox = SimpleNamespace(isChecked=lambda: True)
    mw.targetVideosFilterVideosCheckBox = SimpleNamespace(isChecked=lambda: True)
    mw.targetVideosFilterWebcamsCheckBox = SimpleNamespace(isChecked=lambda: False)
    mw.targetVideosFilterMenuButton = SimpleNamespace(isChecked=lambda: True)
    mw.swapfacesButton = SimpleNamespace(isChecked=lambda: True)
    mw.editFacesButton = SimpleNamespace(isChecked=lambda: False)
    mw.selected_target_face_id = None
    mw.scan_tools_expanded = False
    mw.project_root_path = tmp_path
    mw.geometry = lambda: geometry
    mw.normalGeometry = lambda: normal_geometry
    mw.isMaximized = lambda: is_maximized
    mw.saveState = lambda: _FakeByteArray("live-window-state")
    return mw


def _read_saved_workspace(path: Path) -> dict:
    return json.loads(path.read_text())


def test_save_workspace_includes_inactive_tabs_and_stable_ids(tmp_path, monkeypatch):
    window = _make_workspace_main_window(
        tmp_path, is_theatre_mode=False, is_full_screen=False, is_maximized=False
    )
    a = SimpleNamespace(
        embedding_name="A",
        embedding_store={"ArcFace": np.array([1.0, 2.0])},
        kv_map=None,
    )
    b = SimpleNamespace(
        embedding_name="B",
        embedding_store={"ArcFace": np.array([3.0, 4.0])},
        kv_map={"key": "value"},
    )
    window.merged_embeddings = {"a": a}
    window.embedding_tab_states = [
        {"embeddings": {"a": a}, "filename": "", "list_widget": None},
        {"embeddings": {"b": b}, "filename": "missing.json", "list_widget": None},
    ]
    window.embeddingTabs = SimpleNamespace(
        currentIndex=lambda: 0, count=lambda: 2, tabText=lambda i: ["A", "B"][i]
    )
    monkeypatch.setattr(
        save_load_actions,
        "_save_hashed_kv_payload",
        lambda *a, **kw: "preserved-kv.pth",
    )
    path = tmp_path / "workspace.json"
    save_current_workspace(window, str(path))
    saved = _read_saved_workspace(path)
    assert set(saved["embeddings_data"]) == {"a", "b"}
    assert saved["embeddings_data"]["b"]["embedding_store"]["ArcFace"] == [3.0, 4.0]
    assert saved["embeddings_data"]["b"]["kv_map"] == "preserved-kv.pth"
    assert saved["embedding_tabs_state"]["tabs"][1]["embedding_ids"] == ["b"]


@pytest.mark.parametrize("restore_layout", [False, True])
def test_startup_applies_saved_theme_without_loading_workspace(
    tmp_path, monkeypatch, restore_layout
):
    from PySide6 import QtCore
    from app.ui.widgets.actions import save_load_actions

    dock_state = QtCore.QByteArray(b"saved dock layout")
    saved = {
        "control": {"ThemeSelection": "Light", "AutoLoadWorkspaceToggle": False},
        "window_state_data": {
            "dock_state": dock_state.toBase64().data().decode("ascii"),
            "width": 1200,
            "isMaximized": True,
            "scan_tools_expanded": True,
            "parameter_section_states": {"swapper": False},
        },
    }
    path = tmp_path / "last_workspace.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    theme_widget = MagicMock()
    theme_widget.blockSignals.return_value = False
    window = SimpleNamespace(
        last_workspace_path=path,
        control={"ThemeSelection": "Glass Studio"},
        parameter_widgets={"ThemeSelection": theme_widget},
        schedule_dock_state_restore=MagicMock(),
        scanToolsToggleButton=MagicMock(),
        apply_parameter_section_states=MagicMock(),
    )
    apply_geometry = MagicMock(return_value=False)
    apply_theme = MagicMock()
    load_workspace = MagicMock()
    set_scan_tools = MagicMock()
    monkeypatch.setattr(
        save_load_actions, "_apply_workspace_window_state", apply_geometry
    )
    monkeypatch.setattr(save_load_actions, "load_saved_workspace", load_workspace)
    monkeypatch.setattr(save_load_actions.control_actions, "change_theme", apply_theme)
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "set_scan_tools_expanded",
        set_scan_tools,
    )

    assert (
        save_load_actions.load_last_workspace_appearance(
            window, restore_layout=restore_layout
        )
        is False
    )

    assert window.control["ThemeSelection"] == "Light"
    theme_widget.setCurrentText.assert_called_once_with("Light")
    apply_theme.assert_called_once_with(window, "Light")
    if restore_layout:
        apply_geometry.assert_called_once_with(window, saved["window_state_data"])
        window.schedule_dock_state_restore.assert_called_once_with(
            dock_state,
            expect_maximized=True,
            expect_fullscreen=False,
            expected_width=1200,
        )
        set_scan_tools.assert_called_once_with(window, True)
        window.apply_parameter_section_states.assert_called_once_with(
            {"swapper": False}
        )
    else:
        apply_geometry.assert_not_called()
        window.schedule_dock_state_restore.assert_not_called()
    load_workspace.assert_not_called()


def test_save_workspace_non_theatre_uses_live_window_state(tmp_path):
    save_path = tmp_path / "workspace.json"
    geometry = _FakeGeometry(5, 6, 700, 500)
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=False,
        is_full_screen=True,
        is_maximized=False,
        geometry=geometry,
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is True
    assert saved["isMaximized"] is False
    assert saved["dock_state"] == "live-window-state"
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (5, 6, 700, 500)


def test_save_workspace_non_theatre_fullscreen_uses_restore_geometry(tmp_path):
    save_path = tmp_path / "workspace.json"
    geometry = _FakeGeometry(0, 0, 1920, 1080)
    restore_geometry = _FakeGeometry(50, 60, 800, 500)
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=False,
        is_full_screen=True,
        is_maximized=False,
        geometry=geometry,
        normal_geometry=_FakeGeometry(5, 6, 700, 500),
        fullscreen_restore_geometry=restore_geometry,
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is True
    assert saved["isMaximized"] is False
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (
        50,
        60,
        800,
        500,
    )


def test_save_workspace_theatre_from_fullscreen_uses_live_window_state(tmp_path):
    save_path = tmp_path / "workspace.json"
    base_geometry = _FakeGeometry(100, 200, 900, 600)
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=True,
        is_full_screen=True,
        is_maximized=False,
        geometry=_FakeGeometry(0, 0, 1920, 1080),
        normal_geometry=base_geometry,
        saved_window_state="pre-theatre-layout",
        was_custom_fullscreen=True,
        was_maximized=False,
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is True
    assert saved["isMaximized"] is False
    assert saved["dock_state"] == "pre-theatre-layout"
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (
        100,
        200,
        900,
        600,
    )


def test_save_workspace_theatre_from_maximized_uses_live_window_state(tmp_path):
    save_path = tmp_path / "workspace.json"
    base_geometry = _FakeGeometry(111, 222, 1000, 700)
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=True,
        is_full_screen=False,
        is_maximized=True,
        geometry=_FakeGeometry(0, 0, 1920, 1080),
        normal_geometry=base_geometry,
        saved_window_state="pre-theatre-layout",
        was_custom_fullscreen=False,
        was_maximized=True,
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is False
    assert saved["isMaximized"] is True
    assert saved["dock_state"] == "pre-theatre-layout"
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (
        111,
        222,
        1000,
        700,
    )


def test_save_workspace_theatre_from_normal_uses_live_window_state(tmp_path):
    save_path = tmp_path / "workspace.json"
    base_geometry = _FakeGeometry(123, 234, 1010, 710)
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=True,
        is_full_screen=False,
        is_maximized=False,
        geometry=_FakeGeometry(0, 0, 1920, 1080),
        normal_geometry=base_geometry,
        saved_window_state="pre-theatre-layout",
        was_custom_fullscreen=False,
        was_maximized=False,
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is False
    assert saved["isMaximized"] is False
    assert saved["dock_state"] == "pre-theatre-layout"
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (
        123,
        234,
        1010,
        710,
    )


def test_save_workspace_theatre_forced_fullscreen_uses_pre_theatre_window_state(
    tmp_path,
):
    save_path = tmp_path / "workspace.json"
    base_geometry = _FakeGeometry(444, 555, 1200, 800)
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=True,
        is_full_screen=True,
        is_maximized=False,
        geometry=_FakeGeometry(0, 0, 1920, 1080),
        normal_geometry=base_geometry,
        saved_window_state="pre-theatre-layout",
        was_custom_fullscreen=False,
        was_maximized=False,
        theatre_forced_fullscreen=True,
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)
    assert saved["control"]["TheatreModeUsesFullscreenToggle"] is False
    saved_window = saved["window_state_data"]
    assert saved_window["isFullScreen"] is False
    assert saved_window["isMaximized"] is False
    assert saved_window["dock_state"] == "pre-theatre-layout"
    assert (
        saved_window["x"],
        saved_window["y"],
        saved_window["width"],
        saved_window["height"],
    ) == (444, 555, 1200, 800)


def test_save_workspace_theatre_uses_latest_fullscreen_base_toggle(tmp_path):
    save_path = tmp_path / "workspace.json"
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=True,
        is_full_screen=True,
        is_maximized=False,
        normal_geometry=_FakeGeometry(150, 250, 950, 650),
        saved_window_state="pre-theatre-layout",
        was_custom_fullscreen=True,
        was_maximized=False,
    )

    save_current_workspace(main_window, str(save_path))
    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is True
    assert saved["isMaximized"] is False
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (
        150,
        250,
        950,
        650,
    )

    main_window.is_full_screen = False
    main_window.isMaximized = lambda: False
    main_window._was_custom_fullscreen = False
    main_window._was_maximized = False
    main_window._was_normal_geometry = _FakeGeometry(220, 330, 1110, 720)
    save_current_workspace(main_window, str(save_path))
    saved = _read_saved_workspace(save_path)["window_state_data"]
    assert saved["isFullScreen"] is False
    assert saved["isMaximized"] is False
    assert (saved["x"], saved["y"], saved["width"], saved["height"]) == (
        220,
        330,
        1110,
        720,
    )


def test_save_workspace_persists_theatre_fullscreen_setting_in_control(tmp_path):
    save_path = tmp_path / "workspace.json"
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=False,
        is_full_screen=False,
        is_maximized=False,
    )
    main_window.control["TheatreModeUsesFullscreenToggle"] = True

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)
    assert saved["control"]["TheatreModeUsesFullscreenToggle"] is True


def test_save_workspace_persists_stop_recording_confirmation_setting(tmp_path):
    save_path = tmp_path / "workspace.json"
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=False,
        is_full_screen=False,
        is_maximized=False,
    )
    main_window.control["ConfirmBeforeStoppingRecordingToggle"] = False

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)
    assert saved["control"]["ConfirmBeforeStoppingRecordingToggle"] is False


def test_apply_workspace_window_state_fullscreen_seeds_restore_geometry(monkeypatch):
    restored_rect = _FakeGeometry(140, 150, 910, 610)
    main_window = SimpleNamespace(
        _fullscreen_restore_was_maximized=True,
        _fullscreen_restore_geometry="stale-geometry",
        resize=MagicMock(),
        sizeHint=lambda: "size-hint",
        showFullScreen=MagicMock(),
        showMaximized=MagicMock(),
        setGeometry=MagicMock(),
        menuBar=lambda: SimpleNamespace(show=MagicMock()),
        is_full_screen=False,
        x=lambda: 0,
        y=lambda: 0,
        width=lambda: 1920,
        height=lambda: 1080,
    )

    monkeypatch.setattr(
        save_load_actions,
        "_get_clamped_window_geometry",
        lambda *_args, **_kwargs: restored_rect,
    )

    needs_clamp = _apply_workspace_window_state(
        main_window,
        {
            "isMaximized": False,
            "isFullScreen": True,
            "x": 1,
            "y": 2,
            "width": 3,
            "height": 4,
        },
    )

    assert needs_clamp is False
    main_window.resize.assert_called_once_with("size-hint")
    main_window.showFullScreen.assert_called_once()
    main_window.showMaximized.assert_not_called()
    main_window.setGeometry.assert_not_called()
    assert main_window.is_full_screen is True
    assert main_window._fullscreen_restore_was_maximized is False
    assert main_window._fullscreen_restore_geometry is restored_rect


def test_apply_workspace_window_state_normal_clears_fullscreen_restore_state(
    monkeypatch,
):
    restored_rect = _FakeGeometry(240, 250, 920, 620)
    menu_bar = SimpleNamespace(show=MagicMock())
    main_window = SimpleNamespace(
        _fullscreen_restore_was_maximized=True,
        _fullscreen_restore_geometry="stale-geometry",
        resize=MagicMock(),
        sizeHint=lambda: "size-hint",
        showFullScreen=MagicMock(),
        showMaximized=MagicMock(),
        setGeometry=MagicMock(),
        menuBar=lambda: menu_bar,
        is_full_screen=True,
        x=lambda: 0,
        y=lambda: 0,
        width=lambda: 1920,
        height=lambda: 1080,
    )

    monkeypatch.setattr(
        save_load_actions,
        "_get_clamped_window_geometry",
        lambda *_args, **_kwargs: restored_rect,
    )

    needs_clamp = _apply_workspace_window_state(
        main_window,
        {
            "isMaximized": False,
            "isFullScreen": False,
            "x": 1,
            "y": 2,
            "width": 3,
            "height": 4,
        },
    )

    assert needs_clamp is True
    main_window.setGeometry.assert_called_once_with(restored_rect)
    menu_bar.show.assert_called_once()
    main_window.showFullScreen.assert_not_called()
    assert main_window.is_full_screen is False
    assert main_window._fullscreen_restore_was_maximized is False
    assert main_window._fullscreen_restore_geometry is None


def test_save_workspace_theatre_does_not_serialize_theatre_active_flag(tmp_path):
    save_path = tmp_path / "workspace.json"
    main_window = _make_workspace_main_window(
        tmp_path,
        is_theatre_mode=True,
        is_full_screen=False,
        is_maximized=False,
        saved_window_state="pre-theatre-layout",
    )

    save_current_workspace(main_window, str(save_path))

    saved = _read_saved_workspace(save_path)
    assert "is_theatre_mode" not in saved
    assert "is_theatre_mode" not in saved["window_state_data"]


def test_load_workspace_restores_target_media_filters_without_double_loading_webcams(
    tmp_path, monkeypatch
):
    workspace_path = tmp_path / "workspace.json"
    workspace_path.write_text(
        json.dumps(
            {
                "control": {},
                "target_medias_data": [],
                "input_faces_data": {},
                "embeddings_data": {},
                "target_faces_data": {},
                "markers": {},
                "window_state_data": {
                    "filterImagesCheckBox": True,
                    "filterVideosCheckBox": True,
                    "filterWebcamsCheckBox": True,
                },
            }
        )
    )

    filter_calls = []
    webcam_calls = []

    main_window = SimpleNamespace(
        control={},
        parameters={},
        default_parameters=ParametersDict({}, {}),
        current_widget_parameters=ParametersDict({}, {}),
        target_videos={},
        input_faces={},
        target_faces={},
        merged_embeddings={},
        markers={},
        issue_frames_by_face={},
        dropped_frames=set(),
        job_marker_pairs=[],
        selected_target_face_id=None,
        videoSeekSlider=SimpleNamespace(update=MagicMock()),
        placeholder_update_signal=SimpleNamespace(emit=MagicMock()),
        swapfacesButton=MagicMock(),
        editFacesButton=MagicMock(),
        targetVideosList=MagicMock(),
        inputFacesList=MagicMock(),
        inputEmbeddingsList=MagicMock(),
        targetVideosSortComboBox=SimpleNamespace(currentData=lambda: None),
        targetVideosPathLineEdit=SimpleNamespace(
            setText=MagicMock(), setToolTip=MagicMock()
        ),
        inputFacesPathLineEdit=SimpleNamespace(
            setText=MagicMock(), setToolTip=MagicMock()
        ),
        outputFolderLineEdit=SimpleNamespace(setText=MagicMock()),
        _set_panel_visibility=MagicMock(),
        apply_parameter_section_states=MagicMock(),
        _refresh_panel_visibility_state_from_widgets=MagicMock(),
        restoreState=MagicMock(),
        tabWidget=SimpleNamespace(count=lambda: 0),
        video_loader_worker=None,
        input_faces_loader_worker=None,
    )

    main_window.targetVideosFilterImagesCheckBox = _SignalAwareCheckBox(checked=True)
    main_window.targetVideosFilterVideosCheckBox = _SignalAwareCheckBox(checked=True)
    main_window.targetVideosFilterWebcamsCheckBox = _SignalAwareCheckBox(
        checked=False,
        callbacks=[
            lambda: filter_calls.append("signal-filter"),
            lambda: webcam_calls.append("signal-webcam"),
        ],
    )
    main_window.targetVideosFilterMenuButton = _SignalAwareCheckBox(checked=False)

    # The filter/sort menu toggle drives real Qt layouts; the media-filter
    # behaviour under test is unaffected by it.
    from app.ui.widgets.actions import target_videos_list_actions

    monkeypatch.setattr(
        target_videos_list_actions,
        "toggle_target_video_filters_sorting",
        lambda *_args, **_kwargs: None,
    )

    monkeypatch.setattr(
        save_load_actions,
        "_apply_workspace_window_state",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "block_if_issue_scan_active",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        save_load_actions.list_view_actions,
        "clear_stop_loading_input_media",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.list_view_actions,
        "clear_stop_loading_target_media",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.card_actions,
        "clear_input_faces",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.card_actions,
        "clear_target_faces",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.card_actions,
        "clear_merged_embeddings",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.ui_workers,
        "TargetMediaLoaderWorker",
        _NoOpLoaderWorker,
    )
    monkeypatch.setattr(
        save_load_actions.ui_workers,
        "InputFacesLoaderWorker",
        _NoOpLoaderWorker,
    )
    monkeypatch.setattr(
        save_load_actions.filter_actions,
        "filter_target_videos",
        lambda *_args, **_kwargs: filter_calls.append("final-filter"),
    )
    monkeypatch.setattr(
        save_load_actions.list_view_actions,
        "load_target_webcams",
        lambda *_args, **_kwargs: webcam_calls.append("final-webcam"),
    )
    monkeypatch.setattr(
        save_load_actions.list_view_actions,
        "apply_face_thumbnail_size",
        lambda *_args, **_kwargs: None,
    )
    # The loader now drains the batched thumbnail queue before continuing. The
    # stubbed list_view_actions would report pending work forever, so model a
    # single outstanding batch.
    pending_batches = {"remaining": 1}
    flushed_batches = []

    def flush_target_media_batch(*_args, **_kwargs):
        pending_batches["remaining"] -= 1
        flushed_batches.append("flush")

    monkeypatch.setattr(
        save_load_actions.list_view_actions,
        "_has_pending_target_media_thumbnail_work",
        lambda *_args, **_kwargs: pending_batches["remaining"] > 0,
    )
    monkeypatch.setattr(
        save_load_actions.list_view_actions,
        "_flush_target_media_thumbnail_batch",
        flush_target_media_batch,
    )
    monkeypatch.setattr(
        save_load_actions.common_widget_actions,
        "set_control_widgets_values",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.common_widget_actions,
        "create_control",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.common_widget_actions,
        "set_widgets_values_using_face_id_parameters",
        lambda *_args, **_kwargs: None,
    )
    # Restoring the Edit-Faces button now reaches into the model manager, which
    # is out of scope for this media-filter test.
    monkeypatch.setattr(
        save_load_actions.control_actions,
        "handle_face_editor_button_click",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.layout_actions,
        "fit_image_to_view_onchange",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "remove_all_markers",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "set_issue_frames_by_face",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "set_issue_frames_for_face",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "set_dropped_frames",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        save_load_actions.video_control_actions,
        "update_drop_frame_button_label",
        lambda *_args, **_kwargs: None,
    )

    save_load_actions.load_saved_workspace(main_window, str(workspace_path))

    assert filter_calls == ["final-filter"]
    assert webcam_calls == ["final-webcam"]
    assert flushed_batches == ["flush"]


def test_apply_workspace_window_state_maximized_skips_sizehint_resize_when_already_maximized(
    monkeypatch,
):
    restored_rect = _FakeGeometry(120, 130, 1400, 900)
    monkeypatch.setattr(
        save_load_actions,
        "_get_clamped_window_geometry",
        lambda *_args, **_kwargs: restored_rect,
    )

    # Already maximized: must NOT shrink to sizeHint() before showMaximized().
    already_max_window = SimpleNamespace(
        _fullscreen_restore_was_maximized=False,
        _fullscreen_restore_geometry=None,
        isMaximized=lambda: True,
        isFullScreen=lambda: False,
        resize=MagicMock(),
        sizeHint=lambda: "size-hint",
        showMaximized=MagicMock(),
        showFullScreen=MagicMock(),
        showNormal=MagicMock(),
        setGeometry=MagicMock(),
        menuBar=lambda: SimpleNamespace(show=MagicMock()),
        is_full_screen=False,
        x=lambda: 0,
        y=lambda: 0,
        width=lambda: 2560,
        height=lambda: 1369,
    )
    needs_clamp = _apply_workspace_window_state(
        already_max_window,
        {"isMaximized": True, "isFullScreen": False},
    )
    assert needs_clamp is False
    already_max_window.resize.assert_not_called()
    already_max_window.showMaximized.assert_called_once()

    # Transitioning from maximized -> normal must call showNormal() before setGeometry().
    call_order = []
    max_to_normal_window = SimpleNamespace(
        _fullscreen_restore_was_maximized=False,
        _fullscreen_restore_geometry=None,
        isMaximized=lambda: True,
        isFullScreen=lambda: False,
        resize=MagicMock(),
        sizeHint=lambda: "size-hint",
        showMaximized=MagicMock(),
        showFullScreen=MagicMock(),
        showNormal=MagicMock(side_effect=lambda: call_order.append("showNormal")),
        setGeometry=MagicMock(
            side_effect=lambda rect: call_order.append(("setGeometry", rect))
        ),
        menuBar=lambda: SimpleNamespace(show=MagicMock()),
        is_full_screen=False,
        x=lambda: 0,
        y=lambda: 0,
        width=lambda: 2560,
        height=lambda: 1369,
    )
    needs_clamp_normal = _apply_workspace_window_state(
        max_to_normal_window,
        {
            "isMaximized": False,
            "isFullScreen": False,
            "x": 120,
            "y": 130,
            "width": 1400,
            "height": 900,
        },
    )
    assert needs_clamp_normal is True
    assert call_order == ["showNormal", ("setGeometry", restored_rect)]


def _create_isolated_main_window(monkeypatch, tmp_path):
    """Instantiate a real MainWindow with processor stubs and isolated workspace path."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class _DummySignal:
        def connect(self, *_args, **_kwargs):
            pass

    class _StubModelsProcessor:
        def __init__(self, _mw):
            self.show_build_dialog = _DummySignal()
            self.hide_build_dialog = _DummySignal()
            self.provider_name = "CPU"
            self.device = "cpu"
            self.dfm_models = {}
            self.current_landmark_model_name = None

        def get_gpu_memory(self):
            return 0, 0

        def __getattr__(self, _name):
            return MagicMock()

    class _StubFunctionWorker:
        def __init__(self, _mp):
            self.face_restorers = MagicMock()

        def __getattr__(self, _name):
            return MagicMock()

    class _StubVideoProcessor:
        def __init__(self, _mw):
            self.processing = False
            self.recording = False
            self.media_path = None
            self.file_type = None
            self.media_capture = None
            self.current_frame_number = 0
            self.max_frame_number = 0
            self.frame_display_signal = _DummySignal()
            self.webcam_frame_display_signal = _DummySignal()
            self.single_frame_display_signal = _DummySignal()
            self.play_timer = QtCore.QTimer()
            self.fps = 30.0
            self.num_threads = 1

        def stop_processing(self, *_args, **_kwargs):
            return False

        def stop_capturing(self):
            pass

        def process_current_frame(self):
            pass

        def stop_live_sound(self):
            pass

        def set_number_of_threads(self, n):
            self.num_threads = n

        def __getattr__(self, _name):
            return MagicMock()

    monkeypatch.setattr(main_ui, "ModelsProcessor", _StubModelsProcessor)
    monkeypatch.setattr(main_ui, "FunctionWorker", _StubFunctionWorker)
    monkeypatch.setattr(main_ui, "VideoProcessor", _StubVideoProcessor)
    monkeypatch.setattr(main_ui.MainWindow, "load_last_workspace", lambda self: None)

    window = main_ui.MainWindow(gpu_id=0)
    window.quit_without_saving = True
    window.last_workspace_path = tmp_path / "last_workspace.json"
    return app, window


def test_dock_layout_persists_across_save_and_reload_normal_window(
    monkeypatch, tmp_path
):
    from PySide6 import QtCore
    from app.ui.widgets.actions import save_load_actions as real_save_load_actions

    app, w1 = _create_isolated_main_window(monkeypatch, tmp_path)
    w2 = None
    try:
        ws_path = tmp_path / "workspace_roundtrip.json"
        w1.resize(2560, 1369)
        w1.show()
        for _ in range(5):
            app.processEvents()
        w1.resizeDocks(
            [w1.input_Target_DockWidget, w1.controlOptionsDockWidget],
            [350, 531],
            QtCore.Qt.Orientation.Horizontal,
        )
        for _ in range(5):
            app.processEvents()
        assert w1.input_Target_DockWidget.width() == 350
        assert w1.controlOptionsDockWidget.width() == 531

        monkeypatch.setattr(w1, "isMaximized", lambda: False)
        monkeypatch.setattr(w1, "isFullScreen", lambda: False)
        real_save_load_actions.save_current_workspace(w1, str(ws_path))

        _, w2 = _create_isolated_main_window(monkeypatch, tmp_path)
        fake_screen = SimpleNamespace(
            availableGeometry=lambda: QtCore.QRect(0, 0, 2560, 1400),
            geometry=lambda: QtCore.QRect(0, 0, 2560, 1440),
        )
        monkeypatch.setattr(w2, "screen", lambda: fake_screen)
        monkeypatch.setattr(
            real_save_load_actions,
            "_get_clamped_window_geometry",
            lambda _mw, x, y, w, h: QtCore.QRect(int(x), int(y), int(w), int(h)),
        )
        monkeypatch.setattr(
            real_save_load_actions,
            "_clamp_window_frame_to_available_geometry",
            lambda _mw: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "load_target_webcams",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.common_widget_actions,
            "refresh_frame",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.QtWidgets.QMessageBox,
            "critical",
            MagicMock(side_effect=AssertionError("Unexpected QMessageBox.critical")),
        )

        # Load workspace before w2.show(), matching startup order.
        real_save_load_actions.load_saved_workspace(w2, str(ws_path))
        w2.show()
        for _ in range(10):
            app.processEvents()

        assert w2._pending_dock_state is None
        assert w2.input_Target_DockWidget.width() == 350
        assert w2.controlOptionsDockWidget.width() == 531
    finally:
        for win in (w1, w2):
            if win is not None:
                win.quit_without_saving = True
                win.hide()
                win.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------------------
# KV map purging, malformed workspace guards, presets & provider load order
# ---------------------------------------------------------------------------


def test_purge_unused_kv_maps_protects_completed_jobs_and_kv_map_list(
    tmp_path, monkeypatch
):
    from PySide6 import QtWidgets
    from app.ui.widgets.actions import save_load_actions as real_save_load_actions

    kv_dir = tmp_path / "model_assets" / "reference_kv_data"
    kv_dir.mkdir(parents=True)
    completed_dir = tmp_path / "jobs" / "completed"
    completed_dir.mkdir(parents=True)

    protected_pt = kv_dir / "protected_job.pt"
    protected_pt.write_bytes(b"keep-me")
    orphan_pt = kv_dir / "orphan.pt"
    orphan_pt.write_bytes(b"delete-me")

    missing_ws = str(tmp_path / "gone_workspace.json")
    (kv_dir / "kv_registry.json").write_text(
        json.dumps({"protected_job.pt": [missing_ws], "orphan.pt": [missing_ws]}),
        encoding="utf-8",
    )
    (completed_dir / "job1.json").write_text(
        json.dumps(
            {
                "embeddings_data": {
                    "e1": {
                        "kv_map_list": [
                            "model_assets/reference_kv_data/protected_job.pt"
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *_a, **_k: QtWidgets.QMessageBox.Yes),
    )
    monkeypatch.setattr(
        real_save_load_actions.common_widget_actions,
        "create_and_show_toast_message",
        lambda *_a, **_k: None,
    )

    mw = SimpleNamespace(project_root_path=tmp_path)
    real_save_load_actions.purge_unused_kv_maps(mw)

    assert protected_pt.exists()
    assert not orphan_pt.exists()


def test_workspace_load_handles_malformed_json_and_non_dict_root(tmp_path, monkeypatch):
    from app.ui.widgets.actions import (
        save_load_actions as real_save_load_actions,
        video_control_actions,
    )

    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *_a, **_k: False
    )
    mw = SimpleNamespace(control={}, parameter_widgets={})
    change_theme = MagicMock()
    monkeypatch.setattr(
        real_save_load_actions.control_actions, "change_theme", change_theme
    )

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid", encoding="utf-8")
    mw.last_workspace_path = bad_json
    assert real_save_load_actions.load_last_workspace_appearance(mw) is False
    real_save_load_actions.load_saved_workspace(mw, str(bad_json))

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    mw.last_workspace_path = list_json
    assert real_save_load_actions.load_last_workspace_appearance(mw) is False
    real_save_load_actions.load_saved_workspace(mw, str(list_json))

    bad_ctl = tmp_path / "bad_ctl.json"
    bad_ctl.write_text(json.dumps({"control": "not_a_dict"}), encoding="utf-8")
    mw.last_workspace_path = bad_ctl
    assert real_save_load_actions.load_last_workspace_appearance(mw) is False
    real_save_load_actions.load_saved_workspace(mw, str(bad_ctl))

    assert mw.control["ThemeSelection"] == "Glass Studio"
    change_theme.assert_called_with(mw, "Glass Studio")
    assert not hasattr(real_save_load_actions, "save_current_job")


def test_preset_sanitization_and_apply_syncs_feeder_and_excludes_output_folder(
    tmp_path, monkeypatch
):
    import threading
    from app.ui.widgets.actions import (
        common_actions,
        preset_actions,
        video_control_actions,
    )

    sanitized = preset_actions._sanitize_preset_name("../../evil:name*")
    assert ".." not in sanitized
    assert "/" not in sanitized
    assert ":" not in sanitized
    assert "*" not in sanitized

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    (presets_dir / "p1.json").write_text(json.dumps({"Sharpness": 2}), encoding="utf-8")
    (presets_dir / "p1_ctl.json").write_text(
        json.dumps({"OutputMediaFolder": "/evil/out", "ThreadsSlider": 4}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        common_actions,
        "set_widgets_values_using_face_id_parameters",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        common_actions, "set_control_widgets_values", lambda *_a, **_k: None
    )
    monkeypatch.setattr(common_actions, "refresh_frame", lambda *_a, **_k: None)
    monkeypatch.setattr(
        common_actions, "create_and_show_toast_message", lambda *_a, **_k: None
    )

    vp = SimpleNamespace(
        ui_state_is_dirty=False,
        state_lock=threading.Lock(),
        feeder_control={"OutputMediaFolder": "/safe/out"},
        feeder_parameters={},
    )
    mw = SimpleNamespace(
        project_root_path=tmp_path,
        presetsList=MagicMock(
            currentItem=MagicMock(return_value=SimpleNamespace(text=lambda: "p1"))
        ),
        selected_target_face_id="f1",
        parameters={"f1": ParametersDict({"Sharpness": 1}, {"Sharpness": 1})},
        default_parameters=ParametersDict({"Sharpness": 1}, {"Sharpness": 1}),
        control={"OutputMediaFolder": "/safe/out", "ThreadsSlider": 1},
        controlPresetButton=MagicMock(isChecked=MagicMock(return_value=True)),
        video_processor=vp,
    )
    preset_actions.apply_selected_preset(mw)
    assert mw.control["OutputMediaFolder"] == "/safe/out"
    assert mw.control["ThreadsSlider"] == 4
    assert vp.ui_state_is_dirty is True
    assert vp.feeder_control["ThreadsSlider"] == 4
    assert "f1" in vp.feeder_parameters


def test_workspace_load_applies_execution_provider_before_loading_faces(
    monkeypatch, tmp_path
):
    from app.ui.widgets.actions import (
        control_actions,
        save_load_actions as real_save_load_actions,
    )

    app, win = _create_isolated_main_window(monkeypatch, tmp_path)
    try:
        face_img = tmp_path / "face.png"
        face_img.write_bytes(b"fake")
        ws_path = tmp_path / "provider_order_ws.json"
        ws_path.write_text(
            json.dumps(
                {
                    "control": {"ProvidersPrioritySelection": "CUDA"},
                    "input_faces_data": {
                        "if1": {"media_path": str(face_img)},
                    },
                    "target_medias_data": [],
                }
            ),
            encoding="utf-8",
        )
        win.models_processor.provider_name = "TensorRT"

        events: list[str] = []

        def _spy_change_provider(_mw, provider):
            events.append(f"provider:{provider}")
            win.models_processor.provider_name = provider

        class _SpyFacesWorker(_NoOpLoaderWorker):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                events.append("faces_worker")

        monkeypatch.setattr(
            control_actions, "change_execution_provider", _spy_change_provider
        )
        monkeypatch.setattr(
            real_save_load_actions.ui_workers,
            "InputFacesLoaderWorker",
            _SpyFacesWorker,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "load_target_webcams",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.common_widget_actions,
            "refresh_frame",
            lambda *_a, **_k: None,
        )

        real_save_load_actions.load_saved_workspace(win, str(ws_path))

        assert "provider:CUDA" in events
        assert "faces_worker" in events
        assert events.index("provider:CUDA") < events.index("faces_worker")
    finally:
        win.quit_without_saving = True
        win.hide()
        win.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------------------
# P1 Coverage: KV registry lifecycle & preset_actions save/rename/delete
# ---------------------------------------------------------------------------


def test_kv_registry_load_update_and_unregister_lifecycle(tmp_path):
    from app.ui.widgets.actions import save_load_actions as real_save_load_actions

    kv_dir = tmp_path / "model_assets" / "reference_kv_data"
    kv_dir.mkdir(parents=True)
    reg_path = kv_dir / "kv_registry.json"

    # Missing & corrupted registry safely return {}
    assert real_save_load_actions._load_registry(reg_path) == {}
    reg_path.write_text("{corrupt", encoding="utf-8")
    assert real_save_load_actions._load_registry(reg_path) == {}

    mw = SimpleNamespace(project_root_path=tmp_path)
    ws_a = str((tmp_path / "ws_a.json").resolve())
    ws_b = str((tmp_path / "ws_b.json").resolve())

    real_save_load_actions._update_registry(mw, "kv_1.pt", [ws_a, ws_b])
    real_save_load_actions._update_registry(mw, "kv_1.pt", ws_a)  # duplicate ignored
    loaded = real_save_load_actions._load_registry(reg_path)
    assert loaded["kv_1.pt"] == [ws_a, ws_b]

    assert real_save_load_actions.unregister_parent_from_kv_registry(mw, ws_a) is True
    assert real_save_load_actions._load_registry(reg_path)["kv_1.pt"] == [ws_b]
    assert real_save_load_actions.unregister_parent_from_kv_registry(mw, ws_a) is False


def test_preset_actions_save_rename_and_delete_lifecycle(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from app.ui.widgets.actions import common_actions, preset_actions

    class _FakeList:
        def __init__(self):
            self._items: list[str] = []

        def selectedItems(self):
            return []

        def count(self):
            return len(self._items)

        def item(self, idx):
            return SimpleNamespace(text=lambda s=self._items[idx]: s)

        def clear(self):
            self._items.clear()

        def addItem(self, text):
            self._items.append(text)

    presets_list = _FakeList()
    mw = SimpleNamespace(
        project_root_path=tmp_path,
        presetsList=presets_list,
        selected_target_face_id=None,
        current_widget_parameters=ParametersDict(
            {"Sharpness": 5, "InputFolder": "C:/in"}, {"Sharpness": 5}
        ),
        control={"ThreadsSlider": 6, "OutputMediaFolder": "C:/private"},
        controlPresetButton=SimpleNamespace(isChecked=lambda: True),
    )

    monkeypatch.setattr(
        common_actions, "create_and_show_toast_message", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getText",
        staticmethod(lambda *_a, **_k: ("my_preset", True)),
    )
    preset_actions.save_current_as_preset(mw)

    presets_dir = tmp_path / "presets"
    assert (presets_dir / "my_preset.json").exists()
    assert (presets_dir / "my_preset_ctl.json").exists()
    saved_params = json.loads(
        (presets_dir / "my_preset.json").read_text(encoding="utf-8")
    )
    assert "InputFolder" not in saved_params
    assert saved_params["Sharpness"] == 5
    saved_ctl = json.loads(
        (presets_dir / "my_preset_ctl.json").read_text(encoding="utf-8")
    )
    assert "OutputMediaFolder" not in saved_ctl
    assert saved_ctl["ThreadsSlider"] == 6
    assert "my_preset" in presets_list._items

    # Rename preset + _ctl.json companion
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getText",
        staticmethod(lambda *_a, **_k: ("renamed_preset", True)),
    )
    preset_actions.rename_preset(mw, SimpleNamespace(text=lambda: "my_preset"))
    assert not (presets_dir / "my_preset.json").exists()
    assert (presets_dir / "renamed_preset.json").exists()
    assert (presets_dir / "renamed_preset_ctl.json").exists()

    # Delete preset sends both files to trash
    trashed: list[str] = []
    monkeypatch.setattr(preset_actions, "send2trash", lambda p: trashed.append(p))
    preset_actions.delete_preset(mw, SimpleNamespace(text=lambda: "renamed_preset"))
    assert str(presets_dir / "renamed_preset.json") in trashed
    assert str(presets_dir / "renamed_preset_ctl.json") in trashed


def test_kv_alignment_tagging_invalidates_legacy_input_face_and_warns_legacy_embedding(
    tmp_path, monkeypatch, capsys
):
    """Saved v2 K/V .pt files carry kv_alignment='ffhq_512_v2'; loading an untagged
    legacy input-face .pt with a source photo on disk discards the stale kv_map,
    while an untagged legacy embedding .pt still loads with a [WARN] log."""
    import os
    import torch
    from app.processors.face_denoiser import KV_ALIGNMENT_KEY, KV_ALIGNMENT_VERSION
    from app.ui.widgets.actions import save_load_actions as real_save_load_actions

    app, win = _create_isolated_main_window(monkeypatch, tmp_path)
    try:
        win.project_root_path = tmp_path
        kv_dir = tmp_path / "model_assets" / "reference_kv_data"
        kv_dir.mkdir(parents=True, exist_ok=True)

        # Legacy untagged input-face .pt + existing source image on disk
        face_img = tmp_path / "legacy_face.png"
        face_img.write_bytes(b"fake")
        legacy_input_pt = kv_dir / "legacy_in.pt"
        torch.save({"kv_map": {"l0": {"k": torch.ones(1, 2)}}}, legacy_input_pt)

        # Tagged v2 input-face .pt
        v2_img = tmp_path / "v2_face.png"
        v2_img.write_bytes(b"fake")
        v2_input_pt = kv_dir / "v2_in.pt"
        torch.save(
            {
                "kv_map": {"l0": {"k": torch.full((1, 2), 3.0)}},
                KV_ALIGNMENT_KEY: KV_ALIGNMENT_VERSION,
            },
            v2_input_pt,
        )

        # Legacy untagged embedding .pt
        legacy_emb_pt = kv_dir / "legacy_emb.pt"
        torch.save(
            {"kv_map_list": [{"l0": {"k": torch.full((1, 2), 2.0)}}]}, legacy_emb_pt
        )

        ws_path = tmp_path / "kv_align_ws.json"
        ws_path.write_text(
            json.dumps(
                {
                    "control": {},
                    "input_faces_data": {
                        "if_legacy": {
                            "media_path": str(face_img),
                            "kv_map": str(legacy_input_pt),
                        },
                        "if_v2": {
                            "media_path": str(v2_img),
                            "kv_map": str(v2_input_pt),
                        },
                    },
                    "embeddings_data": {
                        "e_legacy": {
                            "embedding_name": "OldEmb",
                            "embedding_store": {"Inswapper128ArcFace": [1.0, 0.0]},
                            "kv_map": str(legacy_emb_pt),
                        }
                    },
                    "target_medias_data": [],
                }
            ),
            encoding="utf-8",
        )

        legacy_btn = SimpleNamespace(
            face_id="if_legacy",
            media_path=str(face_img),
            cropped_face=None,
            kv_map=None,
            kv_alignment=None,
        )
        v2_btn = SimpleNamespace(
            face_id="if_v2",
            media_path=str(v2_img),
            cropped_face=None,
            kv_map=None,
            kv_alignment=None,
        )

        class _PopulateFacesWorker(_NoOpLoaderWorker):
            def run(self):
                win.input_faces["if_legacy"] = legacy_btn
                win.input_faces["if_v2"] = v2_btn

        def _fake_add_embed(mw_arg, name, store, embedding_id=None):
            mw_arg.merged_embeddings[embedding_id] = SimpleNamespace(
                embedding_name=name,
                embedding_store=store,
                kv_map=None,
                kv_map_list=None,
                kv_alignment=None,
            )

        monkeypatch.setattr(
            real_save_load_actions.ui_workers,
            "InputFacesLoaderWorker",
            _PopulateFacesWorker,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "create_and_add_embed_button_to_list",
            _fake_add_embed,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "restore_embedding_tabs_state",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "load_target_webcams",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.common_widget_actions,
            "refresh_frame",
            lambda *_a, **_k: None,
        )

        real_save_load_actions.load_saved_workspace(win, str(ws_path))
        captured = capsys.readouterr().out

        # Legacy input face with photo on disk is invalidated so it auto-re-extracts
        assert legacy_btn.kv_map is None
        assert legacy_btn.kv_alignment is None
        # V2 input face is restored intact with version tag
        assert v2_btn.kv_map is not None
        assert v2_btn.kv_alignment == KV_ALIGNMENT_VERSION
        # Legacy embedding keeps backward compatibility and logs [WARN]
        emb_btn = win.merged_embeddings["e_legacy"]
        assert emb_btn.kv_map_list is not None
        assert emb_btn.kv_alignment is None
        assert "[WARN] Loaded legacy K/V map for embedding 'OldEmb'" in captured

        # Saving workspace stamps kv_alignment into the saved .pt payload
        win.control["DenoiserUNetEnableBeforeRestorersToggle"] = True
        saved_ws = tmp_path / "saved_v2_ws.json"
        real_save_load_actions.save_current_workspace(win, str(saved_ws))
        saved_data = json.loads(saved_ws.read_text(encoding="utf-8"))
        saved_v2_pt = saved_data["input_faces_data"]["if_v2"]["kv_map"]
        assert saved_v2_pt and os.path.exists(saved_v2_pt)
        reloaded_payload = torch.load(
            saved_v2_pt, map_location="cpu", weights_only=True
        )
        assert reloaded_payload.get(KV_ALIGNMENT_KEY) == KV_ALIGNMENT_VERSION
    finally:
        win.input_faces_loader_worker = None
        win.close()
        app.processEvents()


def test_workspace_kv_deduplicates_torch_load_and_save_and_skips_empty_sentinel(
    tmp_path, monkeypatch
):
    """load_saved_workspace calls torch.load once per unique .pt path (sharing CPU dicts),
    and save_current_workspace calls _save_hashed_kv_payload once per shared object while
    registering all parent paths and skipping empty {} sentinel maps."""
    import torch
    from app.processors.face_denoiser import KV_ALIGNMENT_KEY, KV_ALIGNMENT_VERSION
    from app.ui.widgets.actions import save_load_actions as real_save_load_actions

    app, win = _create_isolated_main_window(monkeypatch, tmp_path)
    try:
        win.project_root_path = tmp_path
        kv_dir = tmp_path / "model_assets" / "reference_kv_data"
        kv_dir.mkdir(parents=True, exist_ok=True)

        img_a = tmp_path / "photo_a.png"
        img_b = tmp_path / "photo_b.png"
        img_empty = tmp_path / "photo_empty.png"
        img_a.write_bytes(b"img-a")
        img_b.write_bytes(b"img-b")
        img_empty.write_bytes(b"img-empty")

        shared_input_pt = kv_dir / "shared_in.pt"
        torch.save(
            {
                "kv_map": {"l0": {"k": torch.full((1, 2), 5.0)}},
                KV_ALIGNMENT_KEY: KV_ALIGNMENT_VERSION,
            },
            shared_input_pt,
        )
        shared_emb_pt = kv_dir / "shared_emb.pt"
        torch.save(
            {
                "kv_map_list": [{"l0": {"k": torch.full((1, 2), 7.0)}}],
                KV_ALIGNMENT_KEY: KV_ALIGNMENT_VERSION,
            },
            shared_emb_pt,
        )

        ws_path = tmp_path / "dedup_ws.json"
        ws_path.write_text(
            json.dumps(
                {
                    "control": {},
                    "input_faces_data": {
                        "if_1": {
                            "media_path": str(img_a),
                            "kv_map": str(shared_input_pt),
                        },
                        "if_2": {
                            "media_path": str(img_b),
                            "kv_map": str(shared_input_pt),
                        },
                        "if_empty": {
                            "media_path": str(img_empty),
                            "kv_map": None,
                        },
                    },
                    "embeddings_data": {
                        "e_1": {
                            "embedding_name": "Emb1",
                            "embedding_store": {"Inswapper128ArcFace": [1.0, 0.0]},
                            "kv_map": str(shared_emb_pt),
                        },
                        "e_2": {
                            "embedding_name": "Emb2",
                            "embedding_store": {"Inswapper128ArcFace": [0.0, 1.0]},
                            "kv_map": str(shared_emb_pt),
                        },
                    },
                    "target_medias_data": [],
                }
            ),
            encoding="utf-8",
        )

        btn_1 = SimpleNamespace(
            face_id="if_1",
            media_path=str(img_a),
            cropped_face=None,
            kv_map=None,
            kv_alignment=None,
        )
        btn_2 = SimpleNamespace(
            face_id="if_2",
            media_path=str(img_b),
            cropped_face=None,
            kv_map=None,
            kv_alignment=None,
        )
        btn_empty = SimpleNamespace(
            face_id="if_empty",
            media_path=str(img_empty),
            cropped_face=None,
            kv_map={},
            kv_alignment=KV_ALIGNMENT_VERSION,
        )

        class _PopulateFacesWorker(_NoOpLoaderWorker):
            def run(self):
                win.input_faces["if_1"] = btn_1
                win.input_faces["if_2"] = btn_2
                win.input_faces["if_empty"] = btn_empty

        def _fake_add_embed(mw_arg, name, store, embedding_id=None):
            mw_arg.merged_embeddings[embedding_id] = SimpleNamespace(
                embedding_name=name,
                embedding_store=store,
                kv_map=None,
                kv_map_list=None,
                kv_alignment=None,
            )

        monkeypatch.setattr(
            real_save_load_actions.ui_workers,
            "InputFacesLoaderWorker",
            _PopulateFacesWorker,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "create_and_add_embed_button_to_list",
            _fake_add_embed,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "restore_embedding_tabs_state",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "load_target_webcams",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.common_widget_actions,
            "refresh_frame",
            lambda *_a, **_k: None,
        )

        orig_torch_load = torch.load
        load_calls: list[str] = []

        def _spy_torch_load(path, *a, **kw):
            load_calls.append(str(path))
            return orig_torch_load(path, *a, **kw)

        monkeypatch.setattr(real_save_load_actions.torch, "load", _spy_torch_load)

        real_save_load_actions.load_saved_workspace(win, str(ws_path))

        # 2 input cards + 2 embeddings sharing 2 unique .pt files => only 2 torch.load calls!
        assert len(load_calls) == 2
        assert btn_1.kv_map is btn_2.kv_map
        assert (
            win.merged_embeddings["e_1"].kv_map_list
            is win.merged_embeddings["e_2"].kv_map_list
        )

        # Now save workspace and verify _save_hashed_kv_payload runs once per shared object
        win.control["DenoiserUNetEnableBeforeRestorersToggle"] = True
        orig_save_hashed = real_save_load_actions._save_hashed_kv_payload
        save_calls: list[dict] = []

        def _spy_save_hashed(*a, **kw):
            save_calls.append(a[1])
            return orig_save_hashed(*a, **kw)

        monkeypatch.setattr(
            real_save_load_actions, "_save_hashed_kv_payload", _spy_save_hashed
        )
        saved_ws = tmp_path / "saved_dedup_ws.json"
        real_save_load_actions.save_current_workspace(win, str(saved_ws))

        # 1 for shared input kv_map + 1 for shared embedding kv_map_list; empty {} skipped
        assert len(save_calls) == 2
        saved_data = json.loads(saved_ws.read_text(encoding="utf-8"))
        assert (
            saved_data["input_faces_data"]["if_1"]["kv_map"]
            == saved_data["input_faces_data"]["if_2"]["kv_map"]
        )
        assert saved_data["input_faces_data"]["if_empty"]["kv_map"] is None
        assert (
            saved_data["embeddings_data"]["e_1"]["kv_map"]
            == saved_data["embeddings_data"]["e_2"]["kv_map"]
        )

        # Verify both img_a and img_b were registered in kv_registry.json
        registry = json.loads(
            (kv_dir / "kv_registry.json").read_text(encoding="utf-8")
        )
        in_kv_name = Path(saved_data["input_faces_data"]["if_1"]["kv_map"]).name
        registered = set(registry.get(in_kv_name, []))
        assert str(img_a.resolve()) in registered
        assert str(img_b.resolve()) in registered
    finally:
        win.input_faces_loader_worker = None
        win.close()
        app.processEvents()


def test_load_workspace_dedups_relative_and_absolute_kv_paths_and_save_embeddings_dedups(
    tmp_path, monkeypatch
):
    """load_saved_workspace deduplicates mixed relative/absolute .pt paths via abspath,
    and save_embeddings_to_file deduplicates shared KV objects while skipping {} / []."""
    import os
    import torch
    from app.processors.face_denoiser import KV_ALIGNMENT_KEY, KV_ALIGNMENT_VERSION
    from app.ui.widgets.actions import save_load_actions as real_save_load_actions

    app, win = _create_isolated_main_window(monkeypatch, tmp_path)
    try:
        win.project_root_path = tmp_path
        kv_dir = tmp_path / "model_assets" / "reference_kv_data"
        kv_dir.mkdir(parents=True, exist_ok=True)
        shared_pt = kv_dir / "shared_rel.pt"
        torch.save(
            {
                "kv_map": {"l0": {"k": torch.full((1, 2), 9.0)}},
                KV_ALIGNMENT_KEY: KV_ALIGNMENT_VERSION,
            },
            shared_pt,
        )
        img_a = tmp_path / "a.png"
        img_b = tmp_path / "b.png"
        img_a.write_bytes(b"a")
        img_b.write_bytes(b"b")

        monkeypatch.chdir(tmp_path)
        rel_pt = os.path.relpath(shared_pt, tmp_path)
        abs_pt = str(shared_pt.resolve())
        assert rel_pt != abs_pt

        ws_path = tmp_path / "rel_abs_ws.json"
        ws_path.write_text(
            json.dumps(
                {
                    "control": {},
                    "input_faces_data": {
                        "if_1": {"media_path": str(img_a), "kv_map": rel_pt},
                        "if_2": {"media_path": str(img_b), "kv_map": abs_pt},
                    },
                    "embeddings_data": {},
                    "target_medias_data": [],
                }
            ),
            encoding="utf-8",
        )

        btn_1 = SimpleNamespace(
            face_id="if_1",
            media_path=str(img_a),
            cropped_face=None,
            kv_map=None,
            kv_alignment=None,
        )
        btn_2 = SimpleNamespace(
            face_id="if_2",
            media_path=str(img_b),
            cropped_face=None,
            kv_map=None,
            kv_alignment=None,
        )

        class _PopulateFacesWorker(_NoOpLoaderWorker):
            def run(self):
                win.input_faces["if_1"] = btn_1
                win.input_faces["if_2"] = btn_2

        monkeypatch.setattr(
            real_save_load_actions.ui_workers,
            "InputFacesLoaderWorker",
            _PopulateFacesWorker,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "restore_embedding_tabs_state",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.list_view_actions,
            "load_target_webcams",
            lambda *_a, **_k: None,
        )
        monkeypatch.setattr(
            real_save_load_actions.common_widget_actions,
            "refresh_frame",
            lambda *_a, **_k: None,
        )

        orig_torch_load = torch.load
        load_calls: list[str] = []

        def _spy_torch_load(path, *a, **kw):
            load_calls.append(str(path))
            return orig_torch_load(path, *a, **kw)

        monkeypatch.setattr(real_save_load_actions.torch, "load", _spy_torch_load)
        real_save_load_actions.load_saved_workspace(win, str(ws_path))

        assert len(load_calls) == 1
        assert btn_1.kv_map is btn_2.kv_map

        # Test save_embeddings_to_file dedup + empty sentinel skip
        shared_list = [{"l0": {"k": torch.full((1, 2), 4.0)}}]
        win.merged_embeddings = {
            "e1": SimpleNamespace(
                embedding_name="E1",
                embedding_store={"Inswapper128ArcFace": np.array([1.0, 0.0], dtype=np.float32)},
                kv_map_list=shared_list,
                kv_map=None,
                kv_alignment=KV_ALIGNMENT_VERSION,
            ),
            "e2": SimpleNamespace(
                embedding_name="E2",
                embedding_store={"Inswapper128ArcFace": np.array([0.0, 1.0], dtype=np.float32)},
                kv_map_list=shared_list,
                kv_map=None,
                kv_alignment=KV_ALIGNMENT_VERSION,
            ),
            "e_empty": SimpleNamespace(
                embedding_name="EEmpty",
                embedding_store={"Inswapper128ArcFace": np.array([0.5, 0.5], dtype=np.float32)},
                kv_map_list=[],
                kv_map={},
                kv_alignment=KV_ALIGNMENT_VERSION,
            ),
        }
        out_emb = tmp_path / "saved_embeddings.json"
        win.loaded_embedding_filename = None
        monkeypatch.setattr(
            real_save_load_actions.QtWidgets.QFileDialog,
            "getSaveFileName",
            lambda *_a, **_kw: (str(out_emb), "JSON (*.json)"),
        )
        monkeypatch.setattr(
            real_save_load_actions.common_widget_actions,
            "create_and_show_toast_message",
            lambda *_a, **_kw: None,
        )

        orig_save = real_save_load_actions._save_hashed_kv_payload
        save_calls: list[dict] = []

        def _spy_save(*a, **kw):
            save_calls.append(a[1])
            return orig_save(*a, **kw)

        monkeypatch.setattr(real_save_load_actions, "_save_hashed_kv_payload", _spy_save)
        real_save_load_actions.save_embeddings_to_file(win, save_as=True)

        assert len(save_calls) == 1
        saved_embs = json.loads(out_emb.read_text(encoding="utf-8"))
        by_name = {e["name"]: e for e in saved_embs}
        assert by_name["E1"]["kv_map"] is not None
        assert by_name["E1"]["kv_map"] == by_name["E2"]["kv_map"]
        assert by_name["EEmpty"]["kv_map"] is None
    finally:
        win.input_faces_loader_worker = None
        win.close()
        app.processEvents()
