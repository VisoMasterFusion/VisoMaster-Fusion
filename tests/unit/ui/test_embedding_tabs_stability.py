import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from shiboken6 import isValid

from app.ui import main_ui
from app.ui.widgets.actions import (
    card_actions,
    control_actions,
)
from app.ui.widgets.actions import (
    list_view_actions as lva,
)


@pytest.fixture
def window(monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(lva.common_widget_actions, "refresh_frame", lambda **_: None)
    w = SimpleNamespace(
        embeddingTabs=QtWidgets.QTabWidget(),
        embedding_tab_states=[],
        merged_embeddings={},
        loaded_embedding_filename="",
        target_faces={},
        control={},
        video_processor=None,
    )
    w.embeddingTabs.currentChanged.connect(
        lambda i: lva._on_embedding_tab_changed(w, i)
    )
    w.embeddingTabs.tabBar().tabMoved.connect(
        lambda *_: lva._activate_embedding_tab(w, w.embeddingTabs.currentIndex())
    )
    lva.add_embedding_tab(w, list_widget=QtWidgets.QListWidget(), title="A")
    yield w
    lva.stop_filter_workers(w)
    w.embeddingTabs.deleteLater()
    app.processEvents()


def add_button(w, eid):
    button = QtWidgets.QPushButton(eid)
    button.embedding_id = eid
    button.embedding_name = eid
    button.embedding_store = {"ArcFace": np.array([1.0, 2.0])}
    item = QtWidgets.QListWidgetItem(w.inputEmbeddingsList)
    button.list_item = item
    w.inputEmbeddingsList.setItemWidget(item, button)
    w.merged_embeddings[eid] = button
    return button


def test_switch_drag_close_preserves_assignments(window):
    w = window
    a = add_button(w, "a")
    face = SimpleNamespace(
        assigned_merged_embeddings={"a": a.embedding_store},
        calculate_assigned_input_embedding=MagicMock(),
    )
    w.target_faces = {"face": face}
    lva.add_embedding_tab(w, list_widget=QtWidgets.QListWidget(), title="B")
    add_button(w, "b")
    assert "a" in face.assigned_merged_embeddings
    w.embeddingTabs.tabBar().moveTab(1, 0)
    assert w.inputEmbeddingsList is w.embeddingTabs.currentWidget()
    assert list(w.merged_embeddings) == ["b"]
    assert lva.get_embedding_tabs_state(w)["tabs"][0]["embedding_ids"] == ["b"]
    lva._on_embedding_tab_close(w, 0)
    assert "a" in face.assigned_merged_embeddings
    assert list(w.merged_embeddings) == ["a"]


def test_restore_all_tabs_without_external_files(window):
    w = window
    a = add_button(w, "a")
    add_button(w, "b")
    snapshot = {
        "tabs": [
            {"title": "A", "embedding_ids": ["a"]},
            {"title": "B", "filename": "missing.json", "embedding_ids": ["b"]},
        ],
        "active_index": 1,
    }
    lva.restore_embedding_tabs_state(w, snapshot)
    restored = lva.get_all_merged_embeddings(w)
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert set(restored) == {"a", "b"}
    assert all(isValid(button) for button in restored.values())
    assert w.embedding_tab_states[0]["embeddings"] == {"a": a}
    assert w.embedding_tab_states[1]["embeddings"] == {"b": restored["b"]}
    assert w.merged_embeddings == {"b": restored["b"]}
    assert np.array_equal(restored["b"].embedding_store["ArcFace"], [1, 2])
    assert w.loaded_embedding_filename == "missing.json"


def test_close_assigned_tab_removes_only_deleted_ids(window):
    w = window
    a = add_button(w, "a")
    lva.add_embedding_tab(w, list_widget=QtWidgets.QListWidget(), title="B")
    b = add_button(w, "b")
    face = SimpleNamespace(
        assigned_merged_embeddings={"a": a.embedding_store, "b": b.embedding_store},
        calculate_assigned_input_embedding=MagicMock(),
    )
    w.target_faces = {"face": face}
    lva._on_embedding_tab_close(w, 1)
    assert list(face.assigned_merged_embeddings) == ["a"]


def test_legacy_filename_only_preserves_inline(window):
    w = window
    a = add_button(w, "saved-id")
    lva.restore_embedding_tabs_state(
        w, {"tabs": [{"filename": "missing.json", "title": "Saved"}]}
    )
    assert w.merged_embeddings == {"saved-id": a}


def test_clear_active_only(window):
    w = window
    a = add_button(w, "a")
    lva.add_embedding_tab(w, list_widget=QtWidgets.QListWidget(), title="B")
    b = add_button(w, "b")
    face = SimpleNamespace(
        assigned_merged_embeddings={"a": a.embedding_store, "b": b.embedding_store},
        calculate_assigned_input_embedding=MagicMock(),
    )
    w.target_faces = {"face": face}
    card_actions.clear_merged_embeddings(w)
    assert list(face.assigned_merged_embeddings) == ["a"]
    assert "a" in lva.get_all_merged_embeddings(w)


def test_real_callbacks():
    assert inspect.isfunction(control_actions.change_theme)


def test_faces_panel_cycles(window):
    app = QtWidgets.QApplication.instance()
    w = QtWidgets.QWidget()
    w.gridLayout_2 = QtWidgets.QGridLayout(w)
    w.facesButtonsWidget = QtWidgets.QWidget(w)
    w.controlButtonsLayout = QtWidgets.QVBoxLayout(w.facesButtonsWidget)
    w.targetFacesList = QtWidgets.QListWidget(w)
    for name in (
        "findTargetFacesButton",
        "clearTargetFacesButton",
        "swapfacesButton",
        "editFacesButton",
        "saveImageButton",
    ):
        setattr(w, name, QtWidgets.QPushButton(name, w))
    w.verticalWidget = QtWidgets.QWidget(w)
    w.facesPanelGroupBox = QtWidgets.QGroupBox(w)
    w._configure_faces_panel_button_column = lambda: (
        main_ui.MainWindow._configure_faces_panel_button_column(w)
    )
    w._configure_faces_panel_button_column()
    top = w.controlButtonsLayout.contentsMargins().top()
    holder = QtWidgets.QWidget()
    right = QtWidgets.QVBoxLayout(holder)
    for _ in range(3):
        right.addWidget(w.targetFacesList)
        main_ui.MainWindow._restore_faces_strip_to_panel(w)
        app.processEvents()
        assert w._faces_list_offset_container.layout().indexOf(w.targetFacesList) >= 0
        assert w.controlButtonsLayout.contentsMargins().top() == top


def test_embedding_editor_preserves_kv_map_roundtrip(tmp_path):
    from collections import OrderedDict
    import json
    from unittest.mock import MagicMock, patch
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
    captured: dict = {}

    def on_finished(data, ftype):
        captured["data"] = data
        captured["ftype"] = ftype

    loader.finished.connect(on_finished)
    loader.run()

    assert list(captured["data"].keys()) == ["Alice", "Bob"]
    assert loader.embedding_metadata["Alice"]["kv_map"] == {"layer0": [[1.0, 2.0]]}
    assert loader.embedding_metadata["Alice"]["custom_tag"] == "keep-me"
    assert "Bob" not in loader.embedding_metadata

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


def test_embedding_editor_rename_order_keys_only_and_bounded_undo_redo(qapp):
    from collections import OrderedDict
    from types import SimpleNamespace
    import numpy as np
    from app.ui.widgets.advanced_embedding_editor import EmbeddingGUI

    gui = EmbeddingGUI()
    try:
        gui.embedding_data = OrderedDict([("a", [1.0]), ("b", [2.0])])
        gui.original_embedding_data = OrderedDict([("a", [1.0]), ("b", [2.0])])
        gui.rename_entry("a", "a_renamed")
        assert list(gui.original_embedding_data.keys()) == ["a_renamed", "b"]
    finally:
        gui.close()

    gui_snap = EmbeddingGUI.__new__(EmbeddingGUI)
    arr_a = np.ones((512,), dtype=np.float32)
    gui_snap.embedding_data = OrderedDict([("a", {"Inswapper128ArcFace": arr_a})])
    gui_snap.original_embedding_data = OrderedDict([("a", None)])
    gui_snap.embedding_metadata = {"a": {"tag": 1}}
    gui_snap.undo_stack = []
    gui_snap.redo_stack = []
    gui_snap.populate_entries = lambda: None
    gui_snap.update_button_visibility = lambda _v: None
    gui_snap.sorting_combo = SimpleNamespace(setCurrentText=lambda _t: None)

    snap_data, _snap_meta, snap_orig, _snap_type = gui_snap._snapshot_state()
    assert snap_data["a"]["Inswapper128ArcFace"] is arr_a
    assert list(snap_orig.keys()) == ["a"] and snap_orig["a"] is None

    for _ in range(60):
        gui_snap._save_state_for_undo()
    assert len(gui_snap.undo_stack) == 50

    for _ in range(55):
        gui_snap.undo_stack.append(gui_snap._snapshot_state())
        gui_snap.undo()
    assert len(gui_snap.redo_stack) <= 50
