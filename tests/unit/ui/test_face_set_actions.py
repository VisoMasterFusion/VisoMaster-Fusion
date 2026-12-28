"""Face Sets in a real (offscreen) main window; only model inference is replaced."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import shiboken6
import torch
from PySide6 import QtCore, QtGui, QtTest, QtWidgets
from shiboken6 import isValid

from app.helpers import face_sets, miscellaneous as misc_helpers
from app.ui import main_ui
from app.ui.widgets import face_set_widgets, ui_workers, widget_components
from app.ui.widgets.actions import (
    card_actions,
    face_set_actions,
    input_faces_list_actions,
    job_manager_actions,
    save_load_actions,
)
from app.ui.widgets.actions import list_view_actions as lva


class _Signal:
    def connect(self, *_args, **_kwargs):
        pass


class _ModelsProcessor:
    def __init__(self, _main_window):
        self.show_build_dialog = _Signal()
        self.hide_build_dialog = _Signal()
        self.provider_name = "CPU"
        self.device = "cpu"
        self.dfm_models = {}
        self.current_landmark_model_name = None

    def get_gpu_memory(self):
        return 0, 0

    def __getattr__(self, _name):
        return MagicMock()


class _FunctionWorker:
    def __init__(self, _models_processor):
        self.face_restorers = MagicMock()

    def __getattr__(self, _name):
        return MagicMock()


class _VideoProcessor:
    def __init__(self, _main_window):
        self.processing = self.recording = False
        self.media_path = self.file_type = self.media_capture = None
        self.current_frame_number = self.max_frame_number = 0
        self.frame_display_signal = _Signal()
        self.webcam_frame_display_signal = _Signal()
        self.single_frame_display_signal = _Signal()
        self.play_timer = QtCore.QTimer()
        self.fps = 30.0
        self.num_threads = 1

    def stop_processing(self, *_args, **_kwargs):
        return False

    def __getattr__(self, _name):
        return MagicMock()


class _InputFacesLoader(ui_workers.InputFacesLoaderWorker):
    """The real worker thread, with a face embedding made from the photo itself."""

    def load_faces(self, folder_name=False, files_list=None):
        for number, path in enumerate(files_list or []):
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is None or not image.any():  # A black photo contains no face
                continue
            crop = np.ascontiguousarray(image[:112, :112])
            pixmap = QtGui.QImage(
                crop.data, 112, 112, 336, QtGui.QImage.Format.Format_BGR888
            ).copy()
            seed = int(crop.astype(np.int64).sum())
            embedding = np.random.default_rng(seed).normal(size=512).astype(np.float32)
            store = {"Inswapper128ArcFace": embedding, "kps_5": np.ones((5, 2))}
            face_id = (
                self.face_ids[number]
                if self.face_ids
                else f"face-{Path(path).stem}-{time.time_ns()}"
            )
            self.thumbnail_ready.emit(path, crop, store, pixmap, face_id)


@pytest.fixture
def messages(monkeypatch):
    """Messages shown to the user, instead of blocking dialogs."""
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        face_set_actions.common_widget_actions,
        "create_and_show_messagebox",
        lambda _mw, title, text, _parent=None: shown.append((title, text)),
    )
    monkeypatch.setattr(
        face_set_actions.common_widget_actions,
        "create_and_show_toast_message",
        lambda _mw, title, text, **_kwargs: shown.append((title, text)),
    )
    return shown


@pytest.fixture
def make_window(monkeypatch, tmp_path, messages):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(main_ui, "ModelsProcessor", _ModelsProcessor)
    monkeypatch.setattr(main_ui, "FunctionWorker", _FunctionWorker)
    monkeypatch.setattr(main_ui, "VideoProcessor", _VideoProcessor)
    monkeypatch.setattr(main_ui.MainWindow, "load_last_workspace", lambda self: None)
    monkeypatch.setattr(ui_workers, "InputFacesLoaderWorker", _InputFacesLoader)
    # Restyling the windows left by the other tests would take a minute.
    monkeypatch.setattr(QtWidgets.QApplication, "setStyleSheet", lambda *_args: None)
    windows = []
    created = 0.0

    def make():
        nonlocal created
        window = main_ui.MainWindow(gpu_id=0)
        created = time.monotonic()
        window.quit_without_saving = True
        window.project_root_path = tmp_path
        window.last_workspace_path = tmp_path / "last_workspace.json"
        windows.append(window)
        return window

    yield make
    for window in windows:
        window.close()
    # Each window left alive slows down the next ones, and the end of the program. One of
    # its timers runs 0.5 s after its creation and needs it.
    while windows and time.monotonic() < created + 0.6:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    for window in windows:
        shiboken6.delete(window)


@pytest.fixture
def window(make_window):
    return make_window()


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timeout"
        QtWidgets.QApplication.processEvents()
        time.sleep(0.002)


def is_idle(window) -> bool:
    worker = getattr(window, "input_faces_loader_worker", None)
    return (
        not any(t._main_window is window for t in face_set_actions._running_tasks)
        and not (worker is not None and worker.isRunning())
        and not lva._has_pending_input_face_thumbnail_work(window)
    )


def settle(window):
    """Wait until background work and the events it posts are finished."""
    for _ in range(3):
        wait_until(lambda: is_idle(window))
        for _ in range(5):
            QtWidgets.QApplication.processEvents()
            time.sleep(0.005)


def make_photos(folder: Path, count: int, first_seed=0) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in range(count):
        noise = np.random.default_rng(first_seed + number).integers(
            0, 255, (128, 128, 3), np.uint8
        )
        path = folder / f"p{first_seed + number}.png"
        assert cv2.imwrite(str(path), noise)
        paths.append(str(path))
    return paths


def save_set(window, name, photos, method="Mean"):
    face_set, _ = face_sets.create_face_set(
        face_set_actions.get_store(window),
        name,
        method,
        photos,
    )
    return face_set


def add_target(window, face_id):
    crop = np.zeros((112, 112, 3), np.uint8)
    lva.add_media_thumbnail_to_target_faces_list(
        window,
        crop,
        {"Inswapper128ArcFace": np.ones(512, np.float32)},
        QtGui.QImage(112, 112, QtGui.QImage.Format.Format_BGR888),
        face_id,
    )
    return window.target_faces[face_id]


def load_photos(window, paths):
    lva._start_input_faces_worker(window, files_list=list(paths))
    settle(window)


def cards_from(window, folder):
    """Input faces loaded from ``folder``."""
    paths = sorted(str(path) for path in folder.iterdir())
    load_photos(window, paths)
    return cards_of(window, paths)


def cards_of(window, paths):
    by_path = {face_sets.path_key(c.media_path): c for c in window.input_faces.values()}
    return [by_path[face_sets.path_key(path)] for path in paths]


def click_photos(window, monkeypatch, paths):
    """Pick photos by hand: a click, then Ctrl+clicks."""
    with monkeypatch.context() as patch:
        for number, card in enumerate(cards_of(window, paths)):
            modifier = (
                QtCore.Qt.KeyboardModifier.ControlModifier
                if number
                else QtCore.Qt.KeyboardModifier.NoModifier
            )
            patch.setattr(
                widget_components.QtWidgets.QApplication,
                "keyboardModifiers",
                staticmethod(lambda modifier=modifier: modifier),
            )
            card.click()


def click_set(window, face_set):
    panel = window.faceSetPanel
    panel.refresh()
    settle(window)
    item = next(
        item
        for item in panel._items()
        if item.data(face_set_widgets._FOLDER_ROLE) == str(face_set.path)
    )
    panel.list_widget.itemClicked.emit(item)
    settle(window)


def selected_sets(window) -> list[str]:
    items = window.faceSetPanel.list_widget.selectedItems()
    return [item.text().split("\n")[0] for item in items]


def assert_same_embedding(first, second):
    assert first.keys() == second.keys() and first
    for model in first:
        assert np.array_equal(first[model], second[model]), model


# ---------------------------------------------------------------------------
# Same result as a selection by hand
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["Mean", "Median"])
def test_set_gives_exactly_the_embedding_of_the_same_photos_by_hand(
    window, monkeypatch, tmp_path, method
):
    photos = make_photos(tmp_path / "photos", 4)
    load_photos(window, photos)
    by_hand, by_set = add_target(window, "a"), add_target(window, "b")
    window.control["EmbMergeMethodSelection"] = method
    by_hand.click()
    click_photos(window, monkeypatch, photos)
    assert len(by_hand.assigned_input_faces) == 4

    face_set = save_set(window, "Set", photos, method)
    # The global method must not matter for the set.
    window.control["EmbMergeMethodSelection"] = "Median" if method == "Mean" else "Mean"
    by_set.click()
    click_set(window, face_set)

    assert_same_embedding(
        by_set.assigned_input_embedding, by_hand.assigned_input_embedding
    )
    assert not set(by_set.assigned_input_faces) & set(by_hand.assigned_input_faces)


def test_denoiser_maps_are_extracted_as_for_the_same_photos(
    window, monkeypatch, tmp_path
):
    photos = make_photos(tmp_path / "photos", 2)

    def kv_map(path):
        seed = int(cv2.imread(path).astype(np.int64).sum())
        generator = torch.Generator().manual_seed(seed)
        return {
            "layer": {
                "k": torch.rand(1, 1024, 8, generator=generator),
                "v": torch.rand(1, 1024, 8, generator=generator),
            }
        }

    extracted = []

    def extract(path, unload_after=True):
        extracted.append(path)
        return kv_map(path)

    window.function_worker = SimpleNamespace(
        denoiser_kv_extraction_lock=torch.multiprocessing.Lock(),
        get_kv_map_for_face=extract,
        unload_denoiser_kv_extractor=lambda: None,
    )
    monkeypatch.setattr(
        widget_components,
        "prepare_input_face_pil_512_ffhq",
        lambda card, _mw=None: card.media_path,
    )
    window.control["DenoiserUNetEnableBeforeRestorersToggle"] = True

    load_photos(window, photos)
    by_hand, by_set = add_target(window, "a"), add_target(window, "b")
    by_hand.click()
    click_photos(window, monkeypatch, photos)
    wait_until(lambda: by_hand.assigned_kv_map)
    assert sorted(extracted) == sorted(photos)
    extracted.clear()

    face_set = save_set(window, "Set", photos)
    by_set.click()
    click_set(window, face_set)
    wait_until(lambda: by_set.assigned_kv_map)

    # Identical photos already cached in window.input_faces are reused without re-running KVExtractor
    assert extracted == []
    names = {path.name for path in face_set.path.iterdir()}
    assert names == {"faceset.json", *face_set.files}  # K/V maps are never stored
    for name in ("k", "v"):
        assert torch.equal(
            by_set.assigned_kv_map["layer"][name],
            by_hand.assigned_kv_map["layer"][name],
        )

    # A Face Set with brand-new photos (no matching cached donor card) still extracts normally
    fresh_photos = make_photos(tmp_path / "fresh_photos", 2, first_seed=50)
    fresh_set = save_set(window, "FreshSet", fresh_photos)
    by_fresh = add_target(window, "c")
    by_fresh.click()
    click_set(window, fresh_set)
    wait_until(lambda: by_fresh.assigned_kv_map)
    assert sorted(extracted) == sorted(fresh_set.photo_paths)


def test_clicking_face_set_with_cached_donors_does_zero_gui_thread_disk_io(
    window, monkeypatch, tmp_path
):
    """Clicking a Face Set with cached donors must never run SHA-256 or KV reuse on the
    Qt GUI thread — neither when Denoiser is OFF nor when Denoiser is ON."""
    photos = make_photos(tmp_path / "photos", 2)

    def kv_map(path):
        seed = int(cv2.imread(path).astype(np.int64).sum())
        generator = torch.Generator().manual_seed(seed)
        return {
            "layer": {
                "k": torch.rand(1, 1024, 8, generator=generator),
                "v": torch.rand(1, 1024, 8, generator=generator),
            }
        }

    extracted = []

    def extract(path, unload_after=True):
        extracted.append(path)
        return kv_map(path)

    window.function_worker = SimpleNamespace(
        denoiser_kv_extraction_lock=torch.multiprocessing.Lock(),
        get_kv_map_for_face=extract,
        unload_denoiser_kv_extractor=lambda: None,
    )
    monkeypatch.setattr(
        widget_components,
        "prepare_input_face_pil_512_ffhq",
        lambda card, _mw=None: card.media_path,
    )
    window.control["DenoiserUNetEnableBeforeRestorersToggle"] = True

    load_photos(window, photos)
    by_hand = add_target(window, "a")
    by_hand.click()
    click_photos(window, monkeypatch, photos)
    wait_until(lambda: by_hand.assigned_kv_map)
    extracted.clear()

    face_set_off = save_set(window, "SetOff", photos)
    face_set_on = save_set(window, "SetOn", photos)

    reuse_threads: list[int] = []
    sha_threads: list[int] = []
    main_tid = threading.main_thread().ident
    orig_reuse = widget_components.reuse_cached_kv_for_input_faces
    orig_sha = face_sets.file_sha256

    def spy_reuse(*args, **kwargs):
        tid = threading.get_ident()
        reuse_threads.append(tid)
        assert tid != main_tid, "reuse_cached_kv_for_input_faces ran on GUI thread"
        return orig_reuse(*args, **kwargs)

    def spy_sha(*args, **kwargs):
        tid = threading.get_ident()
        sha_threads.append(tid)
        assert tid != main_tid, "file_sha256 ran on GUI thread"
        return orig_sha(*args, **kwargs)

    monkeypatch.setattr(widget_components, "reuse_cached_kv_for_input_faces", spy_reuse)
    monkeypatch.setattr(face_sets, "file_sha256", spy_sha)

    # 1. Denoiser OFF: clicking a Face Set must do ZERO reuse/SHA-256 work anywhere
    window.control["DenoiserUNetEnableBeforeRestorersToggle"] = False
    target_off = add_target(window, "off")
    target_off.click()
    click_set(window, face_set_off)
    assert reuse_threads == []
    assert sha_threads == []

    # 2. Denoiser ON: reuse runs strictly off the GUI thread and avoids KVExtractor
    window.control["DenoiserUNetEnableBeforeRestorersToggle"] = True
    target_on = add_target(window, "on")
    target_on.click()
    click_set(window, face_set_on)
    wait_until(lambda: target_on.assigned_kv_map)
    assert extracted == []
    assert len(reuse_threads) >= 1 and all(tid != main_tid for tid in reuse_threads)
    assert len(sha_threads) >= 1 and all(tid != main_tid for tid in sha_threads)
    for name in ("k", "v"):
        assert torch.equal(
            target_on.assigned_kv_map["layer"][name],
            by_hand.assigned_kv_map["layer"][name],
        )


# ---------------------------------------------------------------------------
# Merge method
# ---------------------------------------------------------------------------
def test_each_face_keeps_its_own_merge_method(window, monkeypatch, tmp_path):
    photos = make_photos(tmp_path / "photos", 4)
    load_photos(window, photos)
    with_set, by_hand = add_target(window, "a"), add_target(window, "b")
    by_hand.click()
    click_photos(window, monkeypatch, photos)
    mean = by_hand.assigned_input_embedding
    with_set.click()
    click_set(window, save_set(window, "Set", photos, "Median"))
    median = with_set.assigned_input_embedding
    assert not np.array_equal(
        mean["Inswapper128ArcFace"], median["Inswapper128ArcFace"]
    )
    assert by_hand.assigned_input_embedding is mean

    # The global setting still drives the other faces, and only them.
    window.control["EmbMergeMethodSelection"] = "Median"
    for target in (with_set, by_hand):
        target.calculate_assigned_input_embedding()
    assert_same_embedding(with_set.assigned_input_embedding, median)
    assert_same_embedding(by_hand.assigned_input_embedding, median)
    window.control["EmbMergeMethodSelection"] = "Mean"
    for target in (with_set, by_hand):
        target.calculate_assigned_input_embedding()
    assert_same_embedding(with_set.assigned_input_embedding, median)
    assert_same_embedding(by_hand.assigned_input_embedding, mean)


def test_changing_the_selection_leaves_the_set(window, monkeypatch, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 3), "Median")
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    assert selected_sets(window) == ["Set"]

    click_photos(window, monkeypatch, face_set.photo_paths[:2])
    assert face_sets.active_face_set(window, target) is None
    assert selected_sets(window) == []


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def test_switching_releasing_and_loading_again(window, tmp_path):
    first = save_set(window, "First", make_photos(tmp_path / "photos", 2))
    second = save_set(window, "Second", make_photos(tmp_path / "photos", 3, 10))
    target = add_target(window, "a")
    target.click()

    click_set(window, first)
    before = target.assigned_input_embedding
    click_set(window, second)
    assert face_sets.active_face_set(window, target).name == "Second"
    assert len(target.assigned_input_faces) == 3
    assert sum(card.isChecked() for card in window.input_faces.values()) == 3
    click_set(window, first)
    assert_same_embedding(target.assigned_input_embedding, before)
    assert len(window.input_faces) == 5  # Nothing loaded twice

    click_set(window, first)
    assert not target.assigned_input_faces and not target.assigned_input_embedding
    assert not any(card.isChecked() for card in window.input_faces.values())
    assert selected_sets(window) == []


def test_highlight_follows_the_target_face(window, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    first, second = add_target(window, "a"), add_target(window, "b")
    first.click()
    click_set(window, face_set)
    second.click()
    assert selected_sets(window) == []
    first.click()
    assert selected_sets(window) == ["Set"]


@pytest.mark.parametrize("how", ["clear", "remove"])
def test_highlight_goes_with_the_last_target_face(window, tmp_path, how):
    target = add_target(window, "a")
    target.click()
    click_set(window, save_set(window, "Set", make_photos(tmp_path / "photos", 2)))
    assert selected_sets(window) == ["Set"]
    if how == "clear":
        card_actions.clear_target_faces(window)
    else:
        target.remove_target_face_from_list()
    assert not window.target_faces and selected_sets(window) == []


def test_highlight_is_not_lost_by_a_click_beside_the_sets(window, tmp_path):
    add_target(window, "a").click()
    panel = window.faceSetPanel
    window.embeddingTabs.setCurrentWidget(panel)
    window.show()
    click_set(window, save_set(window, "Set", make_photos(tmp_path / "photos", 2)))
    items = panel.list_widget
    panel.resize(500, 300)
    items.resize(480, 250)
    beside = QtCore.QPoint(items.viewport().width() - 3, items.viewport().height() - 3)
    assert items.itemAt(beside) is None
    items.clearSelection()  # What such a click does on some platforms
    QtTest.QTest.mouseClick(
        items.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=beside
    )
    assert selected_sets(window) == ["Set"]
    assert items.focusPolicy() == QtCore.Qt.FocusPolicy.NoFocus


def test_last_of_two_quick_clicks_wins(window, tmp_path):
    first = save_set(window, "First", make_photos(tmp_path / "photos", 2))
    second = save_set(window, "Second", make_photos(tmp_path / "photos", 2, 10))
    target = add_target(window, "a")
    target.click()
    face_set_actions.toggle_face_set(window, first.path)
    face_set_actions.toggle_face_set(window, second.path)
    settle(window)
    assert face_sets.active_face_set(window, target).name == "Second"


def test_choice_made_during_a_load_is_kept(window, monkeypatch, tmp_path):
    photos = make_photos(tmp_path / "photos", 2)
    load_photos(window, photos)
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2, 10))
    target = add_target(window, "a")
    target.click()
    face_set_actions.toggle_face_set(window, face_set.path)
    click_photos(window, monkeypatch, photos[:1])
    settle(window)
    assert [window.input_faces[i].media_path for i in target.assigned_input_faces] == (
        photos[:1]
    )


def test_embedding_chosen_during_a_load_is_kept(window, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    target = add_target(window, "a")
    lva.create_and_add_embed_button_to_list(
        window, "embedding", {"Inswapper128ArcFace": np.ones(512)}, "e"
    )
    target.click()
    face_set_actions.toggle_face_set(window, face_set.path)
    window.merged_embeddings["e"].click()
    settle(window)
    assert list(target.assigned_merged_embeddings) == ["e"]
    assert not target.assigned_input_faces


@pytest.mark.parametrize(
    "clear", [card_actions.clear_input_faces, lva.clear_all_input_faces]
)
def test_clearing_the_input_faces_forgets_the_sets(window, tmp_path, clear):
    window.control["SkipClearConfirmationToggle"] = True
    load_photos(window, make_photos(tmp_path / "photos", 1))
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2, 10))
    target = add_target(window, "a")
    target.click()
    face_set_actions.toggle_face_set(window, face_set.path)
    clear(window)  # While the set is being read
    settle(window)
    assert not window.input_faces and not target.assigned_input_faces

    click_set(window, face_set)
    assert window.loaded_face_sets and selected_sets(window) == ["Set"]
    clear(window)
    assert window.loaded_face_sets == {} and selected_sets(window) == []


def test_load_without_a_target_face_prepares_the_selection(window, messages, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    click_set(window, face_set)
    assert sum(card.isChecked() for card in window.input_faces.values()) == 2
    assert messages[-1][0] == "Face Set Loaded"


def test_set_replaces_an_assigned_embedding(window, tmp_path):
    target = add_target(window, "a")
    lva.create_and_add_embed_button_to_list(
        window, "embedding", {"Inswapper128ArcFace": np.ones(512)}, "e"
    )
    target.click()
    window.merged_embeddings["e"].click()
    assert target.assigned_merged_embeddings
    click_set(window, save_set(window, "Set", make_photos(tmp_path / "photos", 2)))
    assert not target.assigned_merged_embeddings
    assert not window.merged_embeddings["e"].isChecked()
    assert "e" in window.merged_embeddings


def test_missing_and_unusable_photos_are_reported(window, messages, tmp_path):
    photos = make_photos(tmp_path / "photos", 3)
    face_set = save_set(window, "Set", photos)
    (face_set.path / "photo_002.png").unlink()
    cv2.imwrite(str(face_set.path / "photo_003.png"), np.zeros((128, 128, 3)))
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    assert len(target.assigned_input_faces) == 1
    assert face_sets.active_face_set(window, target).name == "Set"
    title, text = messages[-1]
    assert title == "Face Set Incomplete"
    assert "photo_002.png" in text and "photo_003.png" in text


@pytest.mark.parametrize("damage", ["no photo", "no face", "manifest", "folder"])
def test_unusable_set_changes_nothing(window, messages, tmp_path, damage):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 1))
    photo = face_set.path / "photo_001.png"
    if damage == "no photo":
        photo.unlink()
    elif damage == "no face":
        photo.write_bytes(b"not an image")
    elif damage == "manifest":
        (face_set.path / "faceset.json").write_text("{broken")
    else:
        face_set = face_sets.FaceSet(tmp_path / "gone", "Gone", "Mean", ())
    target = add_target(window, "a")
    target.click()
    face_set_actions.toggle_face_set(window, face_set.path)
    settle(window)
    assert not target.assigned_input_faces
    assert messages[-1][0] == "Face Set Not Loaded"


# ---------------------------------------------------------------------------
# Saving, editing, deleting
# ---------------------------------------------------------------------------
@pytest.fixture
def answer(monkeypatch):
    """Fill the Face Set dialog instead of showing it."""

    def install(fill):
        def run(dialog):
            fill(dialog)
            dialog._save()
            return dialog.result()

        monkeypatch.setattr(face_set_widgets.FaceSetDialog, "exec", run)

    return install


def test_save_selected_faces_with_the_dialog(
    window, monkeypatch, messages, answer, tmp_path
):
    photos = make_photos(tmp_path / "photos", 3)
    load_photos(window, photos)
    add_target(window, "a").click()
    click_photos(window, monkeypatch, [photos[2], photos[0], photos[1]])

    def fill(dialog):
        assert dialog.merge_method == "Mean"
        dialog.name_edit.setText("  Élise   été ")
        dialog.method_selection.setCurrentText("Median")
        dialog.photo_list.setCurrentRow(1)
        dialog._remove_current()

    answer(fill)
    face_set_actions.save_selected_faces(window)
    settle(window)
    (saved,) = face_sets.list_face_sets(tmp_path / "face_sets")
    assert (saved.name, saved.merge_method) == ("Élise été", "Median")
    assert [Path(p).read_bytes() for p in saved.photo_paths] == [
        Path(photos[2]).read_bytes(),
        Path(photos[1]).read_bytes(),
    ]
    assert messages[-1][0] == "Face Set Saved"
    assert not window.merged_embeddings
    assert [i.text().split("\n")[0] for i in window.faceSetPanel._items()] == [
        "Élise été"
    ]


@pytest.fixture
def shown(window, monkeypatch):
    """Embedding on screen each time the picture is refreshed."""
    pictures = []

    def refresh(main_window, *_args, **_kwargs):
        target = main_window.target_faces.get("a")
        if target is not None and target.assigned_input_embedding:
            pictures.append(target.assigned_input_embedding["Inswapper128ArcFace"])

    monkeypatch.setattr(
        face_set_actions.common_widget_actions, "refresh_frame", refresh
    )
    return pictures


def merged(cards, method):
    return misc_helpers.merge_embeddings(
        [card.embedding_store["Inswapper128ArcFace"] for card in cards],
        merge_type=method,
    )


@pytest.mark.parametrize("save", [False, True])
def test_preview_while_saving(
    window, monkeypatch, messages, answer, shown, tmp_path, save
):
    photos = make_photos(tmp_path / "photos", 4)
    load_photos(window, photos)
    target, other = add_target(window, "a"), add_target(window, "b")
    other.click()
    click_photos(window, monkeypatch, photos)
    untouched = other.assigned_input_embedding
    target.click()
    click_photos(window, monkeypatch, photos)
    cards = cards_of(window, photos)
    selection, before = target.assigned_input_faces, target.assigned_input_embedding
    shown.clear()

    def fill(dialog):
        assert shown == []  # Nothing changes when the window opens
        dialog.method_selection.setCurrentText("Median")
        np.testing.assert_allclose(shown[-1], merged(cards, "Median"), rtol=1e-6)
        dialog.photo_list.setCurrentRow(0)
        dialog._remove_current()
        np.testing.assert_allclose(shown[-1], merged(cards[1:], "Median"), rtol=1e-6)
        assert len(shown) == 2
        dialog.name_edit.setText("Set" if save else "")  # An empty name is refused

    answer(fill)
    face_set_actions.save_selected_faces(window)
    settle(window)
    assert len(face_sets.list_face_sets(tmp_path / "face_sets")) == int(save)
    # The face is back to what it was, on the picture too.
    assert target.preview_merge_method is None
    assert target.assigned_input_faces is selection
    assert_same_embedding(target.assigned_input_embedding, before)
    np.testing.assert_allclose(shown[-1], before["Inswapper128ArcFace"], rtol=1e-6)
    assert window.control["EmbMergeMethodSelection"] == "Mean"
    assert other.assigned_input_embedding is untouched


def test_preview_while_editing_a_set(window, monkeypatch, answer, shown, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 3), "Median")
    extra = make_photos(tmp_path / "photos", 1, 20)
    load_photos(window, extra)
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    cards = cards_of(window, face_set.photo_paths)
    added = cards_of(window, extra)
    added[0].setChecked(True)
    shown.clear()

    def fill(dialog):
        # The added photo is part of the preview from the start.
        np.testing.assert_allclose(
            shown[-1], merged(cards + added, "Median"), rtol=1e-6
        )
        dialog.method_selection.setCurrentText("Mean")
        np.testing.assert_allclose(shown[-1], merged(cards + added, "Mean"), rtol=1e-6)
        dialog.name_edit.setText("")

    answer(fill)
    face_set_actions.edit_face_set(window, face_set.path, add_selected=True)
    settle(window)
    np.testing.assert_allclose(shown[-1], merged(cards, "Median"), rtol=1e-6)
    assert face_sets.active_face_set(window, target) == face_set
    assert selected_sets(window) == ["Set"]


def test_no_preview_for_a_face_that_does_not_use_the_photos(
    window, monkeypatch, answer, shown, tmp_path
):
    photos = make_photos(tmp_path / "photos", 4)
    load_photos(window, photos)
    face_set = save_set(window, "Set", photos[:3])
    target = add_target(window, "a")
    target.click()
    click_photos(window, monkeypatch, photos[:2])
    selection = target.assigned_input_faces
    shown.clear()
    answer(lambda dialog: dialog.method_selection.setCurrentText("Median"))
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    face_set_actions.save_selected_faces(window, cards_of(window, photos[2:]))
    settle(window)
    assert shown == []
    assert target.assigned_input_faces is selection


def add_to_selection(window, monkeypatch, paths):
    """Ctrl+click photos: the target face gets them on top of its selection."""
    with monkeypatch.context() as patch:
        patch.setattr(
            widget_components.QtWidgets.QApplication,
            "keyboardModifiers",
            staticmethod(lambda: QtCore.Qt.KeyboardModifier.ControlModifier),
        )
        for card in cards_of(window, paths):
            card.click()


def test_preview_leaves_no_forced_method(window, answer, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 3))
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)

    def back_and_forth(dialog):
        for method in ("Median", "Mean"):
            dialog.method_selection.setCurrentText(method)
            assert target.preview_merge_method == method

    answer(back_and_forth)
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    assert target.preview_merge_method is None


@pytest.mark.parametrize("save", [False, True])
def test_add_photos_selected_by_hand(
    window, monkeypatch, answer, shown, tmp_path, save
):
    """Selecting the photos to add also assigns them to the target face."""
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 3), "Median")
    extra = make_photos(tmp_path / "photos", 1, 20)
    load_photos(window, extra)
    target, other = add_target(window, "a"), add_target(window, "b")
    other.click()
    click_photos(window, monkeypatch, extra)
    others = dict(other.assigned_input_faces)
    target.click()
    click_set(window, face_set)
    add_to_selection(window, monkeypatch, extra)
    assert face_sets.active_face_set(window, target) is None
    selection = dict(target.assigned_input_faces)
    cards = cards_of(window, [*face_set.photo_paths, *extra])
    np.testing.assert_allclose(shown[-1], merged(cards, "Mean"), rtol=1e-6)

    def fill(dialog):
        np.testing.assert_allclose(shown[-1], merged(cards, "Median"), rtol=1e-6)
        dialog.name_edit.setText("Set" if save else "")

    answer(fill)
    face_set_actions.edit_face_set(window, face_set.path, add_selected=True)
    settle(window)
    if save:
        updated = face_sets.read_face_set(face_set.path)
        assert len(updated.files) == 4
        assert face_sets.active_face_set(window, target) == updated
        assert selected_sets(window) == ["Set"]
        assert not cards_of(window, extra)[0].isChecked()
    else:
        assert target.assigned_input_faces == selection
        np.testing.assert_allclose(shown[-1], merged(cards, "Mean"), rtol=1e-6)
    assert other.assigned_input_faces == others


@pytest.fixture
def gui_reads_nothing(monkeypatch):
    """Reading the folder of the sets or a photo on the GUI thread fails the test."""

    def forbid(owner, name):
        original = getattr(owner, name)

        def checked(*args, **kwargs):
            assert threading.current_thread() is not threading.main_thread(), name
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, checked)

    def install():
        for name in (
            "read_face_set",
            "list_face_sets",
            "create_face_set",
            "file_sha256",
            "_sha256",
        ):
            forbid(face_sets, name)
        forbid(Path, "is_file")
        forbid(face_set_actions.os.path, "isfile")

    return install


def test_the_window_never_waits_for_the_disk(
    window, monkeypatch, answer, gui_reads_nothing, tmp_path
):
    photos = make_photos(tmp_path / "photos", 2)
    load_photos(window, photos)
    cards = cards_of(window, photos)
    trashed = []
    monkeypatch.setattr(face_set_actions, "_confirm", lambda *_: True)
    monkeypatch.setattr(face_set_actions, "send2trash", trashed.append)
    answer(lambda dialog: dialog.name_edit.setText("Set"))
    gui_reads_nothing()

    face_set_actions.save_selected_faces(window, cards)
    settle(window)
    (face_set,) = window.faceSetPanel.entries
    answer(lambda dialog: dialog.name_edit.setText("Renamed"))
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    assert [entry.name for entry in window.faceSetPanel.entries] == ["Renamed"]
    face_set_actions.delete_face_set(window, face_set.path, "Renamed")
    settle(window)
    assert trashed == [str(face_set.path)]


def test_dialog_is_only_read_on_the_gui_thread(window, monkeypatch, answer, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    for name in ("name", "merge_method", "photos"):
        getter = getattr(face_set_widgets.FaceSetDialog, name).fget

        def checked(dialog, getter=getter):
            assert threading.current_thread() is threading.main_thread()
            return getter(dialog)

        monkeypatch.setattr(face_set_widgets.FaceSetDialog, name, property(checked))
    answer(lambda dialog: dialog.name_edit.setText("Renamed"))
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    assert face_sets.read_face_set(face_set.path).name == "Renamed"


def test_refused_write_gives_the_input_back(window, messages, answer, tmp_path):
    photos = make_photos(tmp_path / "photos", 3)
    load_photos(window, photos)
    save_set(window, "Set", photos)  # The tab has not read the folder yet
    seen = []

    def fill(dialog):
        seen.append((dialog.name, dialog.merge_method, len(dialog.faces)))
        if len(seen) == 1:
            dialog.name_edit.setText("SET")
            dialog.method_selection.setCurrentText("Median")
            dialog.photo_list.setCurrentRow(0)
            dialog._remove_current()
        else:
            assert messages[-1][0] == "Face Set Not Saved"
            assert "already exists" in messages[-1][1]
            dialog.name_edit.setText("Other")

    answer(fill)
    face_set_actions.save_selected_faces(window, cards_of(window, photos))
    settle(window)
    assert seen == [("", "Mean", 3), ("SET", "Median", 2)]
    saved = {s.name: s for s in face_sets.list_face_sets(tmp_path / "face_sets")}
    assert saved.keys() == {"Set", "Other"}
    assert (saved["Other"].merge_method, len(saved["Other"].files)) == ("Median", 2)


def test_one_operation_at_a_time(window, monkeypatch, messages, answer, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 1))
    released, opened = threading.Event(), []
    read = face_sets.read_face_set

    def slow_read(folder):
        released.wait(10)
        return read(folder)

    monkeypatch.setattr(face_sets, "read_face_set", slow_read)
    answer(opened.append)
    for _ in range(2):
        face_set_actions.edit_face_set(window, face_set.path)
    assert messages[-1][0] == "Face Sets Busy"
    released.set()
    settle(window)
    assert len(opened) == 1
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    assert len(opened) == 2


def test_dialogs_and_tasks_are_deleted(window, answer, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 1))
    dialogs = []
    for name in ("Renamed", ""):  # Saved, then left without saving
        answer(
            lambda dialog, n=name: dialogs.append(dialog) or dialog.name_edit.setText(n)
        )
        face_set_actions.edit_face_set(window, face_set.path)
        (task,) = [
            t for t in face_set_actions._running_tasks if t._main_window is window
        ]
        settle(window)
        assert not isValid(task)
    assert len(dialogs) == 2 and not any(isValid(dialog) for dialog in dialogs)


def test_closing_waits_for_a_write(window, monkeypatch, tmp_path):
    photos = make_photos(tmp_path / "photos", 2)
    started, delivered = threading.Event(), []

    def slow_save():
        started.set()
        time.sleep(0.3)
        return save_set(window, "Set", photos)

    face_set_actions.run_in_background(
        window, slow_save, delivered.append, delivered.append, writes=True
    )
    assert started.wait(10)
    window.close()
    assert [s.name for s in face_sets.list_face_sets(tmp_path / "face_sets")] == ["Set"]
    assert not any(t._main_window is window for t in face_set_actions._running_tasks)
    QtWidgets.QApplication.processEvents()
    assert delivered == []


def test_closing_does_not_wait_for_ever(window):
    released = threading.Event()
    for writes in (True, False):
        face_set_actions.run_in_background(
            window, lambda: released.wait(10), lambda _: None, writes=writes
        )
    tasks = [t for t in face_set_actions._running_tasks if t._main_window is window]
    # Python would wait for a thread that is not a daemon, without limit.
    assert len(tasks) == 2 and all(task._thread.daemon for task in tasks)
    start = time.monotonic()
    face_set_actions.finish_writes(window, timeout=0.2)
    assert time.monotonic() - start < 2
    released.set()
    settle(window)


def test_missing_folder_message(window, messages, tmp_path):
    face_set_actions.open_folder(window, tmp_path / "face_sets")
    settle(window)
    assert "created with the first Face Set" in messages[-1][1]
    face_set_actions.open_folder(window, tmp_path / "face_sets" / "deleted")
    settle(window)
    assert "not available" in messages[-1][1]


def test_open_folder_button(window, monkeypatch, tmp_path):
    opened = []
    monkeypatch.setattr(
        lva, "_open_folder_in_file_manager", lambda _mw, path: opened.append(path)
    )
    store = tmp_path / "my sets"
    store.mkdir()
    face_set_actions.set_store(window, str(store))
    window.faceSetPanel.open_button.click()
    settle(window)
    assert opened == [str(store)]


def test_dialog_refuses_a_used_or_empty_name(window, messages, answer, tmp_path):
    photos = make_photos(tmp_path / "photos", 1)
    save_set(window, "Set", photos)
    window.faceSetPanel.refresh()
    load_photos(window, photos)
    for name in ("SET", "  "):
        answer(lambda dialog, name=name: dialog.name_edit.setText(name))
        face_set_actions.save_selected_faces(window, list(window.input_faces.values()))
        settle(window)
        assert messages.pop()[0] == "Face Set Name"
    assert len(face_sets.list_face_sets(tmp_path / "face_sets")) == 1


def test_save_without_a_usable_selection(window, messages, tmp_path):
    face_set_actions.save_selected_faces(window)
    assert messages.pop()[0] == "No Faces Selected"
    photos = make_photos(tmp_path / "photos", 1)
    load_photos(window, photos)
    Path(photos[0]).unlink()
    face_set_actions.save_selected_faces(window, list(window.input_faces.values()))
    settle(window)
    title, text = messages.pop()
    assert title == "Face Set Not Saved" and photos[0] in text


def test_edit_a_set_in_use(window, monkeypatch, answer, tmp_path):
    trashed = []

    def trash(path):
        trashed.append(Path(path).name)
        Path(path).unlink()

    monkeypatch.setattr(face_set_actions, "send2trash", trash)
    monkeypatch.setattr(face_set_actions, "_confirm", lambda *_: True)
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    extra = make_photos(tmp_path / "photos", 1, 20)
    load_photos(window, extra)
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    cards_of(window, extra)[0].setChecked(True)  # Selected without assigning it

    def fill(dialog):
        assert (len(dialog.files), len(dialog.faces)) == (2, 1)
        dialog.name_edit.setText("Renamed")
        dialog.method_selection.setCurrentText("Median")
        dialog.photo_list.setCurrentRow(0)
        dialog._remove_current()

    answer(fill)
    face_set_actions.edit_face_set(window, face_set.path, add_selected=True)
    settle(window)

    updated = face_sets.read_face_set(face_set.path)
    assert (updated.name, updated.merge_method) == ("Renamed", "Median")
    assert updated.files == ("photo_002.png", "photo_003.png")
    assert trashed == ["photo_001.png"]
    # The face that used the set follows the change.
    assert face_sets.active_face_set(window, target) == updated
    assert [
        Path(window.input_faces[i].media_path).name for i in target.assigned_input_faces
    ] == ["photo_002.png", "photo_003.png"]
    assert selected_sets(window) == ["Renamed"]


def test_refused_confirmation_changes_nothing(window, monkeypatch, answer, tmp_path):
    asked = []
    monkeypatch.setattr(
        face_set_actions, "_confirm", lambda _mw, title, text: asked.append(text)
    )
    monkeypatch.setattr(
        face_set_actions, "send2trash", lambda path: pytest.fail("deleted")
    )
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))

    def remove_first(dialog):
        dialog.photo_list.setCurrentRow(0)
        dialog._remove_current()

    answer(remove_first)
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    face_set_actions.delete_face_set(window, face_set.path, "Set")
    settle(window)
    assert len(asked) == 2
    assert face_sets.read_face_set(face_set.path) == face_set
    assert not face_sets.missing_photos(face_set)


def test_delete_a_set_in_use(window, monkeypatch, tmp_path):
    asked, trashed = [], []
    monkeypatch.setattr(
        face_set_actions,
        "_confirm",
        lambda _mw, _title, text: asked.append(text) or True,
    )
    monkeypatch.setattr(face_set_actions, "send2trash", trashed.append)
    photos = make_photos(tmp_path / "photos", 2)
    load_photos(window, photos)
    face_set = save_set(window, "Set", photos)
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    face_set_actions.delete_face_set(window, face_set.path, "Set")
    settle(window)
    assert trashed == [str(face_set.path)]
    assert "1 target face" in asked[0]
    assert not target.assigned_input_faces and not window.loaded_face_sets
    assert sorted(c.media_path for c in window.input_faces.values()) == sorted(photos)


def test_failed_deletion_keeps_the_photos(window, monkeypatch, messages, tmp_path):
    def refuse(_path):
        raise OSError("in use")

    monkeypatch.setattr(face_set_actions, "_confirm", lambda *_: True)
    monkeypatch.setattr(face_set_actions, "send2trash", refuse)
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    face_set_actions.delete_face_set(window, face_set.path, "Set")
    settle(window)
    assert messages[-1][0] == "Face Set Not Deleted"
    assert face_sets.active_face_set(window, target) == face_set


@pytest.fixture
def trash(monkeypatch):
    """Files that the Input Faces list sends to the recycle bin."""
    import send2trash as module

    files: list[str] = []
    monkeypatch.setattr(module, "send2trash", files.append)
    monkeypatch.setattr(input_faces_list_actions, "send2trash", files.append)
    monkeypatch.setattr(widget_components, "send2trash", files.append)
    return files


@pytest.mark.parametrize("skip_confirmation", [False, True])
@pytest.mark.parametrize("action", ["all", "selected", "card"])
def test_delete_actions_leave_the_photos_of_the_sets(
    window, monkeypatch, messages, trash, tmp_path, action, skip_confirmation
):
    asked = []
    monkeypatch.setattr(
        lva, "_confirm_panel_clear", lambda _mw, _t, text: asked.append(text) or True
    )
    window.control["SkipClearConfirmationToggle"] = skip_confirmation
    photos = make_photos(tmp_path / "photos", 2)
    face_set = save_set(window, "Family", photos)
    load_photos(window, [*photos, *face_set.photo_paths])  # Not through the tab
    messages.clear()

    cards = list(window.input_faces.values())
    if action == "all":
        assert lva.delete_all_input_faces_to_trash(window)
    elif action == "selected":
        input_faces_list_actions._remove_input_face_buttons(
            window, cards, to_trash=True
        )
    else:
        for card in cards:
            card.delete_input_face_to_trash()

    assert sorted(trash) == sorted(photos)
    assert not window.input_faces
    if skip_confirmation or action == "card":
        assert not asked and messages[-1][0] == "Face Set Photos Kept"
        text = messages[-1][1]
    else:
        (text,) = asked
        assert "Send 2 " in text and not messages
    assert f'"Family" ({1 if action == "card" else 2})' in text


def test_photos_beside_the_sets_can_be_deleted(window, trash, tmp_path):
    """The folder of the sets can also hold ordinary folders of photos."""
    window.control["SkipClearConfirmationToggle"] = True
    store = tmp_path / "all photos"
    photos = make_photos(store / "holidays", 1)
    face_set_actions.set_store(window, str(store))
    load_photos(window, photos)
    cards = list(window.input_faces.values())
    # Until the folder is read, it could be a set.
    assert list(face_set_actions.stored_photos(window, cards)) == photos
    window.faceSetPanel.refresh()
    settle(window)
    assert face_set_actions.stored_photos(window, cards) == {}
    lva.delete_all_input_faces_to_trash(window)
    assert trash == photos


def test_photos_of_a_loaded_set_stay_known_after_a_change_of_folder(window, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    add_target(window, "a").click()
    click_set(window, face_set)
    face_set_actions.set_store(window, str(tmp_path / "other"))
    stored = face_set_actions.stored_photos(window, list(window.input_faces.values()))
    assert set(stored.values()) == {"Set"} and len(stored) == 2


# ---------------------------------------------------------------------------
# Tab
# ---------------------------------------------------------------------------
def test_tab_reads_nothing_until_it_is_opened(window, monkeypatch, tmp_path):
    save_set(window, "Set", make_photos(tmp_path / "photos", 1))
    window.show()
    settle(window)
    assert window.faceSetPanel.list_widget.count() == 0
    window.embeddingTabs.setCurrentWidget(window.faceSetPanel)
    settle(window)
    assert window.faceSetPanel.list_widget.count() == 1
    assert not window.faceSetPanel.list_widget.item(0).icon().isNull()


@pytest.mark.parametrize("face_set_tab_first", [False, True])
def test_embedding_tabs_work_around_the_face_set_tab(window, face_set_tab_first):
    tabs, panel = window.embeddingTabs, window.faceSetPanel
    if face_set_tab_first:
        tabs.tabBar().moveTab(tabs.indexOf(panel), 0)
    lva.create_and_add_embed_button_to_list(window, "one", {"m": np.ones(2)}, "1")
    lva.add_embedding_tab(window, title="Second")
    lva.create_and_add_embed_button_to_list(window, "two", {"m": np.ones(2)}, "2")
    tabs.setCurrentWidget(panel)
    assert list(window.merged_embeddings) == ["2"]

    state = lva.get_embedding_tabs_state(window)
    assert [t["embedding_ids"] for t in state["tabs"]] == [["1"], ["2"]]
    assert state["tabs"][1]["title"] == "Second"
    lva._on_embedding_tab_close(window, tabs.indexOf(panel))
    assert tabs.indexOf(panel) >= 0 and len(window.embedding_tab_states) == 2

    lva._on_embedding_tab_close(
        window, tabs.indexOf(window.embedding_tab_states[1]["list_widget"])
    )
    assert list(lva.get_all_merged_embeddings(window)) == ["1"]
    assert tabs.count() == 2 and tabs.indexOf(panel) == (0 if face_set_tab_first else 1)


def test_search_box_filters_the_displayed_tab(window, tmp_path):
    photos = make_photos(tmp_path / "photos", 1)
    for name in ("Alpha", "Beta"):
        save_set(window, name, photos)
    window.embeddingTabs.setCurrentWidget(window.faceSetPanel)
    window.faceSetPanel.refresh()
    settle(window)
    assert window.inputEmbeddingsSearchBox.placeholderText() == "Search Face Sets"
    window.inputEmbeddingsSearchBox.setText("ALP")
    settle(window)
    hidden = {
        item.text().split("\n")[0]: item.isHidden()
        for item in window.faceSetPanel._items()
    }
    assert hidden == {"Alpha": False, "Beta": True}
    window.embeddingTabs.setCurrentWidget(window.embedding_tab_states[0]["list_widget"])
    assert window.inputEmbeddingsSearchBox.placeholderText() == "Search Embeddings"


def test_search_box_follows_the_reset_of_the_tabs(window):
    window.embeddingTabs.setCurrentWidget(window.faceSetPanel)
    settle(window)
    assert window.inputEmbeddingsSearchBox.placeholderText() == "Search Face Sets"
    lva.reset_embedding_tabs(window)  # Before a workspace or a job is loaded
    assert window.embeddingTabs.currentWidget() is not window.faceSetPanel
    assert window.inputEmbeddingsSearchBox.placeholderText() == "Search Embeddings"


def test_restored_folder_is_read_when_the_tab_is_opened(window, tmp_path):
    panel = window.faceSetPanel
    save_set(window, "Old", make_photos(tmp_path / "photos", 1))
    window.show()
    panel.refresh()
    settle(window)
    face_set_actions.restore_folder(window, {"folder": str(tmp_path / "share")})
    save_set(window, "New", make_photos(tmp_path / "photos", 1))
    settle(window)
    assert panel.entries == [] and panel.store_available is None
    window.embeddingTabs.setCurrentWidget(panel)
    settle(window)
    assert [entry.name for entry in panel.entries] == ["New"]


def test_broken_set_stays_visible_with_its_reason(window, messages, tmp_path):
    folder = tmp_path / "face_sets" / "damaged"
    folder.mkdir(parents=True)
    (folder / "faceset.json").write_text("nope")
    panel = window.faceSetPanel
    panel.refresh()
    settle(window)
    (item,) = panel._items()
    assert "damaged" in item.text()
    panel.list_widget.itemClicked.emit(item)
    assert messages[-1][0] == "Face Set Not Loaded"
    texts = [a.text() for a in panel.build_context_menu(item).actions() if a.text()]
    assert texts == ["Open folder", "Delete to recycle bin..."]


# ---------------------------------------------------------------------------
# Workspaces and jobs
# ---------------------------------------------------------------------------
def test_workspace_round_trip(make_window, tmp_path):
    window = make_window()
    store = tmp_path / "my sets"
    store.mkdir()
    face_set_actions.set_store(window, str(store))
    photos = make_photos(tmp_path / "photos", 3)
    face_set = save_set(window, "Set", photos, "Median")
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    saved = target.assigned_input_embedding
    workspace = tmp_path / "workspace.json"
    save_load_actions.save_current_workspace(window, str(workspace))
    text = workspace.read_text(encoding="utf-8")
    assert json.loads(text)["face_sets"]["loaded"][0]["merge_method"] == "Median"

    other = make_window()
    save_load_actions.load_saved_workspace(other, str(workspace))
    settle(other)
    restored = other.target_faces["a"]
    assert face_set_actions.get_store(other) == store
    assert face_sets.active_face_set(other, restored).name == "Set"
    np.testing.assert_allclose(
        restored.assigned_input_embedding["Inswapper128ArcFace"],
        saved["Inswapper128ArcFace"],
        rtol=1e-6,
    )


@pytest.mark.parametrize("restore", ["workspace", "snapshot"])
def test_highlight_after_a_restore(window, tmp_path, restore):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    if restore == "workspace":
        path = tmp_path / "workspace.json"
        save_load_actions.save_current_workspace(window, str(path))
        save_load_actions.load_saved_workspace(window, str(path))
    else:
        data = json.loads(
            json.dumps(job_manager_actions._serialize_job_data(window), default=str)
        )
        job_manager_actions._restore_workspace_from_snapshot(window, data, strict=True)
    # Before anything else asks for it.
    assert face_sets.active_face_set(window, window.target_faces["a"]) is not None
    assert selected_sets(window) == ["Set"]


def test_older_workspace_and_missing_store(window, tmp_path):
    window.loaded_face_sets = {"x": object()}
    window.face_sets_folder = str(tmp_path)
    face_set_actions.restore_folder(window, None)
    face_set_actions.restore_loaded(window, None)
    assert window.loaded_face_sets == {}
    face_set_actions.restore_folder(window, {"folder": str(tmp_path / "gone")})
    assert window.face_sets_folder == str(tmp_path / "gone")


def test_unavailable_folder_is_remembered_and_comes_back(
    make_window, messages, tmp_path
):
    """A network share or a removable disk that is missing when VisoMaster starts."""
    window = make_window()
    store, away = tmp_path / "share", tmp_path / "share is off"
    store.mkdir()
    face_set_actions.set_store(window, str(store))
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 3))
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    workspace = tmp_path / "workspace.json"
    save_load_actions.save_current_workspace(window, str(workspace))
    store.rename(away)

    other = make_window()
    panel = other.faceSetPanel
    save_load_actions.load_saved_workspace(other, str(workspace))
    panel.refresh()
    settle(other)
    assert face_set_actions.get_store(other) == store
    assert panel._items() == [] and panel.store_available is False
    assert "Folder not available" in panel.hint_label.text()
    assert str(store) in panel.hint_label.text()
    assert not panel.hint_label.isHidden()

    # Nothing is written in its place, and the next closing keeps the folder.
    face_set_actions.save_selected_faces(other, cards_from(other, tmp_path / "photos"))
    settle(other)
    assert messages[-1][0] == "Face Set Not Saved" and str(store) in messages[-1][1]
    assert not store.exists()
    save_load_actions.save_current_workspace(other, str(workspace))
    saved = json.loads(workspace.read_text(encoding="utf-8"))
    assert saved["face_sets"]["folder"] == str(store)

    away.rename(store)
    panel.refresh()
    settle(other)
    assert [item.text().split("\n")[0] for item in panel._items()] == ["Set"]
    assert panel.store_available and panel.hint_label.isHidden()
    other.target_faces["a"].click()
    click_set(other, face_set)
    assert face_sets.active_face_set(other, other.target_faces["a"]).name == "Set"


def test_a_folder_that_answers_late_does_not_freeze_the_window(window, monkeypatch):
    released = threading.Event()
    is_dir = Path.is_dir

    def slow_is_dir(path, *args, **kwargs):
        if "slow share" in str(path):
            assert threading.current_thread() is not threading.main_thread()
            released.wait(10)
            return False
        return is_dir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", slow_is_dir)
    panel = window.faceSetPanel
    start = time.monotonic()
    face_set_actions.restore_folder(window, {"folder": "//slow share/sets"})
    panel.refresh()
    QtWidgets.QApplication.processEvents()
    assert time.monotonic() - start < 2
    assert "Reading" in panel.hint_label.text() and panel.store_available is None
    released.set()
    settle(window)
    assert panel.store_available is False


def test_job_keeps_the_set_of_each_face(window, tmp_path):
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 3), "Median")
    target = add_target(window, "a")
    target.click()
    click_set(window, face_set)
    job = json.loads(
        json.dumps(job_manager_actions._serialize_job_data(window), default=str)
    )
    # The set is edited after the job was saved: the job renders as it was saved.
    face_sets.update_face_set(
        face_set, name="Set", merge_method="Mean", files=face_set.files
    )
    window.loaded_face_sets = {}
    face_set_actions.restore_loaded(window, job["face_sets"])
    assert face_sets.active_face_set(window, target).merge_method == "Median"


def test_tab_does_not_keep_the_window_from_shrinking(window):
    tabs, panel = window.embeddingTabs, window.faceSetPanel
    with_panel = tabs.minimumSizeHint().width()
    position = tabs.indexOf(panel)
    title = tabs.tabText(position)
    tabs.removeTab(position)
    without_panel = tabs.minimumSizeHint().width()
    tabs.insertTab(position, panel, title)
    assert with_panel == without_panel


# ---------------------------------------------------------------------------
# An embedding chosen while a set is used
# ---------------------------------------------------------------------------
def add_embedding(window):
    lva.create_and_add_embed_button_to_list(
        window, "embedding", {"Inswapper128ArcFace": np.ones(512)}, "e"
    )
    return window.merged_embeddings["e"]


@pytest.mark.parametrize("with_target", [True, False])
def test_embedding_replaces_the_set(window, tmp_path, with_target):
    card = add_embedding(window)
    if with_target:
        target = add_target(window, "a")
        target.click()
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    click_set(window, face_set)
    card.click()
    assert card.isChecked()
    assert not any(photo.isChecked() for photo in window.input_faces.values())
    assert selected_sets(window) == []
    if with_target:
        assert list(target.assigned_merged_embeddings) == ["e"]
        assert not target.assigned_input_faces
        used = target.assigned_input_embedding["Inswapper128ArcFace"]
        assert np.allclose(used, np.ones(512) / 512**0.5)  # Nothing of the photos
        click_set(window, face_set)  # And back
        assert not target.assigned_merged_embeddings and not card.isChecked()
        assert selected_sets(window) == ["Set"]


def test_embedding_added_with_ctrl_keeps_the_set_highlighted(
    window, monkeypatch, tmp_path
):
    card = add_embedding(window)
    target = add_target(window, "a")
    target.click()
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    click_set(window, face_set)
    with monkeypatch.context() as patch:
        patch.setattr(
            widget_components.QtWidgets.QApplication,
            "keyboardModifiers",
            staticmethod(lambda: QtCore.Qt.KeyboardModifier.ControlModifier),
        )
        card.click()
    assert len(target.assigned_input_faces) == 2 and target.assigned_merged_embeddings
    assert selected_sets(window) == ["Set"]


@pytest.fixture
def set_with_embedding(window, monkeypatch, tmp_path):
    """A target face that uses a set, and an embedding added with Ctrl+click."""
    card = add_embedding(window)
    target = add_target(window, "a")
    target.click()
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    click_set(window, face_set)
    with monkeypatch.context() as patch:
        patch.setattr(
            widget_components.QtWidgets.QApplication,
            "keyboardModifiers",
            staticmethod(lambda: QtCore.Qt.KeyboardModifier.ControlModifier),
        )
        card.click()
    return face_set, target, card


def test_click_on_a_set_with_an_embedding_releases_only_the_set(
    window, set_with_embedding
):
    face_set, target, card = set_with_embedding
    click_set(window, face_set)
    assert not target.assigned_input_faces and selected_sets(window) == []
    assert list(target.assigned_merged_embeddings) == ["e"] and card.isChecked()
    assert not any(photo.isChecked() for photo in window.input_faces.values())


def test_edit_a_set_with_an_embedding(window, monkeypatch, answer, set_with_embedding):
    face_set, target, card = set_with_embedding
    monkeypatch.setattr(face_set_actions, "send2trash", lambda p: Path(p).unlink())
    monkeypatch.setattr(face_set_actions, "_confirm", lambda *_: True)

    def remove_first(dialog):
        dialog.photo_list.setCurrentRow(0)
        dialog._remove_current()

    answer(remove_first)
    face_set_actions.edit_face_set(window, face_set.path)
    settle(window)
    assert len(target.assigned_input_faces) == 1
    assert list(target.assigned_merged_embeddings) == ["e"] and card.isChecked()
    assert selected_sets(window) == ["Set"]


def test_delete_a_set_with_an_embedding_warns(window, monkeypatch, set_with_embedding):
    face_set, target, _card = set_with_embedding
    asked = []
    monkeypatch.setattr(face_set_actions, "send2trash", lambda _path: None)
    monkeypatch.setattr(
        face_set_actions, "_confirm", lambda _mw, _title, text: asked.append(text)
    )
    face_set_actions.delete_face_set(window, face_set.path, "Set")
    settle(window)
    assert "1 target face" in asked[0]


def test_embedding_wins_over_a_set_still_loading(window, tmp_path):
    card = add_embedding(window)
    face_set = save_set(window, "Set", make_photos(tmp_path / "photos", 2))
    face_set_actions.load_face_set(window, face_set.path)
    card.click()
    settle(window)
    assert card.isChecked()
    assert not any(photo.isChecked() for photo in window.input_faces.values())


def test_embedding_leaves_photos_picked_by_hand(window, monkeypatch, tmp_path):
    card = add_embedding(window)
    target = add_target(window, "a")
    target.click()
    photos = make_photos(tmp_path / "photos", 2)
    load_photos(window, photos)
    click_photos(window, monkeypatch, photos)
    card.click()
    assert len(target.assigned_input_faces) == 2 and target.assigned_merged_embeddings
