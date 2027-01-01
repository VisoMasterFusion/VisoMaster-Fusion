from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtGui, QtWidgets

from app.helpers.miscellaneous import MediaMetadata, ThumbnailManager
from app.ui.widgets import widget_components
from app.ui.widgets.actions import (
    common_actions,
    filter_actions,
    input_faces_list_actions,
    list_view_actions,
    target_videos_list_actions,
)
from app.ui.widgets.card_manager import (
    CardLayoutMode,
    CardManager,
    CardSizePreset,
    WIDESCREEN_16_9_PRESETS,
    SQUARE_1_1_PRESETS,
)
from app.ui.widgets.sortable_widgets import (
    DRAG_DROP_FOLDER_KEY,
    DRAG_DROP_FOLDER_LABEL,
    FilterCriteria,
    InputFacesListWidget,
    SortableDataRole,
    SortableImageDimension,
    SortableListWidgetItem,
    SortingMode,
    TargetVideosListWidget,
)


@pytest.mark.parametrize(
    "network_media, black_frames, frame_count, expected_reads",
    [
        (False, 0, 1, 1),
        (False, 12, 24, 1),
        (True, 0, 1, 1),
        (True, 1, 24, 12),
        (True, 12, 24, 12),
        (True, 1, 4, 5),
    ],
)
def test_video_thumbnail_seeks_to_middle_locally_and_limits_network_reads(
    qapp,
    monkeypatch,
    network_media,
    black_frames,
    frame_count,
    expected_reads,
):
    from app.processors.video_utils import nv_video_codec

    capture = MagicMock()
    capture.is_gpu_backed = False
    capture.get.return_value = 20
    values = [0] * black_frames + list(range(61, 61 + frame_count - black_frames))
    capture.read.side_effect = [
        (True, np.full((16, 32, 3), value, dtype=np.uint8)) for value in values
    ] + [(False, None)]
    open_capture = MagicMock(return_value=capture)
    monkeypatch.setattr(nv_video_codec, "open_opencv_video_capture", open_capture)
    monkeypatch.setattr(
        common_actions.misc_helpers,
        "is_network_media_path",
        lambda _path: network_media,
    )
    monkeypatch.setattr(common_actions, "get_video_rotation", lambda _path: 0)
    manager = MagicMock()
    manager.find_existing_thumbnail.return_value = None
    path = r"\\server\share\video.mp4"

    image, metadata = common_actions.extract_frame_as_image(
        SimpleNamespace(thumbnail_manager=manager),
        path,
        "video",
        return_metadata=True,
    )

    open_capture.assert_called_once_with(
        path,
        open_timeout_ms=5000 if network_media else None,
        thumbnail=True,
    )
    assert capture.read.call_count == expected_reads
    assert image.pixelColor(0, 0).red() == values[min(expected_reads, frame_count) - 1]
    seek_positions = [
        args[1]
        for args, _ in capture.set.call_args_list
        if args[0] == common_actions.cv2.CAP_PROP_POS_FRAMES
    ]
    assert seek_positions == ([] if network_media else [10])
    assert not image.isNull() and metadata.total_frames == 20


def test_network_video_stays_selectable_without_a_thumbnail(
    qapp, monkeypatch, tmp_path
):
    from app.ui.widgets.ui_workers import TargetMediaLoaderWorker

    path = tmp_path / "slow.mp4"
    path.touch()
    monkeypatch.setattr(
        common_actions.misc_helpers, "is_network_media_path", lambda _path: True
    )
    monkeypatch.setattr(
        common_actions, "extract_frame_as_image", lambda *_a, **_kw: (None, None)
    )
    worker = TargetMediaLoaderWorker(
        main_window=SimpleNamespace(control={}), folder_name=False
    )
    ready = MagicMock()
    worker.thumbnail_ready.connect(ready)

    worker._process_media_concurrently([(str(path), "video-id", str(tmp_path))])

    preview_path, image, file_type, media_id, metadata = ready.call_args.args
    assert (preview_path, file_type, media_id, metadata) == (
        str(path),
        "video",
        "video-id",
        None,
    )
    assert not image.isNull()


def test_media_toolbar_stays_centered_and_fits_scan_tools(qapp):
    from app.ui.main_ui import MainWindow

    host = QtWidgets.QWidget()
    host.mediaLayout = host
    host.horizontalLayoutMediaButtons = QtWidgets.QHBoxLayout(host)
    host._sync_media_controls_balance = lambda: MainWindow._sync_media_controls_balance(
        host
    )
    host._queue_media_controls_balance = host._sync_media_controls_balance
    for name in (
        "addMarkerButton",
        "removeMarkerButton",
        "previousMarkerButton",
        "nextMarkerButton",
        "frameRewindButton",
        "buttonMediaRecord",
        "buttonMediaPlay",
        "frameAdvanceButton",
        "liveSoundButton",
        "viewFullScreenButton",
        "theatreModeButton",
    ):
        setattr(host, name, QtWidgets.QPushButton(host))
    host.scanToolsToggleButton = QtWidgets.QPushButton("Scan Tools", host)
    scan_font = host.scanToolsToggleButton.font()
    scan_font.setPointSize(18)
    host.scanToolsToggleButton.setFont(scan_font)
    MainWindow._install_media_controls_layout(host)
    MainWindow._normalize_media_control_button_sizes(host)
    host.show()
    for width in (640, 1080):
        host.resize(width, 80)
        host._sync_media_controls_balance()
        qapp.processEvents()
        first = host.addMarkerButton
        last = host.scanToolsToggleButton
        viewport = host.mediaControlsViewportWidget
        left = first.mapTo(viewport, QtCore.QPoint()).x()
        right = last.mapTo(viewport, QtCore.QPoint(last.width(), 0)).x()
        assert abs(left + right - viewport.width()) <= 2
        assert last.width() >= last.sizeHint().width()
        assert last.height() >= last.sizeHint().height()
    host.close()


def test_expanded_scan_toolbar_centers_and_shrinks_gaps(qapp):
    from app.ui.main_ui import MainWindow
    from app.ui.widgets.actions import video_control_actions

    host = QtWidgets.QWidget()
    host.verticalLayoutMediaControls = QtWidgets.QVBoxLayout(host)
    host.horizontalLayoutMediaButtons = QtWidgets.QHBoxLayout()
    host.verticalLayoutMediaControls.addLayout(host.horizontalLayoutMediaButtons)
    host.videoSeekSlider = QtWidgets.QSlider(host)
    host.dropped_frames = set()
    host._queue_media_controls_balance = lambda: (
        MainWindow._sync_media_controls_balance(host)
    )

    video_control_actions.add_scan_review_controls(host)
    host.resize(1080, 100)
    host.show()
    qapp.processEvents()
    assert host.scanToolsSection.isHidden()
    host.scanToolsToggleButton.click()
    qapp.processEvents()
    assert host.scanToolsSection.isVisible()

    spacings = []
    wide = host.scanControlsLayout.sizeHint().width() + 140
    for width in (wide, 620, wide):
        host.resize(width, 100)
        qapp.processEvents()
        host._queue_media_controls_balance()
        qapp.processEvents()
        viewport = host.scanControlsContainer
        first, last = host.runScanButton, host.clearDroppedFramesButton
        left = first.mapTo(viewport, QtCore.QPoint()).x()
        right = last.mapTo(viewport, QtCore.QPoint(last.width(), 0)).x()
        assert host.width() == width
        assert 0 <= left < right <= viewport.width()
        assert abs(left + right - viewport.width()) <= 2
        assert (last.width() < last.sizeHint().width()) == (width < wide)
        spacings.append(host.scanControlsLayout.spacing())

    assert spacings[0] == spacings[2] > spacings[1]
    host.scanToolsToggleButton.click()
    assert host.scanToolsSection.isHidden()
    host.close()


def test_the_bench_button_leaves_the_picture_on_pause_alone(qapp, monkeypatch):
    from app.ui.widgets.actions import video_control_actions as actions

    computed = []
    monkeypatch.setattr(
        actions.common_widget_actions, "refresh_frame", lambda _: computed.append(1)
    )
    host = QtWidgets.QWidget()
    host.verticalLayoutMediaControls = QtWidgets.QVBoxLayout(host)
    host.horizontalLayoutMediaButtons = QtWidgets.QHBoxLayout()
    host.verticalLayoutMediaControls.addLayout(host.horizontalLayoutMediaButtons)
    host.videoSeekSlider = QtWidgets.QSlider(host)
    host.dropped_frames = set()
    host.video_processor = SimpleNamespace(
        processing=False, is_processing_segments=False
    )
    actions.add_scan_review_controls(host)
    assert not host.stepTimesButton.isChecked()
    try:
        host.stepTimesButton.click()
        assert actions.step_times.enabled
        host.stepTimesButton.click()
        assert not actions.step_times.enabled

        host.video_processor.processing = True
        host.stepTimesButton.click()
        assert actions.step_times.enabled
        assert not computed
    finally:
        actions.step_times.set_enabled(False)
    host.close()


def _make_dummy_pixmap(
    w: int = 32, h: int = 32, color: str = "#336699"
) -> QtGui.QPixmap:
    pm = QtGui.QPixmap(w, h)
    pm.fill(QtGui.QColor(color))
    return pm


def _make_media_item(
    path: str,
    file_type: str = "image",
    folder_key: str | None = None,
    width: int = 1920,
    height: int = 1080,
    duration: float | None = None,
) -> SortableListWidgetItem:
    item = SortableListWidgetItem()
    item.setFileType(file_type)
    item.setFileInfo(QtCore.QFileInfo(path))
    item.setFolderPath(
        folder_key
        if folder_key is not None
        else os.path.dirname(os.path.normpath(path))
    )
    meta = MediaMetadata(
        width=width,
        height=height,
        total_frames=int((duration or 0) * 30),
        frame_rate=30.0 if duration else 0.0,
    )
    item.setMediaMetadata(meta)
    item.setImageDimension(SortableImageDimension(width, height))
    item.refresh_tooltip()
    return item


# ---------------------------------------------------------------------------
# 1. ThumbnailManager v3 schema & 320x180 cache
# ---------------------------------------------------------------------------


def test_thumbnail_manager_v3_cache_and_dimensions(tmp_path):
    tm = ThumbnailManager(
        thumbnail_dir=tmp_path / ".thumbnails", max_width=320, max_height=180
    )
    src = tmp_path / "photo.png"
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, :, 2] = 200
    import cv2

    assert cv2.imwrite(str(src), img)

    meta = MediaMetadata(width=1280, height=720)
    thumb_path = tm.create_thumbnail(img, str(src), metadata=meta)
    assert thumb_path and os.path.isfile(thumb_path)

    loaded_meta = tm.get_thumbnail_metadata(thumb_path, str(src))
    assert loaded_meta is not None
    assert loaded_meta.width == 1280
    assert loaded_meta.height == 720

    # Thumbnail should fit inside 320x180
    thumb_bgr = cv2.imread(thumb_path)
    assert thumb_bgr is not None
    th, tw = thumb_bgr.shape[:2]
    assert tw <= 320 and th <= 180
    assert tw == 320


# ---------------------------------------------------------------------------
# 2. SortableListWidget folder grouping, progress, skip, filter, sort, remove
# ---------------------------------------------------------------------------


def test_sortable_list_folder_grouping_progress_and_filtering(qapp, tmp_path):
    lw = TargetVideosListWidget()
    folder_a = str(tmp_path / "alpha")
    folder_b = str(tmp_path / "beta")

    lw.initialize_folder_totals(
        [(folder_a, 2), (folder_b, 2), (DRAG_DROP_FOLDER_KEY, 1)]
    )
    headers = lw.folder_header_items()
    assert len(headers) == 3
    # Drag & Drop is pinned first
    assert headers[0].folderKey() == DRAG_DROP_FOLDER_KEY
    assert headers[0].displayPath() == DRAG_DROP_FOLDER_LABEL
    assert headers[0].isLoading() is True

    item_d = _make_media_item(
        str(tmp_path / "drop1.jpg"), "image", DRAG_DROP_FOLDER_KEY, 800, 600
    )
    item_a1 = _make_media_item(
        os.path.join(folder_a, "b_vid.mp4"), "video", folder_a, 1920, 1080, 12.5
    )
    item_a2 = _make_media_item(
        os.path.join(folder_a, "a_img.png"), "image", folder_a, 640, 480
    )
    item_b1 = _make_media_item(
        os.path.join(folder_b, "portrait.png"), "image", folder_b, 2000, 2000
    )

    lw.add_streamed_items_batch([item_d, item_a1, item_a2, item_b1])
    # Simulate one skipped file in folder_b (e.g., 0-face image)
    lw.record_skipped_in_folder(folder_b)
    lw.finalize_folder_loading()

    for hdr in lw.folder_header_items():
        assert hdr.isLoading() is False

    # Sort alphabetically ascending: a_img.png before b_vid.mp4 inside folder_a
    lw.apply_sort(SortingMode.Alphabetical, QtCore.Qt.SortOrder.AscendingOrder)
    a_items = lw.media_items_in_folder(folder_a)
    assert [it.fileName() for it in a_items] == ["a_img.png", "b_vid.mp4"]

    # Collapse folder_a and verify state roundtrip
    lw.set_folder_expansion_states({folder_a: False})
    assert lw.folder_expansion_states()[folder_a] is False
    assert all(it.isHidden() for it in lw.media_items_in_folder(folder_a))
    lw.set_folder_expansion_states({folder_a: True})
    assert all(not it.isHidden() for it in lw.media_items_in_folder(folder_a))

    # Filter to images >= 1000px wide: only portrait.png should match
    lw.apply_filters(
        FilterCriteria(
            search_text="",
            show_images=True,
            show_videos=False,
            show_webcams=False,
            min_width=1000,
            min_height=0,
        )
    )
    assert item_b1.isHidden() is False
    assert item_a1.isHidden() is True
    assert item_a2.isHidden() is True
    assert item_d.isHidden() is True

    # Reset filters and remove all items from folder_b -> folder_b header auto-removed
    lw.apply_filters(FilterCriteria())
    lw.remove_media_items([item_b1])
    remaining_keys = [h.folderKey() for h in lw.folder_header_items()]
    assert folder_b not in remaining_keys
    assert folder_a in remaining_keys


# ---------------------------------------------------------------------------
# 3. CardManager: 16:9 with text, 1:1 without text, presets + Ctrl+Wheel zoom
# ---------------------------------------------------------------------------


def test_card_manager_widescreen_and_square_presets_and_wheel_zoom(qapp):
    # Target Media: 16:9 WITH 2-line filename text
    target_list = TargetVideosListWidget()
    target_combo = QtWidgets.QComboBox()
    target_combo.addItems(["Small", "Medium", "Large"])
    target_combo.setCurrentText("Medium")
    target_mgr = CardManager(
        target_list,
        layout_mode=CardLayoutMode.WIDESCREEN_16_9,
        show_text=True,
        size_combo=target_combo,
    )

    assert target_mgr.preset == CardSizePreset.MEDIUM
    med_spec = WIDESCREEN_16_9_PRESETS[CardSizePreset.MEDIUM]
    assert target_mgr.thumb_size == QtCore.QSize(
        med_spec.thumb_width, med_spec.thumb_height
    )
    assert (
        target_mgr.card_size.height() > target_mgr.thumb_size.height() + 20
    )  # text reserve

    # Switching via dropdown updates card size
    target_combo.setCurrentText("Large")
    assert target_mgr.preset == CardSizePreset.LARGE
    assert (
        target_mgr.thumb_size.width()
        == WIDESCREEN_16_9_PRESETS[CardSizePreset.LARGE].thumb_width
    )

    # Smooth Ctrl+Wheel zoom overrides preset width while preserving 16:9 aspect ratio
    target_mgr.apply_custom_width(180)
    assert target_mgr.custom_width == 180
    assert target_mgr.thumb_size.width() == 180
    assert target_mgr.thumb_size.height() == round(180 * 9 / 16)

    # Re-selecting preset from dropdown clears custom_width
    target_combo.setCurrentText("Small")
    assert target_mgr.custom_width is None
    assert (
        target_mgr.thumb_size.width()
        == WIDESCREEN_16_9_PRESETS[CardSizePreset.SMALL].thumb_width
    )

    # Input Faces: 1:1 square WITHOUT 2-line filename text
    faces_list = InputFacesListWidget()
    faces_combo = QtWidgets.QComboBox()
    faces_combo.addItems(["Small", "Medium", "Large"])
    faces_combo.setCurrentText("Medium")
    faces_mgr = CardManager(
        faces_list,
        layout_mode=CardLayoutMode.SQUARE_1_1,
        show_text=False,
        size_combo=faces_combo,
    )

    sq_med = SQUARE_1_1_PRESETS[CardSizePreset.MEDIUM]
    assert faces_mgr.thumb_size == QtCore.QSize(sq_med.thumb_width, sq_med.thumb_height)
    # Without 2-line text, card height == thumb height + top/bottom padding only (no text area)
    assert (
        faces_mgr.card_size.height()
        == faces_mgr.thumb_size.height() + faces_mgr.padding * 2
    )

    # Smooth zoom keeps 1:1 square aspect
    faces_mgr.apply_custom_width(112)
    assert faces_mgr.thumb_size == QtCore.QSize(112, 112)


# ---------------------------------------------------------------------------
# 4. Virtualized cards (no setItemWidget) & CheckedRole sync
# ---------------------------------------------------------------------------


def test_virtualized_card_creation_and_checked_role_sync(qapp, tmp_path):
    target_list = TargetVideosListWidget()
    target_mgr = CardManager(
        target_list,
        layout_mode=CardLayoutMode.WIDESCREEN_16_9,
        show_text=True,
    )
    mw = SimpleNamespace(
        targetVideosList=target_list,
        target_videos={},
        target_media_card_manager=target_mgr,
    )

    img_path = str(tmp_path / "sample.jpg")
    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.TargetMediaCardButton,
        target_list,
        mw.target_videos,
        _make_dummy_pixmap(),
        media_path=img_path,
        file_type="image",
        media_id="m1",
        metadata=MediaMetadata(width=1280, height=720),
    )

    btn = mw.target_videos["m1"]
    assert isinstance(btn, widget_components.TargetMediaCardButton)
    assert btn.thumbnail_label is None
    assert btn.text_label is None
    assert btn.list_item is not None
    # Crucial: NO C++ item widget was attached!
    assert target_list.itemWidget(btn.list_item) is None
    assert btn.list_item.cardButton() is btn

    # CheckedRole sync works even when signals are blocked
    btn.blockSignals(True)
    btn.setChecked(True)
    btn.blockSignals(False)
    assert btn.list_item.isChecked() is True
    assert bool(btn.list_item.data(SortableDataRole.CheckedRole)) is True

    btn.toggle()
    assert btn.list_item.isChecked() is False


# ---------------------------------------------------------------------------
# 5. InputFaceCardButton multi-check & Shift-selection across folder headers
# ---------------------------------------------------------------------------


def test_input_face_shift_selection_spans_folder_headers(qapp, tmp_path):
    faces_list = InputFacesListWidget()
    faces_mgr = CardManager(
        faces_list,
        layout_mode=CardLayoutMode.SQUARE_1_1,
        show_text=False,
    )
    mw = SimpleNamespace(
        inputFacesList=faces_list,
        input_faces={},
        target_faces={},
        cur_selected_target_face_button=None,
        input_faces_card_manager=faces_mgr,
    )

    folder1 = str(tmp_path / "f1")
    folder2 = str(tmp_path / "f2")
    entries = [
        ("id1", os.path.join(folder1, "01.png"), folder1),
        ("id2", os.path.join(folder1, "02.png"), folder1),
        ("id3", os.path.join(folder2, "03.png"), folder2),
        ("id4", os.path.join(folder2, "04.png"), folder2),
    ]
    for fid, fpath, fkey in entries:
        list_view_actions.add_media_thumbnail_button(
            mw,
            widget_components.InputFaceCardButton,
            faces_list,
            mw.input_faces,
            _make_dummy_pixmap(),
            media_path=fpath,
            cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
            embedding_store={},
            face_id=fid,
            folder_key=fkey,
        )

    # Verify folder headers exist between items and no itemWidget is set
    assert len(faces_list.folder_header_items()) == 2
    for b in mw.input_faces.values():
        assert faces_list.itemWidget(b.list_item) is None

    # Check first and fourth items across the second folder header via select_all_items_between_range
    b1 = mw.input_faces["id1"]
    b4 = mw.input_faces["id4"]
    r1 = b1.get_item_position()
    r4 = b4.get_item_position()
    assert r1 is not None and r4 is not None and r4 > r1 + 2  # header sits in between

    selected = b1.select_all_items_between_range(r1, r4)
    assert len(selected) == 4
    assert all(mw.input_faces[k].isChecked() for k in ("id1", "id2", "id3", "id4"))
    assert all(
        mw.input_faces[k].list_item.isChecked() for k in ("id1", "id2", "id3", "id4")
    )


# ---------------------------------------------------------------------------
# 6. Panel subfolder controls & Filter actions
# ---------------------------------------------------------------------------


def test_panel_subfolders_controls_loading_and_watch(qapp, monkeypatch):
    target_checkbox = QtWidgets.QCheckBox("Subfolders")
    faces_checkbox = QtWidgets.QCheckBox("Subfolders")
    window = SimpleNamespace(
        control={"AutoLoadTargetFolderToggle": True},
        parameter_widgets={},
        targetVideosSubfoldersCheckBox=target_checkbox,
        inputFacesSubfoldersCheckBox=faces_checkbox,
        video_processor=SimpleNamespace(processing=True),
        _loaded_target_folder_paths=["target"],
        _loaded_input_face_folder_paths=["faces"],
        scan_issue_worker=None,
    )
    watch = MagicMock()
    reload_target = MagicMock()
    reload_faces = MagicMock()
    monkeypatch.setattr(list_view_actions, "set_target_folder_auto_watch", watch)
    monkeypatch.setattr(
        list_view_actions, "reload_loaded_target_folders", reload_target
    )
    monkeypatch.setattr(
        list_view_actions, "reload_loaded_input_face_folders", reload_faces
    )
    target_checkbox.toggled.connect(
        lambda checked: target_videos_list_actions.on_target_subfolders_toggled(
            window, checked
        )
    )
    faces_checkbox.toggled.connect(
        lambda checked: input_faces_list_actions.on_input_faces_subfolders_toggled(
            window, checked
        )
    )

    target_checkbox.setChecked(True)
    faces_checkbox.setChecked(True)
    assert window.control["TargetMediaFolderRecursiveToggle"] is True
    assert window.control["InputFacesFolderRecursiveToggle"] is True
    watch.assert_called_once_with(window, True, scan_on_bind=False)
    reload_target.assert_called_once_with(window)
    reload_faces.assert_called_once_with(window)

    window.control["TargetMediaFolderRecursiveToggle"] = False
    window.control["InputFacesFolderRecursiveToggle"] = False
    common_actions.set_control_widgets_values(window)
    assert not target_checkbox.isChecked()
    assert not faces_checkbox.isChecked()
    reload_target.assert_called_once_with(window)
    reload_faces.assert_called_once_with(window)


def test_synchronous_filter_actions_on_sortable_lists(qapp, tmp_path):
    t_list = TargetVideosListWidget()
    i1 = _make_media_item(str(tmp_path / "cat.png"), "image", str(tmp_path), 1920, 1080)
    i2 = _make_media_item(
        str(tmp_path / "dog.mp4"), "video", str(tmp_path), 640, 360, 5.0
    )
    t_list.add_streamed_items_batch([i1, i2])

    search = QtWidgets.QLineEdit()
    img_cb = QtWidgets.QCheckBox()
    img_cb.setChecked(True)
    vid_cb = QtWidgets.QCheckBox()
    vid_cb.setChecked(False)
    cam_cb = QtWidgets.QCheckBox()
    cam_cb.setChecked(False)
    w_sl = QtWidgets.QSlider()
    w_sl.setRange(0, 4000)
    h_sl = QtWidgets.QSlider()
    h_sl.setRange(0, 4000)

    mw = SimpleNamespace(
        _closing=False,
        targetVideosList=t_list,
        targetVideosSearchBox=search,
        targetVideosFilterImagesCheckBox=img_cb,
        targetVideosFilterVideosCheckBox=vid_cb,
        targetVideosFilterWebcamsCheckBox=cam_cb,
        targetVideosWidthSlider=w_sl,
        targetVideosHeightSlider=h_sl,
        target_videos_filter_worker=None,
    )

    filter_actions.filter_target_videos(mw)
    assert i1.isHidden() is False
    assert i2.isHidden() is True

    # Enable videos and search "dog"
    vid_cb.setChecked(True)
    search.setText("dog")
    filter_actions.filter_target_videos(mw)
    assert i1.isHidden() is True
    assert i2.isHidden() is False


# ---------------------------------------------------------------------------
# 7. Shutdown / closeEvent regression tests (shiboken C++ deletion safety)
# ---------------------------------------------------------------------------


def _make_minimal_saveable_window(tmp_path):
    from PySide6.QtCore import QByteArray, QRect

    t_list = TargetVideosListWidget()
    f_list = InputFacesListWidget()
    t_mgr = CardManager(
        t_list, layout_mode=CardLayoutMode.WIDESCREEN_16_9, show_text=True
    )
    f_mgr = CardManager(f_list, layout_mode=CardLayoutMode.SQUARE_1_1, show_text=False)

    cb_true = QtWidgets.QCheckBox()
    cb_true.setChecked(True)
    cb_false = QtWidgets.QCheckBox()
    cb_false.setChecked(False)

    mw = SimpleNamespace(
        is_full_screen=False,
        isMaximized=lambda: False,
        geometry=lambda: QRect(0, 0, 1280, 720),
        saveState=lambda: QByteArray(),
        panel_visibility_state={
            "target_media": True,
            "input_faces": True,
            "jobs": True,
            "faces": True,
            "parameters": True,
        },
        targetVideosFilterImagesCheckBox=cb_true,
        targetVideosFilterVideosCheckBox=cb_true,
        targetVideosFilterWebcamsCheckBox=cb_false,
        targetVideosFilterMenuButton=cb_false,
        targetVideosList=t_list,
        inputFacesList=f_list,
        target_media_card_manager=t_mgr,
        input_faces_card_manager=f_mgr,
        target_videos={},
        input_faces={},
        target_faces={},
        merged_embeddings={},
        selected_video_button=None,
        selected_target_face_id=None,
        cur_selected_target_face_button=None,
        parameters={},
        default_parameters=SimpleNamespace(data={}),
        control={},
        markers={},
        job_marker_pairs=[],
        issue_frames_by_face={},
        dropped_frames=set(),
        last_target_media_folder_path="",
        last_input_media_folder_path="",
        loaded_embedding_filename="",
        targetVideosPathLineEdit=QtWidgets.QLineEdit(),
        inputFacesPathLineEdit=QtWidgets.QLineEdit(),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        video_processor=SimpleNamespace(
            stop_processing=MagicMock(),
            join_and_clear_threads=MagicMock(),
        ),
        quit_without_saving=False,
        last_workspace_path=tmp_path / "last_workspace.json",
        video_loader_worker=None,
        input_faces_loader_worker=None,
        tabWidget=SimpleNamespace(
            currentIndex=lambda: 0,
            count=lambda: 0,
            tabText=lambda _i: "",
        ),
        current_widget_parameters={},
        swapfacesButton=cb_false,
        editFacesButton=cb_false,
    )
    return mw


def test_close_event_saves_workspace_after_folder_load_without_shiboken_error(
    qapp, tmp_path
):
    import json
    from app.ui import main_ui

    mw = _make_minimal_saveable_window(tmp_path)
    folder = str(tmp_path / "clips")
    os.makedirs(folder, exist_ok=True)
    img_path = os.path.join(folder, "a.png")
    face_path = os.path.join(folder, "face.png")

    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.TargetMediaCardButton,
        mw.targetVideosList,
        mw.target_videos,
        _make_dummy_pixmap(),
        media_path=img_path,
        file_type="image",
        media_id="tm1",
        folder_key=folder,
    )
    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.InputFaceCardButton,
        mw.inputFacesList,
        mw.input_faces,
        _make_dummy_pixmap(),
        media_path=face_path,
        cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
        embedding_store={},
        face_id="if1",
        folder_key=folder,
    )
    mw.targetVideosList.set_folder_expansion_states({folder: False})

    # Simulate completed loader workers still referenced on main_window (the exact trigger)
    dummy_worker = MagicMock()
    dummy_worker.wait.return_value = True
    mw.video_loader_worker = dummy_worker
    mw.input_faces_loader_worker = dummy_worker

    event = QtGui.QCloseEvent()
    main_ui.MainWindow.closeEvent(mw, event)
    assert event.isAccepted()

    saved = json.loads(mw.last_workspace_path.read_text(encoding="utf-8"))
    assert saved["target_medias_data"][0]["folder_key"] == os.path.abspath(folder)
    assert saved["input_faces_data"]["if1"]["folder_key"] == os.path.abspath(folder)
    assert (
        saved["window_state_data"]["target_media_panel_state"][
            "folder_expansion_states"
        ][os.path.abspath(folder)]
        is False
    )


def test_save_workspace_tolerates_already_deleted_list_items(qapp, tmp_path):
    import json
    from app.ui.widgets.actions import save_load_actions

    mw = _make_minimal_saveable_window(tmp_path)
    folder = str(tmp_path / "deleted_test")
    img_path = os.path.join(folder, "x.png")
    face_path = os.path.join(folder, "f.png")

    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.TargetMediaCardButton,
        mw.targetVideosList,
        mw.target_videos,
        _make_dummy_pixmap(),
        media_path=img_path,
        file_type="image",
        media_id="tm_del",
        folder_key=folder,
    )
    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.InputFaceCardButton,
        mw.inputFacesList,
        mw.input_faces,
        _make_dummy_pixmap(),
        media_path=face_path,
        cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
        embedding_store={},
        face_id="if_del",
        folder_key=folder,
    )

    # Explicitly delete all C++ QListWidgetItems before saving
    mw.targetVideosList.clear()
    mw.inputFacesList.clear()

    out_file = tmp_path / "last_workspace.json"
    save_load_actions.save_current_workspace(mw, str(out_file))
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["target_medias_data"][0]["folder_key"] == os.path.abspath(folder)
    assert saved["input_faces_data"]["if_del"]["folder_key"] == os.path.abspath(folder)


# ---------------------------------------------------------------------------
# 8. Regression tests for pre-commit audit fixes
# ---------------------------------------------------------------------------


def test_qaction_triggered_bool_does_not_crash_create_embedding(
    qapp, tmp_path, monkeypatch
):
    faces_list = InputFacesListWidget()
    faces_mgr = CardManager(
        faces_list, layout_mode=CardLayoutMode.SQUARE_1_1, show_text=False
    )
    mw = SimpleNamespace(
        inputFacesList=faces_list,
        input_faces={},
        target_faces={},
        cur_selected_target_face_button=None,
        input_faces_card_manager=faces_mgr,
        scan_issue_worker=None,
    )
    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.InputFaceCardButton,
        faces_list,
        mw.input_faces,
        _make_dummy_pixmap(),
        media_path=str(tmp_path / "f1.png"),
        cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
        embedding_store={},
        face_id="f1",
    )
    btn = mw.input_faces["f1"]

    shown_messages = []
    monkeypatch.setattr(
        widget_components.common_widget_actions,
        "create_and_show_messagebox",
        lambda *args, **kwargs: shown_messages.append(args),
    )

    action = QtGui.QAction("Create embedding from selected faces")
    action.triggered.connect(btn.create_embedding_from_selected_faces)
    action.trigger()  # emits triggered(False)
    assert len(shown_messages) == 1
    assert shown_messages[0][3] is mw


def test_sortable_list_descending_tie_break_ungroup_and_case_keys(qapp, tmp_path):
    lw = TargetVideosListWidget()
    f_upper = str(tmp_path / "Clips")
    f_lower = f_upper.lower() if os.name == "nt" else f_upper

    # Additive totals should accumulate cleanly without producing loaded > total
    lw.initialize_folder_totals([(f_upper, 2)], additive=True)
    i1 = _make_media_item(os.path.join(f_upper, "dup.png"), "image", f_upper, 640, 480)
    i2 = _make_media_item(os.path.join(f_lower, "dup.png"), "image", f_lower, 640, 480)
    lw.add_streamed_items_batch([i1, i2])
    lw.initialize_folder_totals([(f_lower, 1)], additive=True)

    headers = lw.folder_header_items()
    assert len(headers) == 1
    assert headers[0].totalCount() == 3

    # Strict weak ordering must hold in descending order for identical keys
    assert i1.compare_with(i2, SortingMode.FileName, descending=True) is False
    assert i2.compare_with(i1, SortingMode.FileName, descending=True) is False
    lw.apply_sort(SortingMode.FileName, QtCore.Qt.SortOrder.DescendingOrder)
    assert len(lw.folder_header_items()) == 1

    # Disabling grouping removes all headers cleanly; re-enabling restores them without duplication
    lw.setGroupByFolder(False)
    assert len(lw.folder_header_items()) == 0
    assert lw.count() == 2

    lw.setGroupByFolder(True)
    assert len(lw.folder_header_items()) == 1
    assert lw.item(0) is lw.folder_header_items()[0]
    assert lw.count() == 3


def test_upward_shift_selection_and_duplicate_prevention(qapp, tmp_path):
    faces_list = InputFacesListWidget()
    faces_mgr = CardManager(
        faces_list, layout_mode=CardLayoutMode.SQUARE_1_1, show_text=False
    )
    mw = SimpleNamespace(
        inputFacesList=faces_list,
        input_faces={},
        target_faces={},
        cur_selected_target_face_button=None,
        input_faces_card_manager=faces_mgr,
    )
    folder = str(tmp_path / "faces")
    for idx in range(1, 5):
        fpath = os.path.join(folder, f"f{idx}.png")
        list_view_actions.add_media_thumbnail_button(
            mw,
            widget_components.InputFaceCardButton,
            faces_list,
            mw.input_faces,
            _make_dummy_pixmap(),
            media_path=fpath,
            cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
            embedding_store={},
            face_id=f"id{idx}",
            folder_key=folder,
        )

    # Duplicate path in the same folder should be skipped
    list_view_actions.add_media_thumbnail_button(
        mw,
        widget_components.InputFaceCardButton,
        faces_list,
        mw.input_faces,
        _make_dummy_pixmap(),
        media_path=os.path.join(folder, "f1.png"),
        cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
        embedding_store={},
        face_id="id_dup",
        folder_key=folder,
    )
    assert "id_dup" not in mw.input_faces
    assert len(faces_list.sortable_items()) == 4

    # Upward anchor detection: item 4 checked, item 1 newly checked -> anchor must be item 4's row
    b1 = mw.input_faces["id1"]
    b4 = mw.input_faces["id4"]
    b4.setChecked(True)
    b1.setChecked(True)
    assert b1.get_index_of_second_last_selected_item() == b4.get_item_position()


def test_worker_load_finished_emits_exactly_once(qapp):
    from app.ui.widgets import ui_workers

    mw = SimpleNamespace(
        control={},
        targetVideosList=TargetVideosListWidget(),
        inputFacesList=InputFacesListWidget(),
        placeholder_update_signal=MagicMock(),
    )
    t_worker = ui_workers.TargetMediaLoaderWorker(main_window=mw)
    f_worker = ui_workers.InputFacesLoaderWorker(main_window=mw)
    t_hits: list[int] = []
    f_hits: list[int] = []
    t_worker.load_finished.connect(lambda: t_hits.append(1))
    f_worker.load_finished.connect(lambda: f_hits.append(1))

    t_worker.start()
    assert t_worker.wait(5000)
    f_worker.start()
    assert f_worker.wait(5000)
    qapp.processEvents()

    assert len(t_hits) == 1
    assert len(f_hits) == 1


def test_thumbnail_batch_drain_stops_timer_without_hanging(qapp, tmp_path):
    """C1 regression: draining pending thumbnails must stop active QTimers cleanly."""
    t_list = TargetVideosListWidget()
    f_list = InputFacesListWidget()
    t_mgr = CardManager(
        t_list, layout_mode=CardLayoutMode.WIDESCREEN_16_9, show_text=True
    )
    f_mgr = CardManager(f_list, layout_mode=CardLayoutMode.SQUARE_1_1, show_text=False)

    mw = QtWidgets.QWidget()
    mw.targetVideosList = t_list
    mw.inputFacesList = f_list
    mw.target_media_card_manager = t_mgr
    mw.input_faces_card_manager = f_mgr
    mw.target_videos = {}
    mw.input_faces = {}
    mw.control = {}
    mw.placeholder_update_signal = MagicMock()

    img = QtGui.QImage(32, 18, QtGui.QImage.Format.Format_RGB888)
    img.fill(QtGui.QColor("#336699"))
    list_view_actions._queue_target_media_thumbnail(
        mw, str(tmp_path / "a.png"), img, "image", "m1", None
    )
    assert mw._target_media_batch_timer.isActive() is True

    list_view_actions._drain_target_media_thumbnails(mw)
    assert not mw._pending_target_media_thumbnails
    assert mw._target_media_batch_timer.isActive() is False
    assert list_view_actions._has_pending_target_media_thumbnail_work(mw) is False

    list_view_actions._queue_input_face_thumbnail(
        mw, str(tmp_path / "f.png"), np.zeros((8, 8, 3), dtype=np.uint8), {}, img, "f1"
    )
    assert mw._input_face_batch_timer.isActive() is True

    list_view_actions._drain_input_face_thumbnails(mw)
    assert not mw._pending_input_face_thumbnails
    assert mw._input_face_batch_timer.isActive() is False
    assert list_view_actions._has_pending_input_face_thumbnail_work(mw) is False

    # H9 regression: virtualized buttons are parented to the list (not top-level leaks)
    assert mw.target_videos["m1"].parent() is t_list
    assert mw.input_faces["f1"].parent() is f_list
    t_list.clear()
    f_list.clear()


def test_stale_worker_generation_signals_are_ignored(qapp, tmp_path):
    """H7 regression: stale thumbnail_ready signals from old generations are dropped."""
    mw = QtWidgets.QWidget()
    mw.targetVideosList = TargetVideosListWidget()
    mw.inputFacesList = InputFacesListWidget()
    mw.target_videos = {}
    mw.input_faces = {}
    mw.placeholder_update_signal = MagicMock()

    gen1 = list_view_actions._next_target_worker_gen(mw)
    gen2 = list_view_actions._next_target_worker_gen(mw)
    assert gen2 > gen1

    img = QtGui.QImage(16, 16, QtGui.QImage.Format.Format_RGB888)
    list_view_actions.add_media_thumbnail_to_target_videos_list(
        mw, str(tmp_path / "stale.png"), img, "image", "stale_id", None, generation=gen1
    )
    assert not getattr(mw, "_pending_target_media_thumbnails", None)

    list_view_actions._on_target_placeholder_update(
        mw, mw.targetVideosList, True, generation=gen1
    )
    mw.placeholder_update_signal.emit.assert_not_called()


def test_card_theme_tokens_selector_priority():
    """M14 regression: first matching selector must win in _extract_qss_block."""
    from app.ui.widgets.card_manager import CardThemeTokens

    qss = """
    InputFaceCardButton { background-color: #112233; }
    TargetMediaCardButton { background-color: #445566; }
    """
    block = CardThemeTokens._extract_qss_block(
        qss, ("InputFaceCardButton", "TargetMediaCardButton")
    )
    assert "#112233" in block
    assert "#445566" not in block


def test_add_streamed_items_batch_new_folder_preserves_preceding_folder_order(
    qapp, tmp_path
):
    """Regression: inserting a new folder header must not shift the preceding folder's append row."""
    from app.ui.widgets.sortable_widgets import FolderHeaderListWidgetItem

    folder_a = str(tmp_path / "folderA")
    folder_b = str(tmp_path / "folderB")

    lst = TargetVideosListWidget()
    lst.setGroupByFolder(True)

    # First item creates folder A, second creates folder B, third belongs to folder A again.
    it_a1 = _make_media_item(os.path.join(folder_a, "a1.mp4"), "video", folder_a)
    it_b1 = _make_media_item(os.path.join(folder_b, "b1.mp4"), "video", folder_b)
    it_a2 = _make_media_item(os.path.join(folder_a, "a2.mp4"), "video", folder_a)
    lst.add_streamed_items_batch([it_a1, it_b1, it_a2])

    rows = []
    for r in range(lst.count()):
        it = lst.item(r)
        if isinstance(it, FolderHeaderListWidgetItem):
            rows.append(("HDR", it.folderKey()))
        else:
            rows.append(("ITEM", it.fileName()))

    assert rows == [
        ("HDR", folder_a),
        ("ITEM", "a1.mp4"),
        ("ITEM", "a2.mp4"),
        ("HDR", folder_b),
        ("ITEM", "b1.mp4"),
    ]


def test_remove_target_items_releases_capture_before_send2trash(
    qapp, tmp_path, monkeypatch
):
    """Regression: deselect/cap.release must run before send2trash to avoid Windows file locks."""
    from app.ui.widgets.actions import target_videos_list_actions

    events: list[str] = []
    media_file = tmp_path / "open_video.mp4"
    media_file.write_bytes(b"fake")

    mw = QtWidgets.QWidget()
    mw.control = {"SkipClearConfirmationToggle": True}
    mw.targetVideosList = TargetVideosListWidget()
    mw.target_videos = {}
    mw.placeholder_update_signal = MagicMock()

    btn = MagicMock()
    btn.is_webcam = False
    btn.media_path = str(media_file)
    btn.media_id = "vid_1"
    btn.folder_key = ""
    btn.media_capture = MagicMock()
    btn.media_capture.release.side_effect = lambda: events.append("release")
    btn.deselect_currently_selected_video.side_effect = lambda _mw: events.append(
        "deselect"
    )
    mw.selected_video_button = btn
    mw.target_videos["vid_1"] = btn

    item = _make_media_item(str(media_file), "video", "")
    item.setCardButton(btn)
    mw.targetVideosList.addItem(item)

    monkeypatch.setattr(
        target_videos_list_actions,
        "send2trash",
        lambda path: events.append(f"trash:{path}"),
    )
    monkeypatch.setattr(
        target_videos_list_actions,
        "refresh_target_dimension_slider_bounds",
        lambda _mw: None,
    )
    monkeypatch.setattr(
        target_videos_list_actions,
        "update_target_folder_button_tooltip",
        lambda _mw: None,
    )

    target_videos_list_actions._remove_target_items(mw, [item], to_trash=True)
    assert events == ["release", f"trash:{media_file}", "deselect"]


def test_retire_loader_worker_cleans_up_when_finished_fires(qapp):
    """Regression: _retire_loader_worker must not block QThread.finished so cleanup fires."""

    class _SlowWorker(QtCore.QObject):
        thumbnail_ready = QtCore.Signal(str)
        finished = QtCore.Signal()

        def __init__(self):
            super().__init__()
            self._running = True
            self._still_running = True
            self.deleted = False

        def quit(self):
            pass

        def wait(self, _ms):
            return False

        def isRunning(self):
            return self._still_running

        def deleteLater(self):
            self.deleted = True

    mw = QtWidgets.QWidget()
    stale_calls: list[str] = []
    worker = _SlowWorker()
    worker.thumbnail_ready.connect(stale_calls.append)

    list_view_actions._retire_loader_worker(mw, worker)
    assert worker in mw._retiring_loader_workers

    # App-facing signals are disconnected, while finished remains unblocked for cleanup.
    worker.thumbnail_ready.emit("stale")
    assert stale_calls == []

    worker._still_running = False
    worker.finished.emit()
    assert worker not in mw._retiring_loader_workers
    assert worker.deleted is True


def _make_panel_harness():
    from app.ui.core.main_window import Ui_MainWindow
    from app.ui.main_ui import MainWindow

    class _PanelHarness(QtWidgets.QMainWindow, Ui_MainWindow):
        theme_changed = QtCore.Signal()

    harness = _PanelHarness()
    harness.setupUi(harness)
    harness._make_toggle_icon = MainWindow._make_toggle_icon.__get__(harness)
    harness._set_compact_control_font = MainWindow._set_compact_control_font
    return harness, MainWindow


def test_left_panels_allow_narrow_dock_width_with_flow_toolbar(qapp):
    """Both Target Media and Input Faces panels must shrink down to a single
    toolbar item's width, even when their sort/filter drawer is expanded."""
    from app.ui.widgets import sortable_widgets

    harness, MainWindow = _make_panel_harness()

    MainWindow._rebuild_target_media_panel(harness)
    MainWindow._rebuild_input_faces_panel(harness)

    harness.targetVideosSortComboBox.clear()
    for label, mode in sortable_widgets.initialize_combobox_items:
        harness.targetVideosSortComboBox.addItem(label, mode)
    harness.inputFacesSortComboBox.clear()
    for label, mode in sortable_widgets.IMAGE_SORT_COMBOBOX_ITEMS:
        harness.inputFacesSortComboBox.addItem(label, mode)

    target_container = harness.input_Target_DockWidget.widget()
    faces_container = harness.input_Faces_DockWidget.widget()
    assert target_container is not None
    assert faces_container is not None

    target_row1 = [
        harness.buttonTargetVideosPath,
        harness.targetVideosSubfoldersCheckBox,
        harness.targetVideosKeepFoldersCheckBox,
        harness.targetVideosSizeComboBox,
    ]
    faces_row1 = [
        harness.buttonInputFacesPath,
        harness.inputFacesSubfoldersCheckBox,
        harness.inputFacesKeepFoldersCheckBox,
        harness.inputFacesSizeComboBox,
    ]
    target_max_single = max(w.minimumSizeHint().width() for w in target_row1)
    target_sum = sum(w.minimumSizeHint().width() for w in target_row1)
    faces_max_single = max(w.minimumSizeHint().width() for w in faces_row1)
    faces_sum = sum(w.minimumSizeHint().width() for w in faces_row1)

    target_collapsed_w = target_container.minimumSizeHint().width()
    faces_collapsed_w = faces_container.minimumSizeHint().width()
    assert target_collapsed_w <= target_max_single + 16
    assert target_collapsed_w < target_sum // 2
    assert faces_collapsed_w <= faces_max_single + 16
    assert faces_collapsed_w < faces_sum // 2

    harness.targetVideosFilterContainer.setVisible(True)
    harness.inputFacesFilterContainer.setVisible(True)
    assert target_container.minimumSizeHint().width() <= target_max_single + 16
    assert faces_container.minimumSizeHint().width() <= faces_max_single + 16

    harness.close()


def test_panel_rebuild_synchronously_purges_old_contents_and_keeps_flow_items_valid(
    qapp,
):
    import gc
    import shiboken6

    harness, MainWindow = _make_panel_harness()
    old_target_contents = harness.dockWidgetContents
    old_faces_contents = harness.dockWidgetContents_Faces

    MainWindow._rebuild_target_media_panel(harness)
    MainWindow._rebuild_input_faces_panel(harness)

    assert not shiboken6.isValid(old_target_contents)
    assert not shiboken6.isValid(old_faces_contents)

    flow_layouts = [
        harness._target_media_toolbar_layout,
        harness._target_media_type_filter_layout,
        harness._input_faces_toolbar_layout,
    ]
    assert all(isinstance(fl, widget_components.FlowLayout) for fl in flow_layouts)

    for _ in range(3):
        qapp.processEvents()
        gc.collect()

    for fl in flow_layouts:
        assert shiboken6.isValid(fl)
        assert fl.count() > 0
        for idx, item in enumerate(fl._item_list):
            assert shiboken6.isValid(item)
            assert shiboken6.ownedByPython(item)
            assert fl.itemAt(idx) is item
        assert fl.minimumSize().width() >= 0
        assert fl.heightForWidth(220) >= 0

    assert widget_components.FlowLayout.setGeometry in (
        widget_components.FlowLayout._SHIBOKEN_OVERRIDE_REFS
    )
    assert widget_components.FlowLayout.minimumSize in (
        widget_components.FlowLayout._SHIBOKEN_OVERRIDE_REFS
    )

    harness.close()


# ---------------------------------------------------------------------------
# 9. InputFacesLoaderWorker & card_actions (VR find, clear/reaging, removed threshold)
# ---------------------------------------------------------------------------


def test_input_faces_loader_ignores_landmark_refinement_and_bytetrack(qapp, tmp_path):
    import cv2
    import torch
    from app.ui.widgets import ui_workers

    img_path = tmp_path / "portrait.png"
    sample_bgr = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), sample_bgr)

    detect_calls: list[dict] = []
    recognize_calls: list[dict] = []
    raw_kps_5 = np.array(
        [[20.0, 22.0], [44.0, 22.0], [32.0, 34.0], [24.0, 46.0], [40.0, 46.0]],
        dtype=np.float32,
    )

    def _fake_run_detect(_img, detect_mode, **kwargs):
        detect_calls.append({"detect_mode": detect_mode, **kwargs})
        return (
            np.array([[10, 10, 54, 54]], dtype=np.float32),
            np.array([raw_kps_5]),
            np.array([raw_kps_5]),
        )

    def _fake_run_recognize_direct(_img, face_kps, _similarity_type, model_name):
        recognize_calls.append({"kps": face_kps.copy(), "model": model_name})
        return (
            np.ones(512, dtype=np.float32),
            torch.zeros((112, 112, 3), dtype=torch.uint8),
        )

    mw = SimpleNamespace(
        control={
            "DetectorModelSelection": "RetinaFace",
            "DetectorScoreSlider": 50,
            "LandmarkDetectToggle": True,
            "LandmarkDetectModelSelection": "203",
            "LandmarkDetectScoreSlider": 50,
            "DetectFromPointsToggle": True,
            "FaceTrackingEnableToggle": True,
            "AutoRotationToggle": False,
            "RecognitionModelSelection": "Inswapper128ArcFace",
        },
        models_processor=SimpleNamespace(device="cpu"),
        inputFacesList=QtWidgets.QListWidget(),
        function_worker=SimpleNamespace(
            run_detect=_fake_run_detect,
            run_recognize_direct=_fake_run_recognize_direct,
        ),
    )

    emitted: list[tuple] = []
    worker = ui_workers.InputFacesLoaderWorker(
        main_window=mw,
        folder_name=False,
        files_list=[str(img_path)],
        face_ids=["face_1"],
    )
    worker.thumbnail_ready.connect(lambda *args: emitted.append(args))
    worker.run()
    qapp.processEvents()

    assert len(detect_calls) == 1
    assert detect_calls[0]["detect_mode"] == "RetinaFace"
    assert detect_calls[0]["use_landmark_detection"] is False
    assert detect_calls[0]["bypass_bytetrack"] is True
    assert len(recognize_calls) == 1
    assert np.allclose(recognize_calls[0]["kps"], raw_kps_5)
    assert len(emitted) == 1
    assert np.allclose(emitted[0][2]["kps_5"], raw_kps_5)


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
def test_input_faces_loader_always_uses_retinaface_with_auto_rotation(
    qapp, tmp_path, selected_detector
):
    """Input face loading always uses RetinaFace (never bbox-only VR180 or drifted
    video detectors) and passes 90/180/270-deg rotation angles when AutoRotationToggle is on."""
    import cv2
    import torch
    from app.ui.widgets import ui_workers, widget_components as wc

    img_path = tmp_path / f"rotated_{selected_detector.replace(' ', '_')}.png"
    sample_bgr = np.full((80, 64, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), sample_bgr)

    detect_calls: list[dict] = []
    raw_kps_5 = np.array(
        [[20.0, 22.0], [44.0, 22.0], [32.0, 34.0], [24.0, 46.0], [40.0, 46.0]],
        dtype=np.float32,
    )

    def _fake_run_detect(_img, detect_mode, **kwargs):
        detect_calls.append({"detect_mode": detect_mode, **kwargs})
        return (
            np.array([[10, 10, 54, 54]], dtype=np.float32),
            np.array([raw_kps_5]),
            np.array([raw_kps_5]),
        )

    def _fake_run_recognize_direct(_img, _face_kps, _similarity_type, _model_name):
        return (
            np.ones(512, dtype=np.float32),
            torch.zeros((112, 112, 3), dtype=torch.uint8),
        )

    mw = SimpleNamespace(
        control={
            "DetectorModelSelection": selected_detector,
            "DetectorInputSizeSelection": "640",
            "DetectorScoreSlider": 50,
            "AutoRotationToggle": True,
            "RecognitionModelSelection": "Inswapper128ArcFace",
        },
        models_processor=SimpleNamespace(device="cpu"),
        inputFacesList=QtWidgets.QListWidget(),
        function_worker=SimpleNamespace(
            run_detect=_fake_run_detect,
            run_recognize_direct=_fake_run_recognize_direct,
        ),
    )

    worker = ui_workers.InputFacesLoaderWorker(
        main_window=mw,
        folder_name=False,
        files_list=[str(img_path)],
        face_ids=["face_rot"],
    )
    worker.run()
    qapp.processEvents()

    assert len(detect_calls) == 1
    assert detect_calls[0]["detect_mode"] == "RetinaFace"
    assert detect_calls[0]["input_size"] == (640, 640)
    assert detect_calls[0]["rotation_angles"] == [0, 90, 180, 270]
    assert detect_calls[0]["use_landmark_detection"] is False
    assert detect_calls[0]["bypass_bytetrack"] is True

    # Lazy input-face alignment fallbacks (FFHQ crop & ensure_embedding) also use RetinaFace
    detect_calls.clear()
    btn = wc.InputFaceCardButton.__new__(wc.InputFaceCardButton)
    btn.main_window = mw
    btn.face_id = "face_rot"
    btn.media_path = str(img_path)
    btn.cropped_face = np.full((112, 112, 3), 128, dtype=np.uint8)
    btn.embedding_store = {}
    wc.prepare_input_face_pil_512_ffhq(btn, mw)
    assert len(detect_calls) == 1
    assert detect_calls[0]["detect_mode"] == "RetinaFace"
    assert detect_calls[0]["rotation_angles"] == [0, 90, 180, 270]

    detect_calls.clear()
    btn.embedding_store = {}
    btn.ensure_embedding("Inswapper128ArcFace")
    assert len(detect_calls) == 1
    assert detect_calls[0]["detect_mode"] == "RetinaFace"
    assert detect_calls[0]["rotation_angles"] == [0, 90, 180, 270]


def test_find_target_faces_uses_vr_detection_when_vr_mode_enabled(qapp):
    from unittest.mock import patch
    import torch
    from app.processors.video_utils.vr_detection import VRFaceDetection
    from app.ui.widgets.actions import card_actions

    fake_emb = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    fake_thumb = torch.full((64, 64, 3), 128, dtype=torch.uint8)
    fake_crop = torch.full((3, 512, 512), 128, dtype=torch.uint8)
    kps_5 = np.array(
        [[180, 200], [320, 200], [250, 260], [200, 330], [300, 330]], dtype=np.float32
    )
    fake_det = VRFaceDetection(
        bbox=np.array([10.0, 10.0, 100.0, 100.0], dtype=np.float32),
        kps_5=kps_5,
        cropped_face_rgb_chw=fake_crop,
        embeddings={"Inswapper128ArcFace": fake_emb},
        theta=-90.0,
        phi=0.0,
        fov=60.0,
        is_left_eye=True,
        score=0.95,
        cropped_thumbnail_hwc=fake_thumb,
    )

    added_cards: list[dict] = []

    def fake_add_card(_mw, face_img, emb_store, q_image, face_id):
        added_cards.append(
            {
                "shape": face_img.shape,
                "emb_store": emb_store,
                "face_id": face_id,
                "q_image_valid": not q_image.isNull(),
            }
        )

    main_window = SimpleNamespace(
        control={
            "VR180ModeEnableToggle": True,
            "VR180EyeModeSelection": "Both Eyes",
            "VRProjectionSelection": "Equirectangular",
            "VRCoverageSlider": 180,
            "VR180TileDetectionToggle": False,
            "VR180MaxFOVSlider": 120,
            "VR180CropResolutionSelection": "512",
            "DetectorModelSelection": "RetinaFace",
            "MaxFacesToDetectSlider": 10,
            "DetectorScoreSlider": 50,
            "LandmarkDetectModelSelection": "203",
            "LandmarkDetectScoreSlider": 50,
            "LandmarkMeanEyesToggle": False,
            "RecognitionModelSelection": "Inswapper128ArcFace",
        },
        video_processor=SimpleNamespace(
            media_path="vr_test.png",
            file_type="image",
            media_capture=None,
            processing=False,
        ),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            run_detect=MagicMock(
                side_effect=AssertionError("raw run_detect must not run in VR mode")
            ),
            findCosineDistance=lambda _a, _b: 0.0,
        ),
        target_faces={},
        parameters={},
        selected_target_face_id=None,
        _removed_target_face_embeddings=[],
    )

    with (
        patch(
            "app.ui.widgets.actions.video_control_actions.block_if_issue_scan_active",
            return_value=False,
        ),
        patch.object(
            main_window.video_processor,
            "read_target_image",
            create=True,
            return_value=np.zeros((160, 320, 3), dtype=np.uint8),
        ),
        patch(
            "app.processors.video_utils.vr_detection.detect_and_embed_vr_faces",
            return_value=[fake_det],
        ) as mock_vr_detect,
        patch(
            "app.ui.widgets.actions.card_actions.list_view_actions.add_media_thumbnail_to_target_faces_list",
            side_effect=fake_add_card,
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.refresh_frame"
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.update_gpu_memory_progressbar"
        ),
        patch(
            "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
        ),
    ):
        card_actions.find_target_faces(main_window)

    mock_vr_detect.assert_called_once()
    assert mock_vr_detect.call_args.kwargs["deduplicate_stereo"] is True
    assert len(added_cards) == 1
    assert added_cards[0]["shape"] == (64, 64, 3)
    assert added_cards[0]["q_image_valid"] is True
    np.testing.assert_array_equal(
        added_cards[0]["emb_store"]["Inswapper128ArcFace"], fake_emb
    )


def test_find_target_faces_removed_face_threshold_uses_60_on_0_100_scale(qapp):
    from unittest.mock import patch
    import torch
    from app.ui.widgets.actions import card_actions

    removed_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    face_keep_emb = np.array(
        [0.0, 1.0, 0.0, 0.0], dtype=np.float32
    )  # sim=45.0 (< 60.0)
    face_skip_emb = np.array(
        [0.9, 0.1, 0.0, 0.0], dtype=np.float32
    )  # sim=75.0 (>= 60.0)
    kps_2 = np.zeros((2, 5, 2), dtype=np.float32)
    thumb = torch.full((32, 32, 3), 100, dtype=torch.uint8)

    rec_embs = iter([face_keep_emb, face_skip_emb])

    def _fake_cosine(_a, b):
        return 75.0 if float(b[0]) > 0.5 else 45.0

    added_embs: list[np.ndarray] = []

    main_window = SimpleNamespace(
        control={
            "VR180ModeEnableToggle": False,
            "DetectorModelSelection": "RetinaFace",
            "MaxFacesToDetectSlider": 10,
            "DetectorScoreSlider": 50,
            "LandmarkDetectToggle": False,
            "LandmarkDetectModelSelection": "203",
            "LandmarkDetectScoreSlider": 50,
            "LandmarkMeanEyesToggle": False,
            "DetectFromPointsToggle": False,
            "AutoRotationToggle": False,
            "RecognitionModelSelection": "Inswapper128ArcFace",
            "SimilarityTypeSelection": "Opal",
        },
        video_processor=SimpleNamespace(
            media_path="test.png",
            file_type="image",
            media_capture=None,
            processing=False,
        ),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            run_detect=lambda *_a, **_k: (
                np.array([[0, 0, 50, 50], [60, 0, 110, 50]], dtype=np.float32),
                kps_2,
                kps_2,
            ),
            run_recognize_direct=lambda *_a, **_k: (next(rec_embs), thumb),
            findCosineDistance=_fake_cosine,
        ),
        target_faces={},
        parameters={},
        selected_target_face_id=None,
        _removed_target_face_embeddings=[removed_emb],
    )

    with (
        patch(
            "app.ui.widgets.actions.video_control_actions.block_if_issue_scan_active",
            return_value=False,
        ),
        patch.object(
            main_window.video_processor,
            "read_target_image",
            create=True,
            return_value=np.zeros((128, 128, 3), dtype=np.uint8),
        ),
        patch(
            "app.ui.widgets.actions.card_actions.list_view_actions.add_media_thumbnail_to_target_faces_list",
            side_effect=lambda _mw, _img, store, _q, _fid: added_embs.append(
                store["Inswapper128ArcFace"]
            ),
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.refresh_frame"
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.update_gpu_memory_progressbar"
        ),
        patch(
            "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
        ),
    ):
        card_actions.find_target_faces(main_window)

    # 45.0 (< 60.0) must be kept; 75.0 (>= 60.0) must be skipped
    assert len(added_embs) == 1
    np.testing.assert_array_equal(added_embs[0], face_keep_emb)


def test_clear_target_faces_and_reaging_guards(qapp, monkeypatch):
    from app.ui.widgets.actions import (
        card_actions,
        common_actions,
        control_actions,
        video_control_actions,
    )

    monkeypatch.setattr(
        common_actions,
        "set_widgets_values_using_face_id_parameters",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(common_actions, "refresh_frame", lambda *_a, **_k: None)
    monkeypatch.setattr(
        video_control_actions,
        "update_scan_review_button_states",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *_a, **_k: False
    )

    mw = SimpleNamespace(
        target_faces={},
        parameters={},
        targetFacesList=MagicMock(),
        cur_selected_target_face_button=MagicMock(),
        current_kv_tensors_map={"k": "v"},
        selected_target_face_id="f1",
        video_processor=SimpleNamespace(ui_state_is_dirty=False, processing=False),
        swapfacesButton=MagicMock(isChecked=MagicMock(return_value=True)),
    )
    card_actions.clear_target_faces(mw, refresh_frame=False)
    assert mw.cur_selected_target_face_button is None
    assert mw.current_kv_tensors_map is None

    mw.cur_selected_target_face_button = None
    control_actions.apply_face_reaging(mw)
    control_actions.handle_face_reaging_toggle_change(mw, False)

    mw.cur_selected_target_face_button = False
    control_actions.apply_face_reaging(mw)
    control_actions.handle_face_reaging_toggle_change(mw, False)


def test_find_target_faces_bypasses_bytetrack_and_uses_valid_fallback_defaults(
    monkeypatch,
):
    from app.ui.widgets.actions import card_actions, video_control_actions

    monkeypatch.setattr(
        video_control_actions, "block_if_issue_scan_active", lambda *_a, **_k: False
    )
    captured_calls: list[tuple[tuple, dict]] = []

    def _fake_run_detect(*args, **kwargs):
        captured_calls.append((args, kwargs))
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            [],
        )

    mw = SimpleNamespace(
        loading_new_media=False,
        video_processor=SimpleNamespace(
            media_path="sample.png",
            read_target_image=lambda _p: np.zeros((64, 64, 3), dtype=np.uint8),
            file_type="image",
            media_capture=None,
            processing=False,
            current_frame=np.zeros((64, 64, 3), dtype=np.uint8),
            process_current_frame=lambda **_k: None,
        ),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(run_detect=_fake_run_detect),
        control={
            "RecognitionModelSelection": "Inswapper128ArcFace",
            "DetectorInputSizeSelection": "640",
        },
        target_faces={},
        parameters={},
        _removed_target_face_embeddings=[],
    )
    card_actions.find_target_faces(mw)

    assert len(captured_calls) == 1
    args, kwargs = captured_calls[0]
    assert args[1] == "RetinaFace"
    assert kwargs["max_num"] == 20
    assert kwargs["landmark_detect_mode"] == "203"
    assert kwargs["bypass_bytetrack"] is True
    assert kwargs["input_size"] == (640, 640)


def test_target_face_card_button_caches_thread_safe_display_name(qapp):
    list_widget = QtWidgets.QListWidget()
    mw = SimpleNamespace(
        targetFacesList=list_widget,
        target_faces={},
        parameters={"uuid-1234": {"initialized": True}},
        selected_target_face_id=None,
        control={},
        default_parameters=SimpleNamespace(data={}),
        current_widget_parameters=SimpleNamespace(data={}),
    )
    item = QtWidgets.QListWidgetItem()
    list_widget.addItem(item)
    btn = widget_components.TargetFaceCardButton(
        media_path="",
        cropped_face=np.zeros((16, 16, 3), dtype=np.uint8),
        embedding_store={},
        face_id="uuid-1234",
        main_window=mw,
        parent=list_widget,
    )
    btn.list_item = item
    btn.list_widget = list_widget
    list_widget.setItemWidget(item, btn)

    assert btn.display_name == ""
    btn.refresh_display_label()
    assert btn.display_name == "Face 1"
    assert btn.display_label.text() == "Face 1"


def _make_similar_two_face_find_env():
    import torch

    # Two distinct people in the same frame whose ArcFace similarity is ~64.35% (>= 60%)
    emb_left = np.array([1.0, 0.0], dtype=np.float32)
    emb_right = np.array([0.287, 0.958], dtype=np.float32)
    kps_2 = np.array(
        [
            [[20, 20], [40, 20], [30, 30], [22, 42], [38, 42]],
            [[120, 20], [140, 20], [130, 30], [122, 42], [138, 42]],
        ],
        dtype=np.float32,
    )
    thumb = torch.full((32, 32, 3), 100, dtype=torch.uint8)

    def _cosine_pct(v1, v2):
        a = np.asarray(v1, dtype=np.float64).ravel()
        b = np.asarray(v2, dtype=np.float64).ravel()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        return float(100.0 - (1.0 - cos) * 50.0)

    def _add_card(mw, _img, emb_store, _q, face_id):
        btn = SimpleNamespace(
            face_id=face_id,
            embedding_store=dict(emb_store),
            get_embedding=lambda m, _s=dict(emb_store): _s[m],
            click=lambda: None,
        )
        mw.target_faces[face_id] = btn
        mw.parameters[face_id] = {"SimilarityThresholdSlider": 60.0}

    return emb_left, emb_right, kps_2, thumb, _cosine_pct, _add_card


def test_find_target_faces_adds_both_similar_faces_in_same_frame(qapp):
    from unittest.mock import patch
    from app.ui.widgets.actions import card_actions

    emb_left, emb_right, kps_2, thumb, _cosine_pct, _add_card = (
        _make_similar_two_face_find_env()
    )
    assert _cosine_pct(emb_left, emb_right) > 64.0

    rec_embs = iter([emb_left, emb_right])
    main_window = SimpleNamespace(
        control={
            "VR180ModeEnableToggle": False,
            "DetectorModelSelection": "RetinaFace",
            "MaxFacesToDetectSlider": 20,
            "DetectorScoreSlider": 50,
            "LandmarkDetectToggle": False,
            "LandmarkDetectModelSelection": "203",
            "LandmarkDetectScoreSlider": 50,
            "LandmarkMeanEyesToggle": False,
            "DetectFromPointsToggle": False,
            "AutoRotationToggle": False,
            "RecognitionModelSelection": "Inswapper128ArcFace",
        },
        video_processor=SimpleNamespace(
            media_path="two_people.png",
            file_type="image",
            media_capture=None,
            processing=False,
        ),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            run_detect=lambda *_a, **_k: (
                np.array([[10, 10, 50, 50], [110, 10, 150, 50]], dtype=np.float32),
                kps_2,
                kps_2,
            ),
            run_recognize_direct=lambda *_a, **_k: (next(rec_embs), thumb),
            findCosineDistance=_cosine_pct,
        ),
        target_faces={},
        parameters={},
        default_parameters={"SimilarityThresholdSlider": 60.0},
        selected_target_face_id=None,
        _removed_target_face_embeddings=[],
    )

    with (
        patch(
            "app.ui.widgets.actions.video_control_actions.block_if_issue_scan_active",
            return_value=False,
        ),
        patch.object(
            main_window.video_processor,
            "read_target_image",
            create=True,
            return_value=np.zeros((128, 200, 3), dtype=np.uint8),
        ),
        patch(
            "app.ui.widgets.actions.card_actions.list_view_actions.add_media_thumbnail_to_target_faces_list",
            side_effect=_add_card,
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.refresh_frame"
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.update_gpu_memory_progressbar"
        ),
        patch(
            "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
        ),
    ):
        card_actions.find_target_faces(main_window, clear_removed_faces=True)

    assert len(main_window.target_faces) == 2


def test_merge_suppresses_all_matching_detections_of_a_removed_face():
    from app.ui.widgets.actions.card_actions import select_new_faces_for_target_list

    faces = [[None, "left"], [None, "right"]]
    worker = SimpleNamespace(findCosineDistance=lambda *_: 70.0)
    args = (faces, {}, {}, {}, ["removed"], "model", worker)
    assert not select_new_faces_for_target_list(*args, merge_similarity_threshold=65)
    assert (
        select_new_faces_for_target_list(*args, merge_similarity_threshold=80) == faces
    )
    assert len(select_new_faces_for_target_list(*args)) == 1


def test_find_faces_merge_uses_live_threshold_for_existing_cards():
    from app.ui.widgets.actions.card_actions import select_new_faces_for_target_list

    emb, other, *_ = _make_similar_two_face_find_env()
    target = SimpleNamespace(face_id="t", get_embedding=lambda _model: emb)
    params = {"t": {"SimilarityThresholdSlider": 60}}
    args = (
        [[None, other]],
        {"t": target},
        params,
        {},
        [],
        "model",
        SimpleNamespace(findCosineDistance=lambda *_: 70.0),
    )
    assert (
        len(select_new_faces_for_target_list(*args, merge_similarity_threshold=80)) == 1
    )
    assert not select_new_faces_for_target_list(*args)
    assert params["t"]["SimilarityThresholdSlider"] == 60


def test_find_target_faces_adds_second_similar_face_when_first_already_exists(qapp):
    from unittest.mock import patch
    from app.ui.widgets.actions import card_actions

    emb_left, emb_right, kps_2, thumb, _cosine_pct, _add_card = (
        _make_similar_two_face_find_env()
    )
    existing_f1 = SimpleNamespace(
        face_id="existing-f1",
        embedding_store={"Inswapper128ArcFace": emb_left},
        get_embedding=lambda m: {"Inswapper128ArcFace": emb_left}[m],
        click=lambda: None,
    )
    main_window = SimpleNamespace(
        control={
            "VR180ModeEnableToggle": False,
            "DetectorModelSelection": "RetinaFace",
            "MaxFacesToDetectSlider": 20,
            "DetectorScoreSlider": 50,
            "LandmarkDetectToggle": False,
            "LandmarkDetectModelSelection": "203",
            "LandmarkDetectScoreSlider": 50,
            "LandmarkMeanEyesToggle": False,
            "DetectFromPointsToggle": False,
            "AutoRotationToggle": False,
            "RecognitionModelSelection": "Inswapper128ArcFace",
        },
        video_processor=SimpleNamespace(
            media_path="two_people.png",
            file_type="image",
            media_capture=None,
            processing=False,
        ),
        models_processor=SimpleNamespace(device="cpu"),
        function_worker=SimpleNamespace(
            run_detect=lambda *_a, **_k: (
                np.array([[10, 10, 50, 50], [110, 10, 150, 50]], dtype=np.float32),
                kps_2,
                kps_2,
            ),
            run_recognize_direct=None,
            findCosineDistance=_cosine_pct,
        ),
        target_faces={"existing-f1": existing_f1},
        parameters={"existing-f1": {"SimilarityThresholdSlider": 60.0}},
        default_parameters={"SimilarityThresholdSlider": 60.0},
        selected_target_face_id="existing-f1",
        _removed_target_face_embeddings=[],
    )

    with (
        patch(
            "app.ui.widgets.actions.video_control_actions.block_if_issue_scan_active",
            return_value=False,
        ),
        patch.object(
            main_window.video_processor,
            "read_target_image",
            create=True,
            return_value=np.zeros((128, 200, 3), dtype=np.uint8),
        ),
        patch(
            "app.ui.widgets.actions.card_actions.list_view_actions.add_media_thumbnail_to_target_faces_list",
            side_effect=_add_card,
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.refresh_frame"
        ),
        patch(
            "app.ui.widgets.actions.card_actions.common_widget_actions.update_gpu_memory_progressbar"
        ),
        patch(
            "app.ui.widgets.actions.video_control_actions.update_scan_review_button_states"
        ),
    ):
        # Pass 1: existing Face 1 claims emb_left (100%); emb_right (64.35%) is added as Face 2
        rec_pass_1 = iter([emb_left, emb_right])
        main_window.function_worker.run_recognize_direct = lambda *_a, **_k: (
            next(rec_pass_1),
            thumb,
        )
        card_actions.find_target_faces(main_window, clear_removed_faces=True)
        assert len(main_window.target_faces) == 2

        # Pass 2: clicking Find Faces again on the same frame adds 0 duplicates
        rec_pass_2 = iter([emb_left, emb_right])
        main_window.function_worker.run_recognize_direct = lambda *_a, **_k: (
            next(rec_pass_2),
            thumb,
        )
        card_actions.find_target_faces(main_window, clear_removed_faces=True)
        assert len(main_window.target_faces) == 2


def test_target_list_warm_thumbnail_queries_source_once(qapp, tmp_path, monkeypatch):
    from app.ui.widgets.ui_workers import TargetMediaLoaderWorker

    path = tmp_path / "warm.png"
    path.write_bytes(b"fixture")
    manager = ThumbnailManager(thumbnail_dir=tmp_path / "thumbs")
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    manager.create_thumbnail(frame, path, metadata=MediaMetadata(48, 32, 1))
    window = SimpleNamespace(control={}, thumbnail_manager=manager)
    worker = TargetMediaLoaderWorker(window)
    ready = MagicMock()
    worker.thumbnail_ready.connect(ready)

    real_stat = os.stat
    source_calls = []

    def stat(source, *args, **kwargs):
        if isinstance(source, (str, os.PathLike)) and os.fspath(source) == str(path):
            source_calls.append(source)
        return real_stat(source, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    worker._process_media_concurrently([(str(path), "id", str(tmp_path))])

    ready.assert_called_once()
    assert source_calls == [str(path)]
