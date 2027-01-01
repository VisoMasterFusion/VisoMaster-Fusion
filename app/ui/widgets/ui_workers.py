import copy
import uuid
from collections import deque
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Optional, Set
import traceback
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

import torch
import numpy
from PySide6 import QtCore as qtc
from PySide6.QtGui import QImage

from app.helpers import miscellaneous as misc_helpers
from app.processors.utils import grouped_launch
from app.processors.utils.faceutil import FaceAlignmentError
from app.ui.widgets.actions import common_actions as common_widget_actions
from app.ui.widgets.actions import filter_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


def _iter_bounded_futures(
    executor: ThreadPoolExecutor,
    fn,
    entries: List[Tuple[str, str, str]],
    *,
    max_in_flight: int,
    is_running,
):
    """Yields results in input order with bounded submission and responsive cancellation."""
    pending: deque = deque()
    it = iter(entries)

    def _fill() -> None:
        while len(pending) < max_in_flight and is_running():
            try:
                entry = next(it)
            except StopIteration:
                break
            pending.append(executor.submit(fn, *entry))

    try:
        _fill()
        while pending and is_running():
            head = pending[0]
            while not head.done():
                if not is_running():
                    return
                wait({head}, timeout=0.05)
            pending.popleft()
            if not is_running():
                return
            yield head.result()
            _fill()
    finally:
        for fut in pending:
            fut.cancel()


class TargetMediaLoaderWorker(qtc.QThread):
    # Define signals to emit when loading is done or if there are updates - changed to QImage
    thumbnail_ready = qtc.Signal(
        str, QImage, str, str, object
    )  # media path, QImage, file_type, media_id, MediaMetadata|None
    webcam_thumbnail_ready = qtc.Signal(str, QImage, str, str, int, int)
    folders_discovered = qtc.Signal(object)  # list[tuple[str, int]]
    file_skipped = qtc.Signal(str)  # folder_key
    placeholder_update = qtc.Signal(object, bool)  # list_widget, active
    load_finished = (
        qtc.Signal()
    )  # Distinct from QThread.finished to avoid double emission

    def __init__(
        self,
        main_window: "MainWindow",
        folder_name=False,
        files_list=None,
        media_ids=None,
        sort_files_list_by_name=True,
        metadata_enabled=None,
        webcam_mode=False,
        folders_list: Optional[List[str]] = None,
        folder_keys: Optional[List[str]] = None,
        virtual_folder_key: Optional[str] = None,
        recursive: Optional[bool] = None,
        existing_keys: Optional[Set[Tuple[str, str]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.main_window = main_window
        self.folder_name = folder_name
        self.folders_list = list(folders_list) if folders_list else []
        self.files_list = list(files_list) if files_list else []
        self.media_ids = list(media_ids) if media_ids else []
        self.folder_keys = list(folder_keys) if folder_keys else []
        self.virtual_folder_key = virtual_folder_key
        self.sort_files_list_by_name = sort_files_list_by_name
        self.existing_keys: Set[Tuple[str, str]] = (
            set(existing_keys) if existing_keys else set()
        )

        # Always-on lightweight metadata probing by default (cached in v3 thumbnails)
        if metadata_enabled is None:
            metadata_enabled = True
        self.metadata_enabled = bool(metadata_enabled)

        self.webcam_mode = webcam_mode
        self._running = True  # Flag to control the running state
        self.control_snapshot = (
            main_window.control.copy() if getattr(main_window, "control", None) else {}
        )
        if recursive is not None:
            self.recursive = bool(recursive)
        else:
            self.recursive = bool(
                self.control_snapshot.get("TargetMediaFolderRecursiveToggle", False)
            )

        print(
            f"[INFO] TargetMediaLoaderWorker initialized. Metadata extraction: "
            f"{self.metadata_enabled}, recursive: {self.recursive}"
        )

    def run(self):
        grouped_launch.ignore_recordings()
        started = time.perf_counter() if os.getenv("VMF_MEDIA_TIMING") == "1" else None
        self.media_timing_started_at = started
        self.media_timing_first_batch_logged = False
        try:
            folders_to_load: List[str] = []
            if self.folders_list:
                folders_to_load.extend(self.folders_list)
            elif self.folder_name and isinstance(self.folder_name, str):
                folders_to_load.append(self.folder_name)

            if self._running and (folders_to_load or self.files_list):
                self._load_folders_and_files(folders_to_load, self.files_list)
            if self._running and self.webcam_mode:
                self.load_webcams()
        except Exception as exc:
            print(f"[ERROR] Error in TargetMediaLoaderWorker: {exc}")
            traceback.print_exc()
        finally:
            if started is not None:
                elapsed_ms = (time.perf_counter() - started) * 1000
                print(
                    f"[TIMING] media_list.worker_done ms={elapsed_ms:.1f} cancelled={not self._running}"
                )
            self.load_finished.emit()

    def _iter_sorted_recursive_media_files(self, folder_name: str):
        for dirpath, dirnames, filenames in os.walk(folder_name, topdown=True):
            if not self._running:
                return
            dirnames.sort(key=str.lower)
            for filename in sorted(filenames, key=str.lower):
                if not self._running:
                    return
                media_file_path = os.path.abspath(os.path.join(dirpath, filename))
                if misc_helpers.get_file_type(media_file_path):
                    yield media_file_path

    def _scan_single_folder_media(self, folder_name: str) -> List[str]:
        if self.recursive:
            return list(self._iter_sorted_recursive_media_files(folder_name))
        video_files = misc_helpers.get_video_files(folder_name, False)
        image_files = misc_helpers.get_image_files(folder_name, False)
        media_files = [
            os.path.abspath(os.path.join(folder_name, f))
            for f in (video_files + image_files)
        ]
        media_files.sort(key=lambda x: os.path.basename(str(x)).lower())
        return media_files

    def load_videos_and_images_from_folder(self, folder_name: str) -> None:
        self._load_folders_and_files([folder_name], [])

    def load_videos_and_images_from_folders(self, folders_list: List[str]) -> None:
        self._load_folders_and_files(folders_list, [])

    def load_videos_and_images_from_files_list(self, files_list: List[str]) -> None:
        self._load_folders_and_files([], files_list)

    def _load_folders_and_files(
        self, folders_list: List[str], files_list: List[str]
    ) -> None:
        self.placeholder_update.emit(self.main_window.targetVideosList, True)

        paired_entries: List[Tuple[str, str, str]] = []
        folder_counts: Dict[str, int] = {}
        seen_entries: set[Tuple[str, str]] = set(self.existing_keys)
        media_id_idx = 0

        for raw_folder in folders_list:
            if not self._running:
                break
            if not raw_folder or not os.path.isdir(raw_folder):
                continue
            media_files = self._scan_single_folder_media(raw_folder)
            print(
                f"[INFO] TargetMediaLoaderWorker: Preparing thumbnails from folder '{raw_folder}'. "
                f"Total media count: {len(media_files)}, Metadata extraction enabled: {self.metadata_enabled}."
            )
            for media_path in media_files:
                if not self._running:
                    break
                abs_path = os.path.abspath(str(media_path))
                folder_key = (
                    self.virtual_folder_key
                    if self.virtual_folder_key is not None
                    else os.path.normpath(os.path.dirname(abs_path))
                )
                norm_folder = (
                    os.path.normcase(os.path.abspath(folder_key))
                    if folder_key and folder_key != "__drag_and_drop__"
                    else folder_key
                )
                dedup_key = (
                    norm_folder,
                    os.path.normcase(abs_path),
                )
                if dedup_key in seen_entries:
                    continue
                seen_entries.add(dedup_key)
                m_id = (
                    self.media_ids[media_id_idx]
                    if media_id_idx < len(self.media_ids)
                    else str(uuid.uuid1().int)
                )
                media_id_idx += 1
                folder_counts[folder_key] = folder_counts.get(folder_key, 0) + 1
                paired_entries.append((abs_path, m_id, folder_key))

        file_entries: List[Tuple[str, str, str]] = []
        for idx, path in enumerate(files_list):
            if not self._running:
                break
            abs_path = os.path.abspath(str(path))
            m_id = (
                self.media_ids[idx]
                if not folders_list and idx < len(self.media_ids)
                else str(uuid.uuid1().int)
            )
            if idx < len(self.folder_keys) and self.folder_keys[idx] is not None:
                folder_key = str(self.folder_keys[idx])
            elif self.virtual_folder_key is not None:
                folder_key = str(self.virtual_folder_key)
            else:
                folder_key = os.path.normpath(os.path.dirname(abs_path))
            norm_folder = (
                os.path.normcase(os.path.abspath(folder_key))
                if folder_key and folder_key != "__drag_and_drop__"
                else folder_key
            )
            dedup_key = (
                norm_folder,
                os.path.normcase(abs_path),
            )
            if dedup_key in seen_entries:
                continue
            seen_entries.add(dedup_key)
            folder_counts[folder_key] = folder_counts.get(folder_key, 0) + 1
            file_entries.append((abs_path, m_id, folder_key))

        if self.sort_files_list_by_name and file_entries:
            file_entries.sort(key=lambda x: os.path.basename(str(x[0])).lower())
        paired_entries.extend(file_entries)

        if self._running and folder_counts:
            self.folders_discovered.emit(list(folder_counts.items()))

        started = getattr(self, "media_timing_started_at", None)
        if started is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(
                f"[TIMING] media_list.scan_done ms={elapsed_ms:.1f} files={len(paired_entries)}"
            )

        if self._running and paired_entries:
            self._process_media_concurrently(paired_entries)

        if self._running:
            self.placeholder_update.emit(self.main_window.targetVideosList, False)

    def _process_media_concurrently(
        self, paired_entries: List[Tuple[str, str, str]]
    ) -> None:
        """
        Executes media extraction concurrently to maximize I/O throughput.
        Preserves input order while bounding queued work.
        """

        samples: list[tuple[bool, float, float]] | None = (
            [] if os.getenv("VMF_MEDIA_TIMING") == "1" else None
        )

        def _make_error_result(
            media_file_path: str, media_id: str, folder_key: str
        ) -> Tuple[str, QImage, str, str, Optional[object], str]:
            return (media_file_path, QImage(), "error", media_id, None, folder_key)

        def extract_task(
            media_file_path: str, media_id: str, folder_key: str
        ) -> Optional[Tuple[str, QImage, str, str, Optional[object], str]]:
            if not self._running:
                return None
            # Guarantee a return tuple even on failure to maintain 1:1 progress counts
            stat_started = time.perf_counter() if samples is not None else None
            try:
                source_stat = os.stat(media_file_path)
            except OSError:
                return _make_error_result(media_file_path, media_id, folder_key)

            file_type = misc_helpers.get_file_type(media_file_path)
            if not file_type:
                return _make_error_result(media_file_path, media_id, folder_key)

            stat_finished = time.perf_counter() if stat_started is not None else None
            timing: dict[str, Any] | None = {} if samples is not None else None
            thumbnail_result = common_widget_actions.extract_frame_as_image(
                self.main_window,
                media_file_path,
                file_type,
                cache_thumbnail=True,
                return_metadata=self.metadata_enabled,
                source_stat=source_stat,
                timing=timing,
            )
            if (
                samples is not None
                and timing is not None
                and stat_started is not None
                and stat_finished is not None
            ):
                samples.append(
                    (
                        bool(timing.get("cache_hit", False)),
                        (stat_finished - stat_started) * 1000,
                        (time.perf_counter() - stat_finished) * 1000,
                    )
                )

            if self.metadata_enabled:
                q_image, metadata = thumbnail_result
            else:
                q_image, metadata = thumbnail_result, None

            if (
                (q_image is None or q_image.isNull())
                and file_type == "video"
                and misc_helpers.is_network_media_path(media_file_path)
            ):
                # Keep the file selectable if the network preview could not be read.
                q_image = QImage(160, 90, QImage.Format.Format_RGB32)
                q_image.fill(qtc.Qt.GlobalColor.darkGray)
            if q_image and not q_image.isNull():
                q_image.setText("viso_folder_key", folder_key)
                return (
                    media_file_path,
                    q_image,
                    file_type,
                    media_id,
                    metadata,
                    folder_key,
                )

            # Fallback for extraction failure to prevent UI progress bar hanging
            return _make_error_result(media_file_path, media_id, folder_key)

        # Determine thread count safely, capping at 16 to avoid OS resource exhaustion
        max_workers = min(16, (os.cpu_count() or 1) + 4)
        if any(
            misc_helpers.is_network_media_path(path) for path, _, _ in paired_entries
        ):
            max_workers = min(max_workers, 4)

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            for result in _iter_bounded_futures(
                executor,
                extract_task,
                paired_entries,
                max_in_flight=max_workers * 2,
                is_running=lambda: self._running,
            ):
                if not self._running:
                    break
                if not result:
                    continue
                media_path, q_img, f_type, m_id, meta, f_key = result
                if f_type == "error":
                    self.file_skipped.emit(f_key)
                else:
                    # Thread-safe signal emission to the main GUI thread
                    self.thumbnail_ready.emit(media_path, q_img, f_type, m_id, meta)
        finally:
            try:
                executor.shutdown(wait=True, cancel_futures=not self._running)
            except TypeError:
                executor.shutdown(wait=True)

        if samples:
            hits = sum(hit for hit, _, _ in samples)
            stat_ms = sum(stat for _, stat, _ in samples)
            thumbnail_ms = sum(thumbnail for _, _, thumbnail in samples)
            print(
                f"[TIMING] media_list.thumbnail_work files={len(samples)} "
                f"hits={hits} misses={len(samples) - hits} "
                f"stat_sum_ms={stat_ms:.1f} thumbnail_sum_ms={thumbnail_ms:.1f}"
            )

    def load_webcams(self):
        from app.processors.utils import platform_support
        from app.ui.widgets.settings_layout_data import CAMERA_BACKENDS

        self.placeholder_update.emit(self.main_window.targetVideosList, True)
        default_backend = "Default" if platform_support.IS_MACOS else "DirectShow"
        camera_backend = CAMERA_BACKENDS.get(
            self.control_snapshot.get("WebcamBackendSelection", default_backend),
            CAMERA_BACKENDS["Default"],
        )
        max_no = int(self.control_snapshot.get("WebcamMaxNoSelection", 1))

        for i in range(max_no):
            if not self._running:
                break
            try:
                q_image = common_widget_actions.extract_frame_as_image(
                    self.main_window,
                    media_file_path=f"Webcam {i}",
                    file_type="webcam",
                    webcam_index=i,
                    webcam_backend=camera_backend,
                )
                media_id = str(uuid.uuid1().int)

                if q_image and self._running:
                    # Emit the signal to update GUI
                    self.webcam_thumbnail_ready.emit(
                        f"Webcam {i}", q_image, "webcam", media_id, i, camera_backend
                    )
            except Exception:
                traceback.print_exc()

        if self._running:
            self.placeholder_update.emit(self.main_window.targetVideosList, False)

    def stop(self):
        # Stop the thread cooperatively (never call QThread.terminate(), which can
        # leave Python/GIL/CUDA locks deadlocked).
        self._running = False
        self.quit()
        self.wait(1000)


class IssueScanWorker(qtc.QThread):
    progress = qtc.Signal(int, int, int, float)
    completed = qtc.Signal(object, int, int, str, float, bool)
    issue_found = qtc.Signal(str, int)
    issues_batch_found = qtc.Signal(object)
    cancelled = qtc.Signal()
    failed = qtc.Signal(str)

    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self._cancel_event = threading.Event()
        self._scan_ranges = main_window.video_processor._get_issue_scan_ranges()
        self._scan_scope_text = main_window.video_processor.describe_issue_scan_scope(
            self._scan_ranges
        )
        from app.processors.video_utils.issue_scanner import IssueScanner

        self._base_control = IssueScanner._filter_scan_control(
            main_window.control.copy()
        )
        self._base_params = IssueScanner._filter_scan_face_params(
            {
                face_id: params.copy()
                for face_id, params in main_window.parameters.items()
            },
            getattr(main_window, "target_faces", {}).keys(),
        )
        self._control_defaults_snapshot = IssueScanner._filter_scan_control(
            {
                widget_name: widget.default_value
                for widget_name, widget in main_window.parameter_widgets.items()
                if widget_name in main_window.control
            }
        )
        try:
            self._target_faces_snapshot = (
                main_window.video_processor.prepare_issue_scan_target_faces_snapshot(
                    self._scan_ranges,
                    self._base_control,
                    self._base_params,
                    self._control_defaults_snapshot,
                    defer_missing_embeddings=True,
                )
            )
        except TypeError:
            self._target_faces_snapshot = (
                main_window.video_processor.prepare_issue_scan_target_faces_snapshot(
                    self._scan_ranges,
                    self._base_control,
                    self._base_params,
                    self._control_defaults_snapshot,
                )
            )
        # N-H37: Snapshot shared dicts & Qt widget states on GUI thread before run()
        self._markers_snapshot = copy.deepcopy(
            getattr(main_window, "markers", {}) or {}
        )
        self._dropped_frames_snapshot = {
            int(frame)
            for frame in (getattr(main_window, "dropped_frames", set()) or set())
        }
        self._default_params_snapshot = copy.deepcopy(
            getattr(getattr(main_window, "default_parameters", None), "data", {}) or {}
        )
        self._is_master_edit_snapshot = bool(
            getattr(
                getattr(main_window, "editFacesButton", None),
                "isChecked",
                lambda: False,
            )()
        )
        self._reset_frame_number = int(main_window.videoSeekSlider.value())

    def cancel(self):
        self._cancel_event.set()

    def run(self):
        grouped_launch.ignore_recordings()
        try:
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return

            start_time = time.monotonic()
            last_progress_emit_t = start_time
            pending_issues: list[tuple[str, int]] = []

            def _flush_pending_issues() -> None:
                if pending_issues:
                    self.issues_batch_found.emit(list(pending_issues))
                    pending_issues.clear()

            def progress_with_fps(
                processed: int, total: int, frame_number: int
            ) -> None:
                nonlocal last_progress_emit_t
                # Call time.monotonic() ONCE per progress callback (also preserves
                # unit tests that mock time.monotonic with a fixed-length iterator).
                now = time.monotonic()
                if (
                    processed <= 1
                    or processed >= total
                    or (now - last_progress_emit_t) >= 0.05
                ):
                    _flush_pending_issues()
                    elapsed = now - start_time
                    scan_fps = (processed / elapsed) if elapsed > 0 else 0.0
                    last_progress_emit_t = now
                    self.progress.emit(processed, total, frame_number, scan_fps)

            def issue_found_callback(face_id: str, frame_number: int) -> None:
                pending_issues.append((str(face_id), int(frame_number)))
                if len(pending_issues) >= 64:
                    _flush_pending_issues()

            result = self.main_window.video_processor.scan_issue_frames(
                progress_callback=progress_with_fps,
                issue_found_callback=issue_found_callback,
                is_cancelled=self._cancel_event.is_set,
                scan_ranges=self._scan_ranges,
                base_control=self._base_control,
                base_params=self._base_params,
                target_faces_snapshot=self._target_faces_snapshot,
                control_defaults_snapshot=self._control_defaults_snapshot,
                reset_frame_number=self._reset_frame_number,
                markers_snapshot=self._markers_snapshot,
                dropped_frames_snapshot_override=self._dropped_frames_snapshot,
                default_params_snapshot=self._default_params_snapshot,
                is_master_edit_snapshot=self._is_master_edit_snapshot,
            )
            _flush_pending_issues()
            if result is None:
                self.cancelled.emit()
                return
            elapsed_seconds = time.monotonic() - start_time
            self.completed.emit(
                result["issue_frames_by_face"],
                result["frames_scanned"],
                result["faces_with_issues"],
                self._scan_scope_text,
                elapsed_seconds,
                bool(result.get("cancelled", False)),
            )
        except Exception as exc:
            _flush_pending_issues()
            print(f"[ERROR] IssueScanWorker Failed to run: {exc}")
            traceback.print_exc()
            self.failed.emit(str(exc))


class InputFacesLoaderWorker(qtc.QThread):
    # Define signals to emit when loading is done or if there are updates - Changed to QImage
    thumbnail_ready = qtc.Signal(str, numpy.ndarray, object, QImage, str)
    folders_discovered = qtc.Signal(object)  # list[tuple[str, int]]
    file_skipped = qtc.Signal(str)  # folder_key
    placeholder_update = qtc.Signal(object, bool)  # list_widget, active
    load_finished = (
        qtc.Signal()
    )  # Distinct from QThread.finished to avoid double emission

    def __init__(
        self,
        main_window: "MainWindow",
        media_path=False,
        folder_name=False,
        files_list=None,
        face_ids=None,
        folders_list: Optional[List[str]] = None,
        folder_keys: Optional[List[str]] = None,
        virtual_folder_key: Optional[str] = None,
        recursive: Optional[bool] = None,
        existing_keys: Optional[Set[Tuple[str, str]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.main_window = main_window
        self.folder_name = folder_name
        self.folders_list = list(folders_list) if folders_list else []
        self.files_list = list(files_list) if files_list else []
        self.face_ids = list(face_ids) if face_ids else []
        self.folder_keys = list(folder_keys) if folder_keys else []
        self.virtual_folder_key = virtual_folder_key
        self.existing_keys: Set[Tuple[str, str]] = (
            set(existing_keys) if existing_keys else set()
        )
        self._running = True  # Flag to control the running state

        # SNAPSHOT : get parameters in main thread before run()
        self.control_snapshot = (
            main_window.control.copy() if getattr(main_window, "control", None) else {}
        )
        if recursive is not None:
            self.recursive = bool(recursive)
        else:
            self.recursive = bool(
                self.control_snapshot.get("InputFacesFolderRecursiveToggle", False)
            )

    def run(self):
        """
        Main worker thread execution. Loads models first, then processes files.
        """
        grouped_launch.ignore_recordings()
        try:
            has_work = bool(self.folder_name or self.folders_list or self.files_list)
            if has_work and self._running:
                self.placeholder_update.emit(self.main_window.inputFacesList, True)
                self.load_faces(self.folder_name, self.files_list)
                if self._running:
                    self.placeholder_update.emit(self.main_window.inputFacesList, False)
        except Exception as e:
            print(f"[ERROR] Error in InputFacesLoaderWorker: {e}")
            traceback.print_exc()
        finally:
            self.load_finished.emit()

    def load_faces(
        self, folder_name: bool | str = False, files_list: Optional[List[str]] = None
    ) -> None:
        # Use the snapshot - thread-safe
        control = self.control_snapshot
        files_list = list(files_list) if files_list else []

        # Collect (image_path, face_id, folder_key) tuples across folders and/or files
        paired_entries: List[Tuple[str, str, str]] = []
        folder_counts: Dict[str, int] = {}
        seen_entries: set[Tuple[str, str]] = set(self.existing_keys)

        folders_to_scan: List[str] = []
        if self.folders_list:
            folders_to_scan.extend(self.folders_list)
        elif folder_name and isinstance(folder_name, str):
            folders_to_scan.append(folder_name)

        for raw_folder in folders_to_scan:
            if not self._running:
                break
            if not raw_folder or not os.path.isdir(raw_folder):
                continue
            image_files = misc_helpers.get_image_files(raw_folder, self.recursive)
            image_files.sort(key=lambda x: os.path.basename(str(x)).lower())
            for rel_or_abs in image_files:
                if not self._running:
                    break
                full_path = os.path.abspath(
                    rel_or_abs
                    if os.path.isabs(rel_or_abs)
                    else os.path.join(raw_folder, rel_or_abs)
                )
                folder_key = (
                    self.virtual_folder_key
                    if self.virtual_folder_key is not None
                    else os.path.normpath(os.path.dirname(full_path))
                )
                norm_folder = (
                    os.path.normcase(os.path.abspath(folder_key))
                    if folder_key and folder_key != "__drag_and_drop__"
                    else folder_key
                )
                dedup_key = (
                    norm_folder,
                    os.path.normcase(full_path),
                )
                if dedup_key in seen_entries:
                    continue
                seen_entries.add(dedup_key)
                folder_counts[folder_key] = folder_counts.get(folder_key, 0) + 1
                paired_entries.append((full_path, str(uuid.uuid1().int), folder_key))

        if files_list and self._running:
            # DO NOT SORT if loading from a workspace, keep original saved order
            for idx, path in enumerate(files_list):
                if not self._running:
                    break
                abs_path = os.path.abspath(str(path))
                f_id = (
                    self.face_ids[idx]
                    if idx < len(self.face_ids)
                    else str(uuid.uuid1().int)
                )
                if idx < len(self.folder_keys) and self.folder_keys[idx] is not None:
                    folder_key = str(self.folder_keys[idx])
                elif self.virtual_folder_key is not None:
                    folder_key = str(self.virtual_folder_key)
                else:
                    folder_key = os.path.normpath(os.path.dirname(abs_path))
                norm_folder = (
                    os.path.normcase(os.path.abspath(folder_key))
                    if folder_key and folder_key != "__drag_and_drop__"
                    else folder_key
                )
                dedup_key = (
                    norm_folder,
                    os.path.normcase(abs_path),
                )
                if dedup_key in seen_entries:
                    continue
                seen_entries.add(dedup_key)
                folder_counts[folder_key] = folder_counts.get(folder_key, 0) + 1
                paired_entries.append((abs_path, f_id, folder_key))

        if self._running and folder_counts:
            self.folders_discovered.emit(list(folder_counts.items()))

        if not self._running or not paired_entries:
            return

        def load_image_task(
            image_path: str, f_id: str, folder_key: str
        ) -> Tuple[str, str, str, Optional[numpy.ndarray], int, int]:
            """Background CPU task to read and prepare image bytes."""
            if not self._running:
                return image_path, f_id, folder_key, None, 0, 0
            if not misc_helpers.is_image_file(image_path):
                return image_path, f_id, folder_key, None, 0, 0
            frame = misc_helpers.read_image_file(image_path)
            if frame is None:
                return image_path, f_id, folder_key, None, 0, 0
            src_h, src_w = int(frame.shape[0]), int(frame.shape[1])
            # Swap channels from BGR to RGB concurrently into a contiguous uint8 array
            rgb = numpy.ascontiguousarray(frame[..., ::-1])
            if rgb.dtype != numpy.uint8:
                rgb = rgb.astype(numpy.uint8, copy=False)
            del frame
            return image_path, f_id, folder_key, rgb, src_w, src_h

        max_workers = min(6, (os.cpu_count() or 1) + 2)
        max_in_flight = min(8, max_workers)

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            for (
                image_file_path,
                face_id,
                folder_key,
                frame,
                src_w,
                src_h,
            ) in _iter_bounded_futures(
                executor,
                load_image_task,
                paired_entries,
                max_in_flight=max_in_flight,
                is_running=lambda: self._running,
            ):
                if not self._running:  # Check if the thread is still running
                    break

                if frame is None:
                    self.file_skipped.emit(folder_key)
                    continue

                # WORKER SAFETY: Wrap the entire GPU image processing in a try/except block.
                # All CUDA tensor operations MUST execute here synchronously to prevent
                # Context errors or GPU race conditions.
                img = None
                cropped_img = None
                try:
                    img = torch.from_numpy(frame).to(
                        self.main_window.models_processor.device
                    )
                    frame = None
                    img = img.permute(2, 0, 1)

                    # Always use RetinaFace's native 5-point kps_5 (no target-video
                    # landmark refinement, no ByteTrack) so input face auto-rotation,
                    # ArcFace embeddings, and Denoiser K/V crops stay identical and
                    # accurate regardless of the selected target-video detector
                    # (SCRFD, Yolov8, Yunet, Yolov11/12 VR180) or landmark/tracking
                    # settings. Runs once per input photo, not per video frame.
                    detect_mode = misc_helpers.INPUT_FACE_DETECTOR_MODE
                    detector_input_size = misc_helpers.resolve_detector_input_size(
                        control, detect_mode
                    )
                    detect_rot_angles = (
                        [0]
                        if not bool(control.get("AutoRotationToggle", False))
                        else [0, 90, 180, 270]
                    )
                    detect_score = float(control.get("DetectorScoreSlider", 50)) / 100.0
                    _, kpss_5, _ = self.main_window.function_worker.run_detect(
                        img,
                        detect_mode,
                        max_num=1,
                        score=detect_score,
                        input_size=detector_input_size,
                        use_landmark_detection=False,
                        rotation_angles=detect_rot_angles,
                        bypass_bytetrack=True,
                    )

                    if kpss_5 is None or len(kpss_5) == 0:
                        self.file_skipped.emit(folder_key)
                        continue

                    face_kps = kpss_5[0]
                    if not face_kps.any():
                        self.file_skipped.emit(folder_key)
                        continue

                    # Calculate embedding ONLY for the selected recognition model
                    selected_recognition_model = str(
                        control.get("RecognitionModelSelection", "Inswapper128ArcFace")
                    )
                    similarity_type = str("Auto")
                    face_emb, cropped_img = (
                        self.main_window.function_worker.run_recognize_direct(
                            img,
                            face_kps,
                            similarity_type,
                            selected_recognition_model,  # Use selected model
                        )
                    )

                    if face_emb is None:  # Check if recognition failed
                        self.file_skipped.emit(folder_key)
                        continue

                    cropped_img_np = cropped_img.cpu().numpy()
                    # Swap channels from RGB to BGR for pixmap creation
                    face_img = numpy.ascontiguousarray(cropped_img_np[..., ::-1])

                    # QIMAGE THREAD-SAFE
                    height, width, channel = face_img.shape
                    bytes_per_line = 3 * width
                    q_image = QImage(
                        face_img.data,
                        width,
                        height,
                        bytes_per_line,
                        QImage.Format_BGR888,
                    ).copy()
                    q_image.setText("viso_folder_key", folder_key)
                    q_image.setText("viso_src_w", str(src_w))
                    q_image.setText("viso_src_h", str(src_h))

                    embedding_store: Dict[str, numpy.ndarray] = {
                        selected_recognition_model: face_emb,
                        "kps_5": face_kps,
                    }

                    self.thumbnail_ready.emit(
                        image_file_path, face_img, embedding_store, q_image, face_id
                    )

                except FaceAlignmentError:
                    self.file_skipped.emit(folder_key)
                    continue
                except Exception as e:
                    print(
                        f"[ERROR] InputFacesLoaderWorker: Failed to process {image_file_path}. Reason: {e}"
                    )
                    self.file_skipped.emit(folder_key)
                    continue  # Skip this specific corrupt image and continue the loop
                finally:
                    frame = None
                    img = None
                    cropped_img = None
        finally:
            try:
                executor.shutdown(wait=True, cancel_futures=not self._running)
            except TypeError:
                executor.shutdown(wait=True)

    def stop(self):
        # Stop the thread cooperatively (never call QThread.terminate(), which can
        # leave Python/GIL/CUDA locks deadlocked).
        self._running = False
        self.quit()
        self.wait(1000)


class FilterWorker(qtc.QThread):
    filtered_results = qtc.Signal(list, int, int)  # indices, snapshot size, generation

    def __init__(
        self, main_window: "MainWindow", search_text="", filter_list="target_videos"
    ):
        super().__init__()
        self.main_window = main_window
        self.search_text = search_text
        self.filter_list = filter_list
        # Snapshot attributes set by filter_actions before start() is called.
        # Initialised to safe empty defaults so the worker never accesses Qt widgets.
        self.items_snapshot: list = []
        self.include_file_types: list = []
        self.min_image_size: tuple[int, int] = (0, 0)
        self._generation = 0
        self._running_generation = 0
        self._retired = False
        self.filter_list_widget = self.get_list_widget()
        self.filtered_results.connect(self._apply_filtered_results)

    def start(self, priority=qtc.QThread.Priority.InheritPriority):
        if self._retired:
            return
        self._generation += 1
        self._running_generation = self._generation
        super().start(priority)

    @qtc.Slot(list, int, int)
    def _apply_filtered_results(self, visible_indices, snapshot_size, generation):
        # The QThread object lives on the UI thread. Reject obsolete queued
        # signals here and again when the deferred widget update executes.
        def is_current():
            return not self._retired and generation == self._generation

        if is_current():
            filter_actions.update_filtered_list(
                self.main_window,
                self.filter_list_widget,
                visible_indices,
                snapshot_size,
                is_current=is_current,
            )

    def retire(self):
        """Invalidate callbacks and join before the owner releases this worker."""
        self._retired = True
        self.stop_thread()

    def get_list_widget(self):
        list_widget = False
        if self.filter_list == "target_videos":
            list_widget = self.main_window.targetVideosList
        elif self.filter_list == "input_faces":
            list_widget = self.main_window.inputFacesList
        elif self.filter_list == "merged_embeddings":
            list_widget = self.main_window.inputEmbeddingsList
        return list_widget

    def run(self):
        if self.filter_list == "target_videos":
            self.filter_target_videos()
        elif self.filter_list == "input_faces":
            self.filter_input_faces()
        elif self.filter_list == "merged_embeddings":
            self.filter_merged_embeddings()

    def filter_target_videos(self):
        # Operates only on pre-captured plain Python data — no Qt widget access.
        search_text = self.search_text
        include_file_types = self.include_file_types

        min_width, min_height = self.min_image_size

        visible_indices = []
        for index, media_path, file_type, width, height in self.items_snapshot:
            if search_text and search_text not in media_path.lower():
                continue
            if file_type not in include_file_types:
                continue
            # Items whose dimensions are unknown (webcams) are never filtered out
            # by the size sliders.
            if width and height and (width < min_width or height < min_height):
                continue
            visible_indices.append(index)

        self.filtered_results.emit(
            visible_indices, len(self.items_snapshot), self._running_generation
        )

    def filter_input_faces(self):
        # Operates only on pre-captured plain Python data — no Qt widget access.
        search_text = self.search_text

        visible_indices = []
        for index, media_path in self.items_snapshot:
            if not search_text or search_text in media_path.lower():
                visible_indices.append(index)

        self.filtered_results.emit(
            visible_indices, len(self.items_snapshot), self._running_generation
        )

    def filter_merged_embeddings(self):
        # Operates only on pre-captured plain Python data — no Qt widget access.
        search_text = self.search_text

        visible_indices = []
        for index, embedding_name in self.items_snapshot:
            if not search_text or search_text in embedding_name.lower():
                visible_indices.append(index)

        self.filtered_results.emit(
            visible_indices, len(self.items_snapshot), self._running_generation
        )

    def stop_thread(self):
        self._generation += 1
        self.quit()
        self.wait(2000)
