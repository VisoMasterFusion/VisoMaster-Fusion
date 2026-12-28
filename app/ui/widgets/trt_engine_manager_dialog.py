"""Models -> TensorRT Engine Manager dialog.

Provides a dedicated UI module for:
1. Reviewing the cross-GPU 3-precision (FP32 vs BF16 vs FP16) speed gain and
   human-readable quality loss audit across all 80 TensorRT-buildable ONNX models.
2. Choosing per-model precision enforced by the cross-GPU ``fp16_safe_models_list``
   and ``bf16_safe_models_list`` whitelists (locking unsafe models to strict FP32),
   per-model manual TensorRT builder optimization level (``0``-``5``), and
   configurable probe retries, saved globally across sessions.
3. Seeing side-by-side TensorRT cache readiness in ``tensorrt-engines/engine-fp16/``,
   ``tensorrt-engines/engine-bf16/``, and ``tensorrt-engines/engine-fp32/`` (plus
   legacy cache fallback) and deleting individual precision caches when desired.
4. Downloading missing ONNX / companion model files on demand via the internal
   downloader before building.
5. Pre-building TensorRT engines (including lazy-build dynamic-shape models)
   using the headless simulated two-face swap builder (``TrtEngineBuilder``),
   with structured failure diagnostics and a quick Retry Failed action.
"""

from __future__ import annotations

import html
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from app.helpers.build_progress import format_duration
from app.helpers.downloader import download_file
from app.helpers.multipart_zip_downloader import download_multipart_zip_model
from app.helpers.trt_engine_versioning import (
    ACTION_INCOMPATIBLE,
    ACTION_MIGRATE_AND_TAG,
    ACTION_SKIP_ALREADY_PRESENT,
    ACTION_TAG_IN_PLACE,
    COMPAT_OUTDATED,
    COMPAT_UNTAGGED,
    SOURCE_LEGACY_ROOT,
    CacheAuditSummary,
    MigrationCandidate,
    format_gpu_sm,
    get_current_trt_runtime_env,
)
from app.helpers.trt_precision_preferences import (
    DEFAULT_PROBE_MAX_RETRIES,
    DEFAULT_TRT_OPT_LEVEL,
    MAX_PROBE_MAX_RETRIES,
    MIN_PROBE_MAX_RETRIES,
    PRECISION_BF16,
    PRECISION_FP16,
    PRECISION_FP32,
    TrtPrecisionPreferences,
    get_allowed_precisions,
    is_model_bf16_whitelisted,
    is_model_fp16_whitelisted,
    is_model_strict_fp32,
)
from app.processors.trt_engine_builder import ModelBuildResult, TrtEngineBuilder
from app.processors.trt_model_catalog import (
    AUDIT_ENVIRONMENT_NOTE,
    SAFETY_BORDERLINE,
    SAFETY_SAFE_FASTER,
    SAFETY_SAFE_MINIMAL,
    SAFETY_SAFE_SLOWER,
    SAFETY_TRT_ERROR,
    SAFETY_UNAUDITED,
    SAFETY_UNSAFE_CORRUPT,
    TrtModelEntry,
    get_default_selected_models,
    get_missing_download_entries,
    get_model_categories,
    get_trt_model_catalog,
    get_trt_model_entry,
)
from app.processors.models_data import trt_rtx_models
from app.processors.utils import platform_support, trt_rtx
from app.ui.widgets.actions import common_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# Column indices in the categorized model tree widget.
COL_MODEL = 0
COL_PRECISION = 1
COL_OPT_LEVEL = 2
COL_STATUS = 3
COL_SPEEDUP = 4
COL_LATENCY = 5
COL_QUALITY = 6
COL_RECOMMENDATION = 7

# Per-model TensorRT builder optimization level choices shown in COL_OPT_LEVEL.
OPT_LEVEL_CHOICES: tuple[tuple[int, str], ...] = (
    (5, "5 (Max)"),
    (4, "4"),
    (3, "3"),
    (2, "2"),
    (1, "1 (Safe)"),
    (0, "0 (Fast)"),
)

# Custom Qt item data role storing the canonical model_name on child rows.
ROLE_MODEL_NAME = int(QtCore.Qt.ItemDataRole.UserRole) + 1
ROLE_CATEGORY_NAME = int(QtCore.Qt.ItemDataRole.UserRole) + 2


def _should_skip_download_hash_check() -> bool:
    """Mirror ``download_models.py`` portable.cfg handling for optimized models."""
    cfg_path = Path(__file__).resolve().parent.parent.parent.parent / "portable.cfg"
    if cfg_path.is_file():
        try:
            for line in cfg_path.read_text(encoding="utf-8").splitlines():
                if line.strip().upper() == "USE_OPTIMIZED_MODELS=TRUE":
                    return True
        except OSError:
            pass
    return False


def _format_speed_gain(ratio: float | None) -> str:
    """Format a speedup ratio as an intuitive percentage gain and multiplier."""
    if ratio is None:
        return "—"
    pct = (ratio - 1.0) * 100.0
    if pct >= 0.5:
        return f"+{pct:.0f}% ({ratio:.2f}×)"
    if pct <= -0.5:
        return f"{pct:.0f}% ({ratio:.2f}×)"
    return f"~0% ({ratio:.2f}×)"


def _format_quality_summary(
    entry: TrtModelEntry, precision: str = PRECISION_FP16
) -> str:
    """Build a human-readable quality/loss summary for the chosen precision."""
    audit = entry.audit
    if precision == PRECISION_FP32:
        return "FP32 Exact (0 loss)"

    if precision == PRECISION_BF16:
        if audit.bf16_safety_tier == SAFETY_UNAUDITED:
            return "Not audited"
        if audit.bf16_safety_tier == SAFETY_TRT_ERROR:
            return audit.bf16_loss_summary or "Build error"
        if audit.bf16_nan_count > 0:
            return f"Corrupt · NaN ({audit.bf16_nan_count:,})"
        if audit.bf16_grade and audit.bf16_loss_summary:
            return f"{audit.bf16_grade} · {audit.bf16_loss_summary}"
        if audit.bf16_grade:
            return audit.bf16_grade
        if audit.bf16_loss_summary:
            return audit.bf16_loss_summary
        return "—"

    # Default: FP16
    if audit.safety_tier == SAFETY_UNAUDITED:
        return "Not audited"
    if audit.safety_tier == SAFETY_TRT_ERROR:
        return audit.fp16_loss_summary or "Build error"
    if audit.nan_count > 0:
        return f"Corrupt · NaN ({audit.nan_count:,})"
    if audit.has_nan_scores:
        return "Corrupt · NaN scores"
    if audit.fp16_grade and audit.fp16_loss_summary:
        return f"{audit.fp16_grade} · {audit.fp16_loss_summary}"
    if audit.fp16_grade:
        return audit.fp16_grade
    if audit.fp16_loss_summary:
        return audit.fp16_loss_summary
    return "—"


def _format_latency_summary(
    entry: TrtModelEntry, precision: str = PRECISION_FP16
) -> str:
    """Format TRT FP32 -> selected-precision latency in ms for table display."""
    audit = entry.audit
    if precision == PRECISION_FP32:
        if audit.trt_fp32_ms is not None:
            return f"{audit.trt_fp32_ms:.2f} ms (FP32)"
        if audit.cuda_fp32_ms is not None:
            return f"CUDA {audit.cuda_fp32_ms:.2f} ms"
        return "—"

    target_ms = audit.trt_bf16_ms if precision == PRECISION_BF16 else audit.trt_fp16_ms
    if audit.trt_fp32_ms is None or target_ms is None:
        if audit.trt_fp32_ms is not None:
            return f"{audit.trt_fp32_ms:.2f} → — ms"
        if audit.cuda_fp32_ms is not None:
            return f"CUDA {audit.cuda_fp32_ms:.2f} ms"
        return "—"
    return f"{audit.trt_fp32_ms:.2f} → {target_ms:.2f} ms"


def _format_speedup_summary(
    entry: TrtModelEntry, precision: str = PRECISION_FP16
) -> str:
    """Format speed gain for the chosen precision relative to TRT FP32."""
    if precision == PRECISION_FP32:
        return "Baseline (1.00×)" if entry.audit.trt_fp32_ms is not None else "—"
    ratio = (
        entry.audit.speedup_bf16_vs_fp32
        if precision == PRECISION_BF16
        else entry.audit.speedup_fp16_vs_fp32
    )
    return _format_speed_gain(ratio)


def _quality_tier_for_precision(entry: TrtModelEntry, precision: str) -> str:
    """Return the semantic safety tier for ``precision``."""
    if precision == PRECISION_FP32:
        return SAFETY_SAFE_MINIMAL
    if precision == PRECISION_BF16:
        return entry.audit.bf16_safety_tier
    return entry.audit.safety_tier


def _speed_ratio_for_precision(entry: TrtModelEntry, precision: str) -> float | None:
    """Return the speedup ratio for ``precision`` relative to FP32."""
    if precision == PRECISION_FP32:
        return None
    if precision == PRECISION_BF16:
        return entry.audit.speedup_bf16_vs_fp32
    return entry.audit.speedup_fp16_vs_fp32


def _quality_foreground_color(safety_tier: str) -> QtGui.QColor:
    """Return a legible semantic accent color for the audit quality column."""
    palette = {
        SAFETY_SAFE_FASTER: QtGui.QColor("#2ecc71"),
        SAFETY_SAFE_MINIMAL: QtGui.QColor("#5dade2"),
        SAFETY_SAFE_SLOWER: QtGui.QColor("#f1c40f"),
        SAFETY_BORDERLINE: QtGui.QColor("#f39c12"),
        SAFETY_UNSAFE_CORRUPT: QtGui.QColor("#e74c3c"),
        SAFETY_TRT_ERROR: QtGui.QColor("#e67e22"),
        SAFETY_UNAUDITED: QtGui.QColor("#95a5a6"),
    }
    return palette.get(safety_tier, QtGui.QColor("#bdc3c7"))


def _speedup_foreground_color(ratio: float | None) -> Optional[QtGui.QColor]:
    """Color-code FP16 speedup: green for fast wins, amber for slowdowns."""
    if ratio is None:
        return None
    if ratio >= 1.20:
        return QtGui.QColor("#2ecc71")
    if ratio >= 1.05:
        return QtGui.QColor("#5dade2")
    if ratio < 0.95:
        return QtGui.QColor("#f39c12")
    return None


def _is_precision_engine_ready(status: dict[str, Any], precision: str) -> bool:
    """Return True if ``status`` reports a cached engine for ``precision``."""
    if precision == PRECISION_FP16:
        return bool(status.get("fp16_engine_ready", False))
    if precision == PRECISION_BF16:
        return bool(status.get("bf16_engine_ready", False))
    return bool(status.get("fp32_engine_ready", False))


def _set_combo_by_data(combo: QtWidgets.QComboBox, target_data: Any) -> bool:
    """Select the combo box entry whose userData equals ``target_data``."""
    for index in range(combo.count()):
        if combo.itemData(index) == target_data:
            combo.setCurrentIndex(index)
            return True
    return False


def _short_compat_tag(reason: str) -> str:
    """Distill a compatibility mismatch reason into a short badge tag."""
    upper = str(reason or "").upper()
    parts: list[str] = []
    if "ORT" in upper:
        parts.append("ORT")
    if "TRT" in upper:
        parts.append("TRT")
    if "GPU" in upper or "SM_" in upper or "SM" in upper:
        parts.append("GPU")
    return "/".join(parts) if parts else "Env"


def _format_engine_status_text(
    status: dict[str, Any], failure_diagnosis: str | None = None
) -> tuple[str, QtGui.QColor]:
    """Summarize all precision folders' cache readiness (or last failure) in one badge."""
    if failure_diagnosis:
        return "Failed — see details", QtGui.QColor("#e74c3c")

    if not status.get("onnx_available", False):
        return "Missing ONNX", QtGui.QColor("#f39c12")

    fp16_ready = bool(status.get("fp16_engine_ready", False))
    bf16_ready = bool(status.get("bf16_engine_ready", False))
    fp32_ready = bool(status.get("fp32_engine_ready", False))
    preferred = str(status.get("preferred_precision", PRECISION_FP32))

    built_tags: list[str] = []
    if fp16_ready:
        built_tags.append("FP16 ✓")
    if bf16_ready:
        built_tags.append("BF16 ✓")
    if fp32_ready:
        built_tags.append("FP32 ✓")

    if _is_precision_engine_ready(status, preferred):
        return " | ".join(built_tags), QtGui.QColor("#2ecc71")

    pref_compat = status.get(f"{preferred}_compat_status")
    pref_reason = str(status.get(f"{preferred}_compat_reason") or "")
    if pref_compat == COMPAT_OUTDATED:
        return f"Outdated ({_short_compat_tag(pref_reason)})", QtGui.QColor("#e67e22")
    if pref_compat == COMPAT_UNTAGGED:
        return "Untagged — migrate/rebuild", QtGui.QColor("#f39c12")

    other_cached: list[str] = []
    if fp16_ready:
        other_cached.append("FP16")
    if bf16_ready:
        other_cached.append("BF16")
    if fp32_ready:
        other_cached.append("FP32")

    if other_cached:
        return f"Not built ({'/'.join(other_cached)} cached)", QtGui.QColor("#5dade2")
    return "Not built", QtGui.QColor("#95a5a6")


class ModelDownloadWorker(QtCore.QThread):
    """Background worker that downloads missing ONNX and companion model files."""

    item_started = QtCore.Signal(int, int, str)  # (idx_1based, total, asset_name)
    item_progress = QtCore.Signal(int, int)  # (downloaded_bytes, total_bytes)
    log_line = QtCore.Signal(str)
    downloads_finished = QtCore.Signal(
        list, list, bool
    )  # (succeeded, failed, cancelled)

    def __init__(
        self,
        missing_entries: list[dict[str, Any]],
        cancel_event: threading.Event,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.missing_entries = list(missing_entries)
        self.cancel_event = cancel_event

    def run(self) -> None:
        skip_hash = _should_skip_download_hash_check()
        succeeded: list[str] = []
        failed: list[str] = []
        total = len(self.missing_entries)

        try:
            for idx, entry in enumerate(self.missing_entries, start=1):
                asset_name = str(entry.get("model_name", "Unknown"))
                if self.cancel_event.is_set():
                    break

                self.item_started.emit(idx, total, asset_name)
                self.log_line.emit(
                    f"[Download] ({idx}/{total}) Fetching {asset_name}..."
                )

                def _progress(done: int, size: int) -> None:
                    self.item_progress.emit(done, size)

                try:
                    if entry.get("multipart_zip"):
                        ok = download_multipart_zip_model(
                            entry,
                            skip_hash_check=skip_hash,
                            progress_callback=_progress,
                            cancel_event=self.cancel_event,
                        )
                    else:
                        ok = download_file(
                            asset_name,
                            str(entry["local_path"]),
                            str(entry.get("hash", "")),
                            str(entry["url"]),
                            skip_hash_check=skip_hash,
                            progress_callback=_progress,
                            cancel_event=self.cancel_event,
                        )
                except Exception as exc:
                    ok = False
                    self.log_line.emit(
                        f"[Download] Error downloading {asset_name}: {exc}"
                    )

                if self.cancel_event.is_set():
                    self.log_line.emit(
                        f"[Download] Cancelled while downloading {asset_name}."
                    )
                    break

                if ok:
                    succeeded.append(asset_name)
                    self.log_line.emit(f"[Download] Completed {asset_name}.")
                else:
                    failed.append(asset_name)
                    self.log_line.emit(f"[Download] Failed to download {asset_name}.")
        except Exception as exc:
            self.log_line.emit(f"[Download] Unexpected download error: {exc}")
        finally:
            self.downloads_finished.emit(succeeded, failed, self.cancel_event.is_set())


class EngineBuildWorker(QtCore.QThread):
    """Background worker that runs ``TrtEngineBuilder.build_models`` off the GUI thread."""

    model_started = QtCore.Signal(
        int, int, str, str
    )  # (idx, total, model_name, precision)
    model_stage = QtCore.Signal(str, str)  # (model_name, stage_text)
    model_log = QtCore.Signal(str, str)  # (model_name, log_line)
    model_finished = QtCore.Signal(int, int, object)  # (idx, total, ModelBuildResult)
    build_completed = QtCore.Signal(list)  # list[ModelBuildResult]

    def __init__(
        self,
        builder: TrtEngineBuilder,
        selected_models: list[str],
        *,
        rebuild_existing: bool,
        cancel_event: threading.Event,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.builder = builder
        self.selected_models = list(selected_models)
        self.rebuild_existing = rebuild_existing
        self.cancel_event = cancel_event

    def run(self) -> None:
        results: list[ModelBuildResult] = []
        try:
            results = self.builder.build_models(
                self.selected_models,
                rebuild_existing=self.rebuild_existing,
                cancel_event=self.cancel_event,
                on_model_started=lambda i, n, name, prec: self.model_started.emit(
                    i, n, name, prec
                ),
                on_model_stage=lambda name, stage: self.model_stage.emit(name, stage),
                on_model_log=lambda name, line: self.model_log.emit(name, line),
                on_model_finished=lambda i, n, res: self.model_finished.emit(i, n, res),
            )
        except Exception as exc:
            self.model_log.emit("", f"[ERROR] Unexpected engine build failure: {exc}")
        finally:
            self.build_completed.emit(results)


class _NoWheelComboBox(QtWidgets.QComboBox):
    """ComboBox embedded in tree cells that ignores mouse-wheel scrolling.

    Prevents accidental Precision or Opt Level edits when the user scrolls
    through the model table, and removes the global stylesheet minimum width
    so the widget always fits inside its assigned column.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(0)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Let the parent tree widget handle scrolling instead of changing values."""
        event.ignore()


class _EngineModelTreeWidget(QtWidgets.QTreeWidget):
    """Model catalog tree widget hardened against accidental row selection.

    Fixes four Qt6 QTreeWidget quirks when rows contain embedded comboboxes:
    1. Hovering or drag-sweeping across rows never changes row selection.
    2. Regaining focus after a combobox popup closes or the window activates
       does not auto-select the first row when nothing is selected.
    3. Mouse tracking is disabled so passive pointer movement never triggers
       selection or details updates.
    4. Leaving the viewport refreshes paint so no hover highlight lingers.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("trtModelTree")
        self.setDragEnabled(False)
        self.setAutoScroll(False)
        self.setMouseTracking(False)
        self.viewport().setMouseTracking(False)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Ignore pointer movement so hovering or click-dragging never selects rows."""
        event.ignore()

    def focusInEvent(self, event: QtGui.QFocusEvent) -> None:
        """Avoid auto-selecting row 0 when focus returns from popups or window activation."""
        if self.currentItem() is None and event.reason() not in (
            QtCore.Qt.FocusReason.TabFocusReason,
            QtCore.Qt.FocusReason.BacktabFocusReason,
        ):
            QtWidgets.QAbstractScrollArea.focusInEvent(self, event)
            return
        super().focusInEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Force a viewport repaint on leave so hover highlights never stick."""
        super().leaveEvent(event)
        self.viewport().update()


class TrtEngineMigrationDialog(QtWidgets.QDialog):
    """Preview and execute legacy folder migration and untagged engine tagging."""

    def __init__(
        self,
        audit: CacheAuditSummary,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.audit = audit
        self.selected_mode: str | None = None  # "migrate_and_tag" | "delete_all"
        self.delete_incompatible: bool = False
        self.delete_redundant: bool = False

        self.setWindowTitle("Migrate Legacy & Untagged TensorRT Engines")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))
        self.setMinimumSize(940, 520)
        self.resize(1020, 580)

        self._build_ui()
        self._populate_candidates()
        self._update_action_buttons()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        env = self.audit.current_env
        title = QtWidgets.QLabel(
            f"Legacy & Untagged TensorRT Engines ({env.format_summary()})", self
        )
        tfont = title.font()
        tfont.setPointSize(tfont.pointSize() + 2)
        tfont.setBold(True)
        title.setFont(tfont)
        layout.addWidget(title)

        ort_str = env.ort_version or "current"
        trt_str = env.trt_version or "current"
        sm_str = format_gpu_sm(env.gpu_sm) or "current GPU"
        note = QtWidgets.QLabel(
            f"TensorRT version ({trt_str}) and GPU architecture ({sm_str}) are verified "
            "directly from each engine file before migration.\n"
            f"Legacy and untagged files do not store the onnxruntime-gpu version — choose "
            f"'Migrate & Tag' only if these engines were built with your current ONNX Runtime "
            f"({ort_str}); otherwise choose 'Delete Listed & Select for Rebuild' to compile "
            "fresh version-tagged engines.",
            self,
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        self.migration_tree = QtWidgets.QTreeWidget(self)
        self.migration_tree.setColumnCount(5)
        self.migration_tree.setHeaderLabels(
            ["Model", "Source", "Precision / Target", "Verification", "Planned Action"]
        )
        self.migration_tree.setRootIsDecorated(False)
        self.migration_tree.setAlternatingRowColors(True)
        hdr = self.migration_tree.header()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.migration_tree.setColumnWidth(0, 220)
        layout.addWidget(self.migration_tree, 1)

        self.orphan_note_label = QtWidgets.QLabel(self)
        self.orphan_note_label.setWordWrap(True)
        if self.audit.orphan_legacy_files:
            self.orphan_note_label.setText(
                f"Also detected {len(self.audit.orphan_legacy_files)} orphaned legacy "
                ".engine/.profile file(s) without a matching *_ctx.onnx in the old "
                "tensorrt-engines/ folder (will be removed if 'delete incompatible' is checked)."
            )
            self.orphan_note_label.setVisible(True)
        else:
            self.orphan_note_label.setVisible(False)
        layout.addWidget(self.orphan_note_label)

        has_incompat = bool(self.audit.incompatible_candidates) or bool(
            self.audit.orphan_legacy_files
        )
        has_redundant = any(
            c.action == ACTION_SKIP_ALREADY_PRESENT
            for c in self.audit.all_migration_candidates
        )

        self.chk_delete_incompatible = QtWidgets.QCheckBox(
            "Also delete incompatible / disallowed / orphaned legacy engines", self
        )
        self.chk_delete_incompatible.setChecked(has_incompat)
        self.chk_delete_incompatible.setEnabled(has_incompat)
        self.chk_delete_incompatible.toggled.connect(self._update_action_buttons)
        layout.addWidget(self.chk_delete_incompatible)

        self.chk_delete_redundant = QtWidgets.QCheckBox(
            "Also remove redundant legacy copies that are already built in precision folders",
            self,
        )
        self.chk_delete_redundant.setChecked(False)
        self.chk_delete_redundant.setEnabled(has_redundant)
        self.chk_delete_redundant.toggled.connect(self._update_action_buttons)
        layout.addWidget(self.chk_delete_redundant)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self.btn_delete_rebuild = QtWidgets.QPushButton(
            "Delete Listed && Select for Rebuild", self
        )
        self.btn_delete_rebuild.setToolTip(
            "Remove all listed legacy/untagged files and select those models in the "
            "Engine Manager so you can rebuild them fresh."
        )
        self.btn_delete_rebuild.clicked.connect(self._on_delete_rebuild_clicked)
        btn_row.addWidget(self.btn_delete_rebuild)

        migratable_count = len(self.audit.migratable_candidates)
        self.btn_migrate_tag = QtWidgets.QPushButton(
            f"Migrate && Tag Verified ({migratable_count})", self
        )
        mfont = self.btn_migrate_tag.font()
        mfont.setBold(True)
        self.btn_migrate_tag.setFont(mfont)
        self.btn_migrate_tag.clicked.connect(self._on_migrate_clicked)
        btn_row.addWidget(self.btn_migrate_tag)

        self.btn_cancel = QtWidgets.QPushButton("Cancel", self)
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

    def _populate_candidates(self) -> None:
        self.migration_tree.clear()
        for cand in self.audit.all_migration_candidates:
            item = QtWidgets.QTreeWidgetItem(self.migration_tree)
            item.setText(0, cand.model_name)
            source_label = (
                "Legacy folder"
                if cand.source_kind == SOURCE_LEGACY_ROOT
                else f"{os.path.basename(cand.target_precision_dir)}/ (untagged)"
            )
            item.setText(1, source_label)
            target_folder = os.path.basename(cand.target_precision_dir)
            item.setText(2, f"{cand.precision.upper()} → {target_folder}/")
            item.setText(3, self._format_verification(cand))
            action_text, action_color = self._format_action(cand)
            item.setText(4, action_text)
            item.setForeground(4, QtGui.QBrush(action_color))

    @staticmethod
    def _format_verification(cand: MigrationCandidate) -> str:
        compat = cand.compatibility
        if cand.action == ACTION_INCOMPATIBLE:
            return cand.reason or compat.reason
        bits: list[str] = []
        if compat.found_trt:
            mark = "✓" if compat.trt_verified_from_header or compat.found_trt else ""
            bits.append(f"TRT {compat.found_trt} {mark}".strip())
        if compat.found_sm:
            bits.append(f"{format_gpu_sm(compat.found_sm)} ✓")
        if not bits:
            return cand.reason or "Precision matched (ORT unrecorded)"
        return " · ".join(bits) + " (ORT unrecorded)"

    @staticmethod
    def _format_action(cand: MigrationCandidate) -> tuple[str, QtGui.QColor]:
        if cand.action == ACTION_MIGRATE_AND_TAG:
            return "Migrate & Tag", QtGui.QColor("#2ecc71")
        if cand.action == ACTION_TAG_IN_PLACE:
            return "Tag In-Place", QtGui.QColor("#2ecc71")
        if cand.action == ACTION_SKIP_ALREADY_PRESENT:
            return "Skip (already built)", QtGui.QColor("#5dade2")
        return "Incompatible (skip/delete)", QtGui.QColor("#e74c3c")

    def _update_action_buttons(self) -> None:
        can_migrate = (
            bool(self.audit.migratable_candidates)
            or self.chk_delete_incompatible.isChecked()
            or self.chk_delete_redundant.isChecked()
        )
        self.btn_migrate_tag.setEnabled(can_migrate)
        has_any_listed = bool(self.audit.all_migration_candidates) or bool(
            self.audit.orphan_legacy_files
        )
        self.btn_delete_rebuild.setEnabled(has_any_listed)

    def _on_migrate_clicked(self) -> None:
        self.selected_mode = "migrate_and_tag"
        self.delete_incompatible = self.chk_delete_incompatible.isChecked()
        self.delete_redundant = self.chk_delete_redundant.isChecked()
        self.accept()

    def _on_delete_rebuild_clicked(self) -> None:
        total = len(self.audit.all_migration_candidates) + len(
            self.audit.orphan_legacy_files
        )
        reply = QtWidgets.QMessageBox.question(
            self,
            "Delete Legacy / Untagged Engines",
            f"Delete {total} listed legacy/untagged engine item(s) and select "
            "those models in the Engine Manager for a fresh rebuild?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.selected_mode = "delete_all"
        self.delete_incompatible = True
        self.delete_redundant = True
        self.accept()


class TrtEngineManagerDialog(QtWidgets.QDialog):
    """Interactive dialog for configuring TensorRT FP16/BF16/FP32, opt levels, and building engines."""

    _LOG_MAX_BLOCKS = 600

    def __init__(
        self,
        main_window: "MainWindow",
        *,
        initial_setup: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        qt_parent = (
            parent
            if isinstance(parent, QtWidgets.QWidget)
            else (main_window if isinstance(main_window, QtWidgets.QWidget) else None)
        )
        super().__init__(qt_parent)
        self.main_window = main_window
        self.models_processor = main_window.models_processor
        self.function_worker = main_window.function_worker
        self.initial_setup = initial_setup

        self.setWindowTitle("Models — TensorRT Engine Manager")
        self.setWindowIcon(QtGui.QIcon(":/media/media/visomaster_small.png"))
        self.setMinimumSize(1200, 740)
        self.resize(1340, 800)

        # Hardware capability: BF16 TensorRT engines require Ampere+ (sm_80+).
        self._bf16_supported: bool = bool(
            platform_support.supports_trt_bf16(
                getattr(self.models_processor, "gpu_id", 0)
            )
        )

        # Internal state
        self._catalog: list[TrtModelEntry] = get_trt_model_catalog()
        self._model_items: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._category_items: dict[str, QtWidgets.QTreeWidgetItem] = {}
        self._precision_combos: dict[str, QtWidgets.QComboBox] = {}
        self._opt_level_combos: dict[str, QtWidgets.QComboBox] = {}
        self._pending_precisions: dict[str, str] = {}
        self._pending_opt_levels: dict[str, int] = {}
        self._model_statuses: dict[str, dict[str, Any]] = {}
        self._failed_model_diagnostics: dict[str, str] = {}
        self._last_failed_models: list[str] = []
        self._last_cache_audit: CacheAuditSummary | None = None
        self._updating_tree_checks: bool = False
        self._has_unsaved_precision_changes: bool = False
        self._selected_model_name: str | None = None

        # Active background operation state
        self._active_worker: Optional[QtCore.QThread] = None
        self._cancel_event = threading.Event()
        self._pending_build_after_download: list[str] = []
        self._current_model_started_monotonic: float = 0.0
        self._current_model_expected_seconds: float | None = None

        self._elapsed_timer = QtCore.QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._update_elapsed_label)

        self._build_ui()
        self._populate_model_tree()
        self._refresh_provider_banner()
        self._refresh_audit_banners()
        self._update_selection_summary()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(8)

        # --- Header ---
        header_top_row = QtWidgets.QHBoxLayout()
        title_label = QtWidgets.QLabel(
            "TensorRT Model Precision & Engine Builder", self
        )
        title_font = title_label.font()
        title_font.setPointSize(title_font.pointSize() + 3)
        title_font.setBold(True)
        title_label.setFont(title_font)
        header_top_row.addWidget(title_label, 1)

        self.runtime_env_label = QtWidgets.QLabel(
            f"Current Environment: {self._get_runtime_env_summary()}", self
        )
        env_font = self.runtime_env_label.font()
        env_font.setBold(True)
        self.runtime_env_label.setFont(env_font)
        self.runtime_env_label.setStyleSheet("color: #5dade2;")
        header_top_row.addWidget(self.runtime_env_label, 0)
        root_layout.addLayout(header_top_row)

        subtitle_text = (
            "Choose FP16 (whitelisted fastest models), BF16 (whitelisted FP32 dynamic range, "
            "RTX 30/40/50 Ampere+ GPUs), or FP32 (maximum accuracy; locked on unsafe models) "
            "plus a manual TensorRT Opt Level (0–5) per model. Caches are kept in separate folders "
            "(engine-fp16 / engine-bf16 / engine-fp32) so you can switch precisions "
            "without overwriting existing engines.\n"
            f"{AUDIT_ENVIRONMENT_NOTE}"
        )
        if self.initial_setup:
            subtitle_text = (
                "Initial TensorRT Setup — Check any models you want to pre-build below "
                "(or click 'Select Defaults (Core 3)' for RetinaFace, Inswapper128ArcFace, "
                "and Inswapper128).\n" + subtitle_text
            )
        subtitle_label = QtWidgets.QLabel(subtitle_text, self)
        subtitle_label.setWordWrap(True)
        root_layout.addWidget(subtitle_label)

        # --- Provider Warning Banner (hidden when TensorRT is active) ---
        self.provider_banner = QtWidgets.QFrame(self)
        self.provider_banner.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        banner_layout = QtWidgets.QHBoxLayout(self.provider_banner)
        banner_layout.setContentsMargins(8, 6, 8, 6)
        self.provider_banner_label = QtWidgets.QLabel(self.provider_banner)
        self.provider_banner_label.setWordWrap(True)
        banner_layout.addWidget(self.provider_banner_label, 1)
        self.switch_to_trt_button = QtWidgets.QPushButton(
            "Switch to TensorRT", self.provider_banner
        )
        self.switch_to_trt_button.clicked.connect(self._on_switch_to_tensorrt_clicked)
        banner_layout.addWidget(self.switch_to_trt_button)
        self.provider_banner.setVisible(False)
        root_layout.addWidget(self.provider_banner)

        # --- Outdated / Incompatible Engines Banner (hidden when clean) ---
        self.outdated_banner = QtWidgets.QFrame(self)
        self.outdated_banner.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.outdated_banner.setStyleSheet(
            "QFrame { border: 1px solid #e67e22; border-radius: 4px; }"
        )
        outdated_layout = QtWidgets.QHBoxLayout(self.outdated_banner)
        outdated_layout.setContentsMargins(8, 6, 8, 6)
        self.outdated_banner_label = QtWidgets.QLabel(self.outdated_banner)
        self.outdated_banner_label.setWordWrap(True)
        outdated_layout.addWidget(self.outdated_banner_label, 1)
        self.btn_select_outdated = QtWidgets.QPushButton(
            "Select Outdated", self.outdated_banner
        )
        self.btn_select_outdated.setToolTip(
            "Check all models whose cached engines are incompatible with the current ORT/TRT/GPU."
        )
        self.btn_select_outdated.clicked.connect(self._on_select_outdated_clicked)
        outdated_layout.addWidget(self.btn_select_outdated)
        self.btn_delete_outdated = QtWidgets.QPushButton(
            "Delete Outdated", self.outdated_banner
        )
        self.btn_delete_outdated.setToolTip(
            "Delete all incompatible engine caches across precision folders (and clear stale timing cache)."
        )
        self.btn_delete_outdated.clicked.connect(self._on_delete_outdated_clicked)
        outdated_layout.addWidget(self.btn_delete_outdated)
        self.outdated_banner.setVisible(False)
        root_layout.addWidget(self.outdated_banner)

        # --- Legacy / Untagged Engines Migration Banner (hidden when clean) ---
        self.migration_banner = QtWidgets.QFrame(self)
        self.migration_banner.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.migration_banner.setStyleSheet(
            "QFrame { border: 1px solid #4090a3; border-radius: 4px; }"
        )
        migration_layout = QtWidgets.QHBoxLayout(self.migration_banner)
        migration_layout.setContentsMargins(8, 6, 8, 6)
        self.migration_banner_label = QtWidgets.QLabel(self.migration_banner)
        self.migration_banner_label.setWordWrap(True)
        migration_layout.addWidget(self.migration_banner_label, 1)
        self.btn_migrate_banner = QtWidgets.QPushButton(
            "Migrate / Tag Engines...", self.migration_banner
        )
        self.btn_migrate_banner.setToolTip(
            "Verify and move legacy tensorrt-engines/ files into precision folders and apply version tags."
        )
        self.btn_migrate_banner.clicked.connect(self._open_migration_dialog)
        migration_layout.addWidget(self.btn_migrate_banner)
        self.migration_banner.setVisible(False)
        root_layout.addWidget(self.migration_banner)

        # --- Filter & Quick Actions Row 1 (Search / Filters) ---
        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setSpacing(8)

        self.search_box = QtWidgets.QLineEdit(self)
        self.search_box.setPlaceholderText(
            "Filter models by name, category, or audit note..."
        )
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(self._apply_tree_filters)
        filter_row.addWidget(self.search_box, 2)

        self.category_filter_combo = QtWidgets.QComboBox(self)
        self.category_filter_combo.addItem("All Categories")
        for category in get_model_categories():
            self.category_filter_combo.addItem(category)
        self.category_filter_combo.currentTextChanged.connect(self._apply_tree_filters)
        filter_row.addWidget(self.category_filter_combo, 1)

        self.only_unbuilt_checkbox = QtWidgets.QCheckBox("Only Unbuilt", self)
        self.only_unbuilt_checkbox.toggled.connect(self._apply_tree_filters)
        filter_row.addWidget(self.only_unbuilt_checkbox)

        self.only_fp16_checkbox = QtWidgets.QCheckBox(
            "Only Accelerated (FP16/BF16)", self
        )
        self.only_fp16_checkbox.setToolTip(
            "Show only models eligible for FP16 or BF16 acceleration (hide strict-FP32 models)."
        )
        self.only_fp16_checkbox.toggled.connect(self._apply_tree_filters)
        filter_row.addWidget(self.only_fp16_checkbox)

        self.force_rebuild_checkbox = QtWidgets.QCheckBox(
            "Force Rebuild Selected", self
        )
        self.force_rebuild_checkbox.setToolTip(
            "Rebuild selected models even if an engine already exists in the target precision folder."
        )
        filter_row.addWidget(self.force_rebuild_checkbox)

        retries_label = QtWidgets.QLabel("Retries / Model:", self)
        filter_row.addWidget(retries_label)
        self.retries_spinbox = QtWidgets.QSpinBox(self)
        self.retries_spinbox.setRange(MIN_PROBE_MAX_RETRIES, MAX_PROBE_MAX_RETRIES)
        self.retries_spinbox.setValue(self._get_initial_probe_max_retries())
        self.retries_spinbox.setToolTip(
            "Number of TensorRT build probe attempts per model before marking it failed (1–10).\n"
            "After each failed attempt, the model's partial cache and the shared TensorRT timing cache "
            "are cleared automatically so the next retry measures fresh tactic timings."
        )
        self.retries_spinbox.valueChanged.connect(self._on_retries_spinbox_changed)
        filter_row.addWidget(self.retries_spinbox)

        root_layout.addLayout(filter_row)

        # --- Quick Selection & Precision Preset Buttons ---
        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(6)

        self.btn_select_defaults = QtWidgets.QPushButton(
            "Select Defaults (Core 3)", self
        )
        self.btn_select_defaults.setToolTip(
            "Check RetinaFace, Inswapper128ArcFace, and Inswapper128 (unlocked)."
        )
        self.btn_select_defaults.clicked.connect(self.select_default_models)
        preset_row.addWidget(self.btn_select_defaults)

        self.btn_select_missing = QtWidgets.QPushButton("Select Missing Engines", self)
        self.btn_select_missing.setToolTip(
            "Check all models whose engine is not yet built in the chosen precision."
        )
        self.btn_select_missing.clicked.connect(self.select_missing_models)
        preset_row.addWidget(self.btn_select_missing)

        self.btn_select_all = QtWidgets.QPushButton("Select All", self)
        self.btn_select_all.clicked.connect(self.select_all_models)
        preset_row.addWidget(self.btn_select_all)

        self.btn_clear_selection = QtWidgets.QPushButton("Clear", self)
        self.btn_clear_selection.clicked.connect(self.clear_all_selections)
        preset_row.addWidget(self.btn_clear_selection)

        preset_row.addSpacing(12)

        self.btn_precision_default = QtWidgets.QPushButton(
            "Precision: Default (Best Safe)", self
        )
        self.btn_precision_default.setToolTip(
            "Set each model to its cross-GPU recommended default: FP16 where clean & fastest, "
            "BF16 where FP16 is unsafe and BF16 is clean & faster (sm_80+), and FP32 for "
            "mild-drift or strict-FP32 models."
        )
        self.btn_precision_default.clicked.connect(self.apply_default_fp16_precisions)
        preset_row.addWidget(self.btn_precision_default)

        self.btn_precision_all_bf16 = QtWidgets.QPushButton(
            "Precision: Safe BF16", self
        )
        self.btn_precision_all_bf16.setEnabled(self._bf16_supported)
        self.btn_precision_all_bf16.setToolTip(
            "Set all BF16-whitelisted models to BF16 (stored in engine-bf16/) "
            "and all non-BF16 models to FP32."
            if self._bf16_supported
            else "BF16 TensorRT engines require an NVIDIA Ampere or newer GPU (RTX 30/40/50, sm_80+)."
        )
        self.btn_precision_all_bf16.clicked.connect(self.apply_all_bf16_precisions)
        preset_row.addWidget(self.btn_precision_all_bf16)

        self.btn_precision_all_fp32 = QtWidgets.QPushButton("Precision: All FP32", self)
        self.btn_precision_all_fp32.setToolTip(
            "Switch every model to FP32 for maximum numerical accuracy."
        )
        self.btn_precision_all_fp32.clicked.connect(self.apply_all_fp32_precisions)
        preset_row.addWidget(self.btn_precision_all_fp32)

        self.btn_reset_opt_levels = QtWidgets.QPushButton("Reset Opt Levels (5)", self)
        self.btn_reset_opt_levels.setToolTip(
            "Reset every model's TensorRT builder optimization level back to 5 (Max)."
        )
        self.btn_reset_opt_levels.clicked.connect(self.reset_all_opt_levels)
        preset_row.addWidget(self.btn_reset_opt_levels)

        preset_row.addStretch(1)

        self.selection_summary_label = QtWidgets.QLabel(self)
        preset_row.addWidget(self.selection_summary_label)

        root_layout.addLayout(preset_row)

        # --- Main Categorized Model Tree ---
        self.model_tree = _EngineModelTreeWidget(self)
        self.model_tree.setColumnCount(8)
        self.model_tree.setHeaderLabels(
            [
                "Model",
                "Precision",
                "Opt Level",
                "Engine Status",
                "Speed Gain",
                "Latency (FP32 → Sel.)",
                "Quality / Loss",
                "Recommendation",
            ]
        )
        self.model_tree.setAlternatingRowColors(True)
        self.model_tree.setRootIsDecorated(True)
        self.model_tree.setUniformRowHeights(False)
        self.model_tree.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        header = self.model_tree.header()
        header.setSectionResizeMode(
            COL_MODEL, QtWidgets.QHeaderView.ResizeMode.Interactive
        )
        header.setSectionResizeMode(
            COL_PRECISION, QtWidgets.QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            COL_OPT_LEVEL, QtWidgets.QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            COL_STATUS, QtWidgets.QHeaderView.ResizeMode.Interactive
        )
        header.setSectionResizeMode(
            COL_SPEEDUP, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            COL_LATENCY, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            COL_QUALITY, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            COL_RECOMMENDATION, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.model_tree.setColumnWidth(COL_MODEL, 260)
        self.model_tree.setColumnWidth(COL_PRECISION, 108)
        self.model_tree.setColumnWidth(COL_OPT_LEVEL, 116)
        self.model_tree.setColumnWidth(COL_STATUS, 170)
        self._apply_model_tree_stylesheet()

        self.model_tree.itemChanged.connect(self._on_tree_item_changed)
        self.model_tree.itemSelectionChanged.connect(self._on_tree_selection_changed)
        root_layout.addWidget(self.model_tree, 1)

        # --- Selected Model Audit Details & Cache Controls ---
        details_group = QtWidgets.QGroupBox("Selected Model Audit Details", self)
        details_layout = QtWidgets.QHBoxLayout(details_group)
        details_layout.setContentsMargins(10, 6, 10, 6)
        details_layout.setSpacing(10)

        self.details_text_label = QtWidgets.QLabel(
            "Click any model row above to inspect full FP32 / BF16 / FP16 audit metrics, "
            "dependencies, and cache paths.",
            details_group,
        )
        self.details_text_label.setWordWrap(True)
        self.details_text_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        details_layout.addWidget(self.details_text_label, 1)

        cache_btn_col = QtWidgets.QVBoxLayout()
        cache_btn_col.setSpacing(4)
        self.btn_delete_fp16_cache = QtWidgets.QPushButton(
            "Delete FP16 Cache", details_group
        )
        self.btn_delete_fp16_cache.setEnabled(False)
        self.btn_delete_fp16_cache.clicked.connect(
            lambda: self._delete_selected_model_cache(PRECISION_FP16)
        )
        cache_btn_col.addWidget(self.btn_delete_fp16_cache)

        self.btn_delete_bf16_cache = QtWidgets.QPushButton(
            "Delete BF16 Cache", details_group
        )
        self.btn_delete_bf16_cache.setEnabled(False)
        self.btn_delete_bf16_cache.clicked.connect(
            lambda: self._delete_selected_model_cache(PRECISION_BF16)
        )
        cache_btn_col.addWidget(self.btn_delete_bf16_cache)

        self.btn_delete_fp32_cache = QtWidgets.QPushButton(
            "Delete FP32 Cache", details_group
        )
        self.btn_delete_fp32_cache.setEnabled(False)
        self.btn_delete_fp32_cache.clicked.connect(
            lambda: self._delete_selected_model_cache(PRECISION_FP32)
        )
        cache_btn_col.addWidget(self.btn_delete_fp32_cache)
        details_layout.addLayout(cache_btn_col)

        root_layout.addWidget(details_group)

        # --- Informational Status Line (dependency auto-check notices, etc.) ---
        self.info_status_label = QtWidgets.QLabel("", self)
        self.info_status_label.setWordWrap(True)
        root_layout.addWidget(self.info_status_label)

        # --- Live Build / Download Progress Panel (visible while active) ---
        self.progress_group = QtWidgets.QGroupBox("Build / Download Progress", self)
        progress_layout = QtWidgets.QVBoxLayout(self.progress_group)
        progress_layout.setContentsMargins(10, 6, 10, 6)
        progress_layout.setSpacing(6)

        top_prog_row = QtWidgets.QHBoxLayout()
        self.progress_model_label = QtWidgets.QLabel("Idle", self.progress_group)
        prog_font = self.progress_model_label.font()
        prog_font.setBold(True)
        self.progress_model_label.setFont(prog_font)
        top_prog_row.addWidget(self.progress_model_label, 1)

        self.progress_time_label = QtWidgets.QLabel("", self.progress_group)
        top_prog_row.addWidget(self.progress_time_label, 0)
        progress_layout.addLayout(top_prog_row)

        self.progress_stage_label = QtWidgets.QLabel("", self.progress_group)
        self.progress_stage_label.setWordWrap(True)
        progress_layout.addWidget(self.progress_stage_label)

        self.overall_progress_bar = QtWidgets.QProgressBar(self.progress_group)
        self.overall_progress_bar.setRange(0, 100)
        self.overall_progress_bar.setValue(0)
        progress_layout.addWidget(self.overall_progress_bar)

        log_header_row = QtWidgets.QHBoxLayout()
        self.toggle_log_button = QtWidgets.QPushButton(
            "Show Build Log", self.progress_group
        )
        self.toggle_log_button.setCheckable(True)
        self.toggle_log_button.setFlat(True)
        self.toggle_log_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.toggle_log_button.toggled.connect(self._on_toggle_log_clicked)
        log_header_row.addWidget(self.toggle_log_button)
        log_header_row.addStretch(1)

        self.btn_cancel_build = QtWidgets.QPushButton(
            "Cancel Operation", self.progress_group
        )
        self.btn_cancel_build.clicked.connect(self._on_cancel_operation_clicked)
        log_header_row.addWidget(self.btn_cancel_build)
        progress_layout.addLayout(log_header_row)

        self.log_view = QtWidgets.QPlainTextEdit(self.progress_group)
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(self._LOG_MAX_BLOCKS)
        self.log_view.setMinimumHeight(130)
        log_font = QtGui.QFont("Consolas")
        log_font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        self.log_view.setFont(log_font)
        self.log_view.setVisible(False)
        progress_layout.addWidget(self.log_view)

        self.progress_group.setVisible(False)
        root_layout.addWidget(self.progress_group)

        # --- Bottom Action Buttons ---
        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.setSpacing(8)

        self.btn_open_folder = QtWidgets.QPushButton("Open Engines Folder", self)
        self.btn_open_folder.clicked.connect(self._open_engines_folder)
        bottom_row.addWidget(self.btn_open_folder)

        self.btn_open_rtx_folder = QtWidgets.QPushButton("Open RTX Cache Folder", self)
        self.btn_open_rtx_folder.clicked.connect(self._open_rtx_cache_folder)
        bottom_row.addWidget(self.btn_open_rtx_folder)

        self.btn_clear_rtx_cache = QtWidgets.QPushButton("Clear RTX Cache...", self)
        self.btn_clear_rtx_cache.setToolTip(
            f"Delete the files of {trt_rtx.CACHE_ROOT}/ for all models. They are made "
            "again the next time each model is used."
        )
        self.btn_clear_rtx_cache.clicked.connect(self._on_clear_rtx_cache_clicked)
        bottom_row.addWidget(self.btn_clear_rtx_cache)

        self.btn_refresh_status = QtWidgets.QPushButton("Refresh Status", self)
        self.btn_refresh_status.clicked.connect(self.refresh_all_cache_statuses)
        bottom_row.addWidget(self.btn_refresh_status)

        self.btn_migrate_engines = QtWidgets.QPushButton("Migrate Legacy...", self)
        self.btn_migrate_engines.setToolTip(
            "Scan the legacy tensorrt-engines/ folder and precision subfolders for "
            "unmigrated or untagged engines."
        )
        self.btn_migrate_engines.clicked.connect(self._open_migration_dialog)
        bottom_row.addWidget(self.btn_migrate_engines)

        bottom_row.addStretch(1)

        self.btn_retry_failed = QtWidgets.QPushButton("Retry Failed", self)
        self.btn_retry_failed.setVisible(False)
        self.btn_retry_failed.setEnabled(False)
        self.btn_retry_failed.setToolTip(
            "Select only the model(s) that failed in the last build so you can "
            "adjust their Opt Level or precision and retry."
        )
        self.btn_retry_failed.clicked.connect(self._on_retry_failed_clicked)
        bottom_row.addWidget(self.btn_retry_failed)

        self.btn_save_preferences = QtWidgets.QPushButton(
            "Save Build Preferences", self
        )
        self.btn_save_preferences.clicked.connect(self.save_precision_preferences)
        bottom_row.addWidget(self.btn_save_preferences)

        self.btn_build_selected = QtWidgets.QPushButton("Build Selected Engines", self)
        build_font = self.btn_build_selected.font()
        build_font.setBold(True)
        self.btn_build_selected.setFont(build_font)
        self.btn_build_selected.clicked.connect(self._on_build_selected_clicked)
        bottom_row.addWidget(self.btn_build_selected)

        self.btn_close = QtWidgets.QPushButton("Close", self)
        self.btn_close.clicked.connect(self.close)
        bottom_row.addWidget(self.btn_close)

        root_layout.addLayout(bottom_row)

    # ------------------------------------------------------------------
    # Model Tree Population & Refresh
    # ------------------------------------------------------------------

    def _apply_model_tree_stylesheet(self) -> None:
        """Style the model tree and embedded comboboxes to prevent overlap and blue hover glitches.

        Overrides global QComboBox ``min-width: 6em`` (which otherwise overflows fixed
        columns) and applies opaque theme-aware hover/selection colors across both
        ``::item`` and ``::branch`` while leaving ``::item`` foreground color unset
        so per-cell semantic colors (green/amber/red) remain intact.
        """
        control_map = getattr(self.main_window, "control", None) or {}
        theme_name = str(control_map.get("ThemeSelection", "")).lower()
        is_light_theme = (
            "light" in theme_name
            or self.palette().color(QtGui.QPalette.ColorRole.WindowText).lightness()
            < 128
        )

        if is_light_theme:
            row_bg = "#f6f8fa"
            alt_bg = "#edf1f4"
            hover_bg = "#e6ecf0"
            selected_bg = "#bfe0eb"
            selected_inactive_bg = "#d4eaf2"
            text_fg = "#1c2730"
        else:
            row_bg = "#1c1d20"
            alt_bg = "#222428"
            hover_bg = "#272a30"
            selected_bg = "#244957"
            selected_inactive_bg = "#1f3740"
            text_fg = "#f0f0f0"

        self.model_tree.setStyleSheet(
            f"""
            QTreeView#trtModelTree {{
                outline: none;
                background-color: {row_bg};
                alternate-background-color: {alt_bg};
                color: {text_fg};
                selection-background-color: {selected_bg};
                selection-color: {text_fg};
            }}
            QTreeView#trtModelTree::item {{
                border: none;
            }}
            QTreeView#trtModelTree::item:hover:!selected {{
                background-color: {hover_bg};
            }}
            QTreeView#trtModelTree::item:selected,
            QTreeView#trtModelTree::item:selected:active {{
                background-color: {selected_bg};
            }}
            QTreeView#trtModelTree::item:selected:!active {{
                background-color: {selected_inactive_bg};
            }}
            QTreeView#trtModelTree::branch {{
                background-color: {row_bg};
            }}
            QTreeView#trtModelTree::branch:alternate {{
                background-color: {alt_bg};
            }}
            QTreeView#trtModelTree::branch:hover:!selected {{
                background-color: {hover_bg};
            }}
            QTreeView#trtModelTree::branch:selected,
            QTreeView#trtModelTree::branch:selected:active {{
                background-color: {selected_bg};
            }}
            QTreeView#trtModelTree::branch:selected:!active {{
                background-color: {selected_inactive_bg};
            }}
            QTreeView#trtModelTree QComboBox {{
                min-width: 0px;
                min-height: 20px;
                padding: 1px 18px 1px 6px;
                margin: 2px 4px;
            }}
            QTreeView#trtModelTree QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 16px;
                margin: 0px;
            }}
            """
        )

    def _adjust_embedded_column_dimensions(self) -> None:
        """Size Precision/Opt Level columns and row heights from live widget metrics."""
        prec_hint_w = 0
        prec_hint_h = 0
        if self._precision_combos:
            sample_prec = next(iter(self._precision_combos.values()))
            sample_prec.ensurePolished()
            hint = sample_prec.sizeHint()
            prec_hint_w = hint.width()
            prec_hint_h = hint.height()

        opt_hint_w = 0
        opt_hint_h = 0
        if self._opt_level_combos:
            sample_opt = next(iter(self._opt_level_combos.values()))
            sample_opt.ensurePolished()
            hint = sample_opt.sizeHint()
            opt_hint_w = hint.width()
            opt_hint_h = hint.height()

        prec_width = max(96, prec_hint_w + 12)
        locked_text_w = self.model_tree.fontMetrics().horizontalAdvance("FP32 (Locked)")
        prec_width = max(prec_width, locked_text_w + 18)

        opt_width = max(112, opt_hint_w + 12)
        row_height = max(28, max(prec_hint_h, opt_hint_h) + 2)

        self.model_tree.setColumnWidth(COL_PRECISION, prec_width)
        self.model_tree.setColumnWidth(COL_OPT_LEVEL, opt_width)
        for item in self._model_items.values():
            item.setSizeHint(COL_MODEL, QtCore.QSize(0, row_height))

    def _get_initial_probe_max_retries(self) -> int:
        """Read the persisted per-model probe retry count with safe fallback."""
        getter = getattr(self.models_processor, "get_probe_max_retries", None)
        if callable(getter):
            try:
                return int(getter())
            except Exception:
                pass
        prefs = getattr(self.models_processor, "precision_preferences", None)
        if prefs is not None and hasattr(prefs, "get_probe_max_retries"):
            try:
                return int(prefs.get_probe_max_retries())
            except Exception:
                pass
        return DEFAULT_PROBE_MAX_RETRIES

    def _get_initial_model_opt_level(self, model_name: str) -> int:
        """Read the persisted TensorRT builder optimization level for ``model_name``."""
        getter = getattr(self.models_processor, "get_model_opt_level", None)
        if callable(getter):
            try:
                return int(getter(model_name))
            except Exception:
                pass
        prefs = getattr(self.models_processor, "precision_preferences", None)
        if prefs is not None and hasattr(prefs, "get_model_opt_level"):
            try:
                return int(prefs.get_model_opt_level(model_name))
            except Exception:
                pass
        return DEFAULT_TRT_OPT_LEVEL

    def _populate_model_tree(self) -> None:
        """Populate the categorized QTreeWidget with all cataloged ONNX models."""
        self._updating_tree_checks = True
        rtx_active = self._is_rtx_provider_active()
        try:
            self.model_tree.clear()
            self._model_items.clear()
            self._category_items.clear()
            self._precision_combos.clear()
            self._opt_level_combos.clear()
            self._pending_precisions.clear()
            self._pending_opt_levels.clear()
            self._model_statuses.clear()
            self._selected_model_name = None

            # Group catalog entries by ordered category.
            entries_by_category: dict[str, list[TrtModelEntry]] = {
                cat: [] for cat in get_model_categories()
            }
            for entry in self._catalog:
                entries_by_category.setdefault(entry.category, []).append(entry)

            for category_name in get_model_categories():
                entries = entries_by_category.get(category_name, [])
                if not entries:
                    continue

                cat_item = QtWidgets.QTreeWidgetItem(self.model_tree)
                cat_item.setText(COL_MODEL, f"{category_name} ({len(entries)})")
                cat_font = cat_item.font(COL_MODEL)
                cat_font.setBold(True)
                cat_item.setFont(COL_MODEL, cat_font)
                cat_item.setFlags(
                    (cat_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable)
                    | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                    | QtCore.Qt.ItemFlag.ItemIsAutoTristate
                )
                cat_item.setData(COL_MODEL, ROLE_CATEGORY_NAME, category_name)
                cat_item.setExpanded(True)
                self._category_items[category_name] = cat_item

                for entry in entries:
                    model_name = entry.model_name
                    status = self.models_processor.get_model_engine_cache_status(
                        model_name
                    )
                    self._model_statuses[model_name] = status

                    allowed = get_allowed_precisions(
                        model_name, bf16_supported=self._bf16_supported
                    )
                    default_precision = TrtPrecisionPreferences.get_default_precision(
                        model_name, bf16_supported=self._bf16_supported
                    )
                    preferred_precision = str(status["preferred_precision"])
                    if preferred_precision not in allowed:
                        preferred_precision = default_precision
                    if rtx_active:
                        preferred_precision = trt_rtx_models.get(
                            model_name, default_precision
                        )
                    self._pending_precisions[model_name] = preferred_precision

                    item = QtWidgets.QTreeWidgetItem(cat_item)
                    item.setText(COL_MODEL, entry.display_name)
                    item.setData(COL_MODEL, ROLE_MODEL_NAME, model_name)
                    item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                    # Start completely clean with every model unchecked.
                    item.setCheckState(COL_MODEL, QtCore.Qt.CheckState.Unchecked)

                    item.setText(COL_RECOMMENDATION, entry.audit.recommendation)
                    self._model_items[model_name] = item

                    # Precision control enforced by cross-GPU FP16 & BF16 whitelists:
                    # - Strict-FP32 models (only FP32 allowed) are locked to FP32.
                    # - Accelerated models expose only their whitelisted precision(s) + FP32.
                    # - With the TensorRT-RTX provider, every precision is fixed.
                    if rtx_active:
                        engine = "RTX" if model_name in trt_rtx_models else "TensorRT"
                        item.setText(
                            COL_PRECISION, f"{preferred_precision.upper()} (Locked)"
                        )
                        item.setForeground(
                            COL_PRECISION, QtGui.QBrush(QtGui.QColor("#95a5a6"))
                        )
                        item.setToolTip(
                            COL_PRECISION,
                            f"Runs on {engine} in {preferred_precision.upper()}. "
                            f"Precisions are fixed with the {trt_rtx.PROVIDER_NAME} "
                            "provider.",
                        )
                    elif len(allowed) == 1:
                        self._pending_precisions[model_name] = PRECISION_FP32
                        item.setText(COL_PRECISION, "FP32 (Locked)")
                        item.setForeground(
                            COL_PRECISION, QtGui.QBrush(QtGui.QColor("#95a5a6"))
                        )
                        item.setToolTip(
                            COL_PRECISION,
                            f"Locked to FP32 — {entry.audit.recommendation}.",
                        )
                    else:
                        combo = _NoWheelComboBox(self.model_tree)
                        for prec in allowed:
                            combo.addItem(prec.upper(), prec)
                        if not _set_combo_by_data(combo, preferred_precision):
                            _set_combo_by_data(combo, default_precision)
                        self._pending_precisions[model_name] = str(
                            combo.currentData() or PRECISION_FP32
                        )
                        allowed_labels = ", ".join(p.upper() for p in allowed)
                        combo.setToolTip(
                            f"Allowed precisions for {model_name}: {allowed_labels}\n"
                            f"Default: {default_precision.upper()} — {entry.audit.recommendation}."
                        )
                        combo.currentIndexChanged.connect(
                            lambda _idx, m=model_name, c=combo: (
                                self._on_precision_combo_changed(m, c)
                            )
                        )
                        self.model_tree.setItemWidget(item, COL_PRECISION, combo)
                        self._precision_combos[model_name] = combo

                    # Audit gain / latency / quality columns reflect the active precision.
                    self._update_audit_columns_for_model(model_name)

                    # Manual per-model TensorRT builder optimization level (0-5).
                    initial_opt_level = self._get_initial_model_opt_level(model_name)
                    self._pending_opt_levels[model_name] = initial_opt_level
                    opt_combo = _NoWheelComboBox(self.model_tree)
                    for level_value, level_label in OPT_LEVEL_CHOICES:
                        opt_combo.addItem(level_label, level_value)
                    if not _set_combo_by_data(opt_combo, initial_opt_level):
                        _set_combo_by_data(opt_combo, DEFAULT_TRT_OPT_LEVEL)
                    opt_combo.setToolTip(
                        "Manual TensorRT builder optimization level (0–5, default 5).\n"
                        "Lower levels (e.g. 1 or 0) build faster and avoid TensorRT tactic "
                        "crashes on complex graphs such as GFPGAN or GPEN.\n"
                        "Saved per model until you change it."
                    )
                    opt_combo.currentIndexChanged.connect(
                        lambda _idx, m=model_name, c=opt_combo: (
                            self._on_opt_level_combo_changed(m, c)
                        )
                    )
                    opt_combo.setEnabled(not rtx_active)
                    self.model_tree.setItemWidget(item, COL_OPT_LEVEL, opt_combo)
                    self._opt_level_combos[model_name] = opt_combo

                    self._apply_status_to_item(model_name)

            self._sync_all_category_check_states()
            self._adjust_embedded_column_dimensions()
            self.model_tree.clearSelection()
            self.model_tree.setCurrentItem(None)
        finally:
            self._updating_tree_checks = False

    def _update_audit_columns_for_model(self, model_name: str) -> None:
        """Update Speed Gain, Latency, and Quality/Loss cells for the active precision."""
        item = self._model_items.get(model_name)
        entry = get_trt_model_entry(model_name)
        if item is None or entry is None:
            return
        precision = self._pending_precisions.get(model_name, PRECISION_FP32)

        if self._runs_on_rtx(model_name):
            # The audit was measured on classic TensorRT: its figures and warnings
            # (Inswapper128 "Corrupt" in FP16) do not apply to TensorRT RTX.
            for column in (COL_SPEEDUP, COL_LATENCY, COL_QUALITY):
                item.setText(column, "-")
                item.setData(column, QtCore.Qt.ItemDataRole.ForegroundRole, None)
            item.setText(
                COL_RECOMMENDATION, f"Runs on RTX in {precision.upper()}, fixed"
            )
            return

        item.setText(COL_SPEEDUP, _format_speedup_summary(entry, precision))
        speedup_color = _speedup_foreground_color(
            _speed_ratio_for_precision(entry, precision)
        )
        if speedup_color is not None:
            item.setForeground(COL_SPEEDUP, QtGui.QBrush(speedup_color))
        else:
            item.setData(COL_SPEEDUP, QtCore.Qt.ItemDataRole.ForegroundRole, None)

        item.setText(COL_LATENCY, _format_latency_summary(entry, precision))
        item.setText(COL_QUALITY, _format_quality_summary(entry, precision))
        item.setForeground(
            COL_QUALITY,
            QtGui.QBrush(
                _quality_foreground_color(_quality_tier_for_precision(entry, precision))
            ),
        )

    def _apply_status_to_item(self, model_name: str) -> None:
        """Update a single tree row's Engine Status cell using pending precision or last error."""
        item = self._model_items.get(model_name)
        status = self._model_statuses.get(model_name)
        if item is None or status is None:
            return
        display_status = dict(status)
        display_status["preferred_precision"] = self._pending_precisions.get(
            model_name, status["preferred_precision"]
        )
        if self._runs_on_rtx(model_name):
            ready = trt_rtx.has_cache(model_name)
            item.setText(
                COL_STATUS, "✓ RTX cache ready" if ready else "RTX: built on first use"
            )
            item.setForeground(
                COL_STATUS,
                QtGui.QBrush(QtGui.QColor("#2ecc71" if ready else "#95a5a6")),
            )
            item.setToolTip(COL_STATUS, f"{trt_rtx.CACHE_ROOT}/")
            return
        failure_diag = self._failed_model_diagnostics.get(model_name)
        text, color = _format_engine_status_text(
            display_status, failure_diagnosis=failure_diag
        )
        pref_prec = display_status["preferred_precision"]
        compat_reason = str(display_status.get(f"{pref_prec}_compat_reason") or "")
        item.setText(COL_STATUS, text)
        item.setForeground(COL_STATUS, QtGui.QBrush(color))
        item.setToolTip(COL_STATUS, failure_diag or compat_reason or "")

    def _get_runtime_env_summary(self) -> str:
        """Return a human-readable ORT · TRT · sm_XX runtime summary string."""
        getter = getattr(self.models_processor, "get_trt_runtime_env", None)
        if callable(getter):
            try:
                env = getter()
                if env is not None and hasattr(env, "format_summary"):
                    return str(env.format_summary())
            except Exception:
                pass
        try:
            return get_current_trt_runtime_env(
                getattr(self.models_processor, "gpu_id", 0)
            ).format_summary()
        except Exception:
            return "Unknown TensorRT Environment"

    def _refresh_audit_banners(self) -> None:
        """Scan caches for outdated, legacy, or untagged engines and update banners."""
        scanner = getattr(self.models_processor, "scan_tensorrt_engine_cache", None)
        if not callable(scanner):
            self._last_cache_audit = None
            self.outdated_banner.setVisible(False)
            self.migration_banner.setVisible(False)
            return

        try:
            audit = scanner()
        except Exception as exc:
            print(f"[WARN] Could not scan TensorRT engine caches for banners: {exc}")
            self._last_cache_audit = None
            self.outdated_banner.setVisible(False)
            self.migration_banner.setVisible(False)
            return

        self._last_cache_audit = audit
        if hasattr(self, "runtime_env_label"):
            self.runtime_env_label.setText(
                f"Current Environment: {audit.current_env.format_summary()}"
            )

        if audit.has_outdated:
            sample_reasons = list(
                dict.fromkeys(
                    e.compatibility.reason
                    for e in audit.outdated_entries
                    if e.compatibility.reason
                )
            )[:2]
            detail = f" ({'; '.join(sample_reasons)})" if sample_reasons else ""
            self.outdated_banner_label.setText(
                f"⚠ {len(audit.outdated_entries)} cached engine(s) across "
                f"{len(audit.outdated_model_names)} model(s) are incompatible with "
                f"{audit.current_env.format_summary()}{detail} and need rebuilding."
            )
            self.outdated_banner.setVisible(True)
        else:
            self.outdated_banner.setVisible(False)

        if audit.has_legacy_to_migrate or audit.has_untagged_to_tag:
            parts: list[str] = []
            if audit.legacy_entries:
                parts.append(
                    f"{len(audit.legacy_entries)} legacy engine(s) in old tensorrt-engines/"
                )
            if audit.untagged_in_precision_entries:
                parts.append(
                    f"{len(audit.untagged_in_precision_entries)} untagged engine(s) in precision folders"
                )
            if audit.orphan_legacy_files and not audit.legacy_entries:
                parts.append(
                    f"{len(audit.orphan_legacy_files)} orphaned legacy cache file(s)"
                )
            self.migration_banner_label.setText(
                "Found "
                + " and ".join(parts)
                + ". Verify and migrate/tag them into the new versioned structure, or delete & rebuild."
            )
            self.migration_banner.setVisible(True)
        else:
            self.migration_banner.setVisible(False)

    def _on_select_outdated_clicked(self) -> None:
        """Select all models that have outdated/incompatible caches."""
        audit = self._last_cache_audit
        if audit is None or not audit.outdated_entries:
            self.info_status_label.setText("No outdated TensorRT engines found.")
            return
        model_names = set(audit.outdated_model_names)
        self.set_selected_models(model_names)
        self.info_status_label.setText(
            f"Selected {len(model_names)} model(s) with outdated TensorRT engines — "
            "click 'Build Selected Engines' to rebuild them."
        )

    def _on_delete_outdated_clicked(self) -> None:
        """Confirm and delete all incompatible/outdated engine caches."""
        audit = self._last_cache_audit
        if audit is None or not audit.outdated_entries:
            return
        deleter = getattr(self.models_processor, "delete_outdated_engine_caches", None)
        if not callable(deleter):
            return

        reply = QtWidgets.QMessageBox.question(
            self,
            "Delete Outdated Engines",
            f"Delete {len(audit.outdated_entries)} incompatible TensorRT engine cache(s) "
            f"across {len(audit.outdated_model_names)} model(s)?\n\n"
            "Compatible engines will NOT be affected.",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        deleted_count, timing_cleared = deleter()
        self.refresh_all_cache_statuses()
        msg = f"Deleted {deleted_count} outdated TensorRT engine cache(s)."
        if timing_cleared:
            msg += " Cleared stale shared timing cache."
        self.info_status_label.setText(msg)

    def _open_migration_dialog(self) -> None:
        """Scan for legacy/untagged engines and open ``TrtEngineMigrationDialog``."""
        scanner = getattr(self.models_processor, "scan_tensorrt_engine_cache", None)
        migrator = getattr(
            self.models_processor, "migrate_legacy_and_untagged_engines", None
        )
        if not callable(scanner) or not callable(migrator):
            QtWidgets.QMessageBox.information(
                self,
                "Engine Migration Unavailable",
                "This ModelsProcessor instance does not support engine migration.",
            )
            return

        audit = scanner()
        self._last_cache_audit = audit
        if not audit.has_legacy_to_migrate and not audit.has_untagged_to_tag:
            QtWidgets.QMessageBox.information(
                self,
                "No Legacy or Untagged Engines",
                "No legacy engines in tensorrt-engines/ and no untagged engines "
                "in precision subfolders were found.",
            )
            self._refresh_audit_banners()
            return

        dlg = TrtEngineMigrationDialog(audit, parent=self)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted or not dlg.selected_mode:
            return

        candidates = audit.all_migration_candidates
        report = migrator(
            candidates,
            mode=dlg.selected_mode,
            delete_incompatible=dlg.delete_incompatible,
            delete_redundant_legacy=dlg.delete_redundant,
            orphan_legacy_files=audit.orphan_legacy_files,
        )
        self.refresh_all_cache_statuses()

        summary_bits: list[str] = []
        if report.migrated:
            summary_bits.append(f"Migrated: {len(report.migrated)}")
        if report.tagged_in_place:
            summary_bits.append(f"Tagged in-place: {len(report.tagged_in_place)}")
        if report.deleted:
            summary_bits.append(f"Deleted: {len(report.deleted)}")
        if report.skipped:
            summary_bits.append(f"Skipped: {len(report.skipped)}")
        if report.removed_empty_legacy_dir:
            summary_bits.append("Removed empty legacy folder")
        if report.errors:
            summary_bits.append(f"Errors: {len(report.errors)}")

        summary_line = " · ".join(summary_bits) or "No changes applied."
        self.info_status_label.setText(summary_line)

        if dlg.selected_mode == "delete_all":
            affected = {
                c.model_name for c in candidates if c.model_name in self._model_items
            }
            if affected:
                self.set_selected_models(affected)

        detail_text = summary_line
        if report.errors:
            detail_text += "\n\nErrors:\n" + "\n".join(
                f"  • {err}" for err in report.errors[:10]
            )
        QtWidgets.QMessageBox.information(
            self, "TensorRT Engine Migration Complete", detail_text
        )

    def refresh_all_cache_statuses(self) -> None:
        """Re-scan disk caches for every model and refresh the tree & details panel."""
        for entry in self._catalog:
            status = self.models_processor.get_model_engine_cache_status(
                entry.model_name
            )
            self._model_statuses[entry.model_name] = status
            self._apply_status_to_item(entry.model_name)
        self._refresh_audit_banners()
        self._apply_tree_filters()
        self._refresh_selected_model_details()
        self._update_selection_summary()

    # ------------------------------------------------------------------
    # Provider Banner & Switching
    # ------------------------------------------------------------------

    def _is_tensorrt_provider_active(self) -> bool:
        return getattr(self.models_processor, "provider_name", "") in (
            "TensorRT",
            "TensorRT-Engine",
        )

    def _is_rtx_provider_active(self) -> bool:
        """Return True if precisions are fixed by the TensorRT-RTX provider."""
        return (
            getattr(self.models_processor, "provider_name", "")
            == trt_rtx.PROVIDER_NAME
        )

    def _runs_on_rtx(self, model_name: str) -> bool:
        """Return True if the active provider runs ``model_name`` on TensorRT RTX."""
        return self._is_rtx_provider_active() and model_name in trt_rtx_models

    def _is_engine_ready(self, model_name: str) -> bool:
        """Return True if the engine that the active provider would use is on disk."""
        if self._runs_on_rtx(model_name):
            return trt_rtx.has_cache(model_name)
        status = self._model_statuses.get(model_name, {})
        precision = self._pending_precisions.get(
            model_name, status.get("preferred_precision", PRECISION_FP32)
        )
        return _is_precision_engine_ready(status, precision)

    def _refresh_provider_banner(self) -> None:
        """Show/hide the non-TensorRT provider banner and gate Build button."""
        is_trt = self._is_tensorrt_provider_active()
        self.provider_banner.setVisible(not is_trt)
        # Also shown when another provider is active, to free the space of an old cache.
        show_rtx = self._is_rtx_provider_active() or os.path.isdir(trt_rtx.CACHE_ROOT)
        self.btn_open_rtx_folder.setVisible(show_rtx)
        self.btn_clear_rtx_cache.setVisible(show_rtx)
        if not is_trt:
            active = getattr(self.models_processor, "provider_name", "Unknown")
            has_trt = platform_support.has_tensorrt() and platform_support.has_cuda()
            if self._is_rtx_provider_active():
                self.provider_banner_label.setText(
                    f"Active execution provider is '{active}': the precision of each "
                    "model is fixed. Engines are built the first time a model is used, "
                    f"in {trt_rtx.CACHE_ROOT}/ for the models on RTX. Switch to "
                    "TensorRT to choose precisions or build TensorRT engines."
                )
            elif has_trt:
                self.provider_banner_label.setText(
                    f"Active execution provider is '{active}'. You can review audit "
                    "data and save FP16/BF16/FP32 preferences now, or switch to TensorRT "
                    "to build engines."
                )
            else:
                self.provider_banner_label.setText(
                    f"Active execution provider is '{active}', and TensorRT is not "
                    "available on this machine. You can browse audit information and "
                    "edit preferences, but engine building requires NVIDIA TensorRT."
                )
            self.switch_to_trt_button.setVisible(has_trt)

        is_busy = self._active_worker is not None
        self.btn_build_selected.setEnabled(is_trt and not is_busy)
        if not is_busy:
            self._set_preference_controls_enabled(True)

    def _set_preference_controls_enabled(self, enabled: bool) -> None:
        """Enable what changes the saved preferences, never with fixed precisions."""
        enabled = enabled and not self._is_rtx_provider_active()
        for widget in (
            self.retries_spinbox,
            self.btn_precision_default,
            self.btn_precision_all_fp32,
            self.btn_reset_opt_levels,
            self.btn_save_preferences,
        ):
            widget.setEnabled(enabled)
        self.btn_precision_all_bf16.setEnabled(enabled and self._bf16_supported)

    def _on_switch_to_tensorrt_clicked(self) -> None:
        """Switch the application's execution provider to TensorRT from the banner."""
        from app.ui.widgets.actions import control_actions

        was_rtx = self._is_rtx_provider_active()
        self.main_window.control["ProvidersPrioritySelection"] = "TensorRT"
        provider_widget = self.main_window.parameter_widgets.get(
            "ProvidersPrioritySelection"
        )
        if provider_widget is not None and hasattr(provider_widget, "setCurrentText"):
            provider_widget.setCurrentText("TensorRT")
        try:
            control_actions.change_execution_provider(self.main_window, "TensorRT")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Provider Switch Failed", f"Could not switch to TensorRT:\n{exc}"
            )
        if was_rtx:
            self._populate_model_tree()
            self._update_details_panel_for_item(None)
            self._apply_tree_filters()
            self._update_selection_summary()
        self._refresh_provider_banner()

    # ------------------------------------------------------------------
    # Selection, Dependencies & Precision Controls
    # ------------------------------------------------------------------

    def _on_tree_item_changed(
        self, item: QtWidgets.QTreeWidgetItem, column: int
    ) -> None:
        if self._updating_tree_checks or column != COL_MODEL:
            return

        model_name = item.data(COL_MODEL, ROLE_MODEL_NAME)
        category_name = item.data(COL_MODEL, ROLE_CATEGORY_NAME)

        self._updating_tree_checks = True
        try:
            if category_name:
                # Category header toggled -> apply check state to all visible child models.
                target_state = item.checkState(COL_MODEL)
                if target_state != QtCore.Qt.CheckState.PartiallyChecked:
                    for idx in range(item.childCount()):
                        child = item.child(idx)
                        if not child.isHidden():
                            child.setCheckState(COL_MODEL, target_state)
            elif model_name:
                # Auto-check runtime dependencies when a model is newly checked.
                # Dependencies remain unlocked so the user can still uncheck them.
                if item.checkState(COL_MODEL) == QtCore.Qt.CheckState.Checked:
                    entry = get_trt_model_entry(model_name)
                    auto_checked: list[str] = []
                    if entry is not None:
                        for dep_name in entry.dependencies:
                            dep_item = self._model_items.get(dep_name)
                            if (
                                dep_item is not None
                                and dep_item.checkState(COL_MODEL)
                                != QtCore.Qt.CheckState.Checked
                            ):
                                dep_item.setCheckState(
                                    COL_MODEL, QtCore.Qt.CheckState.Checked
                                )
                                auto_checked.append(dep_name)
                    if auto_checked:
                        self.info_status_label.setText(
                            f"Auto-selected companion/dependency model(s) for {model_name}: "
                            f"{', '.join(auto_checked)} (you may uncheck any if desired)."
                        )
            self._sync_all_category_check_states()
        finally:
            self._updating_tree_checks = False

        self._update_selection_summary()

    def _sync_all_category_check_states(self) -> None:
        """Keep every category header's tri-state checkbox in sync with its children."""
        for cat_item in self._category_items.values():
            total = cat_item.childCount()
            if total == 0:
                continue
            checked_count = sum(
                1
                for i in range(total)
                if cat_item.child(i).checkState(COL_MODEL)
                == QtCore.Qt.CheckState.Checked
            )
            if checked_count == 0:
                cat_item.setCheckState(COL_MODEL, QtCore.Qt.CheckState.Unchecked)
            elif checked_count == total:
                cat_item.setCheckState(COL_MODEL, QtCore.Qt.CheckState.Checked)
            else:
                cat_item.setCheckState(COL_MODEL, QtCore.Qt.CheckState.PartiallyChecked)

    def _on_precision_combo_changed(
        self, model_name: str, combo: QtWidgets.QComboBox
    ) -> None:
        """Track unsaved precision edit and update row gain/loss & status cells."""
        new_precision = str(combo.currentData() or PRECISION_FP32)
        self._pending_precisions[model_name] = new_precision
        self._has_unsaved_precision_changes = True
        self._update_audit_columns_for_model(model_name)
        self._apply_status_to_item(model_name)
        if self._selected_model_name == model_name:
            self._refresh_selected_model_details()
        self._update_selection_summary()

    def _on_opt_level_combo_changed(
        self, model_name: str, combo: QtWidgets.QComboBox
    ) -> None:
        """Track unsaved per-model TensorRT optimization level edit."""
        data = combo.currentData()
        new_level = int(data) if data is not None else DEFAULT_TRT_OPT_LEVEL
        self._pending_opt_levels[model_name] = new_level
        self._has_unsaved_precision_changes = True
        if self._selected_model_name == model_name:
            self._refresh_selected_model_details()

    def _on_retries_spinbox_changed(self, _value: int) -> None:
        """Mark build preferences dirty when the probe retry count changes."""
        self._has_unsaved_precision_changes = True

    def get_selected_models(self) -> list[str]:
        """Return canonical names of all currently checked models."""
        return [
            entry.model_name
            for entry in self._catalog
            if (item := self._model_items.get(entry.model_name)) is not None
            and item.checkState(COL_MODEL) == QtCore.Qt.CheckState.Checked
        ]

    def set_selected_models(self, model_names: set[str]) -> None:
        """Programmatically set the exact set of checked models."""
        self._updating_tree_checks = True
        try:
            for name, item in self._model_items.items():
                item.setCheckState(
                    COL_MODEL,
                    QtCore.Qt.CheckState.Checked
                    if name in model_names
                    else QtCore.Qt.CheckState.Unchecked,
                )
            self._sync_all_category_check_states()
        finally:
            self._updating_tree_checks = False
        self._update_selection_summary()

    def select_default_models(self) -> None:
        """Check only the 3 default core models (RetinaFace, Inswapper128ArcFace, Inswapper128)."""
        self.set_selected_models(set(get_default_selected_models()))
        self.info_status_label.setText(
            "Selected default core models: RetinaFace, Inswapper128ArcFace, Inswapper128."
        )

    def select_missing_models(self) -> None:
        """Check every model whose engine is not yet built in its chosen precision."""
        missing: set[str] = set()
        for entry in self._catalog:
            if not self._is_engine_ready(entry.model_name):
                missing.add(entry.model_name)
        self.set_selected_models(missing)
        self.info_status_label.setText(
            f"Selected {len(missing)} model(s) not yet built for their chosen precision."
        )

    def select_all_models(self) -> None:
        """Check all cataloged models."""
        self.set_selected_models({entry.model_name for entry in self._catalog})

    def clear_all_selections(self) -> None:
        """Uncheck all cataloged models."""
        self.set_selected_models(set())

    def apply_default_fp16_precisions(self) -> None:
        """Reset every model to its cross-GPU recommended default precision."""
        for model_name, combo in self._precision_combos.items():
            target = TrtPrecisionPreferences.get_default_precision(
                model_name, bf16_supported=self._bf16_supported
            )
            combo.blockSignals(True)
            if not _set_combo_by_data(combo, target):
                _set_combo_by_data(combo, PRECISION_FP32)
                target = PRECISION_FP32
            combo.blockSignals(False)
            self._pending_precisions[model_name] = target
            self._update_audit_columns_for_model(model_name)
            self._apply_status_to_item(model_name)
        self._has_unsaved_precision_changes = True
        self._refresh_selected_model_details()
        self._update_selection_summary()
        self.info_status_label.setText(
            "Reset to recommended defaults (best safe FP16/BF16; mild-drift & strict-FP32 "
            "models set to FP32; click Save or Build to persist)."
        )

    def apply_all_bf16_precisions(self) -> None:
        """Set all BF16-whitelisted models to BF16 and all other models to FP32 (sm_80+)."""
        if not self._bf16_supported:
            return
        for model_name, combo in self._precision_combos.items():
            target = (
                PRECISION_BF16
                if is_model_bf16_whitelisted(model_name)
                else PRECISION_FP32
            )
            combo.blockSignals(True)
            if not _set_combo_by_data(combo, target):
                _set_combo_by_data(combo, PRECISION_FP32)
                target = PRECISION_FP32
            combo.blockSignals(False)
            self._pending_precisions[model_name] = target
            self._update_audit_columns_for_model(model_name)
            self._apply_status_to_item(model_name)
        self._has_unsaved_precision_changes = True
        self._refresh_selected_model_details()
        self._update_selection_summary()
        self.info_status_label.setText(
            "BF16-whitelisted models set to BF16; non-BF16 models set to FP32 "
            "(click Save or Build to persist)."
        )

    def apply_all_fp32_precisions(self) -> None:
        """Set every model in the UI to FP32."""
        for model_name, combo in self._precision_combos.items():
            combo.blockSignals(True)
            _set_combo_by_data(combo, PRECISION_FP32)
            combo.blockSignals(False)
            self._pending_precisions[model_name] = PRECISION_FP32
            self._update_audit_columns_for_model(model_name)
            self._apply_status_to_item(model_name)
        self._has_unsaved_precision_changes = True
        self._refresh_selected_model_details()
        self._update_selection_summary()
        self.info_status_label.setText(
            "All models set to FP32 (click Save or Build to persist)."
        )

    def reset_all_opt_levels(self) -> None:
        """Reset every model's TensorRT builder optimization level in the UI to 5 (Max)."""
        for model_name, opt_combo in self._opt_level_combos.items():
            opt_combo.blockSignals(True)
            _set_combo_by_data(opt_combo, DEFAULT_TRT_OPT_LEVEL)
            opt_combo.blockSignals(False)
            self._pending_opt_levels[model_name] = DEFAULT_TRT_OPT_LEVEL
        self._has_unsaved_precision_changes = True
        self._refresh_selected_model_details()
        self.info_status_label.setText(
            f"All model optimization levels reset to {DEFAULT_TRT_OPT_LEVEL} "
            "(click Save or Build to persist)."
        )

    def _apply_tree_filters(self) -> None:
        """Filter visible rows by search text, category, unbuilt state, and FP16 eligibility."""
        query = self.search_box.text().strip().lower()
        selected_cat = self.category_filter_combo.currentText()
        only_unbuilt = self.only_unbuilt_checkbox.isChecked()
        only_fp16 = self.only_fp16_checkbox.isChecked()

        for category_name, cat_item in self._category_items.items():
            category_matches = (
                selected_cat == "All Categories" or category_name == selected_cat
            )
            any_child_visible = False

            for i in range(cat_item.childCount()):
                child = cat_item.child(i)
                model_name = child.data(COL_MODEL, ROLE_MODEL_NAME)
                entry = get_trt_model_entry(model_name)
                if entry is None:
                    continue

                visible = category_matches
                if visible and query:
                    haystack = (
                        f"{entry.model_name} {entry.display_name} "
                        f"{entry.category} {entry.audit.recommendation} "
                        f"{entry.audit.detailed_notes}"
                    ).lower()
                    visible = query in haystack

                if visible and only_fp16:
                    if self._runs_on_rtx(model_name):
                        visible = trt_rtx_models[model_name] != PRECISION_FP32
                    else:
                        visible = not is_model_strict_fp32(
                            model_name, bf16_supported=self._bf16_supported
                        )

                if visible and only_unbuilt:
                    visible = not self._is_engine_ready(model_name)

                child.setHidden(not visible)
                if visible:
                    any_child_visible = True

            cat_item.setHidden(not any_child_visible)

    def _update_selection_summary(self) -> None:
        selected = self.get_selected_models()
        fp16_selected = sum(
            1
            for name in selected
            if self._pending_precisions.get(name, PRECISION_FP32) == PRECISION_FP16
        )
        bf16_selected = sum(
            1
            for name in selected
            if self._pending_precisions.get(name, PRECISION_FP32) == PRECISION_BF16
        )
        fp32_selected = len(selected) - fp16_selected - bf16_selected
        self.selection_summary_label.setText(
            f"Selected: {len(selected)} "
            f"({fp16_selected} FP16, {bf16_selected} BF16, {fp32_selected} FP32)"
        )

    # ------------------------------------------------------------------
    # Details Panel & Per-Model Cache Deletion
    # ------------------------------------------------------------------

    def _on_tree_selection_changed(self) -> None:
        """Update the details panel only when a new model row is explicitly selected."""
        selected = self.model_tree.selectedItems()
        if not selected:
            return
        item = selected[0]
        model_name = item.data(COL_MODEL, ROLE_MODEL_NAME)
        if not model_name or model_name == self._selected_model_name:
            return
        self._selected_model_name = str(model_name)
        self._update_details_panel_for_item(item)

    def _get_selected_model_item(self) -> QtWidgets.QTreeWidgetItem | None:
        """Return the tree item for the currently selected model (if any)."""
        if self._selected_model_name:
            return self._model_items.get(self._selected_model_name)
        return None

    def _refresh_selected_model_details(self) -> None:
        """Refresh the details panel for the currently selected model without changing selection."""
        item = self._get_selected_model_item()
        if item is not None:
            self._update_details_panel_for_item(item)

    def _select_model_row(self, model_name: str) -> None:
        """Explicitly select ``model_name`` in the tree and refresh its details panel."""
        item = self._model_items.get(model_name)
        if item is None:
            return
        self.model_tree.setCurrentItem(item)
        item.setSelected(True)
        self._selected_model_name = model_name
        self._update_details_panel_for_item(item)
        self.model_tree.scrollToItem(item)

    def _update_details_panel_for_item(
        self, item: QtWidgets.QTreeWidgetItem | None
    ) -> None:
        model_name = item.data(COL_MODEL, ROLE_MODEL_NAME) if item is not None else None
        entry = get_trt_model_entry(model_name) if model_name else None
        if entry is None:
            self.details_text_label.setText(
                "Click any model row above to inspect full FP32 / BF16 / FP16 audit metrics, "
                "dependencies, and cache availability."
            )
            self.btn_delete_fp16_cache.setEnabled(False)
            self.btn_delete_bf16_cache.setEnabled(False)
            self.btn_delete_fp32_cache.setEnabled(False)
            return

        audit = entry.audit
        status = self._model_statuses.get(entry.model_name, {})
        deps_str = ", ".join(entry.dependencies) if entry.dependencies else "None"

        def _describe_precision_cache(prec: str) -> str:
            loc = status.get(f"{prec}_cache_location")
            compat_status = status.get(f"{prec}_compat_status")
            compat_reason = str(status.get(f"{prec}_compat_reason") or "")
            ver = status.get(f"{prec}_engine_versions") or {}
            if not loc:
                return "Not cached"
            if compat_status == COMPAT_OUTDATED:
                return f"Outdated ({compat_reason or loc})"
            if compat_status == COMPAT_UNTAGGED:
                return (
                    f"Untagged ({loc} — {compat_reason})"
                    if compat_reason
                    else f"Untagged ({loc})"
                )
            ver_bits: list[str] = []
            if ver.get("ort"):
                ver_bits.append(f"ORT {ver['ort']}")
            if ver.get("trt"):
                ver_bits.append(f"TRT {ver['trt']}")
            if ver.get("sm"):
                ver_bits.append(format_gpu_sm(ver["sm"]))
            if ver.get("opt_level") is not None:
                ver_bits.append(f"opt={ver['opt_level']}")
            if ver_bits:
                return f"{loc} ({' · '.join(ver_bits)})"
            return str(loc)

        fp16_loc = _describe_precision_cache(PRECISION_FP16)
        bf16_loc = _describe_precision_cache(PRECISION_BF16)
        fp32_loc = _describe_precision_cache(PRECISION_FP32)
        current_opt_level = self._pending_opt_levels.get(
            entry.model_name, DEFAULT_TRT_OPT_LEVEL
        )
        selected_precision = self._pending_precisions.get(
            entry.model_name, PRECISION_FP32
        )

        # Baseline line
        base_bits: list[str] = [f"Weights: {audit.weights_precision}"]
        if audit.trt_fp32_ms is not None:
            base_bits.append(f"TRT FP32: {audit.trt_fp32_ms:.2f} ms")
        if audit.cuda_fp32_ms is not None:
            base_bits.append(f"CUDA FP32: {audit.cuda_fp32_ms:.2f} ms")
        if audit.verified_opt_levels:
            base_bits.append(f"Verified: {audit.verified_opt_levels}")

        # FP16 comparison line
        fp16_status_tag = (
            "Allowed" if is_model_fp16_whitelisted(entry.model_name) else "Disabled"
        )
        fp16_parts: list[str] = [fp16_status_tag]
        if audit.trt_fp16_ms is not None:
            fp16_parts.append(
                f"{_format_speed_gain(audit.speedup_fp16_vs_fp32)} ({audit.trt_fp16_ms:.2f} ms)"
            )
        fp16_parts.append(_format_quality_summary(entry, PRECISION_FP16))
        fp16_tech: list[str] = []
        if audit.psnr_db is not None:
            fp16_tech.append(f"PSNR {audit.psnr_db:.1f} dB")
        if audit.cosine_similarity is not None:
            fp16_tech.append(f"Cos {audit.cosine_similarity:.5f}")
        if audit.relative_l2_error is not None:
            fp16_tech.append(f"Rel L2 {audit.relative_l2_error:.4f}")
        if audit.nan_count > 0:
            fp16_tech.append(f"NaNs {audit.nan_count:,}")
        fp16_line = " · ".join(fp16_parts) + (
            f" [{', '.join(fp16_tech)}]" if fp16_tech else ""
        )

        # BF16 comparison line
        bf16_status_tag = (
            "Allowed"
            if (self._bf16_supported and is_model_bf16_whitelisted(entry.model_name))
            else (
                "Whitelist (needs sm_80+)"
                if is_model_bf16_whitelisted(entry.model_name)
                else "Disabled"
            )
        )
        bf16_parts: list[str] = [bf16_status_tag]
        if audit.trt_bf16_ms is not None:
            bf16_parts.append(
                f"{_format_speed_gain(audit.speedup_bf16_vs_fp32)} ({audit.trt_bf16_ms:.2f} ms)"
            )
        bf16_parts.append(_format_quality_summary(entry, PRECISION_BF16))
        bf16_tech: list[str] = []
        if audit.bf16_psnr_db is not None:
            bf16_tech.append(f"PSNR {audit.bf16_psnr_db:.1f} dB")
        if audit.bf16_cosine_similarity is not None:
            bf16_tech.append(f"Cos {audit.bf16_cosine_similarity:.5f}")
        if audit.bf16_relative_l2_error is not None:
            bf16_tech.append(f"Rel L2 {audit.bf16_relative_l2_error:.4f}")
        if audit.bf16_nan_count > 0:
            bf16_tech.append(f"NaNs {audit.bf16_nan_count:,}")
        bf16_line = " · ".join(bf16_parts) + (
            f" [{', '.join(bf16_tech)}]" if bf16_tech else ""
        )

        failure_diag = self._failed_model_diagnostics.get(entry.model_name)
        failure_html = ""
        if failure_diag:
            escaped_diag = html.escape(failure_diag).replace("\n", "<br>")
            failure_html = (
                "<br><span style='color:#e74c3c;'>"
                f"<b>Last Build Failure Diagnosis:</b> {escaped_diag}</span>"
            )

        self.details_text_label.setText(
            f"<b>{html.escape(entry.display_name)}</b> "
            f"(<code>{html.escape(entry.model_name)}</code>) — "
            f"{html.escape(audit.recommendation)}<br>"
            f"<b>Baseline:</b> {html.escape(' · '.join(base_bits))}<br>"
            f"<b>FP16:</b> {html.escape(fp16_line)}<br>"
            f"<b>BF16:</b> {html.escape(bf16_line)}<br>"
            f"<b>Selected:</b> {html.escape(selected_precision.upper())} &nbsp;|&nbsp; "
            f"<b>Opt Level:</b> {current_opt_level} &nbsp;|&nbsp; "
            f"<b>Dependencies:</b> {html.escape(deps_str)} &nbsp;|&nbsp; "
            f"<b>Caches:</b> FP16={html.escape(str(fp16_loc))}, "
            f"BF16={html.escape(str(bf16_loc))}, "
            f"FP32={html.escape(str(fp32_loc))}<br>"
            f"{html.escape(audit.detailed_notes)}"
            f"{failure_html}"
        )
        if self._runs_on_rtx(entry.model_name):
            # The audit figures above were measured on classic TensorRT.
            ready = trt_rtx.has_cache(entry.model_name)
            self.details_text_label.setText(
                f"<b>{html.escape(entry.display_name)}</b> "
                f"(<code>{html.escape(entry.model_name)}</code>) — "
                f"Runs on RTX in {html.escape(selected_precision.upper())}, fixed<br>"
                f"<b>RTX cache:</b> {'Ready' if ready else 'Built on first use'} "
                f"&nbsp;|&nbsp; <b>Dependencies:</b> {html.escape(deps_str)}<br>"
                "<b>TensorRT caches (not used with this provider):</b> "
                f"FP16={html.escape(str(fp16_loc))}, "
                f"BF16={html.escape(str(bf16_loc))}, "
                f"FP32={html.escape(str(fp32_loc))}"
            )

        is_busy = self._active_worker is not None
        self.btn_delete_fp16_cache.setEnabled(
            not is_busy
            and bool(
                status.get("fp16_has_any_cache", status.get("fp16_engine_ready", False))
            )
        )
        self.btn_delete_bf16_cache.setEnabled(
            not is_busy
            and bool(
                status.get("bf16_has_any_cache", status.get("bf16_engine_ready", False))
            )
        )
        self.btn_delete_fp32_cache.setEnabled(
            not is_busy
            and bool(
                status.get("fp32_has_any_cache", status.get("fp32_engine_ready", False))
            )
        )

    def _delete_selected_model_cache(self, precision: str) -> None:
        model_name = self._selected_model_name
        if not model_name:
            return

        reply = QtWidgets.QMessageBox.question(
            self,
            "Delete Engine Cache",
            f"Delete the cached {precision.upper()} TensorRT engine for '{model_name}'?\n\n"
            "Other precision folders will NOT be affected.",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        deleted = self.models_processor.delete_model_engine_cache(
            model_name, precision=precision
        )
        self.refresh_all_cache_statuses()
        if deleted:
            self.info_status_label.setText(
                f"Deleted {precision.upper()} TensorRT engine cache for {model_name}."
            )
        else:
            self.info_status_label.setText(
                f"No {precision.upper()} cache files were found to delete for {model_name}."
            )

    def _on_clear_rtx_cache_clicked(self) -> None:
        """Confirm and delete the TensorRT RTX files of every model."""
        reply = QtWidgets.QMessageBox.question(
            self,
            "Clear RTX Cache",
            f"Delete the files of {trt_rtx.CACHE_ROOT}/ for all models?\n\n"
            "Playback stops, the models on RTX are unloaded, and each one is prepared "
            "again on its next use. TensorRT engines will NOT be affected.",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        vp = getattr(self.main_window, "video_processor", None)
        if vp is not None and getattr(vp, "processing", False):
            vp.stop_processing()
        result = self.models_processor.delete_rtx_caches()
        self.refresh_all_cache_statuses()
        if result is None:
            self.info_status_label.setText(
                "A model is being loaded: clear the RTX cache once it is ready."
            )
            return
        deleted, left = result
        msg = f"Deleted {deleted} file(s) from {trt_rtx.CACHE_ROOT}/."
        if left:
            msg += f" {left} file(s) still in use were kept: restart, then clear again."
        self.info_status_label.setText(msg)

    # ------------------------------------------------------------------
    # Precision Persistence
    # ------------------------------------------------------------------

    def save_precision_preferences(self, *, show_feedback: bool = True) -> list[str]:
        """Persist per-model precisions, opt levels, and retry count; unload affected models."""
        prefs = getattr(self.models_processor, "precision_preferences", None)
        if prefs is None or self._is_rtx_provider_active():
            return []

        changed_models = prefs.set_precisions_batch(self._pending_precisions)

        changed_opt_models: list[str] = []
        if hasattr(prefs, "set_opt_levels_batch"):
            changed_opt_models = prefs.set_opt_levels_batch(self._pending_opt_levels)

        retries_changed = False
        if hasattr(prefs, "set_probe_max_retries"):
            retries_changed = bool(
                prefs.set_probe_max_retries(self.retries_spinbox.value())
            )

        self._has_unsaved_precision_changes = False
        if changed_models or changed_opt_models:
            # The engine for the new settings can exist already.
            common_actions.forget_cancelled_builds(self.main_window)

        unloaded: list[str] = []
        if changed_models:
            vp = getattr(self.main_window, "video_processor", None)
            if vp is not None and getattr(vp, "processing", False):
                vp.stop_processing()
            unloaded = self.models_processor.unload_models_with_changed_precision(
                changed_models
            )

        self.refresh_all_cache_statuses()

        if show_feedback:
            update_notes: list[str] = []
            if changed_models:
                update_notes.append(f"{len(changed_models)} precision(s)")
            if changed_opt_models:
                update_notes.append(f"{len(changed_opt_models)} opt level(s)")
            if retries_changed:
                update_notes.append(f"retries={self.retries_spinbox.value()}")

            if update_notes:
                msg = f"Saved build preferences ({', '.join(update_notes)} updated)."
                if unloaded:
                    msg += (
                        f" Unloaded {len(unloaded)} active model(s) so the new "
                        "precision takes effect on next run."
                    )
                self.info_status_label.setText(msg)
            else:
                self.info_status_label.setText("Build preferences saved (no changes).")
        return changed_models

    # ------------------------------------------------------------------
    # Download + Build Workflow
    # ------------------------------------------------------------------

    def _on_build_selected_clicked(self) -> None:
        """Save preferences, check missing ONNX assets, optionally download, and build."""
        if not self._is_tensorrt_provider_active():
            QtWidgets.QMessageBox.warning(
                self,
                "TensorRT Not Active",
                "Switch the execution provider to TensorRT before building engines.",
            )
            return

        selected_models = self.get_selected_models()
        if not selected_models:
            QtWidgets.QMessageBox.information(
                self,
                "No Models Selected",
                "Please check at least one model to build.",
            )
            return

        # Always save precision preferences before building so ModelsProcessor uses them.
        self.save_precision_preferences(show_feedback=False)

        # Stop active playback so GPU memory & worker threads are completely idle.
        vp = getattr(self.main_window, "video_processor", None)
        if vp is not None and getattr(vp, "processing", False):
            vp.stop_processing()

        # Check for missing ONNX / companion downloads and offer internal downloader.
        missing_entries = get_missing_download_entries(selected_models)
        if missing_entries:
            missing_names = [str(e.get("model_name", "")) for e in missing_entries]
            preview_list = "\n".join(f"  • {name}" for name in missing_names[:15])
            if len(missing_names) > 15:
                preview_list += f"\n  … and {len(missing_names) - 15} more"

            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Icon.Question)
            box.setWindowTitle("Missing Model Files")
            box.setText(
                f"{len(missing_names)} required model file(s) are not yet downloaded."
            )
            box.setInformativeText(
                "Would you like to download the missing file(s) using the internal "
                f"downloader before building TensorRT engines?\n\n{preview_list}"
            )
            btn_download = box.addButton(
                "Download && Build", QtWidgets.QMessageBox.ButtonRole.AcceptRole
            )
            btn_skip = box.addButton(
                "Skip Missing && Build Available",
                QtWidgets.QMessageBox.ButtonRole.DestructiveRole,
            )
            btn_cancel = box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(btn_download)
            box.exec()

            clicked = box.clickedButton()
            if clicked == btn_cancel:
                return
            if clicked == btn_download:
                self._start_missing_downloads(missing_entries, selected_models)
                return
            if clicked != btn_skip:
                return

        self._start_engine_build(selected_models)

    def _set_busy_ui_state(self, is_busy: bool) -> None:
        """Disable mutating controls while downloads or TRT builds are running."""
        for widget in (
            self.model_tree,
            self.search_box,
            self.category_filter_combo,
            self.only_unbuilt_checkbox,
            self.only_fp16_checkbox,
            self.force_rebuild_checkbox,
            self.btn_select_defaults,
            self.btn_select_missing,
            self.btn_select_all,
            self.btn_clear_selection,
            self.btn_refresh_status,
            self.btn_clear_rtx_cache,
            self.btn_migrate_engines,
            self.btn_migrate_banner,
            self.btn_select_outdated,
            self.btn_delete_outdated,
            self.btn_close,
            self.switch_to_trt_button,
        ):
            widget.setEnabled(not is_busy)

        self._set_preference_controls_enabled(not is_busy)
        self.btn_retry_failed.setEnabled(not is_busy and bool(self._last_failed_models))
        self.btn_build_selected.setEnabled(
            not is_busy and self._is_tensorrt_provider_active()
        )
        self.btn_cancel_build.setEnabled(is_busy)
        if is_busy:
            self.btn_delete_fp16_cache.setEnabled(False)
            self.btn_delete_bf16_cache.setEnabled(False)
            self.btn_delete_fp32_cache.setEnabled(False)
            self.progress_group.setVisible(True)
        else:
            self._refresh_selected_model_details()

    def _start_missing_downloads(
        self,
        missing_entries: list[dict[str, Any]],
        selected_models_after: list[str],
    ) -> None:
        """Launch ``ModelDownloadWorker`` and chain into engine build on completion."""
        self._cancel_event.clear()
        self._pending_build_after_download = list(selected_models_after)
        self.log_view.clear()
        self.overall_progress_bar.setRange(0, 100)
        self.overall_progress_bar.setValue(0)
        self.progress_model_label.setText(
            f"Downloading {len(missing_entries)} missing model file(s)..."
        )
        self.progress_stage_label.setText("Starting download...")
        self.progress_time_label.setText("")
        self._set_busy_ui_state(True)

        worker = ModelDownloadWorker(missing_entries, self._cancel_event, parent=self)
        worker.item_started.connect(self._on_download_item_started)
        worker.item_progress.connect(self._on_download_item_progress)
        worker.log_line.connect(self._append_log_line)
        worker.downloads_finished.connect(self._on_downloads_finished)
        worker.finished.connect(worker.deleteLater)
        self._active_worker = worker
        worker.start()

    @QtCore.Slot(int, int, str)
    def _on_download_item_started(self, idx: int, total: int, asset_name: str) -> None:
        self.progress_model_label.setText(
            f"Downloading file {idx} of {total}: {asset_name}"
        )
        self.progress_stage_label.setText("Connecting...")
        self.overall_progress_bar.setRange(0, 0)

    @QtCore.Slot(int, int)
    def _on_download_item_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            self.overall_progress_bar.setRange(0, 100)
            pct = min(100, int((downloaded * 100) / total))
            self.overall_progress_bar.setValue(pct)
            done_mb = downloaded / (1024 * 1024)
            tot_mb = total / (1024 * 1024)
            self.progress_stage_label.setText(
                f"Downloaded {done_mb:.1f} MB / {tot_mb:.1f} MB ({pct}%)"
            )
        else:
            done_mb = downloaded / (1024 * 1024)
            self.progress_stage_label.setText(f"Downloaded {done_mb:.1f} MB...")

    @QtCore.Slot(list, list, bool)
    def _on_downloads_finished(
        self, succeeded: list[str], failed: list[str], cancelled: bool
    ) -> None:
        self._active_worker = None
        self.refresh_all_cache_statuses()

        if cancelled:
            self._set_busy_ui_state(False)
            self.progress_stage_label.setText("Download cancelled by user.")
            self.info_status_label.setText(
                f"Download cancelled ({len(succeeded)} downloaded)."
            )
            return

        if failed:
            self.info_status_label.setText(
                f"Downloaded {len(succeeded)} file(s); {len(failed)} failed: "
                f"{', '.join(failed[:5])}."
            )

        models_to_build = list(self._pending_build_after_download)
        self._pending_build_after_download.clear()
        self._start_engine_build(models_to_build)

    def _start_engine_build(self, selected_models: list[str]) -> None:
        """Launch ``EngineBuildWorker`` for ``selected_models``."""
        self._cancel_event.clear()
        if hasattr(self.models_processor, "_build_cancel_event"):
            self.models_processor._build_cancel_event.clear()

        self.overall_progress_bar.setRange(0, max(1, len(selected_models)))
        self.overall_progress_bar.setValue(0)
        self.progress_model_label.setText(
            f"Preparing TensorRT build queue ({len(selected_models)} model(s))..."
        )
        self.progress_stage_label.setText(
            "Loading test portraits and clearing GPU VRAM..."
        )
        self.progress_time_label.setText("")
        self._set_busy_ui_state(True)

        builder = TrtEngineBuilder(self.models_processor, self.function_worker)
        worker = EngineBuildWorker(
            builder,
            selected_models,
            rebuild_existing=self.force_rebuild_checkbox.isChecked(),
            cancel_event=self._cancel_event,
            parent=self,
        )
        worker.model_started.connect(self._on_build_model_started)
        worker.model_stage.connect(self._on_build_model_stage)
        worker.model_log.connect(self._on_build_model_log)
        worker.model_finished.connect(self._on_build_model_finished)
        worker.build_completed.connect(self._on_build_completed)
        worker.finished.connect(worker.deleteLater)
        self._active_worker = worker
        worker.start()

    @QtCore.Slot(int, int, str, str)
    def _on_build_model_started(
        self, idx: int, total: int, model_name: str, precision: str
    ) -> None:
        # Clear any previous failure badge for this model as a fresh build starts.
        if model_name in self._failed_model_diagnostics:
            self._failed_model_diagnostics.pop(model_name, None)
            self._apply_status_to_item(model_name)

        opt_level = self._pending_opt_levels.get(model_name, DEFAULT_TRT_OPT_LEVEL)
        self.progress_model_label.setText(
            f"Model {idx} of {total}: {model_name} ({precision.upper()}, opt_level={opt_level})"
        )
        self.progress_stage_label.setText("Starting TensorRT engine build...")
        self._current_model_started_monotonic = time.monotonic()
        store = getattr(self.models_processor, "_build_time_store", None)
        expected = (
            store.expected_seconds(model_name)
            if store is not None and hasattr(store, "expected_seconds")
            else None
        )
        self._current_model_expected_seconds = (
            float(expected) if expected and expected > 0 else None
        )
        self._update_elapsed_label()
        self._elapsed_timer.start()
        self._append_log_line(
            f"=== [{idx}/{total}] {model_name} ({precision.upper()}, opt_level={opt_level}) ==="
        )

    @QtCore.Slot(str, str)
    def _on_build_model_stage(self, _model_name: str, stage_text: str) -> None:
        self.progress_stage_label.setText(stage_text)

    @QtCore.Slot(str, str)
    def _on_build_model_log(self, _model_name: str, line: str) -> None:
        self._append_log_line(line)

    @QtCore.Slot(int, int, object)
    def _on_build_model_finished(
        self, idx: int, total: int, result: ModelBuildResult
    ) -> None:
        self.overall_progress_bar.setRange(0, max(1, total))
        self.overall_progress_bar.setValue(idx)

        if result.status == "failed":
            diag_text = result.failure_diagnosis or result.message
            self._failed_model_diagnostics[result.model_name] = diag_text
            self._append_log_line(
                f"-> {result.model_name} [FAILED] "
                f"({result.precision.upper()}, opt_level={result.opt_level}, "
                f"{format_duration(result.elapsed_seconds)}): {diag_text}"
            )
        else:
            self._failed_model_diagnostics.pop(result.model_name, None)
            self._append_log_line(
                f"-> {result.model_name} [{result.status.upper()}] "
                f"({format_duration(result.elapsed_seconds)}): {result.message}"
            )

        # Refresh this row's cache status immediately so user sees live progress.
        status = self.models_processor.get_model_engine_cache_status(result.model_name)
        self._model_statuses[result.model_name] = status
        self._apply_status_to_item(result.model_name)
        if self._selected_model_name == result.model_name:
            self._refresh_selected_model_details()

    @QtCore.Slot(list)
    def _on_build_completed(self, results: list[ModelBuildResult]) -> None:
        self._elapsed_timer.stop()
        self._active_worker = None

        built = [r for r in results if r.status == "built"]
        skipped = [r for r in results if r.status == "skipped"]
        failed = [r for r in results if r.status == "failed"]
        missing = [r for r in results if r.status == "missing_onnx"]
        cancelled = [r for r in results if r.status == "cancelled"]

        self._last_failed_models = [r.model_name for r in failed]
        has_failures = bool(self._last_failed_models)
        self.btn_retry_failed.setVisible(has_failures)
        if has_failures:
            self.btn_retry_failed.setText(
                f"Retry Failed ({len(self._last_failed_models)})"
            )
        else:
            self.btn_retry_failed.setText("Retry Failed")

        self._set_busy_ui_state(False)
        self.refresh_all_cache_statuses()

        summary_parts = [
            f"Built: {len(built)}",
            f"Skipped (cached): {len(skipped)}",
        ]
        if failed:
            summary_parts.append(f"Failed: {len(failed)}")
        if missing:
            summary_parts.append(f"Missing ONNX: {len(missing)}")
        if cancelled:
            summary_parts.append(f"Cancelled: {len(cancelled)}")
        summary_text = " · ".join(summary_parts)

        self.progress_model_label.setText("TensorRT Engine Build Finished")
        self.progress_stage_label.setText(summary_text)
        self.info_status_label.setText(summary_text)

        detail_lines = [summary_text]
        if failed:
            detail_lines.append("\nFailed models:")
            for r in failed[:10]:
                diag = r.failure_diagnosis or r.message
                detail_lines.append(
                    f"  • {r.model_name} ({r.precision.upper()}, opt_level={r.opt_level}): {diag}"
                )
            detail_lines.append(
                "\nTip: Click 'Retry Failed' to select only the failed model(s), "
                "lower their Opt Level (e.g. 1 or 0) or try BF16, and build again."
            )

        QtWidgets.QMessageBox.information(
            self,
            "TensorRT Engine Build Complete",
            "\n".join(detail_lines),
        )

    def _on_retry_failed_clicked(self) -> None:
        """Select only the models that failed in the last build and highlight the first one."""
        if not self._last_failed_models:
            return
        self.set_selected_models(set(self._last_failed_models))
        self._select_model_row(self._last_failed_models[0])
        self.info_status_label.setText(
            f"Selected {len(self._last_failed_models)} failed model(s). "
            "Adjust their Opt Level (e.g. 1 or 0) or Precision, then click 'Build Selected Engines'."
        )

    def _on_cancel_operation_clicked(self) -> None:
        if self._active_worker is None:
            return
        reply = QtWidgets.QMessageBox.question(
            self,
            "Cancel Operation",
            "Cancel the current download / TensorRT engine build?\n\n"
            "Already completed engines will be kept; any in-progress build will "
            "be safely aborted and cleaned up.",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply == QtWidgets.QMessageBox.StandardButton.Yes:
            self._cancel_event.set()
            if hasattr(self.models_processor, "_build_cancel_event"):
                self.models_processor._build_cancel_event.set()
            self.btn_cancel_build.setEnabled(False)
            self.progress_stage_label.setText("Cancelling — waiting for worker...")

    def _on_toggle_log_clicked(self, checked: bool) -> None:
        self.log_view.setVisible(checked)
        self.toggle_log_button.setText(
            "Hide Build Log" if checked else "Show Build Log"
        )

    def _append_log_line(self, line: str) -> None:
        self.log_view.appendPlainText(line.rstrip())

    def _update_elapsed_label(self) -> None:
        elapsed = max(0.0, time.monotonic() - self._current_model_started_monotonic)
        elapsed_text = format_duration(elapsed)
        if self._current_model_expected_seconds:
            remaining = self._current_model_expected_seconds - elapsed
            if remaining > 0:
                self.progress_time_label.setText(
                    f"Elapsed {elapsed_text} · ~{format_duration(remaining)} left"
                )
            else:
                self.progress_time_label.setText(
                    f"Elapsed {elapsed_text} (usually ~{format_duration(self._current_model_expected_seconds)})"
                )
        else:
            self.progress_time_label.setText(f"Elapsed {elapsed_text}")

    def _open_engines_folder(self) -> None:
        folder = os.path.abspath(self.models_processor.get_base_tensorrt_cache_dir())
        os.makedirs(folder, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    def _open_rtx_cache_folder(self) -> None:
        folder = os.path.abspath(trt_rtx.CACHE_ROOT)
        os.makedirs(folder, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    # ------------------------------------------------------------------
    # Dialog Close & Unsaved Changes Guard
    # ------------------------------------------------------------------

    def reject(self) -> None:
        """Route Esc / reject through closeEvent so active-worker and unsaved-changes guards run."""
        self.close()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            event.ignore()
            self._on_cancel_operation_clicked()
            return
        if self._active_worker is not None:
            try:
                self._active_worker.wait(5000)
            except Exception:
                pass
            self._active_worker = None

        if self._has_unsaved_precision_changes:
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Icon.Question)
            box.setWindowTitle("Unsaved Build Preferences")
            box.setText(
                "Save your TensorRT build preference changes "
                "(precision, opt level, retries) before closing?"
            )
            box.setStandardButtons(
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel
            )
            box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Save)
            choice = box.exec()
            if choice == QtWidgets.QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if choice == QtWidgets.QMessageBox.StandardButton.Save:
                self.save_precision_preferences(show_feedback=False)

        self._elapsed_timer.stop()
        super().closeEvent(event)
