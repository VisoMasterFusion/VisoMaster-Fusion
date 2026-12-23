"""Small text over the picture while a setting is not applied to it yet."""

import time
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from app.processors.models_data import compound_models_mapping, restorer_model_mapping

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

CHECK_EVERY_MS = 100
# Seconds of work before the text appears: a quick preview must not make it blink.
SHOW_AFTER_SECONDS = 0.4
_MARGINS = 14  # Left and right padding of the style, with a little room

_DISPLAY_NAMES = {model: label for label, model in restorer_model_mapping.items()}
_DISPLAY_NAMES.update(
    {part: name for name, parts in compound_models_mapping.items() for part in parts}
)


class LoadingIndicator(QtWidgets.QLabel):
    """Names the models being loaded, then says that the picture is computed again.

    It disappears once the picture shows the current settings. It only reads the
    state of the application, so nothing has to report to it.
    """

    def __init__(self, main_window: "MainWindow", parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self._main_window = main_window
        self._busy_since: float | None = None
        self._shown: tuple[str, int] | None = None
        self.setObjectName("loadingIndicator")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.setStyleSheet(
            "#loadingIndicator { background: rgba(0, 0, 0, 140); color: white;"
            " border-radius: 4px; padding: 2px 6px; font-size: 8pt; }"
        )
        self.move(6, 6)
        self.hide()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(CHECK_EVERY_MS)

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def current_text(self) -> str:
        """What the application is doing, or an empty text when it is up to date."""
        models_processor = getattr(self._main_window, "models_processor", None)
        loading = tuple(getattr(models_processor, "_models_loading", None) or ())
        if loading:
            names = sorted({_DISPLAY_NAMES.get(name, name) for name in loading})
            return f"Loading {', '.join(names)}..."
        video_processor = getattr(self._main_window, "video_processor", None)
        previews = getattr(video_processor, "worker_pool_manager", None)
        if (
            previews is None
            or video_processor.processing
            or video_processor.is_processing_segments
        ):
            return ""
        worker = previews.current_single_frame_worker
        if previews.pending_single_frame_request is not None or (
            worker is not None and worker.is_alive()
        ):
            return "Updating the picture..."
        return ""

    def refresh(self) -> None:
        text = self.current_text()
        if not text:
            self._busy_since = None
            self.hide()
            return
        now = time.monotonic()
        if self._busy_since is None:
            self._busy_since = now
        if now - self._busy_since < SHOW_AFTER_SECONDS:
            return
        room = max(self.parentWidget().width() - 2 * self.x(), 0)
        if self.isVisible() and (text, room) == self._shown:
            return
        self._shown = (text, room)
        self.setMaximumWidth(room)
        self.setText(
            self.fontMetrics().elidedText(
                text, QtCore.Qt.TextElideMode.ElideRight, max(room - _MARGINS, 0)
            )
        )
        self.adjustSize()
        self.show()
        self.raise_()
