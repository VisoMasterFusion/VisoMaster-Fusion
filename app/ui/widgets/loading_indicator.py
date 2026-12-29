"""Small text over the picture while a setting is not applied to it yet."""

import html
import time
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from app.processors.models_data import compound_models_mapping, restorer_model_mapping
from app.processors.step_times import step_times

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

CHECK_EVERY_MS = 100
STEP_TIMES_EVERY_MS = 500
# Seconds of work before the text appears: a quick preview must not make it blink.
SHOW_AFTER_SECONDS = 0.4
_STYLE = (
    "{ background: rgba(0, 0, 0, 140); color: white;"
    " border-radius: 4px; padding: 2px 6px; font-size: 8pt; }"
)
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
        self.setStyleSheet(f"#loadingIndicator {_STYLE}")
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


class StepTimesIndicator(QtWidgets.QLabel):
    """The milliseconds of each step of a frame, slowest first, when asked for."""

    LINES = 14
    SMALLEST_MS = 0.05

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("stepTimesIndicator")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.setStyleSheet(f"#stepTimesIndicator {_STYLE}")
        self.hide()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(STEP_TIMES_EVERY_MS)

    def stop(self) -> None:
        self._timer.stop()
        step_times.set_enabled(False)
        self.hide()

    def current_text(self) -> str:
        fps, times = step_times.read()
        if not times:
            return "Time per step: play or record the video"
        total = sum(times.values())
        title = f"{total:.0f} ms per frame ({fps:.1f} fps)"
        if not step_times.playing():
            title += ", last playback"
        slowest = sorted(times.items(), key=lambda item: -item[1])
        shown = [item for item in slowest if item[1] >= self.SMALLEST_MS]
        shown, rest = shown[: self.LINES], shown[self.LINES :]
        if rest:
            shown.append(("Smaller steps", sum(ms for _, ms in rest)))
        rows = "".join(
            f"<tr><td align='right'>{ms:.1f}&nbsp;&nbsp;</td>"
            f"<td>{html.escape(name)}</td></tr>"
            for name, ms in shown
        )
        return f"<b>{title}</b><table cellspacing='0'>{rows}</table>"

    def refresh(self) -> None:
        if not step_times.enabled:
            self.hide()
            return
        self.setText(self.current_text())
        self.adjustSize()
        # On the right: the text about the models being loaded is on the left.
        self.move(max(6, self.parentWidget().width() - self.width() - 6), 6)
        self.show()
        self.raise_()
