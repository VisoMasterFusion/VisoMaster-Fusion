"""Changes the face restorer without making the interface wait."""

import threading
import time
import traceback
from typing import TYPE_CHECKING, Any, Callable, Iterable

from app.processors.models_data import compound_models_mapping
from app.processors.utils import grouped_launch

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# Seconds without a new choice before a restorer is loaded.
SETTLE_SECONDS = 0.2
# Quitting waits this long for a load in progress.
CLOSE_TIMEOUT_SECONDS = 5.0


class RestorerUpdater:
    """Releases the restorers no longer selected and loads the selected ones.

    Both can take seconds: a release waits for the picture being computed and a load
    creates a GPU session. One thread does it, for the last choice only. The preview
    waits for it (see ``is_restorer_update_pending``): started before the release, it
    would load the new restorer while the old one is still in VRAM.
    """

    def __init__(
        self,
        main_window: "MainWindow",
        selected_models: Callable[[], Iterable[str]],
        on_updated: Callable[[], None],
    ) -> None:
        self._main_window = main_window
        self._selected_models = selected_models
        self._on_updated = on_updated
        self._lock = threading.Lock()
        self._request: object | None = None
        self._thread: threading.Thread | None = None

    @property
    def pending(self) -> bool:
        return self._request is not None

    def request(self) -> None:
        with self._lock:
            self._request = object()
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="RestorerUpdate", daemon=True
                )
                self._thread.start()

    def cancel(self) -> None:
        """Forget the change. A model being loaded is kept only if still selected."""
        with self._lock:
            self._request = None

    def finish_now(self) -> None:
        """Release the old restorers at once; the first frame loads the selected ones.

        For the start of a recording, which needs that VRAM.
        """
        if self.pending:
            self.cancel()
            self._main_window.models_processor.purge_unused_restorers()

    def close(self) -> None:
        self.cancel()
        thread = self._thread
        if thread is not None:
            thread.join(CLOSE_TIMEOUT_SECONDS)

    def _run(self) -> None:
        grouped_launch.ignore_recordings()
        while True:
            with self._lock:
                request = self._request
                if request is None:
                    self._thread = None
                    return
            time.sleep(SETTLE_SECONDS)
            # A workspace or a preset being applied changes the settings one by one.
            if self._request is not request or getattr(
                self._main_window, "_batch_update_in_progress", False
            ):
                continue
            try:
                self._update(request)
            except Exception as exc:
                print(f"[ERROR] Could not change the face restorer: {exc}")
                traceback.print_exc()
            finally:
                with self._lock:
                    if self._request is request:
                        self._request = None
            self._on_updated()

    def _update(self, request: object) -> None:
        self._wait_for_preview(request)
        if self._request is not request:
            return
        models_processor = self._main_window.models_processor
        # Release first, so that both models are not in VRAM together.
        models_processor.purge_unused_restorers()
        for model_name in dict.fromkeys(self._selected_models()):
            for part in compound_models_mapping.get(model_name, (model_name,)):
                if (
                    self._request is not request
                    or not models_processor.is_model_active_in_ui(model_name)
                ):
                    return
                if models_processor.load_model(part) is None:
                    break

    def _wait_for_preview(self, request: object) -> None:
        """The preview already running can still load the previous restorer."""
        video_processor = getattr(self._main_window, "video_processor", None)
        previews = getattr(video_processor, "worker_pool_manager", None)
        worker: Any = getattr(previews, "current_single_frame_worker", None)
        while (
            isinstance(worker, threading.Thread)
            and worker.is_alive()
            and self._request is request
        ):
            worker.join(0.05)


def _updater(main_window: Any) -> RestorerUpdater | None:
    updater = getattr(main_window, "_restorer_updater", None)
    return updater if isinstance(updater, RestorerUpdater) else None


def is_restorer_update_pending(main_window: Any) -> bool:
    updater = _updater(main_window)
    return updater is not None and updater.pending


def cancel_restorer_update(main_window: Any) -> None:
    if (updater := _updater(main_window)) is not None:
        updater.cancel()


def finish_restorer_update(main_window: Any) -> None:
    if (updater := _updater(main_window)) is not None:
        updater.finish_now()


def close_restorer_updater(main_window: Any) -> None:
    if (updater := _updater(main_window)) is not None:
        updater.close()
