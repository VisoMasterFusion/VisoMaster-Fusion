"""Finds the faces of the next frames in advance, several frames at a time.

The detection stage follows the faces from one frame to the next, so it takes the frames
one by one. But its slowest part, the detection and recognition models, only depends on
the picture. That part runs here on a few threads; tracking, matching and smoothing stay
in order, in ``SequentialDetector``, which uses the results when they are there.
"""

import contextlib
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy
import torch

from app.processors.utils import grouped_launch

if TYPE_CHECKING:
    from app.processors.video_utils.sequential_detector import (
        BundleSteps,
        SequentialDetector,
    )

THREADS = 3
LOOKAHEAD = 5  # frames held in advance
LANDMARK_THREADS = 2
LANDMARK_FRAMES = 3  # tracked frames waiting for their landmarks

# Everything the raw detections and the embeddings depend on, besides the picture.
_SETTINGS = (
    "DetectorModelSelection",
    "DetectorInputSizeSelection",
    "DetectorScoreSlider",
    "MaxFacesToDetectSlider",
    "AutoRotationToggle",
    "LandmarkDetectToggle",
    "LandmarkDetectModelSelection",
    "LandmarkMeanEyesToggle",
    "DetectFromPointsToggle",
    "FaceTrackingEnableToggle",
    "RecognitionModelSelection",
    # Not searched in advance: a marker can turn them on while frames are waiting.
    "VR180ModeEnableToggle",
    "ManualRotationEnableToggle",
    "ManualRotationAngleSlider",
)


def settings_key(control: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(control.get(name) for name in _SETTINGS)


@dataclass(slots=True)
class DetectionsAhead:
    """What was found in one frame, before any tracking."""

    settings: tuple[Any, ...]
    picture: torch.Tensor  # the reduced frame given to the detector
    raw_detections: tuple[Any, Any, Any, Any]
    embeddings: dict[bytes, numpy.ndarray | None] = field(default_factory=dict)


class DetectionPrefetcher:
    def __init__(
        self,
        detector: "SequentialDetector",
        device_type: str,
        gpu_id: int,
        current_settings: Callable[[], tuple[Any, ...] | None] = lambda: None,
    ):
        self._detector = detector
        self._current_settings = current_settings
        self._gpu_id = gpu_id
        self._use_cuda = device_type == "cuda" and torch.cuda.is_available()
        self._streams = threading.local()
        self._pool = ThreadPoolExecutor(THREADS, thread_name_prefix="FaceSearch")
        self._landmark_pool = ThreadPoolExecutor(
            LANDMARK_THREADS, thread_name_prefix="FaceLandmarks"
        )

    def submit(
        self, frame_bgr: Any, control: Mapping[str, Any] | None
    ) -> "Future[DetectionsAhead | None] | None":
        """Starts the search in one frame; None when it must be done in order."""
        if not isinstance(frame_bgr, numpy.ndarray) or not isinstance(control, Mapping):
            return None
        if control.get("VR180ModeEnableToggle", False) or control.get(
            "ManualRotationEnableToggle", False
        ):
            return None
        return self._pool.submit(self._search, frame_bgr, dict(control))

    def submit_landmarks(self, steps: "BundleSteps") -> "Future[None]":
        """Finds the landmarks of a frame whose faces are already tracked."""
        return self._landmark_pool.submit(self._landmarks, steps)

    def _own_stream(self) -> Any:
        if not self._use_cuda:
            return contextlib.nullcontext()
        if getattr(self._streams, "stream", None) is None:
            torch.cuda.set_device(self._gpu_id)
            self._streams.stream = torch.cuda.Stream(device=self._gpu_id)
            grouped_launch.ignore_recordings()
        return torch.cuda.stream(self._streams.stream)

    def _search(
        self, frame_bgr: numpy.ndarray, control: dict
    ) -> DetectionsAhead | None:
        current = self._current_settings()
        if current is not None and current != settings_key(control):
            return None  # it would load the model that was just replaced
        with torch.no_grad(), self._own_stream():
            return self._detector.search_ahead(frame_bgr, control)

    def _landmarks(self, steps: "BundleSteps") -> None:
        with self._own_stream():
            self._detector.landmark_step(steps)

    def close(self) -> None:
        for pool in (self._pool, self._landmark_pool):
            pool.shutdown(wait=True, cancel_futures=True)
