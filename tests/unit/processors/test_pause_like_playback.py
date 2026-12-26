"""A stopped video frame uses the face search of playback."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.processors.external.yolox.tracker.basetrack import BaseTrack
from app.processors.face_detectors import FaceDetectors
from app.processors.video_utils import sequential_detector
from app.processors.workers.frame_worker import FrameWorker
from app.processors.workers.frame_worker_standard import StandardProcessor
from app.processors.workers.function_worker import FunctionWorker

FOUND = sequential_detector.FrameDetections(
    *(np.ones(shape) for shape in ((1, 4), (1, 5, 2), (1, 68, 2), (1, 203, 2))),
    face_metadata=[{"match_status": "verified"}],
)
CONTROL = {"swap_enabled": True, "FaceTrackingEnableToggle": True}


@pytest.fixture
def calls(monkeypatch):
    calls = []

    class Detector:
        result = FOUND

        def __init__(self, main_window):
            pass

        def recall_frame(self, *args):
            self.recalled = args

        def run_bundle(self, **kwargs):
            calls.append(kwargs)
            return self.result

    monkeypatch.setattr(sequential_detector, "SequentialDetector", Detector)
    calls_and_class = SimpleNamespace(calls=calls, detector=Detector)
    return calls_and_class


def make_worker(file_type="video", targets=("face",), gpu_decode=False):
    worker = FrameWorker.__new__(FrameWorker)
    worker.main_window = SimpleNamespace(target_faces=dict.fromkeys(targets))
    worker.video_processor = SimpleNamespace(
        file_type=file_type,
        media_capture=SimpleNamespace(is_gpu_backed=gpu_decode),
        media_path="clip.mp4",
        sequential_detector=None,
    )
    worker.models_processor = MagicMock(device="cpu")
    worker.frame = np.zeros((8, 12, 3), np.uint8)
    worker.frame_number = 7
    worker.parameters = {"face": {"a": 1}}
    worker.precomputed_bboxes = None
    worker.is_single_frame = True
    worker.standard_processor = StandardProcessor(worker)
    return worker


def test_stopped_video_frame_uses_the_playback_search(calls):
    worker = make_worker()
    worker._detect_like_playback(CONTROL)
    (call,) = calls.calls
    assert call["frame_rgb"] is worker.frame and call["frame_tensor"] is None
    assert call["local_params_for_worker"] is worker.parameters
    assert call["frame_number"] == 7
    assert worker.precomputed_bboxes is FOUND.bboxes
    assert worker.precomputed_kpss_203 is FOUND.kpss_203
    assert worker.precomputed_face_metadata == [{"match_status": "verified"}]


def test_the_settings_of_playback_are_used(calls):
    make_worker()._detect_like_playback(CONTROL)
    assert calls.calls[0]["local_control_for_worker"] == CONTROL


@pytest.fixture
def detectors():
    """Real face tracking, on a detector that returns the boxes it is given."""
    detectors = FaceDetectors(MagicMock(), MagicMock())
    detectors.detector_map["RetinaFace"]["function"] = lambda **kwargs: kwargs["img"]
    detectors.reset_tracker()
    yield detectors
    detectors.reset_tracker()


def find(detectors, number, tracking=None):
    left = 20.0 + number**1.5
    box = np.array([[left, 30, left + 40 + number % 3, 80]], np.float32)
    points = np.full((1, 5, 2), left, np.float32)
    picture = Found((box, points, points, np.array([0.9])))
    worker = FunctionWorker.__new__(FunctionWorker)
    worker.face_detectors = detectors
    found = worker.run_detect(
        picture, control_override=CONTROL, return_track_ids=True, tracking=tracking
    )
    return found[0].tolist(), found[-1]


class Found(tuple):
    shape = (3, 200, 300)


def test_a_frame_tracked_again_gives_the_same_box(detectors):
    for number in range(6):
        find(detectors, number)
    before = detectors.copy_tracking()
    played = find(detectors, 6)
    for number in range(7, 10):
        find(detectors, number)
    after = detectors.copy_tracking()

    assert find(detectors, 6, before) == played
    assert find(detectors, 6, before) == played  # and as often as wanted
    assert find(detectors, 6, {})[0] != played[0]
    # Playback goes on as if nothing had happened.
    expected = find(detectors, 10, after)
    assert find(detectors, 10) == expected


def test_a_new_face_does_not_take_the_number_of_another_one(detectors):
    find(detectors, 0)
    before = detectors.copy_tracking()
    (known,) = find(detectors, 1)[1]
    detectors.reset_tracker()  # stopping playback starts the numbers again at 1
    far = np.array([[21, 30, 61, 80], [200, 90, 240, 140]], np.float32)
    points = np.ones((2, 5, 2), np.float32)
    found = detectors.run_detect_from(
        before,
        Found((far, points, points, np.array([0.9, 0.9]))),
        control_override=CONTROL,
        return_track_ids=True,
    )
    assert found[-1] == [known]
    assert BaseTrack._count == known + 1  # the number given to the second face


def test_gpu_decoding_searches_in_vram_like_playback(calls):
    make_worker(gpu_decode=True)._detect_like_playback(CONTROL)
    assert calls.calls[0]["frame_rgb"] is None
    assert tuple(calls.calls[0]["frame_tensor"].shape) == (3, 8, 12)


@pytest.mark.parametrize(
    "options, control",
    [
        ({"file_type": "image"}, CONTROL),
        ({"file_type": "webcam"}, CONTROL),
        ({"targets": ()}, CONTROL),
        ({}, {"swap_enabled": False, "edit_enabled": False}),
    ],
)
def test_other_pictures_keep_their_search(calls, options, control):
    worker = make_worker(**options)
    worker._detect_like_playback(control)
    assert not calls.calls and worker.precomputed_bboxes is None


def test_vr_keeps_its_search(calls):
    calls.detector.result = None
    worker = make_worker()
    worker._detect_like_playback(CONTROL)
    assert calls.calls and worker.precomputed_bboxes is None


def test_pause_starts_from_what_playback_knew_before_the_frame():
    playback = sequential_detector.SequentialDetector(MagicMock())
    playback._temporal_memory = [{"face_id": "a", "embedding": np.ones(3)}]
    playback._next_local_track_id = 4
    playback.main_window.function_worker.copy_face_tracking.return_value = {"a": 1}
    playback.remember_frame("clip.mp4", 7)
    playback._temporal_memory[0]["embedding"][:] = 9
    playback.reset_state()  # stopping playback clears its state

    paused = sequential_detector.SequentialDetector(MagicMock())
    paused.recall_frame(playback, "clip.mp4", 7)
    assert paused._temporal_memory[0]["embedding"].tolist() == [1, 1, 1]
    assert paused._next_local_track_id == 4
    assert paused._own_tracking == {"a": 1} and playback._own_tracking is None
    # A refresh must not change what the next one starts from.
    paused._temporal_memory[0]["embedding"][:] = 5
    again = sequential_detector.SequentialDetector(MagicMock())
    again.recall_frame(playback, "clip.mp4", 7)
    assert again._temporal_memory[0]["embedding"].tolist() == [1, 1, 1]


@pytest.mark.parametrize("media, frame", [("other.mp4", 7), ("clip.mp4", 8)])
def test_a_frame_playback_did_not_reach_starts_from_nothing(media, frame):
    playback = sequential_detector.SequentialDetector(MagicMock())
    playback._temporal_memory = [{"face_id": "a"}]
    playback.remember_frame("clip.mp4", 7)
    paused = sequential_detector.SequentialDetector(MagicMock())
    paused.recall_frame(playback, media, frame)
    assert paused._temporal_memory == []
    assert paused._own_tracking == {}  # a tracker of its own, that has seen nothing


def test_only_the_last_frames_are_kept():
    playback = sequential_detector.SequentialDetector(MagicMock())
    for number in range(200):
        playback.remember_frame("clip.mp4", number)
    assert len(playback._frame_memory) == playback._FRAME_MEMORY_SIZE
    assert ("clip.mp4", 199) in playback._frame_memory
