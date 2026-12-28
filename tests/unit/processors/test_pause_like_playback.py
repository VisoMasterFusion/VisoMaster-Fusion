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
            calls_and_class.recalled = args[1:]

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
        recording=False,
        is_processing_segments=False,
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
        ({}, CONTROL | {"VR180ModeEnableToggle": True}),
    ],
)
def test_other_pictures_keep_their_search(calls, options, control):
    worker = make_worker(**options)
    worker._detect_like_playback(control)
    assert not calls.calls and worker.precomputed_bboxes is None


def test_the_boxes_alone_are_searched_like_playback(calls):
    worker = make_worker(targets=())
    worker._detect_like_playback({"ShowByteTrackBBoxToggle": True})
    assert calls.calls and worker.precomputed_bboxes is FOUND.bboxes


@pytest.mark.parametrize("state", ["recording", "is_processing_segments"])
def test_the_first_frame_of_a_recording_forgets_the_preview(calls, state):
    worker = make_worker()
    worker._detect_like_playback(CONTROL)
    assert calls.recalled == ("clip.mp4", 7, CONTROL)
    setattr(worker.video_processor, state, True)
    worker._detect_like_playback(CONTROL)
    assert calls.recalled == (None, 7, CONTROL)


def make_detector(targets=("face",), recording=False, is_processing_segments=False):
    player = SimpleNamespace(
        recording=recording, is_processing_segments=is_processing_segments
    )
    return sequential_detector.SequentialDetector(
        MagicMock(target_faces=dict.fromkeys(targets), video_processor=player)
    )


@pytest.mark.parametrize(
    "targets, change",
    [
        (("face",), {"ByteTrackTrackThreshSlider": 70}),
        (("face",), {"RecognitionModelSelection": "GhostArcFace"}),
        (("face",), {"GlobalInputResizeToggle": True}),
        (("another",), {}),
    ],
)
def test_what_was_known_is_forgotten_when_it_no_longer_fits(targets, change):
    playback = make_detector()
    playback._temporal_memory = [{"face_id": "face"}]
    playback.remember_frame("clip.mp4", 7, CONTROL)
    paused = make_detector(targets)
    paused.recall_frame(playback, "clip.mp4", 7, CONTROL | change)
    assert paused._temporal_memory == [] and paused._own_tracking == {}
    paused = make_detector()  # other settings can be tried on the same swap
    paused.recall_frame(playback, "clip.mp4", 7, CONTROL | {"DetectorScoreSlider": 9})
    assert paused._temporal_memory == [{"face_id": "face"}]


def test_turning_the_picture_on_pause_leaves_the_tracker_of_playback_alone():
    playback = make_detector(targets=())
    playback._last_rotation_key = (False, 0)
    playback._temporal_memory = [{"face_id": "face"}]
    playback.main_window.function_worker.copy_face_tracking.return_value = {"a": 1}
    playback.remember_frame("clip.mp4", 7, CONTROL)
    paused = make_detector(targets=())
    paused.recall_frame(playback, "clip.mp4", 7, CONTROL)
    assert paused._own_tracking == {"a": 1}
    turned = {"ManualRotationEnableToggle": True, "ManualRotationAngleSlider": 90}
    paused.run_bundle(np.zeros((8, 8, 3), np.uint8), CONTROL | turned)
    assert paused._own_tracking == {} and paused._temporal_memory == []
    paused.main_window.function_worker.reset_face_tracker.assert_not_called()


def test_pause_starts_from_what_playback_knew_before_the_frame():
    playback = make_detector()
    playback._temporal_memory = [{"face_id": "a", "embedding": np.ones(3)}]
    playback._next_local_track_id = 4
    playback.main_window.function_worker.copy_face_tracking.return_value = {"a": 1}
    playback.remember_frame("clip.mp4", 7, CONTROL)
    playback._temporal_memory[0]["embedding"][:] = 9
    playback.reset_state()  # stopping playback clears its state

    paused = make_detector()
    paused.recall_frame(playback, "clip.mp4", 7, CONTROL)
    assert paused._temporal_memory[0]["embedding"].tolist() == [1, 1, 1]
    assert paused._next_local_track_id == 4
    assert paused._own_tracking == {"a": 1} and playback._own_tracking is None
    # A refresh must not change what the next one starts from.
    paused._temporal_memory[0]["embedding"][:] = 5
    again = make_detector()
    again.recall_frame(playback, "clip.mp4", 7, CONTROL)
    assert again._temporal_memory[0]["embedding"].tolist() == [1, 1, 1]


@pytest.mark.parametrize("media, frame", [("other.mp4", 7), ("clip.mp4", 8)])
def test_a_frame_playback_did_not_reach_starts_from_nothing(media, frame):
    playback = make_detector()
    playback._temporal_memory = [{"face_id": "a"}]
    playback.remember_frame("clip.mp4", 7, CONTROL)
    paused = make_detector()
    paused.recall_frame(playback, media, frame, CONTROL)
    assert paused._temporal_memory == []
    assert paused._own_tracking == {}  # a tracker of its own, that has seen nothing


def test_each_step_of_a_frame_searched_ahead_is_remembered():
    playback = make_detector()
    playback.remember_frame("clip.mp4", 7, CONTROL, playback.TRACKING_STATE)
    playback._smoothed_kps = {1: "frame 6"}  # frame 6 is finished only now
    playback._next_local_track_id = 9
    playback.remember_frame("clip.mp4", 7, CONTROL, playback.SMOOTHING_STATE)
    paused = make_detector()
    paused.recall_frame(playback, "clip.mp4", 7, CONTROL)
    assert paused._smoothed_kps == {1: "frame 6"}
    assert paused._next_local_track_id == -1


def test_a_frame_tracked_before_a_reset_leaves_nothing_behind():
    detector = make_detector()

    def steps(value):
        yield
        yield
        detector._smoothed_kps[1] = value
        return FOUND

    for reset in (False, True):
        frame = steps("before")
        tracked_at = detector.resets
        next(frame)
        detector.landmark_step(frame)
        if reset:
            detector.reset_state()
        assert detector.smoothing_step(frame, tracked_at) is FOUND
        assert detector._smoothed_kps == ({} if reset else {1: "before"})


def test_a_frame_with_no_step_to_do_gives_nothing():
    detector = make_detector()
    steps = detector.track_step(
        frame_rgb=np.zeros((8, 8, 3), np.uint8),
        local_control_for_worker={"VR180ModeEnableToggle": True},
    )
    detector.landmark_step(steps)
    assert detector.smoothing_step(steps) is None


def test_only_the_last_frames_are_kept():
    playback = make_detector()
    for number in range(200):
        playback.remember_frame("clip.mp4", number, CONTROL)
    assert len(playback._frame_memory) == playback._FRAME_MEMORY_SIZE
    assert ("clip.mp4", 199) in playback._frame_memory


@pytest.mark.parametrize("state", ["recording", "is_processing_segments"])
def test_nothing_is_kept_during_a_recording(state):
    detector = make_detector(**{state: True})
    detector._next_local_track_id = 4
    detector._pending_reset.set()
    detector.remember_frame("clip.mp4", 7, CONTROL)
    assert detector._frame_memory == {}
    assert not detector._pending_reset.is_set()  # still forgets the preview
