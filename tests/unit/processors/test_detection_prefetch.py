"""Face search in advance: what is searched, on which threads, when it is refused."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.processors.video_utils.detection_prefetch import (
    DetectionPrefetcher,
    settings_key,
)

FRAME = np.zeros((4, 4, 3), np.uint8)


class _Detector:
    def __init__(self):
        self.threads = set()

    def search_ahead(self, frame, control):
        self.threads.add(threading.current_thread().name.split("_")[0])
        if control.get("fail"):
            raise RuntimeError("no memory left")
        return int(frame[0, 0, 0])

    def landmark_step(self, steps):
        self.threads.add(threading.current_thread().name.split("_")[0])
        steps.append("landmarks")


@pytest.fixture
def prefetcher():
    prefetcher = DetectionPrefetcher(_Detector(), "cpu", 0)
    yield prefetcher
    prefetcher.close()


def test_every_frame_keeps_its_own_result(prefetcher):
    searches = [prefetcher.submit(FRAME + n, {}) for n in range(20)]
    assert [search.result(5) for search in searches] == list(range(20))
    assert prefetcher._detector.threads == {"FaceSearch"}


def test_landmarks_run_on_their_own_threads(prefetcher):
    steps = []
    prefetcher.submit_landmarks(steps).result(5)
    assert steps == ["landmarks"]
    assert prefetcher._detector.threads == {"FaceLandmarks"}


@pytest.mark.parametrize(
    ("frame", "control"),
    [
        (None, {}),
        (FRAME, None),
        (FRAME, {"VR180ModeEnableToggle": True}),
        (FRAME, {"ManualRotationEnableToggle": True}),
    ],
)
def test_searched_in_order_instead(prefetcher, frame, control):
    assert prefetcher.submit(frame, control) is None


def test_the_settings_are_those_of_the_submission(prefetcher):
    control = {"fail": True}
    search = prefetcher.submit(FRAME, control)
    control["fail"] = False
    with pytest.raises(RuntimeError):
        search.result(5)


def test_a_search_for_a_replaced_model_is_skipped():
    current = [settings_key({"DetectorModelSelection": "SCRFD"})]
    prefetcher = DetectionPrefetcher(_Detector(), "cpu", 0, lambda: current[0])
    old, new = {"DetectorModelSelection": "RetinaFace"}, {
        "DetectorModelSelection": "SCRFD"
    }
    assert prefetcher.submit(FRAME, old).result(5) is None
    assert prefetcher.submit(FRAME + 4, new).result(5) == 4
    prefetcher.close()


@pytest.mark.parametrize(
    "name", ["VR180ModeEnableToggle", "ManualRotationEnableToggle"]
)
def test_turning_the_picture_during_playback_changes_the_settings(name):
    assert settings_key({name: False}) != settings_key({name: True})


def test_settings_key_follows_the_detector_only():
    control = {"DetectorScoreSlider": 50, "AutoRotationToggle": True}
    assert settings_key(control) == settings_key({**control, "FaceBlurSlider": 3})
    assert settings_key(control) != settings_key({**control, "DetectorScoreSlider": 51})
    assert settings_key(control) != settings_key(
        {**control, "AutoRotationToggle": False}
    )


def test_a_failed_search_falls_back_to_the_usual_one(capsys):
    from app.processors.video_utils.media_pipeline import MediaPipeline

    prefetcher = DetectionPrefetcher(_Detector(), "cpu", 0)
    failed = prefetcher.submit(FRAME, {"fail": True})
    assert MediaPipeline._result_ahead(None) is None
    assert MediaPipeline._result_ahead(failed) is None
    assert "no memory left" in capsys.readouterr().out
    prefetcher.close()


@pytest.mark.parametrize("found, taken", [("search", 5), (None, 1)])
def test_frames_are_only_kept_when_their_faces_are_searched(found, taken):
    """Decoded by the card, they are not searched ahead and would fill its memory."""
    import queue
    import threading
    from collections import deque

    from app.processors.video_utils.media_pipeline import MediaPipeline

    pipeline = SimpleNamespace(
        raw_frame_queue=queue.Queue(),
        state_lock=threading.Lock(),
        feeder_control={"swap_enabled": True},
        main_window=SimpleNamespace(target_faces={"a": 1}),
    )
    for number in range(8):
        pipeline.raw_frame_queue.put((number, "picture"))
    frames = deque()
    prefetcher = SimpleNamespace(submit=lambda *_: found)
    MediaPipeline._pull_ahead(pipeline, prefetcher, frames, 5)
    assert [item[0] for item, _ in frames] == list(range(taken))
