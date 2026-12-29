import threading
from types import SimpleNamespace

import pytest

from app.processors import step_times as module
from app.processors.step_times import (
    OTHER,
    TRACKING,
    StepTimes,
    model_must_be_alone,
    model_run,
    model_starts,
    phase,
    step,
    timed,
)


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(seconds=100.0, waits=0)

    def wait(*_):
        now.waits += 1

    monkeypatch.setattr(module.time, "perf_counter", lambda: now.seconds)
    monkeypatch.setattr(module.platform_support, "blocking_stream_sync", wait)
    now.spend = lambda ms: setattr(now, "seconds", now.seconds + ms / 1000)
    return now


def frame(times, clock, swap=20, restore=30, paused=False):
    with times.part("swap", OTHER, paused=paused):
        clock.spend(5)
        with step("Swap"):
            clock.spend(swap)
            with step("Restorer"):
                clock.spend(restore)
        phase("Paste Back")
        clock.spend(5)


def play(times, clock, function, frames=40):
    """The share of each step in the time of a frame."""
    for _ in range(frames):
        function()
        clock.spend(1)
        times.frame_finished()
    found = times.read()[1]
    total = sum(found.values())
    return {label: ms / total for label, ms in found.items()}


def test_off_it_never_waits_for_the_card(clock):
    times = StepTimes()
    frame(times, clock)
    times.frame_finished()
    assert clock.waits == 0
    assert times.read() == (0.0, {})


def test_a_step_leaves_out_the_one_inside(clock):
    times = StepTimes()
    times.set_enabled(True)
    found = play(times, clock, lambda: frame(times, clock))
    assert found == pytest.approx(
        {OTHER: 5 / 60, "Swap": 20 / 60, "Restorer": 30 / 60, "Paste Back": 5 / 60}
    )


def test_on_pause_nothing_is_timed_and_the_last_figures_stay(clock):
    times = StepTimes()
    times.set_enabled(True)
    frame(times, clock, paused=True)
    assert clock.waits == 0
    assert times.read() == (0.0, {})

    play(times, clock, lambda: frame(times, clock))
    assert times.playing()
    shown = times.read()
    clock.spend(60000)
    waits = clock.waits
    with times.part("swap", OTHER, paused=True), times.part("track", TRACKING):
        with step("Swap"):
            clock.spend(500)
    assert clock.waits == waits
    assert not times.playing()
    assert times.read() == shown


def test_playing_again_starts_over(clock):
    times = StepTimes()
    times.set_enabled(True)
    play(times, clock, lambda: frame(times, clock))
    clock.spend(5000)
    found = play(times, clock, lambda: frame(times, clock, swap=60, restore=0))
    assert found["Swap"] == pytest.approx(60 / 70)


def test_the_steps_of_playback_add_up_to_the_real_time_of_a_frame(clock):
    times = StepTimes()
    times.set_enabled(True)
    for _ in range(40):
        frame(times, clock)  # 60 ms on this thread, but 25 frames come out per second
        clock.seconds = round(clock.seconds - 0.02, 6)
        times.frame_finished()
    fps, found = times.read()
    assert fps == pytest.approx(25)
    assert sum(found.values()) == pytest.approx(40)
    assert found["Restorer"] == pytest.approx(20)


def test_only_a_few_frames_are_followed_while_playing(clock):
    times = StepTimes()
    times.set_enabled(True)
    frame(times, clock)
    waits = clock.waits
    for _ in range(module._FOLLOW_ONE_IN - 1):
        frame(times, clock)
    assert clock.waits == waits
    frame(times, clock)
    assert clock.waits == 2 * waits


def test_a_frame_that_waited_for_a_model_is_left_out(clock):
    times = StepTimes()
    times.set_enabled(True)
    with times.part("swap", OTHER):
        clock.spend(30000)
        times.model_loaded()
    times.frame_finished()
    assert times.read() == (0.0, {})


def test_an_error_in_a_step_is_not_hidden_and_the_next_frame_is_fine(clock):
    times = StepTimes()
    times.set_enabled(True)
    with pytest.raises(ValueError), times.part("swap", OTHER):
        with step("Swap"):
            raise ValueError
    assert times.read() == (0.0, {})
    found = play(times, clock, lambda: frame(times, clock))
    assert found["Swap"] == pytest.approx(20 / 60)


def test_a_detection_asked_by_another_step_belongs_to_that_step(clock):
    times = StepTimes()
    times.set_enabled(True)

    @timed("Landmarks", detection=True)
    def landmarks():
        clock.spend(3)

    def track():
        with times.part("track", TRACKING):
            landmarks()
            with step("Restorer"):
                landmarks()

    found = play(times, clock, track)
    assert found == pytest.approx({TRACKING: 0, "Landmarks": 0.5, "Restorer": 0.5})


def test_another_thread_is_not_mixed_with_the_frame_followed(clock):
    times = StepTimes()
    times.set_enabled(True)

    def other():
        with step("Elsewhere"):
            clock.spend(7)

    def both():
        with times.part("swap", OTHER):
            thread = threading.Thread(target=other)
            thread.start()
            thread.join()

    assert set(play(times, clock, both)) == {OTHER}


def test_turning_it_off_forgets_everything(clock):
    times = StepTimes()
    times.set_enabled(True)
    play(times, clock, lambda: frame(times, clock))
    times.set_enabled(False)
    times.set_enabled(True)
    assert times.read() == (0.0, {})


def swap_and_blend(times, clock, models=("Swap",)):
    """A model of 10 ms (40 when it shares the card), and small operations of 40 ms."""
    with times.part("swap", OTHER):
        for name in models:
            with step(name), model_run():
                clock.spend(7)  # waiting for its turn
                alone = model_must_be_alone()
                model_starts(alone)
                clock.spend(10 if alone else 33)
        with step("Blending"):
            clock.spend(40)
    clock.seconds = round(clock.seconds - 0.02, 6)
    times.frame_finished()
    return alone


def test_a_model_counts_for_what_it_takes_alone_on_the_card(clock):
    times = StepTimes()
    times.set_enabled(True)
    for _ in range(40):
        swap_and_blend(times, clock)
    fps, found = times.read()
    assert sum(found.values()) == pytest.approx(1000 / fps)
    # 80 ms per frame on the thread and 60 per frame that comes out: 4/3 at a time.
    blending = module._REST * 40 / (80 * fps / 1000)
    assert found["Swap"] / found["Blending"] == pytest.approx(10 / blending, rel=0.01)


def test_the_models_run_alone_only_once_in_a_while(clock):
    times = StepTimes()
    times.set_enabled(True)
    alone = [swap_and_blend(times, clock) for _ in range(150)]  # 9 seconds
    assert alone.count(True) == 1
    clock.spend(2000)
    alone = [swap_and_blend(times, clock) for _ in range(module._FOLLOW_ONE_IN)]
    assert alone.count(True) == 1


def test_a_model_that_was_just_turned_on_is_measured_right_away(clock):
    times = StepTimes()
    times.set_enabled(True)
    for _ in range(module._FOLLOW_ONE_IN * 2):
        swap_and_blend(times, clock)
    for _ in range(module._FOLLOW_ONE_IN * 3):
        swap_and_blend(times, clock, ("Swap", "Restorer"))
    assert times.read()[1]["Restorer"] > 0
    assert times._models == pytest.approx({"Swap": 0.010, "Restorer": 0.010})


def test_on_pause_and_when_off_a_model_never_asks_to_be_alone(clock):
    times = StepTimes()
    assert not swap_and_blend(times, clock)
    assert clock.waits == 0
    times.set_enabled(True)
    with times.part("swap", OTHER, paused=True), step("Swap"), model_run():
        assert not model_must_be_alone()
    assert clock.waits == 0


def test_two_frames_never_ask_to_be_alone_at_the_same_time(clock):
    times = StepTimes()
    times.set_enabled(True)

    def ask():
        """Whether the next frame followed, on another thread, runs alone."""
        found = []

        def one():
            with times.part("swap", OTHER), step("Swap"), model_run():
                found.append(model_must_be_alone())
                clock.spend(10)

        for _ in range(module._FOLLOW_ONE_IN):
            thread = threading.Thread(target=one)
            thread.start()
            thread.join()
        return any(found)

    with times.part("swap", OTHER):
        with step("Swap"), model_run():
            assert model_must_be_alone()
            assert not ask()
        times.model_loaded()  # this frame says nothing: the next one takes its place
    assert ask()
    assert not ask()


def test_after_an_error_the_next_frame_can_run_alone(clock):
    times = StepTimes()
    times.set_enabled(True)
    with pytest.raises(ValueError), times.part("swap", OTHER):
        raise ValueError
    assert any(swap_and_blend(times, clock) for _ in range(module._FOLLOW_ONE_IN))


def test_turned_on_in_the_middle_of_a_scan_it_does_not_time_the_scan(clock):
    times = StepTimes()
    with times.part("scan", TRACKING, paused=True):
        times.set_enabled(True)
        for _ in range(20):
            with times.part("track", TRACKING), step("Swap"), model_run():
                assert not model_must_be_alone()
    assert clock.waits == 0
    assert not times._parts


def test_steps_that_take_no_time_do_not_stop_the_display(clock):
    times = StepTimes()
    times.set_enabled(True)

    for _ in range(20):
        with times.part("swap", OTHER), step("Swap"), model_run():
            clock.spend(0 if model_must_be_alone() else 10)
        clock.spend(1)
        times.frame_finished()
    assert times.read() == (0.0, {})


def test_without_a_measure_alone_the_shared_time_is_used(clock):
    times = StepTimes()
    times.set_enabled(True)
    for _ in range(40):  # on the processor, models never get the card for themselves
        with times.part("swap", OTHER), step("Swap"), model_run():
            clock.spend(30)
        times.frame_finished()
    fps, found = times.read()
    assert found["Swap"] == pytest.approx(1000 / fps)
