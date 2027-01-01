import os
import sys
import json

import psutil
import pytest

from app import recording_watchdog


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects are required")
def test_job_terminates_descendants_before_return(tmp_path):
    child_pid_file = tmp_path / "descendant.pid"
    code = (
        "import pathlib, subprocess, sys; "
        "from app.recording_watchdog import wait_for_watchdog; "
        "wait_for_watchdog(); "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); "
        "sys.exit(17)"
    )
    result = recording_watchdog.run_child(
        [sys.executable, "-c", code, str(child_pid_file)],
        os.environ.copy(),
        tmp_path,
    )
    assert result == 17
    pid = int(child_pid_file.read_text())
    assert not psutil.pid_exists(pid)
    assert not list(tmp_path.glob(".watchdog-ready-*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects are required")
def test_child_does_not_run_if_assignment_fails(tmp_path, monkeypatch):
    marker = tmp_path / "started"
    code = (
        "import pathlib, sys; "
        "from app.recording_watchdog import wait_for_watchdog; "
        "wait_for_watchdog(); pathlib.Path(sys.argv[1]).touch()"
    )

    def reject(_job, _process):
        raise OSError("job assignment failed")

    monkeypatch.setattr(recording_watchdog._WindowsJob, "assign", reject)
    with pytest.raises(OSError, match="job assignment failed"):
        recording_watchdog.run_child(
            [sys.executable, "-c", code, str(marker)], os.environ.copy(), tmp_path
        )
    assert not marker.exists()
    assert not list(tmp_path.glob(".watchdog-ready-*"))


def test_supervisor_only_restarts_failed_recoverable_recording(tmp_path, monkeypatch):
    from app.processors.video_utils.recovery_session import CUDA_FATAL_EXIT_CODE

    results = iter([CUDA_FATAL_EXIT_CODE, 0])
    launches = []

    def run(_command, env, _directory):
        launches.append(dict(env))
        return next(results)

    monkeypatch.setattr(recording_watchdog, "run_child", run)
    monkeypatch.setattr(recording_watchdog.time, "sleep", lambda _seconds: None)
    assert recording_watchdog.supervise(["app"], {}, tmp_path, lambda: True) == 0
    assert "VISOMASTER_RESUME_RECORDING" not in launches[0]
    assert launches[1]["VISOMASTER_RESUME_RECORDING"] == "1"

    launches.clear()
    monkeypatch.setattr(recording_watchdog, "run_child", lambda *_args: 5)
    assert recording_watchdog.supervise(["app"], {}, tmp_path, lambda: False) == 5


def test_supervisor_restarts_native_crash_with_active_checkpoint(tmp_path, monkeypatch):
    launches = []
    results = iter([0xC0000005, 0])
    monkeypatch.setattr(
        recording_watchdog,
        "run_child",
        lambda _command, env, _directory: launches.append(dict(env)) or next(results),
    )
    monkeypatch.setattr(recording_watchdog.time, "sleep", lambda _seconds: None)
    assert recording_watchdog.supervise(["app"], {}, tmp_path, lambda: True) == 0
    assert launches[1]["VISOMASTER_RESUME_RECORDING"] == "1"


@pytest.mark.parametrize("resume_on_start", [False, True])
def test_deferral_keeps_session_available(tmp_path, monkeypatch, resume_on_start):
    from app.processors.video_utils.recovery_session import (
        RECOVERY_DEFERRED_EXIT_CODE,
        has_active_recovery,
        save_session,
    )

    directory = tmp_path / ("a" * 32)
    save_session(directory, {"version": 1, "status": "active"})
    launches = []

    def defer(_command, environment, _directory):
        launches.append(
            (
                environment.get("VISOMASTER_RESUME_RECORDING"),
                environment.get(recording_watchdog.MANUAL_RECOVERY_ENV),
            )
        )
        return RECOVERY_DEFERRED_EXIT_CODE

    monkeypatch.setattr(recording_watchdog, "run_child", defer)
    assert recording_watchdog.pending_recovery_directories(tmp_path) == [directory]
    assert (
        recording_watchdog.supervise(
            ["app"],
            {},
            directory,
            lambda: has_active_recovery(directory),
            resume_on_start=resume_on_start,
        )
        == RECOVERY_DEFERRED_EXIT_CODE
    )
    assert launches == ([("1", "1")] if resume_on_start else [(None, None)])
    assert has_active_recovery(directory)


def test_watchdog_restart_drops_manual_confirmation_flag(tmp_path, monkeypatch):
    launches = []
    results = iter([86, 0])

    def run(_command, environment, _directory):
        launches.append(dict(environment))
        return next(results)

    monkeypatch.setattr(recording_watchdog, "run_child", run)
    monkeypatch.setattr(recording_watchdog.time, "sleep", lambda _: None)
    assert (
        recording_watchdog.supervise(
            ["app"],
            {},
            tmp_path,
            lambda: True,
            resume_on_start=True,
        )
        == 0
    )
    assert launches[0][recording_watchdog.MANUAL_RECOVERY_ENV] == "1"
    assert recording_watchdog.MANUAL_RECOVERY_ENV not in launches[1]
    assert launches[1]["VISOMASTER_RESUME_RECORDING"] == "1"


def test_automatic_restart_can_defer_unavailable_recovery(tmp_path, monkeypatch):
    from app.processors.video_utils.recovery_session import (
        CUDA_FATAL_EXIT_CODE,
        RECOVERY_DEFERRED_EXIT_CODE,
    )

    launches = []
    results = iter([CUDA_FATAL_EXIT_CODE, RECOVERY_DEFERRED_EXIT_CODE])

    def run(_command, environment, _directory):
        launches.append(dict(environment))
        return next(results)

    monkeypatch.setattr(recording_watchdog, "run_child", run)
    monkeypatch.setattr(recording_watchdog.time, "sleep", lambda _: None)
    assert (
        recording_watchdog.supervise(["app"], {}, tmp_path, lambda: True)
        == RECOVERY_DEFERRED_EXIT_CODE
    )
    assert len(launches) == 2
    assert recording_watchdog.MANUAL_RECOVERY_ENV not in launches[-1]


@pytest.mark.skipif(os.name != "nt", reason="Windows mutexes are required")
def test_live_recovery_directory_cannot_be_adopted(tmp_path):
    with recording_watchdog.claim_recovery_directory(tmp_path) as claimed:
        assert claimed
        with recording_watchdog.claim_recovery_directory(tmp_path) as duplicate:
            assert not duplicate
    with recording_watchdog.claim_recovery_directory(tmp_path) as claimed:
        assert claimed


@pytest.mark.skipif(os.name != "nt", reason="Windows mutexes are required")
def test_second_instance_starts_without_prompting_for_live_task(tmp_path, monkeypatch):
    import main
    from app.processors.video_utils.recovery_session import (
        has_active_recovery,
        save_session,
    )

    monkeypatch.setattr(main, "__file__", str(tmp_path / "main.py"))
    running = tmp_path / "temp_files" / "recording_recovery" / ("a" * 32)
    save_session(running, {"version": 1, "status": "active"})
    launches = []

    def run(_command, environment, directory):
        launches.append((directory, environment.get("VISOMASTER_RESUME_RECORDING")))
        return 0

    monkeypatch.setattr(recording_watchdog, "run_child", run)
    with recording_watchdog.claim_recovery_directory(running) as claimed:
        assert claimed
        assert main._run_supervised() == 0
        [(second_directory, resume)] = launches
        assert second_directory != running
        assert resume is None
        assert has_active_recovery(running)

    assert main._run_supervised() == 0
    assert launches[-1] == (running, "1")


def test_supervisor_caps_total_restarts_even_when_checkpoint_advances(
    tmp_path, monkeypatch
):
    from app.processors.video_utils.recovery_session import CUDA_FATAL_EXIT_CODE

    launches = []

    def fail(*_args):
        launches.append(1)
        return CUDA_FATAL_EXIT_CODE

    monkeypatch.setattr(recording_watchdog, "run_child", fail)
    monkeypatch.setattr(recording_watchdog.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        recording_watchdog, "_recovery_position", lambda _directory: (0, len(launches))
    )
    assert (
        recording_watchdog.supervise(["app"], {}, tmp_path, lambda: True)
        == CUDA_FATAL_EXIT_CODE
    )
    assert len(launches) == 1001  # Initial launch followed by 1,000 restarts.


def test_supervisor_stops_repeated_crashes_at_the_same_checkpoint(
    tmp_path, monkeypatch
):
    from app.processors.video_utils.recovery_session import save_session

    launches = []
    delays = []
    manifest = tmp_path / "recording.json"
    save_session(
        tmp_path,
        {
            "version": 1,
            "status": "active",
            "kind": "recording",
            "strategy": "resume",
            "checkpoint_path": str(manifest),
        },
    )

    def fail(*_args):
        launches.append(1)
        # A committed frame advance during the third launch resets the retry budget.
        if len(launches) == 3:
            manifest.write_text(
                json.dumps({"completed": [{}], "segments": [[0, 500]]}),
                encoding="utf-8",
            )
        return 86

    monkeypatch.setattr(recording_watchdog, "run_child", fail)
    monkeypatch.setattr(recording_watchdog.time, "sleep", delays.append)
    assert recording_watchdog.supervise(["app"], {}, tmp_path, lambda: True) == 86
    assert delays == [2, 4, 2, 4, 8]
    assert len(launches) == 6


@pytest.mark.parametrize("keep_files", [False, True])
def test_supervisor_cleans_finished_recovery_directory(
    tmp_path, monkeypatch, keep_files
):
    marker = tmp_path / "completed"
    marker.write_text("data", encoding="utf-8")
    if keep_files:
        (tmp_path / recording_watchdog.KEEP_RECOVERY_FILES).touch()
    monkeypatch.setattr(recording_watchdog, "run_child", lambda *_args: 0)
    assert recording_watchdog.supervise(["app"], {}, tmp_path, lambda: False) == 0
    assert tmp_path.exists() == keep_files
