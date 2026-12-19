"""Process supervision primitives for recording recovery on Windows."""

import ctypes
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable
import uuid

if os.name == "nt":
    from ctypes import wintypes

from app.processors.video_utils.recovery_session import (
    KEEP_RECOVERY_FILES,
    MANUAL_RECOVERY_ENV,
    MANIFEST,
    RECOVERY_DEFERRED_EXIT_CODE,
    CheckpointError,
    has_active_recovery,
    load_session,
)

_READY_ENV = "VISOMASTER_WATCHDOG_READY"


class WatchdogUnavailable(OSError):
    """Windows or the recording state directory prevented supervised startup."""


@contextmanager
def claim_recovery_directory(directory: Path):
    """Keep other watchdogs from adopting this directory while it is in use."""
    if os.name != "nt":
        raise WatchdogUnavailable("Recording watchdog requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    directory_key = os.path.normcase(str(directory.resolve())).encode("utf-8")
    name = "Local\\VisoMaster-Recovery-" + hashlib.sha256(directory_key).hexdigest()
    handle = kernel.CreateMutexW(None, False, name)
    error = ctypes.get_last_error()
    if not handle:
        raise WatchdogUnavailable(str(ctypes.WinError(error)))
    try:
        yield error != 183  # ERROR_ALREADY_EXISTS
    finally:
        kernel.CloseHandle(handle)


def pending_recovery_directories(root: Path):
    """Find interrupted sessions without probing any media."""
    candidates = []
    for manifest in root.glob(f"*/{MANIFEST}"):
        try:
            if manifest.parent.name != uuid.UUID(hex=manifest.parent.name).hex:
                continue
            if has_active_recovery(manifest.parent):
                candidates.append((manifest.stat().st_mtime_ns, manifest.parent))
        except (ValueError, OSError, CheckpointError):
            continue
    return [directory for _, directory in sorted(candidates, reverse=True)]


def wait_for_watchdog() -> None:
    """Wait until the parent has placed this process in its Windows job."""
    ready = os.environ.pop(_READY_ENV, "")
    if not ready:
        return
    deadline = time.monotonic() + 30
    while not Path(ready).is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError("Recording watchdog did not release application startup")
        time.sleep(0.05)


class _WindowsJob:
    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("Recording watchdog requires Windows")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        kernel.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel.QueryInformationJobObject.restype = wintypes.BOOL
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_ulonglong)
                for name in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._kernel = kernel
        self._handle = kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(
            self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    def assign(self, process: subprocess.Popen) -> None:
        if not self._kernel.AssignProcessToJobObject(
            self._handle, getattr(process, "_handle")
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    def terminate_and_wait(self) -> None:
        class Accounting(ctypes.Structure):
            _fields_ = [
                ("TotalUserTime", ctypes.c_longlong),
                ("TotalKernelTime", ctypes.c_longlong),
                ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD),
            ]

        handles = []
        try:
            capacity = 32
            while True:

                class ProcessIds(ctypes.Structure):
                    _fields_ = [
                        ("assigned", wintypes.DWORD),
                        ("count", wintypes.DWORD),
                        ("ids", ctypes.c_size_t * capacity),
                    ]

                processes = ProcessIds()
                if self._kernel.QueryInformationJobObject(
                    self._handle,
                    3,
                    ctypes.byref(processes),
                    ctypes.sizeof(processes),
                    None,
                ):
                    break
                error = ctypes.get_last_error()
                if error != 234 or capacity >= 65536:
                    raise ctypes.WinError(error)
                capacity *= 2
            for pid in processes.ids[: processes.count]:
                handle = self._kernel.OpenProcess(0x00100000, False, pid)
                if handle:
                    handles.append(handle)
                else:
                    error = ctypes.get_last_error()
                    if error != 87:  # Process already exited.
                        raise ctypes.WinError(error)

            if not self._kernel.TerminateJobObject(self._handle, 1):
                raise ctypes.WinError(ctypes.get_last_error())
            deadline = time.monotonic() + 30
            for handle in handles:
                remaining = max(0, int((deadline - time.monotonic()) * 1000))
                result = self._kernel.WaitForSingleObject(handle, remaining)
                if result == 0x102:
                    raise TimeoutError("Watchdog could not stop the old process tree")
                if result != 0:
                    raise ctypes.WinError(ctypes.get_last_error())
            while True:
                accounting = Accounting()
                if not self._kernel.QueryInformationJobObject(
                    self._handle,
                    1,
                    ctypes.byref(accounting),
                    ctypes.sizeof(accounting),
                    None,
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not accounting.ActiveProcesses:
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError("Watchdog could not stop the old process tree")
                time.sleep(0.05)
        finally:
            for handle in handles:
                self._kernel.CloseHandle(handle)

    def close(self) -> None:
        if self._handle:
            self._kernel.CloseHandle(self._handle)
            self._handle = None


def run_child(command: list[str], environment: dict[str, str], directory: Path) -> int:
    """Run one child, terminating its entire job before returning."""
    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        job = _WindowsJob()
    except OSError as exc:
        raise WatchdogUnavailable(str(exc)) from exc
    ready = directory / f".watchdog-ready-{uuid.uuid4().hex}"
    child_env = dict(environment)
    child_env[_READY_ENV] = str(ready)
    process = None
    assigned = False
    try:
        process = subprocess.Popen(command, env=child_env)
        try:
            job.assign(process)
            assigned = True
            ready.touch(exist_ok=False)
        except OSError as exc:
            raise WatchdogUnavailable(str(exc)) from exc
        return process.wait()
    finally:
        try:
            if assigned:
                job.terminate_and_wait()
            elif process is not None and process.poll() is None:
                process.kill()
                process.wait()
        finally:
            job.close()
            if ready.exists():
                ready.unlink()


def _recovery_position(directory: Path) -> tuple[int, int]:
    """Read committed queue and frame progress without scanning video files."""
    state = load_session(directory) or {}
    finished_jobs = 0
    if state.get("kind") == "batch":
        finished_jobs = len(state.get("completed", ()))  # Includes skipped jobs.
        state = state.get("current_recording") or {}
    frame = -1
    if state.get("strategy") == "resume" and state.get("checkpoint_path"):
        try:
            with Path(state["checkpoint_path"]).open(encoding="utf-8") as stream:
                checkpoint = json.load(stream)
            completed = len(checkpoint["completed"])
            if completed:
                frame = checkpoint["segments"][completed - 1][1]
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            pass  # A crash can precede the first checkpoint write.
    return finished_jobs, frame


def supervise(
    command: list[str],
    environment: dict[str, str],
    directory: Path,
    can_resume: Callable[[], bool],
    *,
    max_restarts: int = 1000,
    max_stalled_restarts: int = 3,
    resume_on_start: bool = False,
) -> int:
    """Restart failed children only when a recoverable task exists."""
    if max_restarts < 0 or max_stalled_restarts < 0:
        raise ValueError("Invalid watchdog restart limit")
    child_env = dict(environment)
    child_env.pop("VISOMASTER_RESUME_RECORDING", None)
    child_env.pop(MANUAL_RECOVERY_ENV, None)
    if resume_on_start:
        child_env["VISOMASTER_RESUME_RECORDING"] = "1"
        child_env[MANUAL_RECOVERY_ENV] = "1"
    restarts = 0
    stalled_restarts = 0
    last_position = None
    print(
        f"[INFO] Recording watchdog started; recovery directory: {directory}",
        flush=True,
    )
    while True:
        exit_code = run_child(command, child_env, directory)
        if (
            exit_code == RECOVERY_DEFERRED_EXIT_CODE
            and child_env.get("VISOMASTER_RESUME_RECORDING") == "1"
        ):
            return exit_code
        if exit_code == 0:
            if not can_resume() and not (directory / KEEP_RECOVERY_FILES).exists():
                shutil.rmtree(directory, ignore_errors=True)
            return exit_code
        if not can_resume():
            print(
                f"[INFO] Recording watchdog: child exited with code {exit_code} without an active recovery session.",
                flush=True,
            )
            return exit_code
        if restarts >= max_restarts:
            print(
                f"[ERROR] Recording watchdog restart limit reached; kept recovery files in {directory}.",
                flush=True,
            )
            return exit_code
        position = _recovery_position(directory)
        if last_position is None or position > last_position:
            last_position = position
            stalled_restarts = 0
        elif stalled_restarts >= max_stalled_restarts:
            print(
                f"[ERROR] Recording watchdog stopped after {max_stalled_restarts} "
                f"restarts without checkpoint progress; kept recovery files in {directory}.",
                flush=True,
            )
            return exit_code
        restarts += 1
        stalled_restarts += 1
        print(
            f"[WARN] Application exited with code {exit_code}; "
            f"resuming recording (attempt {restarts}/{max_restarts}).",
            flush=True,
        )
        child_env["VISOMASTER_RESUME_RECORDING"] = "1"
        child_env.pop(MANUAL_RECOVERY_ENV, None)
        time.sleep(2 ** min(stalled_restarts, 5))
