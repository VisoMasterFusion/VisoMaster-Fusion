"""Standalone stdlib-only dependency updater for the VisoMaster Fusion portable launcher.

IMPORTANT: This script MUST NOT import PySide6 or any other package from
``site-packages``. On Windows, the GUI launcher holds file locks on
``PySide6/Qt6Core.dll`` (and related binaries) while running, causing
``uv pip install`` to fail with ``Access is denied (os error 5)`` whenever
PySide6 or shiboken6 is upgraded or downgraded.

When the launcher detects a dependency update that modifies launcher-loaded
packages, it spawns this script in a separate console window and exits. This
script waits for the launcher PID to terminate, runs ``uv pip install``,
updates ``DEPS_SHA`` (lowercase hex) in ``portable.cfg``, and optionally
relaunches the GUI launcher.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

_UV_HTTP_TIMEOUT = "120"
_UV_HTTP_RETRIES = "5"
_UV_CONCURRENT_DOWNLOADS = "4"


def wait_for_pid_exit(pid: int, timeout_seconds: float = 30.0) -> bool:
    """Wait until process ``pid`` exits. Returns True if exited before timeout."""
    if pid <= 0:
        return True

    if os.name == "nt":
        SYNCHRONIZE = 0x00100000
        WAIT_OBJECT_0 = 0x00000000
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            # Process already exited or cannot be opened.
            return True
        try:
            timeout_ms = max(0, int(timeout_seconds * 1000))
            res = kernel32.WaitForSingleObject(handle, timeout_ms)
            return res == WAIT_OBJECT_0
        finally:
            kernel32.CloseHandle(handle)

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.1)
    return False


def compute_sha256_lowercase(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def write_deps_sha_to_cfg(cfg_path: Path, deps_sha: str) -> None:
    """Merge-write ``DEPS_SHA=<deps_sha>`` into ``portable.cfg``."""
    lines: list[str] = []
    kv: dict[str, tuple[int, str]] = {}

    if cfg_path.exists():
        raw = cfg_path.read_text(encoding="utf-8").splitlines()
        lines = raw[:]
        for i, line in enumerate(lines):
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = (i, v.strip())
    else:
        lines = ["LAUNCHER_ENABLED=1"]
        kv = {"LAUNCHER_ENABLED": (0, "1")}

    if "DEPS_SHA" in kv:
        idx, _ = kv["DEPS_SHA"]
        lines[idx] = f"DEPS_SHA={deps_sha}"
    else:
        lines.append(f"DEPS_SHA={deps_sha}")

    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_detached_update(
    *,
    uv_exe: Path,
    python_exe: Path,
    req_file: Path,
    cfg_file: Path,
    app_dir: Path,
    wait_pid: int = 0,
    relaunch: bool = False,
) -> int:
    """Wait for launcher exit, run ``uv pip install``, update checksum, and relaunch."""
    if wait_pid > 0:
        print(
            f"[Updater] Waiting for launcher (PID {wait_pid}) to close so DLL locks are released...",
            flush=True,
        )
        exited = wait_for_pid_exit(wait_pid, timeout_seconds=30.0)
        if not exited:
            print(
                "[Updater] WARNING: Timed out waiting for launcher to close; attempting update anyway.",
                flush=True,
            )
        elif os.name == "nt":
            # Brief settle delay so Windows finishes releasing DLL mappings.
            time.sleep(0.35)

    env = os.environ.copy()
    env.setdefault("UV_HTTP_TIMEOUT", _UV_HTTP_TIMEOUT)
    env.setdefault("UV_HTTP_RETRIES", _UV_HTTP_RETRIES)
    env.setdefault("UV_CONCURRENT_DOWNLOADS", _UV_CONCURRENT_DOWNLOADS)

    cmd = [
        str(uv_exe),
        "pip",
        "install",
        "-r",
        str(req_file),
        "--python",
        str(python_exe),
    ]
    print(f"[Updater] Running: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=str(app_dir), env=env, shell=False)

    if result.returncode != 0:
        print(
            f"\n[Updater] ERROR: Dependency update failed (exit code {result.returncode}).",
            flush=True,
        )
        print(
            "[Updater] Make sure VisoMaster and all Python windows are closed, then try again.",
            flush=True,
        )
        return int(result.returncode)

    if req_file.is_file():
        try:
            deps_sha = compute_sha256_lowercase(req_file)
            write_deps_sha_to_cfg(cfg_file, deps_sha)
            print(f"[Updater] Updated DEPS_SHA in {cfg_file.name}.", flush=True)
        except Exception as exc:
            print(
                f"[Updater] WARNING: Could not update {cfg_file.name}: {exc}",
                flush=True,
            )

    print("[Updater] Dependency update completed successfully.", flush=True)

    if relaunch:
        print("[Updater] Relaunching VisoMaster Fusion Launcher...", flush=True)
        popen_kwargs: dict = {
            "cwd": str(app_dir),
            "env": env,
            "shell": False,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        subprocess.Popen(
            [str(python_exe), "-X", "utf8", "-m", "app.ui.launcher"],
            **popen_kwargs,
        )

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detached dependency updater for VisoMaster Fusion Portable Launcher."
    )
    parser.add_argument("--wait-pid", type=int, default=0)
    parser.add_argument("--uv", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--req", required=True, type=Path)
    parser.add_argument("--cfg", required=True, type=Path)
    parser.add_argument("--app-dir", required=True, type=Path)
    parser.add_argument("--relaunch", action="store_true")
    parser.add_argument("--pause-on-error", action="store_true")
    args = parser.parse_args(argv)

    rc = run_detached_update(
        uv_exe=args.uv,
        python_exe=args.python,
        req_file=args.req,
        cfg_file=args.cfg,
        app_dir=args.app_dir,
        wait_pid=args.wait_pid,
        relaunch=args.relaunch,
    )
    if rc != 0 and args.pause_on_error and sys.stdin and sys.stdin.isatty():
        try:
            input("\nPress Enter to close...")
        except EOFError:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
