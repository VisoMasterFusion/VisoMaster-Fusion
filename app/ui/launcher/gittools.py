# gittools.py
# ---------------------------------------------------------------------------
# Git Utilities for VisoMaster Fusion Launcher
# ---------------------------------------------------------------------------
# Provides simple Git integration for update checks, commit info, backups,
# and rollback operations. All commands are executed using the portable
# Git binary bundled with the app to ensure consistent behavior across systems.
# Also manages dependency/model checksum state (DEPS_SHA, MODELS_SHA) for maintenance tracking.
# ---------------------------------------------------------------------------

import os
import subprocess
import threading
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from .core import PATHS
import filecmp
import sys
from PySide6.QtWidgets import QApplication, QMessageBox


RELEASE_BAT_URL = "https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases/latest/download/Start_Portable.bat"
_remote_bat_cache: Path | None = None
_remote_bat_cache_lock = threading.Lock()


def _get_release_bat(force: bool = False) -> Path | None:
    """Download the latest Start_Portable.bat from the release page (cached per session).

    Returns the local path on success, or None if the download failed.
    """
    global _remote_bat_cache
    with _remote_bat_cache_lock:
        if _remote_bat_cache and _remote_bat_cache.exists() and not force:
            return _remote_bat_cache

    target = PATHS["PORTABLE_DIR"] / "Start_Portable.bat.new"
    tmp_target = (
        PATHS["PORTABLE_DIR"]
        / f"Start_Portable.bat.new.{os.getpid()}.{threading.get_ident()}.part"
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        ssl_context = None
        try:
            import ssl
            import certifi

            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ssl_context = None
        with urllib.request.urlopen(
            RELEASE_BAT_URL, timeout=10, context=ssl_context
        ) as resp:
            data = resp.read()
        tmp_target.write_bytes(data)
        with _remote_bat_cache_lock:
            os.replace(tmp_target, target)
            _remote_bat_cache = target
            return target
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"[Launcher] Could not download latest Start_Portable.bat: {e}")
        tmp_target.unlink(missing_ok=True)
        return None


# ---------- Git Command Wrapper ----------


_GIT_NETWORK_SUBCOMMANDS = frozenset({"fetch", "pull", "push", "clone", "ls-remote"})


def run_git(
    args: list[str],
    capture: bool = False,
    check: bool = False,
    timeout: float | None = None,
):
    """Run a Git command in the app repo context using the portable git.exe."""
    exe = str(PATHS["GIT_EXE"])
    repo = str(PATHS["APP_DIR"])
    git_dir = os.path.join(repo, ".git")

    if not Path(exe).exists():
        print(f"[Launcher] ERROR: git.exe not found at {exe}")
        return None

    if timeout is None:
        subcmd = next((a for a in args if not a.startswith("-")), "")
        timeout = 30.0 if subcmd in _GIT_NETWORK_SUBCOMMANDS else 15.0

    env = os.environ.copy()
    env["PATH"] = f"{Path(exe).parent}{os.pathsep}{env['PATH']}"
    cmd = [exe, f"--git-dir={git_dir}", f"--work-tree={repo}"] + args

    try:
        return subprocess.run(
            cmd,
            cwd=repo,
            env=env,
            text=True,
            capture_output=capture,
            check=check,
            timeout=timeout,
            shell=False,
        )
    except FileNotFoundError:
        print(f"[Launcher] ERROR: Git executable missing or inaccessible: {exe}")
    except subprocess.SubprocessError as e:
        print(f"[Launcher] ERROR running Git command: {e}")
    except Exception as e:
        print(f"[Launcher] Unexpected Git error: {e}")
    return None


# ---------- Commit Utilities ----------


def fetch_commit_list(n: int = 10):
    """Return a list of recent commits (hash, date, message)."""
    try:
        result = run_git(
            ["log", "--pretty=format:%h|%ad|%s", "--date=short", "-n", str(n)],
            capture=True,
        )
        if not result or result.returncode != 0:
            msg = result.stderr.strip() if result else "No response from Git."
            print(f"[Launcher] Git log failed: {msg}")
            return []

        commits = []
        for ln in result.stdout.strip().splitlines():
            parts = ln.split("|", 2)
            if len(parts) == 3:
                commits.append({"hash": parts[0], "date": parts[1], "msg": parts[2]})
        return commits
    except Exception as e:
        print(f"[Launcher] Error fetching commit list: {e}")
        return []


def get_current_short_commit() -> str | None:
    """Return the current 7-character commit hash."""
    try:
        from .cfgtools import read_portable_cfg  # avoid circular import

        cfg = read_portable_cfg()
        curr = cfg.get("CURRENT_COMMIT")
        if curr and len(curr) >= 7:
            return curr[:7]
        r = run_git(["rev-parse", "HEAD"], capture=True)
        if r and r.returncode == 0:
            return r.stdout.strip()[:7]
    except Exception as e:
        print(f"[Launcher] Error reading current commit: {e}")
    return None


# ---------- Change Detection ----------


def git_changed_files(tracked_only: bool = True) -> list[str]:
    """Return a list of modified or changed tracked files."""
    try:
        args = ["status", "--porcelain", "-z"]
        if tracked_only:
            args.append("--untracked-files=no")
        r = run_git(args, capture=True)
        if not r or r.returncode != 0:
            return []
        files: list[str] = []
        tokens = r.stdout.split("\0")
        i = 0
        while i < len(tokens):
            entry = tokens[i]
            i += 1
            if len(entry) < 4:
                continue
            status = entry[:2]
            path = entry[3:]
            if path:
                files.append(path)
            if "R" in status or "C" in status:
                i += 1
        return files
    except Exception as e:
        print(f"[Launcher] Error detecting changed files: {e}")
        return []


# ---------- Backup ----------


def backup_changed_files(changed: list[str]) -> str | None:
    """Create a zip backup of modified tracked files and return its path."""
    if not changed:
        return None
    import zipfile

    repo_dir = PATHS["APP_DIR"]
    backups_dir = PATHS["PORTABLE_DIR"] / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    zip_path = backups_dir / f"git-changes-backup-{stamp}.zip"

    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in changed:
                p = (repo_dir / rel).resolve()
                if not p.exists():
                    print(f"[Launcher] Skipping missing file: {rel}")
                    continue
                if repo_dir not in p.parents:
                    print(f"[Launcher] Skipping file outside repo: {rel}")
                    continue
                zf.write(p, arcname=rel)
        print(f"[Launcher] Backup created: {zip_path.name}")
        return str(zip_path)
    except PermissionError:
        print("[Launcher] ERROR: Permission denied while creating backup.")
    except zipfile.BadZipFile:
        print("[Launcher] ERROR: Backup archive creation failed (corrupt zip).")
    except Exception as e:
        print(f"[Launcher] Backup failed: {e}")
    return None


# ---------- Self-Update Trigger ----------


def is_launcher_update_available() -> bool:
    """Check if the local Start_Portable.bat differs from the one on the release page."""
    root_bat = PATHS["BASE_DIR"] / "Start_Portable.bat"
    if not root_bat.exists():
        return False

    remote_bat = _get_release_bat()
    if remote_bat is None or not remote_bat.exists():
        return False

    # filecmp.cmp returns True if files are identical, so we return the opposite.
    return not filecmp.cmp(str(root_bat), str(remote_bat), shallow=False)


def trigger_self_update_if_needed(parent_widget=None):
    """
    Creates an updater script and quits the application to allow the update.
    This is now only called when the user explicitly clicks the update button.
    """

    root_bat = PATHS["BASE_DIR"] / "Start_Portable.bat"
    remote_bat = _get_release_bat()
    if remote_bat is None or not remote_bat.exists():
        QMessageBox.critical(
            parent_widget,
            "Update Error",
            "Could not download the latest Start_Portable.bat from the release page.",
        )
        return

    print("[Launcher] Start_Portable.bat update requested. Relaunching...")
    QMessageBox.information(
        parent_widget,
        "Launcher Update Required",
        "The launcher script (Start_Portable.bat) has been updated.\n\n"
        "The application will now close and restart itself to apply the changes.",
    )

    def _escape_bat_path(path: Path) -> str:
        return str(path.resolve()).replace("%", "%%")

    remote_bat_esc = _escape_bat_path(remote_bat)
    root_bat_esc = _escape_bat_path(root_bat)
    root_dir_esc = _escape_bat_path(root_bat.parent)

    updater_script_content = (
        "@echo off\n"
        "chcp 65001 >nul\n"
        "echo Waiting for launcher to exit...\n"
        "ping 127.0.0.1 -n 4 >nul\n"
        "echo Replacing Start_Portable.bat...\n"
        f'copy /y "{remote_bat_esc}" "{root_bat_esc}"\n'
        "if %errorlevel% neq 0 (\n"
        "    echo ERROR: Failed to copy launcher script.\n"
        "    exit /b 1\n"
        ")\n"
        f'del "{remote_bat_esc}"\n'
        "echo Update complete. Restarting launcher...\n"
        f'start "" /d "{root_dir_esc}" "Start_Portable.bat"\n'
        "exit /b 0\n"
    )

    updater_path = PATHS["PORTABLE_DIR"] / "update_start_portable.bat"

    # Write temporary updater batch file
    try:
        updater_path.write_text(updater_script_content, encoding="utf-8")
        print(f"[Launcher] Updater written -> {updater_path}")
    except Exception as e:
        print(f"[Launcher] ERROR: Could not write updater script: {e}")
        QMessageBox.critical(
            parent_widget, "Update Error", f"Could not create the updater script:\n{e}"
        )
        return

    # Launch updater detached from current process
    try:
        subprocess.Popen(
            ["cmd.exe", "/c", str(updater_path.resolve())],
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        print(f"[Launcher] Updater launched -> {updater_path}")
    except Exception as e:
        print(f"[Launcher] ERROR launching updater -> {e}")
        QMessageBox.critical(
            parent_widget, "Update Error", f"Could not launch the updater script:\n{e}"
        )
        return

    print("[Launcher] Update initiated. It is safe to close this window.")
    sys.stdout.flush()

    # Quit current application to allow replacement (only after Popen succeeded)
    QApplication.quit()
