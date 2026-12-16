# core.py
# ---------------------------------------------------------------------------
# Core Utilities for VisoMaster Fusion Launcher
# ---------------------------------------------------------------------------
# Provides:
#   • Centralized filesystem path resolution via PATHS
#   • Basic runtime validation (must_exist)
#   • Theme application (True-Dark QSS)
#   • Portable subprocess helpers for Python and UV operations
# ---------------------------------------------------------------------------

from pathlib import Path
import importlib.metadata
import os
import re
import sys
import subprocess
from PySide6 import QtWidgets


# ---------- Path Resolution ----------


def resolve_paths():
    """Return all filesystem paths used by the launcher."""
    script_path = Path(__file__).resolve()
    ui_dir = script_path.parent.parent  # .../app/ui
    app_dir = ui_dir.parent  # .../app
    repo_dir = app_dir.parent  # .../VisoMaster-Fusion
    base_dir = repo_dir.parent  # .../VisoMaster
    portable_dir = base_dir / "portable-files"

    uv_exe = portable_dir / "uv" / "uv.exe"
    if not uv_exe.exists() and (portable_dir / "uv.exe").exists():
        uv_exe = portable_dir / "uv.exe"

    return {
        "BASE_DIR": base_dir,
        "PORTABLE_DIR": portable_dir,
        "APP_DIR": repo_dir,
        "PYTHON_EXE": portable_dir / "python" / "python.exe",
        "UV_EXE": uv_exe,
        "GIT_EXE": portable_dir / "git" / "bin" / "git.exe",
        "STYLES_DIR": app_dir / "ui" / "styles",
        "LOGO_PNG": app_dir / "ui" / "core" / "media" / "visomaster_logo.png",
        "SMALL_ICON": app_dir / "ui" / "core" / "media" / "visomaster_small.png",
        "REQ_FILE": repo_dir / "requirements_cu13.txt",
        "MAIN_PY": repo_dir / "main.py",
        "DOWNLOAD_PY": repo_dir / "download_models.py",
        "OPTIMIZE_PY": app_dir / "tools" / "optimize_models.py",
        "DEPS_UPDATER_PY": script_path.parent / "deps_updater.py",
        "PORTABLE_CFG": base_dir / "portable.cfg",
    }


PATHS = resolve_paths()


# ---------- Validation ----------


def must_exist(p: Path, what: str):
    """Exit early with a clear message if a required path is missing."""
    if not Path(p).exists():
        print(f"[Launcher] ERROR: Missing {what}: {p}")
        sys.exit(1)


# ---------- Theme Handling ----------


def apply_theme_to_app(app: QtWidgets.QApplication):
    """Apply the True-Dark QSS theme to the launcher."""
    qss_path = PATHS["STYLES_DIR"] / "true_dark.qss"
    if not qss_path.exists():
        print(f"[Launcher] Warning: true_dark.qss not found in {PATHS['STYLES_DIR']}")
        return
    try:
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[Launcher] Error applying theme: {e}")


# ---------- Subprocess Helpers ----------


def run_python(script_path: Path, args: list | None = None):
    """Run a Python script using the portable Python interpreter.

    The working directory is always set to APP_DIR (the repo root) so that
    `python -m app.ui.launcher` and similar module invocations find the `app/`
    package regardless of where the caller's cwd is.
    """
    cmd = [str(PATHS["PYTHON_EXE"]), str(script_path)] + (args or [])
    return subprocess.run(cmd, cwd=str(PATHS["APP_DIR"]), shell=False)


# UV network tuning defaults.
# These can be overridden by setting environment variables before launching.
# UV_HTTP_TIMEOUT: per-request HTTP read timeout in seconds (default 120 s).
#   Increase if large wheels (torch, onnxruntime) time out on slow connections.
# UV_HTTP_RETRIES: number of retry attempts on transient network errors (default 5).
# UV_CONCURRENT_DOWNLOADS: parallel download slots (default 4).
#   Reduce to 1 on very slow / metered connections to avoid overloading the pipe.
_UV_HTTP_TIMEOUT = "120"
_UV_HTTP_RETRIES = "5"
_UV_CONCURRENT_DOWNLOADS = "4"

# Packages whose DLLs/binaries are loaded into the running GUI launcher process
# on Windows and therefore cannot be replaced in-place by ``uv pip install``.
_LAUNCHER_LOCKED_PACKAGES: tuple[str, ...] = (
    "pyside6",
    "pyside6-addons",
    "pyside6-essentials",
    "pyside6-pdf",
    "pyside6-webengine",
    "shiboken6",
    "pyqtdarktheme-fork",
    "pyqt-toast-notification",
    "psutil",
)
_PINNED_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s;#]+)")


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_pinned_requirements(req_file: Path) -> dict[str, str]:
    """Return ``{normalized_name: version}`` for pinned ``==`` entries in ``req_file``."""
    pinned: dict[str, str] = {}
    if not req_file.is_file():
        return pinned
    for raw_line in req_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        match = _PINNED_REQ_RE.match(line)
        if match:
            pinned[_normalize_pkg_name(match.group(1))] = match.group(2).strip()
    return pinned


def get_locked_packages_requiring_restart(req_file: Path | None = None) -> list[str]:
    """Return launcher-loaded packages whose pinned version differs from installed.

    On Windows, upgrading or downgrading any of these packages while the PySide6
    launcher is running causes ``Access is denied (os error 5)`` on locked DLLs
    such as ``Qt6Core.dll``.
    """
    target_req = Path(req_file) if req_file is not None else PATHS["REQ_FILE"]
    pinned = _parse_pinned_requirements(target_req)
    if not pinned:
        return []

    changing: list[str] = []
    for pkg in _LAUNCHER_LOCKED_PACKAGES:
        req_ver = pinned.get(pkg)
        if req_ver is None:
            continue
        try:
            installed_ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            installed_ver = None
        if installed_ver != req_ver:
            changing.append(pkg)
    return changing


def launch_detached_deps_updater(relaunch: bool = True) -> subprocess.Popen:
    """Spawn the stdlib-only ``deps_updater.py`` helper and return its process.

    The caller should exit the GUI launcher immediately afterward so Windows
    releases all DLL locks before ``uv pip install`` runs.
    """
    env = os.environ.copy()
    env.setdefault("UV_HTTP_TIMEOUT", _UV_HTTP_TIMEOUT)
    env.setdefault("UV_HTTP_RETRIES", _UV_HTTP_RETRIES)
    env.setdefault("UV_CONCURRENT_DOWNLOADS", _UV_CONCURRENT_DOWNLOADS)

    cmd = [
        str(PATHS["PYTHON_EXE"]),
        "-X",
        "utf8",
        str(PATHS["DEPS_UPDATER_PY"]),
        "--wait-pid",
        str(os.getpid()),
        "--uv",
        str(PATHS["UV_EXE"]),
        "--python",
        str(PATHS["PYTHON_EXE"]),
        "--req",
        str(PATHS["REQ_FILE"]),
        "--cfg",
        str(PATHS["PORTABLE_CFG"]),
        "--app-dir",
        str(PATHS["APP_DIR"]),
        "--pause-on-error",
    ]
    if relaunch:
        cmd.append("--relaunch")

    popen_kwargs: dict = {
        "cwd": str(PATHS["APP_DIR"]),
        "env": env,
        "shell": False,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE

    return subprocess.Popen(cmd, **popen_kwargs)


def uv_pip_install():
    """Run dependency installation using the portable uv executable.

    Passes uv network tuning via environment variables so that slow or unstable
    connections (common in portable installs) do not abort mid-install with a
    cryptic timeout error. Existing user-provided uv environment values win.
    """
    env = os.environ.copy()
    env.setdefault("UV_HTTP_TIMEOUT", _UV_HTTP_TIMEOUT)
    env.setdefault("UV_HTTP_RETRIES", _UV_HTTP_RETRIES)
    env.setdefault("UV_CONCURRENT_DOWNLOADS", _UV_CONCURRENT_DOWNLOADS)

    return subprocess.run(
        [
            str(PATHS["UV_EXE"]),
            "pip",
            "install",
            "-r",
            str(PATHS["REQ_FILE"]),
            "--python",
            str(PATHS["PYTHON_EXE"]),
        ],
        cwd=str(PATHS["APP_DIR"]),
        env=env,
        check=True,
        shell=False,
    )
