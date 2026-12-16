from __future__ import annotations

import contextlib
import subprocess


def test_uv_pip_install_uses_uv_environment_variables(monkeypatch):
    from app.ui.launcher import core

    monkeypatch.setattr(
        core,
        "PATHS",
        {
            "UV_EXE": "uv.exe",
            "REQ_FILE": "requirements_cu13.txt",
            "PYTHON_EXE": "python.exe",
            "APP_DIR": "repo",
        },
    )
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "999")
    monkeypatch.delenv("UV_HTTP_RETRIES", raising=False)
    monkeypatch.delenv("UV_CONCURRENT_DOWNLOADS", raising=False)

    recorded = {}

    def fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(core.subprocess, "run", fake_run)

    result = core.uv_pip_install()

    assert result.returncode == 0
    assert recorded["cmd"] == [
        "uv.exe",
        "pip",
        "install",
        "-r",
        "requirements_cu13.txt",
        "--python",
        "python.exe",
    ]
    assert "--timeout" not in recorded["cmd"]
    assert "--retries" not in recorded["cmd"]
    assert "--concurrent-downloads" not in recorded["cmd"]
    assert recorded["kwargs"]["check"] is True
    assert recorded["kwargs"]["env"]["UV_HTTP_TIMEOUT"] == "999"
    assert recorded["kwargs"]["env"]["UV_HTTP_RETRIES"] == "5"
    assert recorded["kwargs"]["env"]["UV_CONCURRENT_DOWNLOADS"] == "4"


def test_update_deps_failure_skips_checksum_update(monkeypatch):
    from app.ui.launcher import launcher_window

    monkeypatch.setattr(
        launcher_window, "get_locked_packages_requiring_restart", lambda: []
    )

    checksum_writes = []
    dialogs = []

    monkeypatch.setattr(
        launcher_window,
        "with_busy_state",
        lambda *_args, **_kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        launcher_window,
        "uv_pip_install",
        lambda: (_ for _ in ()).throw(
            subprocess.CalledProcessError(2, ["uv", "pip", "install"])
        ),
    )
    monkeypatch.setattr(
        launcher_window,
        "write_checksum_state",
        lambda **kwargs: checksum_writes.append(kwargs),
    )
    monkeypatch.setattr(
        launcher_window.QtWidgets.QMessageBox,
        "critical",
        lambda *args: dialogs.append(args),
    )

    # Windows offers a detached retry. Decline it to exercise the failure path.
    def decline_retry(*args):
        dialogs.append(args)
        return launcher_window.QtWidgets.QMessageBox.No

    monkeypatch.setattr(
        launcher_window.QtWidgets.QMessageBox, "question", decline_retry
    )

    launcher_window.LauncherWindow.on_update_deps(object())

    assert checksum_writes == []
    assert dialogs


def test_update_deps_success_updates_checksum_and_refreshes(monkeypatch):
    from app.ui.launcher import launcher_window

    monkeypatch.setattr(
        launcher_window, "get_locked_packages_requiring_restart", lambda: []
    )

    events = []

    class DummyWindow:
        def _load_checksum_status(self):
            events.append("load")

        def _refresh_update_indicators(self):
            events.append("refresh")

    monkeypatch.setattr(
        launcher_window,
        "with_busy_state",
        lambda *_args, **_kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(launcher_window, "uv_pip_install", lambda: events.append("uv"))
    monkeypatch.setattr(
        launcher_window, "compute_file_sha256", lambda _path: "deps-sha"
    )
    monkeypatch.setattr(
        launcher_window,
        "write_checksum_state",
        lambda **kwargs: events.append(("checksum", kwargs)),
    )

    launcher_window.LauncherWindow.on_update_deps(DummyWindow())

    assert events == [
        "uv",
        ("checksum", {"deps_sha": "deps-sha"}),
        "load",
        "refresh",
    ]


def test_launcher_run_python_returns_completed_process(tmp_path, monkeypatch):
    from pathlib import Path
    from app.ui.launcher import core

    monkeypatch.setattr(
        core,
        "PATHS",
        {"PYTHON_EXE": Path("python.exe"), "APP_DIR": tmp_path},
    )
    monkeypatch.setattr(
        core.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0),
    )
    res = core.run_python(tmp_path / "script.py")
    assert res.returncode == 0


def test_git_changed_files_parses_porcelain_z_with_spaces_and_renames(monkeypatch):
    from app.ui.launcher import gittools

    monkeypatch.setattr(
        gittools,
        "run_git",
        lambda args, capture=False: subprocess.CompletedProcess(
            args,
            0,
            stdout=" M file with spaces.py\0R  new name.py\0old name.py\0",
            stderr="",
        ),
    )
    assert gittools.git_changed_files(True) == [
        "file with spaces.py",
        "new name.py",
    ]


def test_gittools_get_release_bat_uses_timeout_and_ssl_context(tmp_path, monkeypatch):
    import ssl
    from app.ui.launcher import gittools

    captured: dict = {}

    class FakeUrlResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"@echo off\r\n"

    def fake_urlopen(url, timeout=None, context=None):
        captured["url"] = url
        captured["timeout"] = timeout
        captured["context"] = context
        return FakeUrlResp()

    monkeypatch.setattr(gittools, "PATHS", {"PORTABLE_DIR": tmp_path})
    monkeypatch.setattr(gittools, "_remote_bat_cache", None)
    monkeypatch.setattr(gittools.urllib.request, "urlopen", fake_urlopen)

    bat = gittools._get_release_bat(force=True)
    assert bat == tmp_path / "Start_Portable.bat.new"
    assert bat.read_bytes() == b"@echo off\r\n"
    assert captured["timeout"] == 10
    assert isinstance(captured["context"], ssl.SSLContext)


def test_compute_models_sha256_normalizes_absolute_and_relative_paths(
    tmp_path, monkeypatch
):
    from app.ui.launcher import cfgtools

    monkeypatch.setattr(cfgtools, "PATHS", {"APP_DIR": tmp_path})
    sha_abs = cfgtools.compute_models_sha256(
        [{"model_name": "A", "local_path": str(tmp_path / "model_assets" / "a.onnx")}]
    )
    sha_rel = cfgtools.compute_models_sha256(
        [{"model_name": "A", "local_path": "model_assets/a.onnx"}]
    )
    assert sha_abs == sha_rel


def test_optimize_models_exceptions_and_failure_skips_cfg_write(monkeypatch):
    from app.tools import optimize_models
    from app.ui.launcher import launcher_window

    assert "faceparser_resnet34.onnx" in optimize_models.MODEL_EXCEPTIONS
    assert "faceparser_fp16.onnx" not in optimize_models.MODEL_EXCEPTIONS

    cfg_writes = []
    monkeypatch.setattr(
        launcher_window,
        "with_busy_state",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        launcher_window.QtWidgets.QMessageBox,
        "question",
        lambda *_a, **_kw: launcher_window.QtWidgets.QMessageBox.Yes,
    )
    monkeypatch.setattr(
        launcher_window.QtWidgets.QMessageBox, "critical", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        launcher_window,
        "run_python",
        lambda _p: subprocess.CompletedProcess(["py"], 1),
    )
    monkeypatch.setattr(
        launcher_window,
        "write_portable_cfg",
        lambda d: cfg_writes.append(d),
    )
    launcher_window.LauncherWindow.on_optimize_models(object())
    assert cfg_writes == []
