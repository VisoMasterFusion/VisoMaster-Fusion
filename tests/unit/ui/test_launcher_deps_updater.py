import ast
import hashlib
import subprocess
from pathlib import Path

from app.ui.launcher import core as launcher_core
from app.ui.launcher import deps_updater


def test_deps_updater_imports_only_stdlib():
    """deps_updater.py must never import PySide6 or site-packages modules."""
    source = Path(deps_updater.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"PySide6", "shiboken6", "app", "torch", "numpy", "cv2", "psutil"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Unexpected imports: {imported & forbidden}"


def test_compute_sha256_lowercase_and_write_cfg(tmp_path):
    req = tmp_path / "requirements_cu13.txt"
    req.write_text("pyside6==6.11.3\n", encoding="utf-8")
    expected = hashlib.sha256(req.read_bytes()).hexdigest().lower()
    assert deps_updater.compute_sha256_lowercase(req) == expected
    assert expected == expected.lower()

    cfg = tmp_path / "portable.cfg"
    cfg.write_text(
        "LAUNCHER_ENABLED=1\nBRANCH=dev\nDEPS_SHA=oldvalue\nMODELS_SHA=abc\n",
        encoding="utf-8",
    )
    deps_updater.write_deps_sha_to_cfg(cfg, expected)
    text = cfg.read_text(encoding="utf-8")
    assert f"DEPS_SHA={expected}" in text
    assert "BRANCH=dev" in text
    assert "MODELS_SHA=abc" in text


def test_run_detached_update_success_and_failure(tmp_path, monkeypatch):
    req = tmp_path / "requirements_cu13.txt"
    req.write_text("pyside6==6.11.3\n", encoding="utf-8")
    cfg = tmp_path / "portable.cfg"
    cfg.write_text("LAUNCHER_ENABLED=1\n", encoding="utf-8")

    # Failure case: DEPS_SHA must NOT be updated.
    monkeypatch.setattr(
        deps_updater.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1),
    )
    rc_fail = deps_updater.run_detached_update(
        uv_exe=tmp_path / "uv.exe",
        python_exe=tmp_path / "python.exe",
        req_file=req,
        cfg_file=cfg,
        app_dir=tmp_path,
        wait_pid=0,
        relaunch=False,
    )
    assert rc_fail == 1
    assert "DEPS_SHA=" not in cfg.read_text(encoding="utf-8")

    # Success case: DEPS_SHA is written and relaunch invokes launcher module.
    launched = []
    monkeypatch.setattr(
        deps_updater.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0),
    )
    monkeypatch.setattr(
        deps_updater.subprocess,
        "Popen",
        lambda cmd, **kw: launched.append(cmd),
    )
    rc_ok = deps_updater.run_detached_update(
        uv_exe=tmp_path / "uv.exe",
        python_exe=tmp_path / "python.exe",
        req_file=req,
        cfg_file=cfg,
        app_dir=tmp_path,
        wait_pid=0,
        relaunch=True,
    )
    assert rc_ok == 0
    expected_sha = deps_updater.compute_sha256_lowercase(req)
    assert f"DEPS_SHA={expected_sha}" in cfg.read_text(encoding="utf-8")
    assert launched and launched[0][-2:] == ["-m", "app.ui.launcher"]


def test_get_locked_packages_requiring_restart(tmp_path, monkeypatch):
    req = tmp_path / "requirements_cu13.txt"
    req.write_text(
        "# comment\npyside6==6.11.3\nshiboken6==6.11.3\nnumpy==2.0.0\n",
        encoding="utf-8",
    )

    fake_installed = {
        "pyside6": "6.12.1",
        "shiboken6": "6.12.1",
        "numpy": "1.26.4",
    }
    monkeypatch.setattr(
        launcher_core.importlib.metadata,
        "version",
        lambda name: fake_installed[name],
    )
    changing = launcher_core.get_locked_packages_requiring_restart(req)
    assert changing == ["pyside6", "shiboken6"]

    fake_installed["pyside6"] = "6.11.3"
    fake_installed["shiboken6"] = "6.11.3"
    assert launcher_core.get_locked_packages_requiring_restart(req) == []
