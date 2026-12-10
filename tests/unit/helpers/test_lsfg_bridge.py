from pathlib import Path

from app.helpers.lsfg_bridge import LosslessScalingBridge


def test_recommended_base_fps():
    assert LosslessScalingBridge.recommended_base_fps(120, 2) == 60
    assert LosslessScalingBridge.recommended_base_fps(144, 3) == 48


def test_recommended_base_fps_rejects_invalid_values():
    for refresh_rate, multiplier in ((0, 2), (120, 0), (-1, 2)):
        try:
            LosslessScalingBridge.recommended_base_fps(refresh_rate, multiplier)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_explicit_executable(tmp_path: Path):
    executable = tmp_path / "LosslessScaling.exe"
    executable.write_bytes(b"")

    bridge = LosslessScalingBridge(executable)
    if bridge.supported_platform():
        assert bridge.find_executable() == executable.resolve()
    else:
        assert bridge.find_executable() is None


def test_process_running_rejects_invalid_handle():
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    fake_kernel32 = MagicMock()
    invalid_handle = ctypes.c_void_p(-1).value
    fake_kernel32.CreateToolhelp32Snapshot.return_value = invalid_handle

    with (
        patch.object(LosslessScalingBridge, "supported_platform", return_value=True),
        patch("ctypes.windll", SimpleNamespace(kernel32=fake_kernel32), create=True),
    ):
        assert LosslessScalingBridge._process_running() is False
        fake_kernel32.CloseHandle.assert_not_called()
        assert fake_kernel32.CreateToolhelp32Snapshot.restype is not None
