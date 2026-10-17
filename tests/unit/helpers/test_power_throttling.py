import sys

from app.helpers import power_throttling


def test_disable_power_throttling_never_raises():
    applied, reason = power_throttling.disable_power_throttling()
    if sys.platform == "win32":
        assert applied, reason
    else:
        assert (applied, reason) == (False, "not Windows")


def test_env_var_keeps_windows_default(monkeypatch):
    monkeypatch.setattr(power_throttling.sys, "platform", "win32")
    monkeypatch.setenv("VISOMASTER_ALLOW_POWER_THROTTLING", "1")
    assert power_throttling.disable_power_throttling() == (
        False,
        "VISOMASTER_ALLOW_POWER_THROTTLING=1",
    )
