import sys

import pytest

from app.helpers import power_throttling


def test_disable_power_throttling_never_raises(monkeypatch):
    monkeypatch.delenv("VISOMASTER_ALLOW_POWER_THROTTLING", raising=False)
    applied, reason = power_throttling.disable_power_throttling()
    if sys.platform == "win32":
        assert applied, reason
    elif sys.platform == "darwin":
        assert (applied, reason) == (True, "App Nap disabled")
    else:
        assert (applied, reason) == (False, "not Windows")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_app_nap_is_only_asked_once(monkeypatch):
    monkeypatch.delenv("VISOMASTER_ALLOW_POWER_THROTTLING", raising=False)
    assert power_throttling.disable_power_throttling()[0]
    activity = power_throttling._macos_activity
    assert activity
    assert power_throttling.disable_power_throttling()[0]
    assert power_throttling._macos_activity == activity


def test_env_var_keeps_windows_default(monkeypatch):
    monkeypatch.setattr(power_throttling.sys, "platform", "win32")
    monkeypatch.setenv("VISOMASTER_ALLOW_POWER_THROTTLING", "1")
    assert power_throttling.disable_power_throttling() == (
        False,
        "VISOMASTER_ALLOW_POWER_THROTTLING=1",
    )


def test_env_var_keeps_macos_default(monkeypatch):
    monkeypatch.setattr(power_throttling.sys, "platform", "darwin")
    monkeypatch.setenv("VISOMASTER_ALLOW_POWER_THROTTLING", "1")
    assert power_throttling.disable_power_throttling() == (
        False,
        "VISOMASTER_ALLOW_POWER_THROTTLING=1",
    )


def test_windows_10_refuses_the_timer_flag_and_still_gets_the_rest():
    masks = []

    def windows_10(mask):
        masks.append(mask)
        return 87 if mask & power_throttling._IGNORE_TIMER_RESOLUTION else 0

    applied, reason = power_throttling._disable(windows_10)
    assert (applied, reason) == (True, "disabled (execution speed only)")
    assert masks == [0x5, 0x1]


def test_another_error_is_reported_without_a_second_try():
    masks = []

    def refused(mask):
        masks.append(mask)
        return 5

    assert power_throttling._disable(refused) == (
        False,
        "SetProcessInformation failed (error 5)",
    )
    assert masks == [0x5]
