"""Opt VisoMaster out of Windows power throttling (EcoQoS).

Windows 11 throttles a process whose window is in the background, minimized or
covered: its threads may run on efficiency settings and its timer-resolution
requests are ignored, so every short sleep / timed wait lasts ~15.6 ms instead
of ~1 ms. The frame pipeline is full of such waits, so a recording ran ~40 %
slower when the window was not in front.

Opting out keeps processing speed independent of the window state. The setting
only applies to this process and is lost when it exits.

Set VISOMASTER_ALLOW_POWER_THROTTLING=1 to keep the Windows default (e.g. to
save battery on a laptop).
"""

import os
import sys

_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_EXECUTION_SPEED = 0x1
_IGNORE_TIMER_RESOLUTION = 0x4


def disable_power_throttling() -> tuple[bool, str]:
    """Exempt the current process from EcoQoS and timer-resolution throttling.

    Returns ``(applied, reason)``. Never raises: a failure only leaves the
    Windows default in place.
    """
    if sys.platform != "win32":
        return False, "not Windows"
    if os.environ.get("VISOMASTER_ALLOW_POWER_THROTTLING", "0") == "1":
        return False, "VISOMASTER_ALLOW_POWER_THROTTLING=1"
    try:
        import ctypes
        from ctypes import wintypes

        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL

        # ControlMask = the features we decide on, StateMask = 0: never throttled.
        mask = _EXECUTION_SPEED | _IGNORE_TIMER_RESOLUTION
        state = _PowerThrottlingState(_PROCESS_POWER_THROTTLING_CURRENT_VERSION, mask, 0)
        ok = kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
        if not ok:
            return False, f"SetProcessInformation failed (error {ctypes.get_last_error()})"
        return True, "disabled"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
