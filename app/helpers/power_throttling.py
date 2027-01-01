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
from collections.abc import Callable

_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_EXECUTION_SPEED = 0x1
_IGNORE_TIMER_RESOLUTION = 0x4  # Windows 11 only: Windows 10 refuses the whole call
_ERROR_INVALID_PARAMETER = 87

# NSActivityOptions of macOS
_NS_ACTIVITY_USER_INITIATED = 0x00FFFFFF
_NS_ACTIVITY_LATENCY_CRITICAL = 0xFF00000000
_macos_activity = None


def _disable(apply: Callable[[int], int]) -> tuple[bool, str]:
    error = apply(_EXECUTION_SPEED | _IGNORE_TIMER_RESOLUTION)
    if error == 0:
        return True, "disabled"
    if error == _ERROR_INVALID_PARAMETER:
        error = apply(_EXECUTION_SPEED)
        if error == 0:
            return True, "disabled (execution speed only)"
    return False, f"SetProcessInformation failed (error {error})"


def _keep_macos_awake() -> tuple[bool, str]:
    """Opt out of App Nap, which slows the app down when its window is not visible."""
    global _macos_activity
    if os.environ.get("VISOMASTER_ALLOW_POWER_THROTTLING", "0") == "1":
        return False, "VISOMASTER_ALLOW_POWER_THROTTLING=1"
    if _macos_activity is not None:
        return True, "App Nap disabled"
    try:
        import ctypes

        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
        for lookup in (objc.objc_getClass, objc.sel_registerName):
            lookup.restype = ctypes.c_void_p
            lookup.argtypes = [ctypes.c_char_p]

        def send(target, selector, *args, types=()):
            prototype = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, *types
            )
            function = ctypes.cast(objc.objc_msgSend, prototype)
            return function(target, objc.sel_registerName(selector), *args)

        reason = send(
            objc.objc_getClass(b"NSString"),
            b"stringWithUTF8String:",
            b"Video processing",
            types=(ctypes.c_char_p,),
        )
        info = send(objc.objc_getClass(b"NSProcessInfo"), b"processInfo")
        activity = send(
            info,
            b"beginActivityWithOptions:reason:",
            _NS_ACTIVITY_USER_INITIATED | _NS_ACTIVITY_LATENCY_CRITICAL,
            reason,
            types=(ctypes.c_uint64, ctypes.c_void_p),
        )
        if not activity:
            return False, "NSProcessInfo refused the activity"
        _macos_activity = send(activity, b"retain")  # held until the app exits
        return True, "App Nap disabled"
    except Exception as e:
        return False, repr(e)


def disable_power_throttling() -> tuple[bool, str]:
    """Exempt the current process from EcoQoS and timer-resolution throttling.

    On macOS, opts out of App Nap instead. Returns ``(applied, reason)``. Never
    raises: a failure only leaves the default of the system in place.
    """
    if sys.platform == "darwin":
        return _keep_macos_awake()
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

        def apply(mask: int) -> int:
            """Return 0, or the Windows error code."""
            # ControlMask = the features we decide on, StateMask = 0: never throttled.
            state = _PowerThrottlingState(
                _PROCESS_POWER_THROTTLING_CURRENT_VERSION, mask, 0
            )
            ok = kernel32.SetProcessInformation(
                kernel32.GetCurrentProcess(),
                _PROCESS_POWER_THROTTLING,
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
            return 0 if ok else ctypes.get_last_error() or -1

        return _disable(apply)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
