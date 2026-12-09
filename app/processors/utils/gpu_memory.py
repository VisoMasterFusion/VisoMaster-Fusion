"""In-process NVML GPU memory reader with zero subprocess or third-party dependencies.

On Windows WDDM, ``torch.cuda.mem_get_info()`` reports the CUDA driver's virtualized
per-process WDDM memory budget rather than real system-wide physical VRAM usage
across all running processes. Querying NVML (``nvml.dll`` / ``libnvidia-ml.so.1``)
directly via ``ctypes`` provides the exact physical VRAM values shown by
``nvidia-smi`` and Windows Task Manager in microseconds with zero subprocess
overhead.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import threading
from typing import Any, Optional

import torch

_NVML_SUCCESS = 0
_BYTES_PER_MIB = 1024 * 1024


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_NVML_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)


def get_cuda_pci_bus_id(gpu_id: int) -> Optional[str]:
    """Return the PCI bus ID (``dddd:bb:dd.0``) for a CUDA logical ``gpu_id``.

    Only queries PyTorch when CUDA is already initialized so telemetry never
    lazily initializes a CUDA context.
    """
    try:
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return None
        props = torch.cuda.get_device_properties(gpu_id)
        dom = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if isinstance(dom, int) and isinstance(bus, int) and isinstance(dev, int):
            if dom > 0xFFFF:
                return f"{dom:08x}:{bus:02x}:{dev:02x}.0"
            return f"{dom:04x}:{bus:02x}:{dev:02x}.0"
    except Exception:
        pass
    return None


def resolve_cuda_visible_device_token(gpu_id: int) -> Optional[str]:
    """Return the ``CUDA_VISIBLE_DEVICES`` entry for logical ``gpu_id``, if set."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    tokens = [tok.strip() for tok in raw.split(",")]
    try:
        idx = int(gpu_id)
    except (TypeError, ValueError):
        return None
    if 0 <= idx < len(tokens) and tokens[idx]:
        return tokens[idx]
    return None


def _load_nvml_library() -> Optional[ctypes.CDLL]:
    """Load the platform NVML shared library without external packages."""
    candidates: list[str]
    if os.name == "nt":
        candidates = [
            "nvml.dll",
            os.path.join(
                os.environ.get("SystemRoot", r"C:\Windows"),
                "System32",
                "nvml.dll",
            ),
            os.path.join(
                os.environ.get("ProgramFiles", r"C:\Program Files"),
                "NVIDIA Corporation",
                "NVSMI",
                "nvml.dll",
            ),
        ]
    elif sys.platform.startswith("linux"):
        candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    else:
        return None

    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def _get_symbol(lib: Any, *names: str) -> Any:
    for name in names:
        fn = getattr(lib, name, None)
        if fn is not None:
            return fn
    return None


class _NvmlMemoryReader:
    """Thread-safe lazy NVML reader with handle caching and clean shutdown."""

    def __init__(self, loader=_load_nvml_library):
        self._loader = loader
        self._lock = threading.Lock()
        self._lib: Any = None
        self._initialized = False
        self._unavailable = False
        self._atexit_registered = False
        self._handles: dict[tuple[int, Optional[str], str], ctypes.c_void_p] = {}

        self._nvml_init: Any = None
        self._nvml_shutdown: Any = None
        self._get_handle_by_index: Any = None
        self._get_handle_by_pci_bus_id: Any = None
        self._get_handle_by_uuid: Any = None
        self._get_memory_info_v2: Any = None
        self._get_memory_info_v1: Any = None

    def _bind_symbols(self, lib: Any) -> bool:
        nvml_init = _get_symbol(lib, "nvmlInit_v2", "nvmlInit")
        nvml_shutdown = _get_symbol(lib, "nvmlShutdown")
        get_by_index = _get_symbol(
            lib, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"
        )
        get_by_pci = _get_symbol(
            lib, "nvmlDeviceGetHandleByPciBusId_v2", "nvmlDeviceGetHandleByPciBusId"
        )
        get_by_uuid = _get_symbol(lib, "nvmlDeviceGetHandleByUUID")
        get_mem_v2 = _get_symbol(lib, "nvmlDeviceGetMemoryInfo_v2")
        get_mem_v1 = _get_symbol(lib, "nvmlDeviceGetMemoryInfo")

        if (
            nvml_init is None
            or nvml_shutdown is None
            or get_by_index is None
            or (get_mem_v2 is None and get_mem_v1 is None)
        ):
            return False

        nvml_init.argtypes = []
        nvml_init.restype = ctypes.c_int

        nvml_shutdown.argtypes = []
        nvml_shutdown.restype = ctypes.c_int

        get_by_index.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        get_by_index.restype = ctypes.c_int

        if get_by_pci is not None:
            get_by_pci.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_by_pci.restype = ctypes.c_int

        if get_by_uuid is not None:
            get_by_uuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_by_uuid.restype = ctypes.c_int

        if get_mem_v2 is not None:
            get_mem_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
            get_mem_v2.restype = ctypes.c_int

        if get_mem_v1 is not None:
            get_mem_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV1)]
            get_mem_v1.restype = ctypes.c_int

        self._nvml_init = nvml_init
        self._nvml_shutdown = nvml_shutdown
        self._get_handle_by_index = get_by_index
        self._get_handle_by_pci_bus_id = get_by_pci
        self._get_handle_by_uuid = get_by_uuid
        self._get_memory_info_v2 = get_mem_v2
        self._get_memory_info_v1 = get_mem_v1
        return True

    def _ensure_initialized(self) -> bool:
        if self._initialized:
            return True
        if self._unavailable:
            return False

        lib = self._loader()
        if lib is None or not self._bind_symbols(lib):
            self._unavailable = True
            return False

        try:
            rc = self._nvml_init()
        except Exception:
            rc = -1

        if rc != _NVML_SUCCESS:
            self._unavailable = True
            return False

        self._lib = lib
        self._initialized = True
        if not self._atexit_registered:
            atexit.register(self.shutdown)
            self._atexit_registered = True
        return True

    def _resolve_handle(
        self, gpu_id: int, pci_bus_id: Optional[str]
    ) -> Optional[ctypes.c_void_p]:
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        cache_key = (int(gpu_id), pci_bus_id, cuda_visible)
        cached = self._handles.get(cache_key)
        if cached is not None:
            return cached

        handle = ctypes.c_void_p()

        # 1. Exact physical GPU lookup via PCI bus ID when CUDA is initialized.
        if pci_bus_id and self._get_handle_by_pci_bus_id is not None:
            try:
                rc = self._get_handle_by_pci_bus_id(
                    pci_bus_id.encode("ascii"), ctypes.byref(handle)
                )
                if rc == _NVML_SUCCESS and handle.value:
                    self._handles[cache_key] = handle
                    return handle
            except Exception:
                pass

        # 2. Respect CUDA_VISIBLE_DEVICES mapping before CUDA initializes.
        token = resolve_cuda_visible_device_token(gpu_id)
        if token is not None:
            if (
                token.startswith(("GPU-", "MIG-"))
                and self._get_handle_by_uuid is not None
            ):
                try:
                    rc = self._get_handle_by_uuid(
                        token.encode("ascii"), ctypes.byref(handle)
                    )
                    if rc == _NVML_SUCCESS and handle.value:
                        self._handles[cache_key] = handle
                        return handle
                except Exception:
                    pass
            elif token.isdigit():
                try:
                    rc = self._get_handle_by_index(int(token), ctypes.byref(handle))
                    if rc == _NVML_SUCCESS and handle.value:
                        self._handles[cache_key] = handle
                        return handle
                except Exception:
                    pass

        # 3. Direct NVML device index fallback.
        try:
            rc = self._get_handle_by_index(int(gpu_id), ctypes.byref(handle))
            if rc == _NVML_SUCCESS and handle.value:
                self._handles[cache_key] = handle
                return handle
        except Exception:
            pass

        return None

    def _read_handle_memory(self, handle: ctypes.c_void_p) -> Optional[tuple[int, int]]:
        if self._get_memory_info_v2 is not None:
            try:
                mem_v2 = _NvmlMemoryV2()
                mem_v2.version = _NVML_MEMORY_V2_VERSION
                rc = self._get_memory_info_v2(handle, ctypes.byref(mem_v2))
                if rc == _NVML_SUCCESS and mem_v2.total > 0:
                    total_mb = int(mem_v2.total) // _BYTES_PER_MIB
                    used_mb = int(mem_v2.used) // _BYTES_PER_MIB
                    return used_mb, total_mb
            except Exception:
                pass

        if self._get_memory_info_v1 is not None:
            try:
                mem_v1 = _NvmlMemoryV1()
                rc = self._get_memory_info_v1(handle, ctypes.byref(mem_v1))
                if rc == _NVML_SUCCESS and mem_v1.total > 0:
                    total_mb = int(mem_v1.total) // _BYTES_PER_MIB
                    used_mb = int(mem_v1.used) // _BYTES_PER_MIB
                    return used_mb, total_mb
            except Exception:
                pass

        return None

    def query(
        self, gpu_id: int, pci_bus_id: Optional[str] = None
    ) -> Optional[tuple[int, int]]:
        """Return ``(used_MiB, total_MiB)`` or ``None`` if NVML is unavailable."""
        with self._lock:
            if not self._ensure_initialized():
                return None

            for attempt in range(2):
                handle = self._resolve_handle(gpu_id, pci_bus_id)
                if handle is None:
                    return None
                result = self._read_handle_memory(handle)
                if result is not None:
                    return result
                # Clear cached handles and retry once (e.g. after GPU reset / TDR).
                self._handles.clear()
                if attempt == 0:
                    continue
            return None

    def shutdown(self) -> None:
        with self._lock:
            self._handles.clear()
            if self._initialized and self._nvml_shutdown is not None:
                try:
                    self._nvml_shutdown()
                except Exception:
                    pass
            self._initialized = False


_NVML_READER = _NvmlMemoryReader()


def query_nvml_gpu_memory(
    gpu_id: int, pci_bus_id: Optional[str] = None
) -> Optional[tuple[int, int]]:
    """Query system-wide physical GPU VRAM ``(used_MiB, total_MiB)`` via NVML."""
    return _NVML_READER.query(gpu_id, pci_bus_id=pci_bus_id)
