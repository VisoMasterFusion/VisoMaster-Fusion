"""Execution-provider capability detection.

VisoMaster Fusion targets Windows/Linux with NVIDIA hardware, where the
TensorRT and CUDA execution providers are always assumed present. macOS has
neither, so every code path that hard-codes ``"cuda"`` needs a way to ask what
this machine can actually do.

This module is the single source of truth for that question. It reports the
execution providers that are genuinely usable here (in priority order) and maps
each one to the torch device the rest of the pipeline should run tensors on.

Provider names are the user-facing strings stored in
``control["ProvidersPrioritySelection"]`` and matched in
``ModelsProcessor.update_provider_configuration``.
"""

import functools
import os
import platform
import subprocess
import sys
import threading
import weakref

import torch

SYSTEM_PLATFORM = platform.system()
IS_MACOS = sys.platform == "darwin"


def _onnxruntime_providers() -> list:
    """Available ONNX Runtime EPs, or an empty list if ORT cannot be queried."""
    try:
        import onnxruntime

        return list(onnxruntime.get_available_providers())
    except Exception:
        return []


def has_cuda() -> bool:
    """True when a usable CUDA device is present."""
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def has_mps() -> bool:
    """True when torch can run on Apple's Metal Performance Shaders backend."""
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


def has_tensorrt() -> bool:
    """True when the TensorRT python bindings import."""
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception:
        return False


def has_tensorrt_rtx(gpu_id: int = 0) -> bool:
    """True when the optional TensorRT RTX plugin is installed and the GPU can use it.

    The plugin needs Ampere or newer (sm_80+), so it leaves out the RTX 20 series.
    It is loaded only on such a card, to check that it works there.
    """
    from app.processors.utils import trt_rtx

    return (
        trt_rtx.is_installed()
        and supports_trt_bf16(gpu_id)
        and trt_rtx.can_use(gpu_id)
    )


def has_coreml() -> bool:
    """True when ONNX Runtime exposes the CoreML execution provider."""
    return "CoreMLExecutionProvider" in _onnxruntime_providers()


def has_neural_engine() -> bool:
    """True on Apple Silicon, which is the only Mac hardware with a Neural Engine.

    Intel Macs expose the CoreML EP too, but it can only fall back to their CPU
    and (via MPSGraph) an integrated/AMD GPU that CoreML drives poorly.
    """
    return IS_MACOS and platform.machine() == "arm64"


def available_execution_providers(gpu_id: int = 0) -> list:
    """Execution providers usable on this machine, best first.

    Always ends with ``"CPU"``, which is available everywhere and is the
    guaranteed-working fallback.

    On Intel Macs CoreML is offered but deliberately ranked *below* CPU. Measured
    on an i7-9750H / Radeon Pro 5300M across the per-frame hot path
    (det_10g 62ms vs 65ms, w600k_r50 84ms vs 89ms, inswapper_128 1021ms vs
    1244ms), CoreML lost every time: the models carry dynamic dimensions, and
    RequireStaticInputShapes — which is mandatory for correct output, see
    ``ModelsProcessor.coreml_ep_options`` — hands those subgraphs back to the CPU
    EP anyway, leaving only partitioning overhead. Apple Silicon has the Neural
    Engine and a very different profile, so CoreML leads there.
    """
    providers = []
    if has_cuda():
        if has_tensorrt():
            if has_tensorrt_rtx(gpu_id):
                providers.append("TensorRT-RTX")
            providers.extend(["TensorRT", "TensorRT-Engine"])
        providers.append("CUDA")
    if has_coreml() and has_neural_engine():
        providers.append("CoreML")
    providers.append("CPU")
    if has_coreml() and not has_neural_engine():
        providers.append("CoreML")
    return providers


def default_execution_provider(gpu_id: int = 0) -> str:
    """The provider to select when the user has not chosen one."""
    return available_execution_providers(gpu_id)[0]


def unified_memory_mb() -> tuple[int, int]:
    """``(used, total)`` system memory in MB, which the GPU shares on a Mac."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        return (memory.total - memory.available) // 2**20, memory.total // 2**20
    except Exception:
        return 0, 0


@functools.lru_cache(maxsize=1)
def _ffmpeg_encoders_listing() -> str:
    """Cached ``ffmpeg -encoders`` output used for macOS VideoToolbox probing."""
    try:
        return subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def has_videotoolbox_encoder(encoder_name: str) -> bool:
    """True on Apple Silicon Macs whose FFmpeg includes ``encoder_name``.

    VideoToolbox is restricted to Apple Silicon because Intel Macs only support
    it with a fixed bitrate, not with the ``-q:v`` quality mode the app exposes.
    """
    if not (IS_MACOS and has_neural_engine()):
        return False
    return encoder_name in _ffmpeg_encoders_listing()


def sdr_hevc_encoder() -> str:
    """FFmpeg HEVC encoder for normal SDR recordings on this machine."""
    if not IS_MACOS:
        return "hevc_nvenc" if has_cuda() else "libx265"
    if has_videotoolbox_encoder("hevc_videotoolbox"):
        return "hevc_videotoolbox"
    return "libx265"


def torch_device_for_provider(provider_name: str, gpu_id: int = 0) -> tuple:
    """Map a provider name to ``(device, device_type)`` for torch tensors.

    ``device`` is the string handed to ``torch.Tensor.to()``; ``device_type`` is
    the bare backend name used for ``torch.autocast`` and for the ``!= "cpu"``
    checks scattered through the pipeline.
    """
    if provider_name in ("TensorRT", "TensorRT-Engine", "TensorRT-RTX", "CUDA"):
        return f"cuda:{gpu_id}", "cuda"
    if provider_name == "CoreML":
        # Torch stays on CPU even though MPS exists. The inference path binds
        # torch tensors straight into ONNX Runtime via io_binding
        # (device_type=..., buffer_ptr=tensor.data_ptr()). ORT has no "mps"
        # device and cannot dereference a Metal buffer pointer, so an MPS tensor
        # would be bound as garbage. CoreML still runs the model itself on the
        # GPU/Neural Engine — only the pre/post-processing is CPU-side.
        return "cpu", "cpu"
    return "cpu", "cpu"


def default_torch_device(gpu_id: int = 0) -> str:
    """Torch device matching this machine's default execution provider.

    Deliberately derived from the provider rather than from raw hardware
    capability, so torch tensors always live somewhere the active ONNX Runtime
    provider can bind them.
    """
    return torch_device_for_provider(default_execution_provider(gpu_id), gpu_id)[0]


def supports_fp16(device_type: str) -> bool:
    """Whether half precision is worth using on this backend.

    CUDA has fast fp16 throughout. MPS supports fp16 but several ops used by the
    swapper pipeline fall back to (or outright fail on) fp32, so fp16 is only
    enabled for CUDA.
    """
    return device_type == "cuda"


def supports_trt_bf16(gpu_id: int = 0) -> bool:
    """Return True when the target CUDA GPU natively supports TensorRT BF16 (sm_80+).

    TensorRT BF16 Tensor Cores require NVIDIA Ampere (RTX 30-series, sm_80/86),
    Ada Lovelace (RTX 40-series, sm_89), Blackwell (RTX 50-series, sm_120), or newer.
    """
    if not has_cuda():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(gpu_id)
        return int(major) >= 8
    except Exception:
        return False


# --- CUDA host-sync policy ---------------------------------------------------
#
# ``cudaStreamSynchronize`` spin-waits under CUDA's default
# ``cudaDeviceScheduleAuto`` policy: a thread waiting on the GPU polls a flag
# rather than sleeping, so every worker blocked on inference burns a core. With
# N worker threads each performing dozens of syncs per frame, that is a large
# amount of CPU spent doing nothing.
#
# An event created with ``cudaEventBlockingSync`` — which is what
# ``torch.cuda.Event(blocking=True)`` gives us — waits on an OS primitive
# instead. Recording it on a stream and synchronizing the event is equivalent to
# synchronizing the stream, but the thread sleeps. Measured on torch 2.11+cu130:
# with work queued, ~23us spinning vs ~39us blocking, so the trade is roughly
# +16us of wake-up latency per sync in exchange for the core.
#
# Set VISOMASTER_CUDA_SPIN_SYNC=1 to restore the old spin-wait behaviour, so the
# two policies can be A/B'd on the same build without a rebuild.

_SPIN_SYNC: bool = os.environ.get("VISOMASTER_CUDA_SPIN_SYNC", "0") == "1"
_TLS = threading.local()
_CUDA_OK: bool | None = None


def _cuda_ok() -> bool:
    """Cached ``has_cuda()``. Called on the per-inference hot path."""
    global _CUDA_OK
    if _CUDA_OK is None:
        _CUDA_OK = has_cuda()
    return _CUDA_OK


def spin_sync_enabled() -> bool:
    """True when the legacy spin-wait sync policy has been forced on."""
    return _SPIN_SYNC


def blocking_stream_sync(
    stream: "torch.cuda.Stream | None" = None,
    device: "int | str | torch.device | None" = None,
) -> None:
    """Host-wait for a CUDA stream without spinning a core.

    Equivalent to ``stream.synchronize()`` — or
    ``torch.cuda.current_stream(device).synchronize()`` when *stream* is ``None`` —
    except that the calling thread sleeps instead of polling.

    No-op when CUDA is unavailable, so call sites do not need to guard.
    """
    if not _cuda_ok() or not torch.cuda.is_initialized():
        return

    if stream is None and device is not None:
        stream = torch.cuda.current_stream(device)

    if _SPIN_SYNC:
        if stream is None:
            torch.cuda.current_stream().synchronize()
        else:
            stream.synchronize()
        return

    if stream is not None:
        dev_idx = (
            stream.device.index
            if getattr(stream, "device", None) is not None
            and stream.device.index is not None
            else torch.cuda.current_device()
        )
    else:
        dev_idx = torch.cuda.current_device()

    # Cache one blocking event per CUDA device per thread so multi-GPU threads
    # never record an event created on device 0 onto a stream on device 1.
    events_by_dev = getattr(_TLS, "sync_events", None)
    if events_by_dev is None:
        events_by_dev = {}
        _TLS.sync_events = events_by_dev

    ev = events_by_dev.get(dev_idx)
    if ev is None:
        if dev_idx != torch.cuda.current_device():
            with torch.cuda.device(dev_idx):
                ev = torch.cuda.Event(blocking=True)
        else:
            ev = torch.cuda.Event(blocking=True)
        events_by_dev[dev_idx] = ev

    if dev_idx != torch.cuda.current_device():
        with torch.cuda.device(dev_idx):
            ev.record(stream)
    else:
        ev.record(stream)
    ev.synchronize()


_PINNED_STAGING_MIN_BYTES: int = 64 * 1024
_PINNED_STAGING_MAX_BYTES: int = 512 * 1024


class _StagingSlot:
    __slots__ = ("buf", "__weakref__")

    def __init__(self) -> None:
        self.buf: torch.Tensor | None = None


_STAGING_SLOTS_LOCK = threading.Lock()
_STAGING_SLOTS: "weakref.WeakSet[_StagingSlot]" = weakref.WeakSet()
_PINNED_STAGING_GENERATION: int = 0


def _get_thread_staging_slot() -> _StagingSlot:
    slot = getattr(_TLS, "staging_slot", None)
    if slot is None:
        slot = _StagingSlot()
        _TLS.staging_slot = slot
        with _STAGING_SLOTS_LOCK:
            _STAGING_SLOTS.add(slot)
    return slot


def clear_pinned_staging_buffers() -> None:
    """Release per-thread pinned staging buffers across all live threads."""
    global _PINNED_STAGING_GENERATION
    with _STAGING_SLOTS_LOCK:
        _PINNED_STAGING_GENERATION += 1
        for slot in list(_STAGING_SLOTS):
            slot.buf = None


def _get_tls_pinned_staging(nbytes: int) -> tuple[torch.Tensor, _StagingSlot]:
    """Return a per-thread reusable pinned uint8 staging buffer of at least ``nbytes``."""
    slot = _get_thread_staging_slot()
    buf = slot.buf
    if buf is not None and buf.numel() >= nbytes:
        return buf, slot
    gen = _PINNED_STAGING_GENERATION
    cap = _PINNED_STAGING_MIN_BYTES
    while cap < nbytes and cap < _PINNED_STAGING_MAX_BYTES:
        cap *= 2
    cap = min(max(cap, nbytes), _PINNED_STAGING_MAX_BYTES)
    buf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
    with _STAGING_SLOTS_LOCK:
        if _PINNED_STAGING_GENERATION == gen:
            slot.buf = buf
    return buf, slot


def _sync_cuda_devices(
    dev_indices: set[int | None],
    *,
    on_error_slot: _StagingSlot | None = None,
) -> None:
    """Synchronize every CUDA device with in-flight DMA, even if one sync raises."""
    first_err: BaseException | None = None
    for dev_idx in dev_indices:
        try:
            blocking_stream_sync(device=dev_idx)
        except BaseException as exc:
            if on_error_slot is not None:
                on_error_slot.buf = None
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def _clone_on_one_core(host: torch.Tensor) -> torch.Tensor:
    """Same result as ``host.clone()`` for a contiguous CPU tensor.

    From 32768 values, PyTorch shares even a plain copy between all the cores, and they
    keep spinning for a while afterwards. With one such copy per frame in each worker
    thread, the whole processor is busy for nothing and the card waits for its orders.
    """
    raw = host.reshape(-1).view(torch.uint8).numpy().copy()
    return torch.from_numpy(raw).view(host.dtype).view(host.shape)


def copy_to_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """Same result as ``tensor.cpu()``, without holding up the other worker threads.

    ``.cpu()`` copies into ordinary memory, and the CUDA driver makes the other threads
    wait until all the work queued before that copy is done. A copy into pinned memory
    is queued like any other GPU work, and only the calling thread waits for it.

    Small and medium transfers reuse a bounded per-thread pinned staging buffer and
    return an independent pageable CPU clone, preventing variable-shape pinned host
    allocator churn while guaranteeing zero aliasing with subsequent calls.
    """
    tensor = tensor.detach()
    if tensor.device.type != "cuda" or tensor.numel() == 0:
        return tensor.cpu()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    nbytes = tensor.numel() * tensor.element_size()
    dev_idx = tensor.device.index
    if nbytes <= _PINNED_STAGING_MAX_BYTES:
        staging, slot = _get_tls_pinned_staging(nbytes)
        view = staging[:nbytes].view(tensor.dtype).view(tensor.shape)
        copy_started = False
        try:
            copy_started = True
            view.copy_(tensor, non_blocking=True)
        finally:
            if copy_started:
                _sync_cuda_devices({dev_idx}, on_error_slot=slot)
        return _clone_on_one_core(view)
    host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    copy_started = False
    try:
        copy_started = True
        host.copy_(tensor, non_blocking=True)
    finally:
        if copy_started:
            _sync_cuda_devices({dev_idx})
    return host


def copy_many_to_cpu(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Copy multiple tensors to CPU with a single non-spinning sync per CUDA device."""
    results: list[torch.Tensor | None] = [None] * len(tensors)
    cuda_items: list[tuple[int, torch.Tensor, int, int]] = []
    offset = 0
    for idx, raw in enumerate(tensors):
        t = raw.detach()
        if t.device.type != "cuda" or t.numel() == 0:
            results[idx] = t.cpu()
            continue
        if not t.is_contiguous():
            t = t.contiguous()
        nbytes = t.numel() * t.element_size()
        offset = (offset + 15) & ~15
        cuda_items.append((idx, t, offset, nbytes))
        offset += nbytes

    if not cuda_items:
        return tuple(results)  # type: ignore[arg-type]

    if offset <= _PINNED_STAGING_MAX_BYTES:
        staging, slot = _get_tls_pinned_staging(offset)
        staged_views: list[tuple[int, torch.Tensor, torch.Tensor]] = [
            (
                idx,
                t,
                staging[item_offset : item_offset + nbytes]
                .view(t.dtype)
                .view(t.shape),
            )
            for idx, t, item_offset, nbytes in cuda_items
        ]
        pending_devices: set[int | None] = set()
        try:
            for _idx, t, view in staged_views:
                pending_devices.add(t.device.index)
                view.copy_(t, non_blocking=True)
        finally:
            if pending_devices:
                _sync_cuda_devices(pending_devices, on_error_slot=slot)
        for idx, _t, view in staged_views:
            results[idx] = _clone_on_one_core(view)
    else:
        hosts: list[tuple[int, torch.Tensor, torch.Tensor]] = [
            (idx, t, torch.empty(t.shape, dtype=t.dtype, pin_memory=True))
            for idx, t, _item_offset, _nbytes in cuda_items
        ]
        pending_devices = set()
        try:
            for _idx, t, host in hosts:
                pending_devices.add(t.device.index)
                host.copy_(t, non_blocking=True)
        finally:
            if pending_devices:
                _sync_cuda_devices(pending_devices)
        for idx, _t, host in hosts:
            results[idx] = host

    return tuple(results)  # type: ignore[arg-type]


def sync_device(
    device_type: str, device: "int | str | torch.device | None" = None
) -> None:
    """Block until queued work on ``device_type`` has completed.

    Replaces bare ``torch.cuda.current_stream().synchronize()`` calls, which
    raise on machines without CUDA. Uses the non-spinning wait above on CUDA.
    """
    if device_type == "cuda" and has_cuda():
        blocking_stream_sync(device=device)
    elif device_type == "mps" and has_mps():
        torch.mps.synchronize()


def empty_cache(device_type: str = "") -> None:
    """Release cached allocator memory on whichever backend is active."""
    if has_cuda() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    elif has_mps():
        torch.mps.empty_cache()


def clear_all_vram_caches(device_type: str = "") -> None:
    """Release all module-level GPU tensor caches across the pipeline and free allocator memory.

    Pushes all resident LRU tensor caches (static grids, faceutil caches, VR
    perspective/equirect/feathered masks, and PerformRecast caches) to empty
    and triggers the device caching allocator cleanup.
    """
    try:
        from app.helpers.miscellaneous import clear_static_grid_cache

        clear_static_grid_cache()
    except Exception:
        pass
    try:
        from app.processors.utils.faceutil import clear_faceutil_caches

        clear_faceutil_caches()
    except Exception:
        try:
            from app.processors.utils.faceutil import clear_faded_mask_cache

            clear_faded_mask_cache()
        except Exception:
            pass
    try:
        from app.processors.external.Equirec2Perspec_vr import clear_persp_cache

        clear_persp_cache()
    except Exception:
        pass
    try:
        from app.processors.external.Perspec2Equirec_vr import clear_p2e_caches

        clear_p2e_caches()
    except Exception:
        pass
    try:
        from app.processors.perform_recast import PerformRecast

        PerformRecast.clear_caches()
    except Exception:
        pass
    clear_pinned_staging_buffers()
    empty_cache(device_type)
