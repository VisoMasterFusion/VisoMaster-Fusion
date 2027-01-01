"""Sends all the operations of a model to the card in one go (a CUDA graph).

A model is hundreds of small operations. Each one goes through a driver lock shared by
all threads, so with several frames at the same time the card waits for its orders.
TensorRT can record them once and replay them with a single call, but it records again
as soon as a picture is at another address. Here a model therefore always reads and
writes at the same addresses, and the pictures are copied there and back on the card.
"""

import ctypes
import gc
import math
import os
import threading
import weakref
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace
from typing import Any

# Models of the classic TensorRT provider to record: the whole model runs on TensorRT,
# its output is the same as without a graph, and it is faster.
TENSORRT_MODELS: frozenset[str] = frozenset(
    {
        "Inswapper128",
        "Inswapper128ArcFace",
        "SimSwap512",
        "SimSwapArcFace",
        "GhostArcFace",
        "GhostFacev1",
        "GhostFacev2",
        "GhostFacev3",
        "CSCS",
        "CSCSArcFace",
        "CSCSIDArcFace",
        "GFPGANv1.4",
        "GFPGAN1024",
        "GPENBFR256",
        "GPENBFR512",
        "GPENBFR1024",
        "GPENBFR2048",
        "RestoreFormerPlusPlus",
        "OSDFaceVAEEncoder",
        "OSDFaceUNet",
        "OSDFaceVAEDecoder",
        "RefLDMVAEEncoder",
        "RefLDM_UNET_EXTERNAL_KV",
        "RefLDMVAEDecoder",
        "FaceLandmark68",
        "FaceLandmark3d68",
        "FaceLandmark98",
        "FaceLandmark106",
        "FaceLandmark203",
        "FaceLandmark478",
        "FaceLandmarkORFormer98",
        "FaceLandmarkTUFA98",
        "FaceLandmarkTUFA314",
        "FaceLandmarkHRFFA",
        "FaceLandmarkGLRSmall",
        "FaceLandmarkGLRLarge",
        "FaceBlendShapes",
        "YoloFace8n",
        "YoloFace11nVR180",
        "YoloFace12nVR180",
        "YawNet",
        "DEIMv2Wholebody49Head",
        "FaceParser",
        "XSeg",
        "Occluder",
        "MODNet",
        "LivePortraitMotionExtractor",
        "LivePortraitAppearanceFeatureExtractor",
        "PerformRecastMotionExtractor",
        "PerformRecastAppearanceFeatureExtractor",
        "PerformRecastSpadeGenerator",
        "DeoldifyVideo",
        "DDColorArt",
        "DDcolor",
    }
)
# Those whose file does not tell the sizes of the outputs: they are measured before the
# model is opened to be recorded, so that it is not in VRAM twice.
MEASURED_FIRST: frozenset[str] = frozenset(
    {
        "SimSwap512",
        "RestoreFormerPlusPlus",
        "FaceParser",
        "PerformRecastAppearanceFeatureExtractor",
        "PerformRecastSpadeGenerator",
    }
)

_TYPES = {  # onnxruntime -> torch and numpy
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(bool)": "bool",
}
# The driver records for one thread at a time. Taken before the lock that keeps the
# other models from running, never after.
_RECORDING = threading.RLock()
_RECORDING_RUNS = 4  # TensorRT records during the second or the third run
_NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING, as torch.cuda.Stream()
_OWN_RECORDINGS_ONLY = 1  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
_THREAD = threading.local()
_STREAMS = threading.Lock()
_free_streams: dict[int, list[int]] = {}


def has_fixed_sizes(session: Any) -> bool:
    return all(
        value.type in _TYPES and _is_known(value.shape)
        for value in [*session.get_inputs(), *session.get_outputs()]
    )


def _driver() -> Any:
    return (
        ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    )


def ignore_recordings() -> None:
    """Lets this thread work while another one records a model.

    By default the driver refuses many calls of ALL threads during a recording, even a
    simple reservation of memory ("operation not permitted when stream is capturing").
    What this thread does is on other streams, and is not part of the recording.
    """
    if getattr(_THREAD, "ready", False):
        return
    import torch

    if not torch.cuda.is_available():
        return
    mode = ctypes.c_int(_OWN_RECORDINGS_ONLY)
    try:
        driver = _driver()
        # A thread can come here before the card was used at all.
        error = driver.cuInit(0) or driver.cuThreadExchangeStreamCaptureMode(
            ctypes.byref(mode)
        )
    except (OSError, AttributeError):
        error = 0  # no such driver here: nothing is recorded either
    _THREAD.ready = not error


def wait_for_card(gpu_id: int) -> None:
    """``torch.cuda.synchronize``, once no model is being recorded: the driver refuses
    it then, for all threads. Not for a thread that keeps the other models from running:
    nothing is recorded meanwhile."""
    import torch

    with _RECORDING:
        torch.cuda.synchronize(gpu_id)


def own_stream(gpu_id: int) -> Any:
    """A stream that nothing else uses.

    ``torch.cuda.Stream()`` only has 32 of them and then gives the same ones again: the
    work of another thread would be recorded with the model, and replayed at each call
    with memory that is gone.
    """
    import torch

    ignore_recordings()
    with _STREAMS:
        waiting = _free_streams.setdefault(gpu_id, [])
        handle = waiting.pop() if waiting else None
    if handle is None:
        created = ctypes.c_void_p()
        with torch.cuda.device(gpu_id):
            torch.cuda.current_stream().synchronize()  # opens the card if needed
            # Without this flag, the stream and the default one wait for each other at
            # each launch.
            error = _driver().cuStreamCreate(ctypes.byref(created), _NON_BLOCKING)
        if error or not created.value:
            raise RuntimeError(f"No new stream on the card (CUDA error {error}).")
        handle = created.value
    stream = torch.cuda.ExternalStream(handle, device=gpu_id)
    # For the next model once this one is unloaded.
    weakref.finalize(stream, _free_streams[gpu_id].append, handle).atexit = False
    return stream


def _copies() -> tuple[Any, Any]:
    """Copies on a stream: from the card to itself, and from a numpy array to it."""
    driver = _driver()
    on_card, to_card = driver.cuMemcpyDtoDAsync_v2, driver.cuMemcpyHtoDAsync_v2
    for copy, source in ((on_card, ctypes.c_uint64), (to_card, ctypes.c_void_p)):
        copy.argtypes = [ctypes.c_uint64, source, ctypes.c_size_t, ctypes.c_void_p]
    return on_card, to_card


class _Recorded:
    """The operations of a session for one set of sizes, with their addresses."""

    def __init__(self, memory: dict[str, Any], run: Callable[[Any], None]) -> None:
        self.memory = memory
        self.run = run
        # Tracks (source_data_ptr, weakref_to_source_tensor) for inputs marked
        # immutable by callers (e.g. static Ref-LDM external K/V buffers across
        # DDIM/DPM steps) so unchanged multi-megabyte D2D copies are skipped.
        self.last_immutable: dict[str, tuple[int, weakref.ref[Any]]] = {}

    def check(self, name: str, element_type: Any, count: int) -> None:
        """The copies move as many bytes as here, whatever the caller gives."""
        import numpy as np

        expected = self.memory[name]
        kind = str(expected.dtype).removeprefix("torch.")
        given = kind if element_type is None else np.dtype(element_type).name
        if given != kind or count != expected.numel():
            raise ValueError(
                f"{name}: {expected.numel()} values in {kind} were expected, not "
                f"{count} in {given}."
            )


class _Binding:
    """What the callers use of ``onnxruntime.IOBinding``; keeps the addresses only.

    ``choose`` gives the recorded operations for the sizes of the inputs, when they are
    only known at the call: the inputs must then be bound before the outputs.
    """

    def __init__(
        self,
        recorded: _Recorded | None,
        choose: Callable[[Mapping[str, tuple[int, ...]]], _Recorded] | None = None,
    ) -> None:
        self.recorded = recorded
        self._choose = choose
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._types: dict[str, Any] = {}
        self.inputs: dict[str, int] = {}
        self.immutable_inputs: dict[str, Any] = {}
        self.cpu_inputs: dict[str, Any] = {}
        self.outputs: dict[str, tuple[int, Any]] = {}

    def mark_immutable(self, name: str, tensor: Any) -> None:
        """Declare that ``name``'s bound GPU tensor is read-only for reuse across calls."""
        self.immutable_inputs[name] = tensor

    def bind_input(
        self,
        name: str,
        device_type: str,
        device_id: int,
        element_type: Any,
        shape: Any,
        buffer_ptr: int,
    ) -> None:
        self._shapes[name] = tuple(shape)
        self._types[name] = element_type
        if self.recorded is not None:
            self.recorded.check(name, element_type, math.prod(shape))
        expected = (
            list(shape)
            if self.recorded is None
            else list(self.recorded.memory[name].shape)
        )
        single = all(size == 1 for size in [*shape, *expected])  # [] and [1]
        if device_type != "cuda" or not (single or list(shape) == expected):
            raise ValueError(
                f"{name}: {expected} on the card was expected, not {list(shape)} "
                f"({device_type})."
            )
        self.inputs[name] = buffer_ptr

    def bind_cpu_input(self, name: str, value: Any) -> None:
        import numpy as np

        if self.recorded is None:
            raise ValueError(f"{name}: a picture on the card was expected.")
        expected = self.recorded.memory[name]
        value = np.ascontiguousarray(
            value, dtype=str(expected.dtype).removeprefix("torch.")
        )
        if value.size != expected.numel():
            raise ValueError(
                f"{name}: {list(expected.shape)} was expected, not {list(value.shape)}."
            )
        self.cpu_inputs[name] = value

    def bind_output(
        self,
        name: str,
        device_type: str = "cuda",
        device_id: int = 0,
        element_type: Any = None,
        shape: Any = None,
        buffer_ptr: int | None = None,
    ) -> None:
        if self.recorded is None and self._choose is not None:
            self.recorded = self._choose(self._shapes)
            for given, sizes in self._shapes.items():
                self.recorded.check(given, self._types[given], math.prod(sizes))
        if buffer_ptr is not None and self.recorded is not None and shape is not None:
            self.recorded.check(name, element_type, math.prod(shape))
        own = None
        if buffer_ptr is None:
            import torch

            assert self.recorded is not None
            own = torch.empty_like(self.recorded.memory[name])
            buffer_ptr = own.data_ptr()
        self.outputs[name] = (buffer_ptr, own)

    def clear_binding_inputs(self) -> None:
        self.inputs.clear()
        self.immutable_inputs.clear()
        self.cpu_inputs.clear()
        self._shapes.clear()
        self._types.clear()
        if self._choose is not None:
            self.recorded = None

    def clear_binding_outputs(self) -> None:
        self.outputs.clear()

    def synchronize_inputs(self) -> None:
        """The copies wait on the stream of the session."""

    def synchronize_outputs(self) -> None:
        """The caller waits for the stream of the session."""

    def copy_outputs_to_cpu(self) -> list[Any]:
        from app.processors.utils import platform_support

        if any(own is None for _, own in self.outputs.values()):
            raise RuntimeError("The caller already holds the memory of this output.")
        return [
            platform_support.copy_to_cpu(own).numpy()
            for _, own in self.outputs.values()
        ]


def _record(
    session: Any,
    gpu_id: int,
    shapes: Mapping[str, tuple[int, ...]],
    alone: Callable[[], AbstractContextManager[Any]],
    runs: int = _RECORDING_RUNS,
    open_plain: Callable[[], Any] | None = None,
    outputs: Mapping[str, tuple[int, ...]] | None = None,
) -> _Recorded:
    """Gives ``session`` its own addresses for inputs of these sizes, and records it.

    A session opened without CUDA graphs works in the same way with no ``runs``.
    When the file does not tell the sizes of the outputs, ``open_plain`` opens such a
    session to measure them: the classic provider records at the very first run, so
    that one must already use the final addresses. ``outputs`` gives the known ones.
    """
    import numpy as np
    import onnxruntime
    import torch

    device = f"cuda:{gpu_id}"
    memory = {
        value.name: torch.zeros(
            tuple(shapes[value.name]),
            dtype=getattr(torch, _TYPES[value.type]),
            device=device,
        )
        for value in session.get_inputs()
    }

    def binding(target_session: Any, outputs: Mapping[str, tuple[int, ...]]) -> Any:
        fixed = onnxruntime.IOBinding(target_session)
        for value in session.get_inputs():
            kind = np.dtype(_TYPES[value.type]).type
            source = memory[value.name]
            fixed.bind_input(
                value.name, "cuda", gpu_id, kind, list(source.shape), source.data_ptr()
            )
        for value in session.get_outputs():
            if value.name not in outputs:
                fixed.bind_output(value.name, "cuda", gpu_id)
                continue
            memory[value.name] = target = torch.zeros(
                tuple(outputs[value.name]),
                dtype=getattr(torch, _TYPES[value.type]),
                device=device,
            )
            kind = np.dtype(_TYPES[value.type]).type
            fixed.bind_output(
                value.name, "cuda", gpu_id, kind, list(target.shape), target.data_ptr()
            )
        return fixed

    # Not the Python session itself: a loop of references would keep its VRAM after
    # an unload.
    run_session = session._sess.run_with_iobinding
    pairs = {
        (size, given)
        for value in session.get_inputs()
        for size, given in zip(value.shape, shapes[value.name])
    }
    named = {size: given for size, given in pairs if isinstance(size, str)}
    outputs = outputs or {
        value.name: tuple(named.get(size, size) for size in value.shape)
        for value in session.get_outputs()
    }
    with _RECORDING, alone():
        if not all(map(_is_known, outputs.values())):
            if runs and open_plain is None:
                raise RuntimeError("The sizes of the outputs are not known.")
            measured = open_plain() if runs and open_plain else session
            torch.cuda.synchronize(gpu_id)
            probe = binding(measured, {})
            measured._sess.run_with_iobinding(probe._iobinding, None)
            torch.cuda.synchronize(gpu_id)
            outputs = {
                name: tuple(value.shape())
                for name, value in zip(outputs, probe.get_outputs())
            }
            del probe, measured
        fixed = binding(session, outputs)
        torch.cuda.synchronize(gpu_id)
        for _ in range(runs):
            run_session(fixed._iobinding, None)
        torch.cuda.synchronize(gpu_id)
    return _Recorded(
        memory, lambda options: run_session(fixed._iobinding, options)
    )


def output_sizes(
    session: Any,
    gpu_id: int,
    alone: Callable[[], AbstractContextManager[Any]] = nullcontext,
    sizes: Mapping[str, int] | None = None,
) -> dict[str, tuple[int, ...]]:
    """Measures the outputs of a model, opened without CUDA graphs."""
    sizes = sizes or {}
    shapes = {
        value.name: tuple(sizes.get(size, size) for size in value.shape)
        for value in session.get_inputs()
    }
    recorded = _record(session, gpu_id, shapes, alone, runs=0)
    return {
        value.name: tuple(recorded.memory[value.name].shape)
        for value in session.get_outputs()
    }


def _not_loaded(options: Any) -> None:
    raise RuntimeError("This model could not be loaded again.")


def _free(session: Any) -> None:
    """Empties ``session``. The description of its inputs and outputs also keeps the
    model in VRAM: a copy takes its place."""
    for name in ("_inputs_meta", "_outputs_meta", "_overridable_initializers"):
        values = getattr(session, name, None) or []
        copies = [
            SimpleNamespace(name=v.name, shape=list(v.shape), type=v.type)
            for v in values
        ]
        setattr(session, name, copies)
    about = getattr(session, "_model_meta", None)
    names = ("producer_name", "graph_name", "graph_description", "domain")
    names += ("description", "version", "custom_metadata_map")
    copy = SimpleNamespace(**{name: getattr(about, name, None) for name in names})
    session._model_meta = copy
    for name in ("_input_meminfos", "_output_meminfos", "_input_epdevices", "_sess"):
        setattr(session, name, None)
    gc.collect()


def _is_known(shape: Any) -> bool:
    return all(isinstance(size, int) and size > 0 for size in shape)


def group_launches(
    session: Any,
    gpu_id: int,
    stream_handle: int,
    alone: Callable[[], AbstractContextManager[Any]] = nullcontext,
    sizes: Mapping[str, int] | None = None,
    open_plain: Callable[[], Any] | None = None,
    outputs: Mapping[str, tuple[int, ...]] | None = None,
) -> Any:
    """Gives ``session`` its own addresses, and records its operations.

    ``session`` must have been opened on that stream with CUDA graphs enabled.
    ``alone`` keeps the other models from running: while the driver records, their
    calls can fail ("operation not permitted when stream is capturing").
    ``sizes`` gives a number to the sizes that only have a name in the file.
    ``outputs`` gives the sizes of the outputs, when they were measured before.
    ``open_plain`` opens the same model without CUDA graphs, to measure its outputs. It
    also allows sizes that are only known at the first call: the model is recorded then.
    If others come later, the session without graphs replaces it for all sizes, because
    two recordings of a big model would take twice the VRAM. It then works as usual,
    with the addresses of the callers.
    """
    import onnxruntime
    import torch

    on_card, to_card = _copies()
    sizes = sizes or {}
    shapes = {
        value.name: tuple(sizes.get(size, size) for size in value.shape)
        for value in session.get_inputs()
    }
    unknown = [name for name, shape in shapes.items() if not _is_known(shape)]
    first = None
    known: dict[tuple[tuple[int, ...], ...], _Recorded] = {}
    if not unknown:
        first = known[tuple(shapes.values())] = _record(
            session, gpu_id, shapes, alone, open_plain=open_plain, outputs=outputs
        )
    elif open_plain is None:
        raise RuntimeError(f"The sizes of {', '.join(unknown)} are not known.")
    opening = threading.Lock()
    owner = weakref.ref(session)  # not the session itself: it would never be freed
    replaced = False

    def choose(given: Mapping[str, tuple[int, ...]]) -> _Recorded:
        nonlocal replaced
        key = tuple(given[name] for name in shapes)
        with opening:
            used = known.get(key)
            # Not one that is left from a replacement that failed: it is tried again.
            if used is not None and used.run is not _not_loaded:
                return used
            assert open_plain is not None
            if not known and not replaced and owner()._sess is not None:
                try:
                    known[key] = _record(
                        owner(), gpu_id, given, alone, open_plain=open_plain
                    )
                    return known[key]
                except Exception as error:
                    print(f"[WARN] No CUDA graph for this model: {error}")
            if not replaced:
                # Nobody runs the recorded one while it is replaced, and what is
                # already bound to it goes on with the other one.
                with _RECORDING, alone():
                    torch.cuda.synchronize(gpu_id)
                    for used in known.values():
                        used.run = _not_loaded
                    _free(owner())
                    vars(owner()).update(vars(open_plain()))
                    for sizes_of, used in known.items():
                        same = dict(zip(shapes, sizes_of))
                        plain = _record(owner(), gpu_id, same, nullcontext, runs=0)
                        used.memory, used.run = plain.memory, plain.run
                        used.last_immutable.clear()
                known.clear()
                owner().io_binding = lambda: onnxruntime.IOBinding(owner())
                replaced = True
            return _record(owner(), gpu_id, given, alone, runs=0)

    def move(target: int, source: int, size: int, copy: Any = on_card) -> None:
        error = copy(target, source, size, stream_handle)
        if error:
            raise RuntimeError(f"Copy on the card failed (CUDA error {error}).")

    def run_grouped(binding: Any, run_options: Any = None) -> None:
        if not isinstance(binding, _Binding):
            owner()._sess.run_with_iobinding(binding._iobinding, run_options)
            return
        used = binding.recorded
        if used is None:
            raise RuntimeError("The inputs must be bound before the outputs.")
        memory = used.memory
        last_immutable = used.last_immutable
        for name, address in binding.inputs.items():
            imm_tensor = binding.immutable_inputs.get(name)
            if imm_tensor is not None:
                prev = last_immutable.get(name)
                if prev is not None and prev[0] == address and prev[1]() is imm_tensor:
                    continue
                move(memory[name].data_ptr(), address, memory[name].nbytes)
                try:
                    last_immutable[name] = (address, weakref.ref(imm_tensor))
                except TypeError:
                    last_immutable.pop(name, None)
            else:
                last_immutable.pop(name, None)
                move(memory[name].data_ptr(), address, memory[name].nbytes)
        for name, value in binding.cpu_inputs.items():
            last_immutable.pop(name, None)
            # A few numbers: the driver has read them when this returns.
            move(memory[name].data_ptr(), value.ctypes.data, value.nbytes, to_card)
        used.run(run_options)
        for name, (address, _) in binding.outputs.items():
            move(address, memory[name].data_ptr(), memory[name].nbytes)

    if first is not None:
        session.io_binding = lambda: _Binding(first)
    else:
        session.io_binding = lambda: _Binding(None, choose)
    session.run_with_iobinding = run_grouped
    return session
