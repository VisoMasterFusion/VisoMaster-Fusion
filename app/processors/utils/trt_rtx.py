"""TensorRT for RTX execution provider, an optional ONNX Runtime plugin.

Unlike the classic TensorRT provider it is not compiled into onnxruntime: the
``onnxruntime-ep-nv-tensorrt-rtx`` package ships a DLL that must be registered
once per process, after which its devices are attached to the session options.

Engines are generic and compiled for the GPU just in time, so the first load
takes seconds instead of minutes. The compiled kernels are kept in
``CACHE_ROOT``, one folder per model, which makes later loads faster.
"""

import contextlib
import importlib.util
import os
import re
import threading
import weakref
from contextlib import AbstractContextManager, nullcontext
from functools import lru_cache
from typing import Any, Callable, Mapping

from app.processors.utils import grouped_launch
from app.processors.utils.grouped_launch import own_stream as own_stream
from app.processors.utils.trt_rtx_repairs import (
    REPAIRS,
    is_clean_performrecast_v2,
    mostly_fp16,
    to_fp32,
)

EP_NAME = "NvTensorRTRTXExecutionProvider"
PROVIDER_NAME = "TensorRT-RTX"
CACHE_ROOT = "tensorrt-rtx-cache"

# Models whose operations are sent to the card in one go: all their sizes are fixed,
# and their output is the same as without it. The upscalers gain nothing.
GROUPED_MODELS = frozenset(
    {
        "Inswapper128",
        "CSCS",
        "CSCSArcFace",
        "CSCSIDArcFace",
        "SimSwapArcFace",
        "GFPGANv1.4",
        "GFPGAN1024",
        "GPENBFR256",
        "GPENBFR512",
        "GPENBFR1024",
        "GPENBFR2048",
        "CodeFormer",
        "RestoreFormerPlusPlus",
        "VQFRv2",
        "OSDFaceVAEEncoder",
        "RefLDMVAEEncoder",
        "RefLDMVAEDecoder",
        "RefLDM_UNET_EXTERNAL_KV",
        "FaceLandmark68",
        "FaceLandmark106",
        "FaceLandmark203",
        "FaceLandmarkORFormer98",
        "FaceLandmarkTUFA98",
        "FaceLandmarkTUFA314",
        "FaceLandmarkGLRSmall",
        "FaceLandmarkGLRLarge",
        "YoloFace8n",
        "YoloFace12nVR180",
        "LivePortraitMotionExtractor",
        "PerformRecastAppearanceFeatureExtractor",
        "PerformRecastMotionExtractor",
        "PerformRecastSpadeGenerator",
        "PerformRecastWarpingModule",
        "XSeg",
        "Occluder",
        "MODNet",
        "DeoldifyArt",
        "DeoldifyStable",
    }
)

SERIALIZE_LIMIT = 1_900_000_000  # bytes of weights; protobuf stops at 2 GB

# Raise the number of a kind when the code that makes it changes its result: the copies
# on users' disks are then made again. Version 1 has no mark in the file name.
COPY_VERSIONS = {
    "coreml": 1,  # see coreml.py
    "fp16": 1,
    "fp16_repaired": 6,
    "fp32": 1,
    "fp32_repaired": 2,
}

# Sizes that are variable in the file but constant in VisoMaster (512 px faces).
# TensorRT RTX refuses these graphs, or crashes, while they are left variable.
FIXED_SIZES: dict[str, dict[str, int]] = {
    "XSeg": {"unk__358": 1},
    "DeoldifyArt": {"height": 384, "width": 384},
    "DeoldifyStable": {"height": 384, "width": 384},
    "RealEsrganx2Plus": {"batch_size": 1, "height": 512, "width": 512},
    "RealEsrganx4Plus": {"batch_size": 1, "height": 512, "width": 512},
    "RealEsrx4v3": {"batch_size": 1, "height": 512, "width": 512},
    "BSRGANx2": {"batch_size": 1, "height": 512, "width": 512},
    "BSRGANx4": {"batch_size": 1, "height": 512, "width": 512},
    "UltraSharpx4": {"batch_size": 1, "height": 512, "width": 512},
    "UltraMixx4": {"batch_size": 1, "height": 512, "width": 512},
    "FaceParser": {"batch_size": 1},
    "FaceLandmark98": {"N": 1},
    "FaceLandmark478": {"N": 1},
    "FaceLandmark106": {"None": 1},
    "Inswapper128ArcFace": {"None": 1},
    "OSDFaceVAEEncoder": {"batch": 1},
    "OSDFaceVAEDecoder": {"batch": 1},
    "MODNet": {"batch_size": 1, "height": 512, "width": 512},
    "combo_relu3_3_relu3_1": {"batch_size": 1},
    "PerformRecastAppearanceFeatureExtractor": {"batch": 1},
    "PerformRecastMotionExtractor": {"batch": 1},
    "PerformRecastSpadeGenerator": {"batch": 1},
    "PerformRecastWarpingModule": {"batch": 1},
    "RefLDMVAEEncoder": {"batch_size": 1, "height": 512, "width": 512},
    "RefLDMVAEDecoder": {"batch_size": 1, "latent_height": 64, "latent_width": 64},
    "RefLDM_UNET_EXTERNAL_KV": {"latent_height": 64, "latent_width": 64},
}

_register_lock = threading.Lock()
_registered = False


def is_installed() -> bool:
    """True when the plugin package is present and onnxruntime can load plugins.

    Does not load the DLLs of the plugin.
    """
    try:
        if importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx") is None:
            return False
        import onnxruntime
    except (ImportError, ValueError):
        return False
    return hasattr(onnxruntime, "register_execution_provider_library")


def _register() -> None:
    global _registered
    with _register_lock:
        if _registered:
            return
        import onnxruntime
        import onnxruntime_ep_nv_tensorrt_rtx as plugin

        onnxruntime.register_execution_provider_library(
            EP_NAME, plugin.get_library_path()
        )
        _registered = True


def _cuda_luid(gpu_id: int) -> str | None:
    """Windows identifier of a CUDA GPU, written as onnxruntime does."""
    if os.name != "nt":
        return None
    import ctypes

    device, mask = ctypes.c_int(), ctypes.c_uint()
    luid = ctypes.create_string_buffer(8)
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
        if (
            driver.cuInit(0)
            or driver.cuDeviceGet(ctypes.byref(device), gpu_id)
            or driver.cuDeviceGetLuid(luid, ctypes.byref(mask), device)
        ):
            return None
    except (OSError, AttributeError):
        return None
    return str(int.from_bytes(luid.raw, "little"))


def _cuda_gpus() -> list[dict[str, str | None]]:
    """What identifies each CUDA GPU in the metadata of the onnxruntime devices."""
    import torch

    gpus = []
    for gpu_id in range(torch.cuda.device_count()):
        gpu = torch.cuda.get_device_properties(gpu_id)
        address = (gpu.pci_domain_id, gpu.pci_bus_id, gpu.pci_device_id)
        gpus.append(
            {
                "LUID": _cuda_luid(gpu_id),  # Windows
                "pci_bus_id": "{:04x}:{:02x}:{:02x}.0".format(*address),  # Linux
            }
        )
    return gpus


def _match_device(
    devices: list[Any], gpus: list[dict[str, str | None]], gpu_id: int
) -> Any:
    """The one of ``devices`` that is the CUDA GPU ``gpu_id``.

    The plugin leaves out the GPUs it does not support, so positions in the two lists
    do not correspond. On the wrong GPU the session would use the memory of another
    one: raises unless the match is certain.
    """
    if 0 <= gpu_id < len(gpus):
        if len(devices) == len(gpus) == 1:
            return devices[0]
        for key, value in gpus[gpu_id].items():
            found = [d for d in devices if d.device.metadata.get(key) == value]
            twins = [gpu for gpu in gpus if gpu[key] == value]
            if value is not None and len(found) == len(twins) == 1:
                return found[0]
    raise RuntimeError(
        f"TensorRT RTX does not support GPU {gpu_id}, or cannot tell which one it is."
    )


def _gpu_device(gpu_id: int) -> Any:
    import onnxruntime

    devices = [d for d in onnxruntime.get_ep_devices() if d.ep_name == EP_NAME]
    return _match_device(devices, _cuda_gpus(), gpu_id)


@lru_cache(maxsize=None)
def can_use(gpu_id: int) -> bool:
    """True when the plugin really loads on this computer and finds the GPU.

    Loads the DLLs of the plugin, once: about 0.3 s.
    """
    try:
        _register()
        _gpu_device(gpu_id)
    except Exception as error:
        print(f"[WARN] TensorRT RTX cannot be used on GPU {gpu_id}: {error}")
        return False
    return True


def cache_dir_for(model_name: str) -> str:
    folder = re.sub(r'[<>:"/\\|?*]', "_", model_name)
    return os.path.abspath(os.path.join(CACHE_ROOT, folder))


def has_cache(model_name: str) -> bool:
    """Return True once ``model_name`` has been built for TensorRT RTX."""
    return not needs_build(model_name)


def needs_build(model_name: str) -> bool:
    """True until TensorRT RTX has written its own cache file for ``model_name``.

    An FP16 copy of the model alone does not count: an interrupted build leaves one.
    """
    try:
        names = os.listdir(cache_dir_for(model_name))
    except OSError:
        return True
    return not any(name.startswith(EP_NAME) for name in names)


def delete_caches() -> tuple[int, int]:
    """Deletes the caches of all models. Returns the numbers of files deleted and left."""
    deleted = left = 0
    root = os.path.abspath(CACHE_ROOT)
    for model in os.listdir(root) if os.path.isdir(root) else ():
        folder = os.path.join(root, model)
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if not (name.startswith(EP_NAME) or name.endswith((".onnx", ".tmp"))):
                continue  # not made here
            try:
                os.remove(os.path.join(folder, name))
                deleted += 1
            except OSError:  # open in a session, or in another VisoMaster
                left += 1
        with contextlib.suppress(OSError):  # not empty
            os.rmdir(folder)
    return deleted, left


def _copy_path(onnx_path: str, cache_dir: str, kind: str) -> str:
    """Where the copy goes: the name changes with the model file and the version."""
    source = os.stat(onnx_path)
    version = COPY_VERSIONS[kind]
    mark = f"_v{version}" if version > 1 else ""
    return os.path.join(
        cache_dir, f"{kind}{mark}_{source.st_size}_{int(source.st_mtime)}.onnx"
    )


def _remove_copies(cache_dir: str, kind: str, keep: str | None = None) -> None:
    """Deletes the copies of this kind that no load will use any more."""
    made_here = re.compile(rf"{kind}(_v\d+)?_\d+_\d+\.onnx")
    for name in os.listdir(cache_dir):
        path = os.path.join(cache_dir, name)
        if made_here.fullmatch(name) and path != keep:
            with contextlib.suppress(OSError):  # still open: next time
                os.remove(path)


def _prepared_copy(
    onnx_path: str, cache_dir: str, kind: str, prepare: Callable[[str], Any]
) -> str:
    """Path of the file made by ``prepare`` from the model, on first use."""
    copy = _copy_path(onnx_path, cache_dir, kind)
    if not os.path.isfile(copy):
        import onnx

        partial = f"{copy}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            onnx.save(prepare(onnx_path), partial)
            os.replace(partial, copy)
        finally:
            with contextlib.suppress(OSError):  # already renamed after a success
                os.remove(partial)
    _remove_copies(cache_dir, kind, keep=copy)
    return copy


def _half_precision(onnx_path: str) -> Any:
    """FP16 version of the model.

    The classic provider converts to FP16 while building its engine; this one runs
    the file as it is.
    """
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(onnx_path)
    # The converter reads the shapes by serializing the model, which protobuf
    # refuses above 2 GB: read them from the graph alone, without its weights.
    weights = sum(len(tensor.raw_data) for tensor in model.graph.initializer)
    too_big = weights > SERIALIZE_LIMIT
    if too_big:
        graph_only = onnx.load(onnx_path, load_external_data=False)
        shapes = onnx.shape_inference.infer_shapes(graph_only).graph.value_info
        del model.graph.value_info[:]
        model.graph.value_info.extend(shapes)
    return convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=too_big,
        op_block_list=["Resize", "GridSample", "Range", "CumSum"],
    )


def _file_in_precision(
    model_name: str, onnx_path: str, cache_dir: str, precision: str, gpu_id: int = 0
) -> str:
    """Path of a file that computes in ``precision``: this provider follows the file."""
    import onnx

    repair = REPAIRS.get((model_name, precision))
    if repair is not None:
        if (
            model_name == "PerformRecastMotionExtractor"
            and precision == "fp32"
            and is_clean_performrecast_v2(
                onnx.load(onnx_path, load_external_data=False)
            )
        ):
            _remove_copies(cache_dir, f"{precision}_repaired")
            return onnx_path
        return _prepared_copy(
            onnx_path,
            cache_dir,
            f"{precision}_repaired",
            lambda path: repair(path, gpu_id),
        )
    if precision == "fp16":
        # A converted copy is about half the size of the model: nothing to check then.
        copy = _copy_path(onnx_path, cache_dir, "fp16")
        converted = os.path.isfile(copy) and os.path.getsize(
            copy
        ) < 0.9 * os.path.getsize(onnx_path)
        if not converted and mostly_fp16(
            onnx.load(onnx_path, load_external_data=False)
        ):
            # Already in FP16: used directly. Converting it again can also give two
            # nodes the same name. Earlier versions made a useless copy.
            _remove_copies(cache_dir, "fp16")
            return onnx_path
        return _prepared_copy(onnx_path, cache_dir, "fp16", _half_precision)
    if mostly_fp16(onnx.load(onnx_path, load_external_data=False)):
        return _prepared_copy(
            onnx_path, cache_dir, "fp32", lambda path: to_fp32(onnx.load(path))
        )
    return onnx_path


def file_for_cuda(
    model_name: str, onnx_path: str, gpu_id: int = 0, official_hash: str = ""
) -> str:
    """The rewritten GPEN also runs three to four times faster on plain CUDA.

    It computes in FP16, which is very slow before the RTX 20 and GTX 16 cards: these
    keep the original file.
    """
    if not model_name.startswith("GPENBFR"):
        return onnx_path
    try:
        import torch

        if torch.cuda.get_device_capability(gpu_id)[0] < 7:
            return onnx_path
        warn_if_not_official(model_name, "fp16", onnx_path, official_hash)
        cache_dir = cache_dir_for(model_name)
        os.makedirs(cache_dir, exist_ok=True)
        return _file_in_precision(model_name, onnx_path, cache_dir, "fp16", gpu_id)
    except Exception as error:  # a full disk, for example
        print(f"[WARN] {model_name} keeps its original file: {error}")
        return onnx_path


_official_files: dict[tuple[str, int, int], bool] = {}


def warn_if_not_official(
    model_name: str, precision: str, onnx_path: str, official_hash: str
) -> bool:
    """Says so when a file that gets rewritten here is not the one it was written for.

    The rewrites look for parts of the network by their names. A modified or
    externally simplified model changes them: the model can then lose its speed,
    or part of its precision.
    """
    if (model_name, precision) not in REPAIRS or not official_hash:
        return False
    from app.helpers.integrity_checker import check_file_integrity

    file = os.stat(onnx_path)
    key = (os.path.abspath(onnx_path), file.st_size, file.st_mtime_ns)
    if key not in _official_files:
        _official_files[key] = check_file_integrity(onnx_path, official_hash)
    if _official_files[key]:
        return False
    print(
        f"[WARN] {model_name}: this is not the original model file. It can be "
        "slower or less exact. Run 'Check / Update Models' in the launcher (or "
        "'python download_models.py') to restore the official file."
    )
    return True


_OUTPUT_TYPES = {
    "tensor(float)": ("float32", "float32"),
    "tensor(float16)": ("float16", "float16"),
    "tensor(int64)": ("int64", "int64"),
    "tensor(int32)": ("int32", "int32"),
}


def _own_output_memory(session: Any, gpu_id: int) -> Any:
    """Makes the bindings of ``session`` give every output its own Torch memory.

    When the caller binds an output without a buffer, the plugin takes it from an
    allocator shared by all its sessions. A session on another CUDA stream can still
    be writing to that memory, so a landmark or an embedding is wrong once in a few
    hundred calls when several threads work. Torch memory belongs to one caller.
    """
    import numpy as np
    import onnxruntime
    import torch

    from app.processors.utils import platform_support

    fixed = {
        output.name: (tuple(output.shape), *_OUTPUT_TYPES[output.type])
        for output in session.get_outputs()
        if output.type in _OUTPUT_TYPES
        and all(isinstance(size, int) and size > 0 for size in output.shape)
    }

    class Binding(onnxruntime.IOBinding):
        def __init__(self, bound_session: Any) -> None:
            super().__init__(bound_session)
            self._buffers: dict[str, Any] = {}

        def bind_output(
            self,
            name: str,
            device_type: str = "cpu",
            device_id: int = 0,
            element_type: Any = None,
            shape: Any = None,
            buffer_ptr: Any = None,
        ) -> None:
            if buffer_ptr is None and device_type == "cuda" and name in fixed:
                shape, torch_type, numpy_type = fixed[name]
                buffer = torch.empty(
                    shape, dtype=getattr(torch, torch_type), device=f"cuda:{gpu_id}"
                )
                self._buffers[name] = buffer
                element_type = getattr(np, numpy_type)
                buffer_ptr = buffer.data_ptr()
            else:
                self._buffers[name] = None
            super().bind_output(
                name, device_type, device_id, element_type, shape, buffer_ptr
            )

        def clear_binding_outputs(self) -> None:
            super().clear_binding_outputs()
            self._buffers.clear()

        def copy_outputs_to_cpu(self) -> list[Any]:
            buffers = list(self._buffers.values())
            if not buffers or any(buffer is None for buffer in buffers):
                return super().copy_outputs_to_cpu()
            return [platform_support.copy_to_cpu(buffer).numpy() for buffer in buffers]

    # A plain reference would keep the session, and its VRAM, alive after an unload.
    reference = weakref.ref(session)
    session.io_binding = lambda: Binding(reference())
    return session


def _rtx_profile_options(
    onnx_path: str | bytes,
    profile_options: Mapping[str, str] | None,
) -> dict[str, str]:
    """Translate ``trt_profile_*`` / ``nv_profile_*`` maps for TensorRT-RTX.

    Filters shape entries to inputs that actually carry at least one dynamic
    dimension in ``onnx_path`` so static inputs (e.g. ``x_noisy_plus_lq_latent``
    in ReF-LDM v0.0.3) never trigger TRT-RTX profile constraint mismatches.
    """
    if not profile_options:
        return {}
    key_map = {
        "trt_profile_min_shapes": "nv_profile_min_shapes",
        "trt_profile_opt_shapes": "nv_profile_opt_shapes",
        "trt_profile_max_shapes": "nv_profile_max_shapes",
        "nv_profile_min_shapes": "nv_profile_min_shapes",
        "nv_profile_opt_shapes": "nv_profile_opt_shapes",
        "nv_profile_max_shapes": "nv_profile_max_shapes",
    }
    dynamic_inputs: set[str] | None = None
    if isinstance(onnx_path, str) and os.path.isfile(onnx_path):
        try:
            import onnx

            graph = onnx.load(onnx_path, load_external_data=False).graph
            dynamic_inputs = {
                inp.name
                for inp in graph.input
                if any(
                    not d.HasField("dim_value") or d.dim_value <= 0
                    for d in inp.type.tensor_type.shape.dim
                )
            }
        except Exception:
            dynamic_inputs = None

    translated: dict[str, str] = {}
    for src_key, spec_str in profile_options.items():
        dst_key = key_map.get(src_key)
        if not dst_key or not spec_str:
            continue
        if dynamic_inputs is None:
            translated[dst_key] = spec_str
            continue
        kept = [
            entry
            for entry in spec_str.split(",")
            if ":" in entry and entry.split(":", 1)[0].strip() in dynamic_inputs
        ]
        if kept:
            translated[dst_key] = ",".join(kept)
    return translated


def create_session(
    model_name: str,
    onnx_path: str | bytes,
    gpu_id: int,
    configure: Callable[[Any], None],
    cuda_options: Mapping[str, Any],
    stream_handle: str | None = None,
    precision: str = "fp32",
    on_stage: Callable[[str], None] = lambda stage: None,
    alone: Callable[[], AbstractContextManager[Any]] = nullcontext,
    profile_options: Mapping[str, str] | None = None,
) -> Any:
    """Opens a session on TensorRT RTX, with CUDA for the nodes it cannot run.

    ``onnx_path`` can also be the content of a model, which is then used as it is.
    ``configure`` applies the caller's own settings to the new session options.
    ``precision`` is the one the model computes in: fp16 or fp32.
    ``on_stage`` receives a short text at each step, for a progress window.
    ``alone`` keeps the other models from running while this one is recorded.
    ``profile_options`` supplies optional dynamic-shape min/opt/max profiles.
    Raises when the plugin or the model cannot be used; callers fall back to CUDA.
    """
    import onnxruntime

    _register()
    device = _gpu_device(gpu_id)
    cache_dir = cache_dir_for(model_name)
    os.makedirs(cache_dir, exist_ok=True)

    grouped = model_name in GROUPED_MODELS and stream_handle is not None
    options = {
        "nv_runtime_cache_path": cache_dir,
        # On by default in the plugin, which then records at every call, from any
        # thread: with several workers, calls fail or give wrong results. See
        # grouped_launch for the way to record once.
        "enable_cuda_graph": "1" if grouped else "0",
        # By default the working memory goes back to a pool shared by all sessions
        # as soon as a run is queued, before it has finished on the caller's stream.
        "nv_persistent_context_memory": "1",
    }
    cuda = {key: str(value) for key, value in cuda_options.items()}
    if stream_handle is not None:
        options["user_compute_stream"] = stream_handle
        cuda["user_compute_stream"] = stream_handle

    on_stage(f"Preparing the {precision.upper()} model...")
    if isinstance(onnx_path, str):
        onnx_path = _file_in_precision(
            model_name, onnx_path, cache_dir, precision, gpu_id
        )
    options.update(_rtx_profile_options(onnx_path, profile_options))
    on_stage("Building the TensorRT RTX engine...")

    def open_session(with_graph: bool | None = None) -> Any:
        ep_options = dict(options)
        if with_graph is not None:
            ep_options["enable_cuda_graph"] = "1" if with_graph else "0"
        session_options = onnxruntime.SessionOptions()
        configure(session_options)
        for size_name, size in FIXED_SIZES.get(model_name, {}).items():
            session_options.add_free_dimension_override_by_name(size_name, size)
        session_options.add_provider_for_devices([device], ep_options)
        session_options.add_provider("CUDAExecutionProvider", cuda)
        session = onnxruntime.InferenceSession(onnx_path, sess_options=session_options)
        if EP_NAME not in session.get_providers():
            raise RuntimeError(f"TensorRT RTX did not take any part of {model_name}.")
        return session

    if grouped and stream_handle is not None:
        try:
            return grouped_launch.group_launches(
                open_session(with_graph=True),
                gpu_id,
                int(stream_handle),
                alone,
                open_plain=lambda: open_session(with_graph=False),
            )
        except Exception as error:
            print(f"[WARN] {model_name} runs without a CUDA graph: {error}")
        options["enable_cuda_graph"] = "0"
    return _own_output_memory(open_session(with_graph=False), gpu_id)
