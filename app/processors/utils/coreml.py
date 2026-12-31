"""CoreML on Apple Silicon: the models that need more than ``coreml_graph``.

``coreml_graph`` prepares most models. A few are still cut into pieces after it, or do
not run at all: weights that depend on the face (GPEN), 3D convolutions and 3D sampling
(warping), weights kept in another file (OSDFace), Deoldify. They get their own copy here.

Nothing here runs on Windows, Linux or Intel Macs.
"""

import contextlib
import os
import platform
import shutil
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from app.processors.utils import platform_support

CACHE_ROOT = "coreml-cache"

# Free dimensions of the files rewritten here, always the same in the app.
_COLOR = {"height": 384, "width": 384}
FIXED_SIZES: dict[str, dict[str, int]] = {
    "DeoldifyArt": _COLOR,
    "DeoldifyStable": _COLOR,
    "DeoldifyVideo": _COLOR,
    "OSDFaceUNet": {"batch": 1},
    "PerformRecastAppearanceFeatureExtractor": {"batch": 1},
}
WARPING_MODELS = {"LivePortraitWarpingSpade", "PerformRecastWarpingModule"}
# Models written again with operations that CoreML takes, see ``common_operations``.
# Deoldify in half precision is slower, and its colors are up to 4 % off.
COMMON_MODELS = {
    "DeoldifyArt",
    "DeoldifyStable",
    "DeoldifyVideo",
    "LivePortraitAppearanceFeatureExtractor",
    "PerformRecastAppearanceFeatureExtractor",
}
# Models that are faster on the CPU: their sizes vary, or CoreML refuses too much.
CPU_MODELS = {
    "FaceBlendShapes",
    "FaceLandmark478",
    "RefLDM_UNET_EXTERNAL_KV",
    "VQFRv2",
}
# Detectors that also run at 640 px, see DetectorInputSizeSelection.
DETECTOR_SIZES = (512, 640)

_model_locks: defaultdict[str, Any] = defaultdict(threading.Lock)
_sized: "weakref.WeakKeyDictionary[Any, dict[int, Any]]" = weakref.WeakKeyDictionary()
_sized_lock = threading.Lock()


def _rewrite(model_name: str) -> Callable[[str], Any] | None:
    """The function that makes the copy CoreML runs best, from the path of the model."""
    from app.processors.utils import coreml_rewrites
    from app.processors.utils.trt_rtx_repairs import gpen_fp16

    if model_name.startswith("GPENBFR"):
        return gpen_fp16  # made for TensorRT RTX, CoreML also takes it whole
    if model_name in WARPING_MODELS:
        return coreml_rewrites.warping_module
    if model_name == "OSDFaceUNet":
        return coreml_rewrites.quick_to_load
    if model_name in COMMON_MODELS:
        sizes = FIXED_SIZES.get(model_name, {})
        return lambda path: coreml_rewrites.common_operations(path, sizes)
    return None


def _units(model_name: str) -> str:
    """Where CoreML runs the copies made here.

    The Neural Engine only computes in half precision. On an M4 it takes GPENBFR1024 in
    65 ms, against 250 ms for the GPU, and no pixel of 8 faces moves by more than 1/255.
    """
    chosen = os.environ.get("VISOMASTER_COREML_UNITS")
    if chosen:
        return chosen
    return "CPUAndNeuralEngine" if model_name.startswith("GPENBFR") else "ALL"


def handles(model_name: str) -> bool:
    """True for a model this module opens itself, on a Mac with a Neural Engine."""
    return platform_support.has_neural_engine() and (
        model_name in CPU_MODELS or _rewrite(model_name) is not None
    )


def open_model(model_name: str, onnx_path: str, options: Any, providers: Any) -> Any:
    """Opens a model for which ``handles`` is true."""
    import onnxruntime

    from app.processors.utils import trt_rtx

    if model_name in CPU_MODELS:
        options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        return onnxruntime.InferenceSession(
            onnx_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
    providers = [
        (p[0], {**p[1], "MLComputeUnits": _units(model_name)})
        if isinstance(p, (tuple, list)) and p[0] == "CoreMLExecutionProvider"
        else p
        for p in providers
    ]
    folder = os.path.abspath(os.path.join(CACHE_ROOT, model_name))
    os.makedirs(folder, exist_ok=True)
    rewrite = _rewrite(model_name)
    assert rewrite is not None
    with _model_locks[model_name]:
        copy = trt_rtx._prepared_copy(onnx_path, folder, "coreml", rewrite)
    weights = None
    if model_name == "OSDFaceUNet":
        weights = _use_weights_of(onnx_path, copy, options)
        for name, size in FIXED_SIZES[model_name].items():
            options.add_free_dimension_override_by_name(name, size)
    session = _create_session(model_name, copy, options, providers)
    # The session may read them until it is unloaded: they go away together.
    session._vm_coreml_weights = weights
    return session


def _use_weights_of(original: str, copy: str, options: Any) -> list[Any]:
    """Gives ``options`` the weights that ``copy`` left in the data file of the original.

    CoreML does not find them by itself: ONNX Runtime then silently runs the whole model
    on one CPU core. They are read from the disk as needed, not loaded at once.
    """
    import numpy as np
    import onnx
    import onnxruntime

    files: dict[str, Any] = {}
    names, values = [], []
    for weight in onnx.load(copy, load_external_data=False).graph.initializer:
        if weight.data_location != onnx.TensorProto.EXTERNAL:
            continue
        place = {entry.key: entry.value for entry in weight.external_data}
        path = os.path.join(os.path.dirname(original), place["location"])
        if path not in files:
            files[path] = np.memmap(path, dtype=np.uint8, mode="c")
        start = int(place.get("offset", 0))
        data = files[path][start : start + int(place["length"])]
        kind = onnx.helper.tensor_dtype_to_np_dtype(weight.data_type)
        array = np.asarray(data.view(kind).reshape(tuple(weight.dims)))
        names.append(weight.name)
        values.append(onnxruntime.OrtValue.ortvalue_from_numpy(array))
    options.add_external_initializers(names, values)
    return values


def _create_session(
    model_name: str, path: str, options: Any, providers: Any, label: str = "model"
) -> Any:
    """Opens the model, and keeps what CoreML prepares from it for the next launches."""
    import onnxruntime

    def _open(chosen: Any) -> Any:
        return onnxruntime.InferenceSession(
            path, sess_options=options, providers=chosen
        )

    source = os.stat(path)
    version = f"{onnxruntime.__version__}_{platform.mac_ver()[0]}"
    mark = f"{label}_{version}_{source.st_size}_{int(source.st_mtime)}"
    parent = os.path.abspath(os.path.join(CACHE_ROOT, model_name))
    folder = os.path.join(parent, f"{mark}.ready")
    finished = os.path.join(folder, "finished")
    with _model_locks[model_name]:
        try:
            for name in os.listdir(parent) if os.path.isdir(parent) else ():
                former = os.path.join(parent, name)
                if name.startswith(f"{label}_") and name.endswith(".ready"):
                    # Another version, or a launch stopped before the end.
                    if former != folder or not os.path.isfile(finished):
                        shutil.rmtree(former, ignore_errors=True)
            os.makedirs(folder, exist_ok=True)
            session = _open([_with_cache(p, folder) for p in providers])
            if not os.path.isfile(finished):
                share_weights(folder)
                with open(finished, "w"):
                    pass
            return session
        except Exception as error:  # a full disk, for example
            print(f"[WARN] {model_name} is prepared at each launch: {error}")
            shutil.rmtree(folder, ignore_errors=True)
            return _open(providers)


def share_weights(folder: str) -> None:
    """Keeps one file for the weights that CoreML writes several times in ``folder``.

    ONNX Runtime writes them for CoreML, which copies them when it compiles the model.
    """
    import filecmp

    for source, _, names in os.walk(folder):
        if "weight.bin" not in names or not source.endswith(
            os.path.join("compiled_model.mlmodelc", "weights")
        ):
            continue
        kept = os.path.join(source, "weight.bin")
        package = os.path.dirname(os.path.dirname(source))
        for place in ("tmp", "Data/com.microsoft.OnnxRuntime/weights"):
            double = os.path.join(package, *place.split("/"), "weight.bin")
            partial = f"{double}.tmp"
            with contextlib.suppress(OSError):  # it only takes more room
                if not os.path.samefile(kept, double) and filecmp.cmp(
                    kept, double, shallow=False
                ):
                    os.link(kept, partial)
                    os.replace(partial, double)


def _with_cache(provider: Any, folder: str) -> Any:
    name, options = provider if isinstance(provider, (tuple, list)) else (provider, {})
    if name != "CoreMLExecutionProvider":
        return provider
    return name, {**options, "ModelCacheDirectory": folder}


def for_input_size(processor: Any, model_name: str, session: Any, size: Any) -> Any:
    """The session of a detector for one input size (512 or 640), made on first use.

    ``coreml_graph`` prepares detectors for 512 px only. Returns ``session`` when the
    size is not one of the settings of the app, or when that is not possible.
    """
    height, width = int(size[0]), int(size[1])
    if (
        height != width
        or height not in DETECTOR_SIZES
        or session.get_inputs()[0].shape[2] == height
        or not platform_support.has_neural_engine()
    ):
        return session
    with _sized_lock:
        sizes = _sized.setdefault(session, {})
        if height not in sizes:
            try:
                import onnxruntime

                options = onnxruntime.SessionOptions()
                options.log_severity_level = 3
                processor._configure_session_options(options, processor.providers)
                options.add_free_dimension_override_by_name("?", height)
                sizes[height] = _create_session(
                    model_name,
                    processor.models_data[model_name]["local_path"],
                    options,
                    processor.providers,
                    f"size{height}",
                )
            except Exception as error:
                print(f"[WARN] {model_name} keeps its input size: {error}")
                # Not the session itself: it would keep itself in memory for ever.
                sizes[height] = None
        sized = sizes[height]
        return session if sized is None else sized
