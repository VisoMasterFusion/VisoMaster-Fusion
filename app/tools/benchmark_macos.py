"""Compare CPU and CoreML speed for the downloaded models on this Mac.

    .venv/bin/python -m app.tools.benchmark_macos
    .venv/bin/python -m app.tools.benchmark_macos --models Inswapper128 GFPGANv1.4

For each model it times the CPU provider, CoreML on the original graph and CoreML
on the graph rewritten by ``coreml_graph``, checks that the CoreML output matches
the CPU's, and prints how many pieces CoreML split the graph into (1 is ideal).
Models that stay in half precision are also timed in single precision ("as fp32");
coreml_graph.SINGLE_PRECISION lists those that already run that way.
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

from app.processors.models_data import models_list
from app.processors.utils import coreml_graph, platform_support

# What a typical swap runs on each frame, plus the most used optional steps.
DEFAULT_MODELS = [
    "RetinaFace",
    "FaceLandmark203",
    "Inswapper128ArcFace",
    "Inswapper128",
    "InStyleSwapper256 Version A",
    "Occluder",
    "XSeg",
    "FaceParser",
    "GFPGANv1.4",
    "GPENBFR256",
    "GPENBFR512",
    "CodeFormer",
    "RestoreFormerPlusPlus",
    "RealEsrganx2Plus",
]
CPU = ["CPUExecutionProvider"]


def coreml(units: str) -> list:
    options = {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": units,
        "RequireStaticInputShapes": "1",
        "AllowLowPrecisionAccumulationOnGPU": "1",
    }
    return [("CoreMLExecutionProvider", options), *CPU]


def make_session(path: str, providers: list, profile_dir: str | None = None):
    for level in (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL,
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    ):
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 4
        options.graph_optimization_level = level
        if profile_dir:
            options.enable_profiling = True
            options.profile_file_prefix = os.path.join(profile_dir, "profile")
        try:
            return onnxruntime.InferenceSession(path, options, providers=providers)
        except Exception as e:
            error = e
    raise error


def make_feed(session) -> dict:
    """Smooth, image-like input. Pure noise is unrepresentative for restorers."""
    rng = np.random.default_rng(0)
    feed = {}
    for item in session.get_inputs():
        # Only a graph that could not be prepared still has a free (batch) dimension.
        shape = [d if isinstance(d, int) else 1 for d in item.shape]
        dtype = np.float64 if "double" in item.type else np.float32
        if len(shape) == 4:
            ramp = np.linspace(0, 6, shape[2])[:, None] + np.linspace(0, 4, shape[3])
            value = np.stack([np.sin(ramp + c) for c in range(shape[1])])[None] * 0.5
        elif shape:
            value = rng.standard_normal(shape)
            value /= np.linalg.norm(value)
        else:
            value = np.array(0.7)
        feed[item.name] = np.asarray(value, dtype=dtype)
    return feed


def measure(session, feed: dict, budget: float) -> tuple[float, list]:
    outputs = session.run(None, feed)  # Warm-up: CoreML finishes compiling here.
    times: list[float] = []
    start = time.perf_counter()
    # Three runs at least, or as many as fit in 20 s for a model that takes that long.
    while (
        not times
        or (len(times) < 3 and time.perf_counter() - start < 20)
        or (len(times) < 50 and time.perf_counter() - start < budget)
    ):
        before = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - before) * 1000)
    return statistics.median(times), outputs


def coreml_pieces(path: str, feed: dict, providers: list) -> tuple[int, Counter]:
    """(number of CoreML subgraphs, operators left on the CPU)."""
    with tempfile.TemporaryDirectory() as folder:
        session = make_session(path, providers, folder)
        session.run(None, feed)
        events = json.loads(Path(session.end_profiling()).read_text())
    pieces, on_cpu = 0, Counter()
    for event in events:
        if not event.get("name", "").endswith("_kernel_time"):
            continue
        args = event["args"]
        if args.get("provider") == "CoreMLExecutionProvider":
            pieces += 1
        elif "op_name" in args:
            on_cpu[args["op_name"]] += 1
    return pieces, on_cpu


def single_precision_copy(path: str, folder: str) -> str | None:
    """Path of an fp32 copy of the model, or None if it has no fp16 weights."""
    model = onnx.load(path)
    if not any(
        w.data_type == onnx.TensorProto.FLOAT16 for w in model.graph.initializer
    ):
        return None
    target = os.path.join(folder, "fp32.onnx")
    onnx.save(coreml_graph.widen_to_fp32(model), target)
    return target


def benchmark_model(name: str, path: str, args: argparse.Namespace) -> bool:
    """Print the timings of one model. False if CoreML failed or was inaccurate."""
    prepared = coreml_graph.prepare_model(name, path, "coreml-cache")
    ok = prepared != path
    cpu_session = make_session(prepared, CPU)
    feed = make_feed(cpu_session)
    cpu_ms, expected = measure(cpu_session, feed, args.seconds)
    print(f"\n{name}\n  CPU                        {cpu_ms:8.1f} ms", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        graphs = {"original": path, "rewritten": prepared}
        if widened := single_precision_copy(prepared, folder):
            graphs["as fp32"] = widened
        for units in args.units or [coreml_graph.compute_units(name)]:
            for label, graph in graphs.items():
                try:
                    session = make_session(graph, coreml(units))
                    ms, actual = measure(session, feed, args.seconds)
                    pieces, on_cpu = coreml_pieces(graph, feed, coreml(units))
                except Exception as e:
                    print(f"  CoreML {units} {label}: FAILED {str(e)[:300]}")
                    ok &= label != "rewritten"
                    continue
                error = np.abs(expected[0].astype("f8") - actual[0].astype("f8")).mean()
                error /= np.abs(expected[0]).max() + 1e-9
                if label == "rewritten" and args.max_error:
                    ok &= bool(error <= args.max_error)
                print(
                    f"  CoreML {units:<18} {label:<9} {ms:8.1f} ms  "
                    f"{cpu_ms / ms:5.1f}x  mean error {error:.1e}  pieces {pieces}  "
                    f"on CPU {dict(on_cpu.most_common(6))}",
                    flush=True,
                )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--units", nargs="+", help="default: what the app uses for each model"
    )
    parser.add_argument("--seconds", type=float, default=2.0, help="per measurement")
    parser.add_argument(
        "--max-error", type=float, help="fail if mean error exceeds this fraction"
    )
    args = parser.parse_args()
    if not platform_support.has_coreml():
        print("CoreML is not available in this onnxruntime build.")
        return 1

    paths = {m["model_name"]: m["local_path"] for m in models_list}
    failed = []
    for name in args.models:
        if not os.path.isfile(paths[name]):
            print(f"{name}: not downloaded, skipped")
            continue
        try:
            ok = benchmark_model(name, paths[name], args)
        except Exception as e:
            print(f"\n{name}: FAILED {str(e)[:300]}")
            ok = False
        if not ok:
            failed.append(name)
    if failed:
        print(f"\nFailed: {', '.join(failed)}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
