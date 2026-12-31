"""Rewrite ONNX graphs so the CoreML execution provider can run them whole.

ONNX Runtime hands CoreML only the nodes CoreML supports and runs the rest on the
CPU. Every unsupported node in the middle of a model therefore splits it, and
each split costs a GPU -> CPU -> GPU round trip. For the models shipped here
that overhead cancelled out the benefit of the GPU, for two reasons:

* **Dynamic dimensions.** CoreML must run with ``RequireStaticInputShapes`` (it
  returns wrong-shaped outputs otherwise), so a model declaring a symbolic batch
  or image size is rejected even though the app always feeds it one fixed size.
* **Missing operators.** In MLProgram format the provider has no kernel for
  ``Pad``, ``BatchNormalization``, ``Flatten``, ``Gather`` or ``ReduceL2``. The 14 reflect-pads
  in Inswapper128, for example, cut it into some 15 fragments.

:func:`optimize_for_coreml` pins the dimensions and replaces those operators
with exact equivalents built from supported ones. It changes no weights and no
numerics, does not need macOS to run, and is unit tested against the original
graphs on the CPU provider.
"""

import hashlib
import os
from pathlib import Path
from typing import Callable

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper, shape_inference

from app.processors.utils import platform_support
from app.processors.utils.coreml_rewrites import different_names

# Bump whenever the rewrite changes, so stale cached graphs are rebuilt.
REWRITE_VERSION = 6

# Height/width the app feeds to models that leave them symbolic. Batch size is
# always 1 and needs no entry.
STATIC_SPATIAL_SIZE = {
    # Every run_detect() caller uses 512, see FaceDetectors.run_detect.
    "RetinaFace": 512,
    "SCRFD2.5g": 512,
    # _MODNET_INPUT_SIZE in FaceMattings.run_modnet.
    "MODNet": 512,
    # tile_size in FrameEnhancers.enhance_core.
    "RealEsrganx2Plus": 512,
    "RealEsrganx4Plus": 512,
    "RealEsrx4v3": 512,
    "BSRGANx2": 512,
    "BSRGANx4": 512,
    "UltraSharpx4": 512,
    "UltraMixx4": 512,
    # render_factor in FrameEnhancers.enhance_core.
    "DDColorArt": 384,
    "DDcolor": 384,
    # 512 px faces, and their latent image.
    "RefLDMVAEEncoder": 512,
    "RefLDMVAEDecoder": 64,
}

# Half-precision models to run in single precision. CodeFormer does not compile in
# half precision. The swappers are faster in half precision on a real GPU (M4 Pro:
# 36 against 43 ms), though not on the virtual one of the CI runner.
SINGLE_PRECISION = frozenset(("CodeFormer",))

# Single-precision models to run in half precision, the only one the Neural Engine
# computes in. Compared on real faces with the CPU: the other models tried this way
# were slower, or gave a different picture (DeoldifyStable, GhostFacev3, GFPGANv1.4).
HALF_PRECISION = frozenset(("AlphaFace", "FaceReaging", "RealEsrx4v3"))

# Hardware CoreML may use, measured on an M4 Pro with app.tools.benchmark_macos.
# The GPU alone is best for nearly every model. Given the choice, CoreML puts part
# of the half-precision ones on the Neural Engine: Inswapper128 then takes 132 ms
# instead of 36 ms, and RestoreFormerPlusPlus is slower and less accurate.
DEFAULT_COMPUTE_UNITS = "CPUAndGPU"
COMPUTE_UNITS = {
    # 146 ms on the Neural Engine, 200 ms with ALL, 310 ms on the GPU.
    "RealEsrganx2Plus": "CPUAndNeuralEngine",
    # On an M4, Neural Engine against GPU: 141 / 277 ms, 117 / 393 ms, 32 / 128 ms and
    # 88 / 150 ms.
    "InStyleSwapper256 Version A": "CPUAndNeuralEngine",
    "InStyleSwapper256 Version B": "CPUAndNeuralEngine",
    "InStyleSwapper256 Version C": "CPUAndNeuralEngine",
    "AlphaFace": "CPUAndNeuralEngine",
    "FaceReaging": "CPUAndNeuralEngine",
    "RealEsrx4v3": "CPUAndNeuralEngine",
    # The GPU of an M4 refuses it ("Error in building plan").
    "MODNet": "CPUAndNeuralEngine",
    # Same kind of network, not measured: leave the choice to CoreML.
    "RealEsrganx4Plus": "ALL",
    "BSRGANx2": "ALL",
    "BSRGANx4": "ALL",
    "UltraSharpx4": "ALL",
    "UltraMixx4": "ALL",
}

# Results bigger than this are left to ONNX Runtime rather than folded here.
_MAX_FOLDED_ELEMENTS = 1_000_000
_MAX_FOLD_PASSES = 300
# Weights bigger than this are set aside while shapes are being resolved.
_SMALL_TENSOR_ELEMENTS = 4096
# Operators that move data without rounding. Half-precision arithmetic is not
# folded: ONNX Runtime may evaluate it in fp32, and storing an fp16 result instead
# is enough to tip near-ties in the codebook lookup of RestoreFormerPlusPlus.
_EXACT_OPS = frozenset(
    ("Cast", "Concat", "Expand", "Gather", "Identity", "Reshape", "Slice", "Split")
    + ("Squeeze", "Tile", "Transpose", "Unsqueeze", "ConstantOfShape")
)


def compute_units(model_name: str) -> str:
    """CoreML's MLComputeUnits for a model. VISOMASTER_COREML_UNITS overrides all."""
    chosen = os.environ.get("VISOMASTER_COREML_UNITS")
    if chosen:
        return chosen
    if not platform_support.has_neural_engine():
        return DEFAULT_COMPUTE_UNITS  # an Intel Mac would run these on its CPU
    return COMPUTE_UNITS.get(model_name, DEFAULT_COMPUTE_UNITS)


def pin_input_shapes(model: onnx.ModelProto, spatial_size: int | None) -> bool:
    """Replace symbolic input dimensions in place. False if any must stay dynamic."""
    graph = model.graph
    changed = False
    fully_static = True
    for graph_input in graph.input:
        for axis, dim in enumerate(graph_input.type.tensor_type.shape.dim):
            if dim.HasField("dim_value") and dim.dim_value > 0:
                continue
            if axis == 0:
                dim.dim_value = 1
            elif axis >= 2 and spatial_size:
                dim.dim_value = spatial_size
            else:
                fully_static = False
                continue
            changed = True
    if changed:
        # Recorded shapes describe the old input size. Drop them so inference
        # recomputes them instead of reporting a conflict.
        graph.ClearField("value_info")
        for output in graph.output:
            output.type.tensor_type.ClearField("shape")
    return fully_static


def _make_initializers_constant(model: onnx.ModelProto) -> None:
    """Stop listing weights as graph inputs, as exports before ONNX IR 4 had to.

    A weight that is also an input may be overridden by the caller, so ONNX Runtime
    does not treat it as constant and CoreML rejects the nodes that use it.
    """
    graph = model.graph
    initializers = {i.name for i in graph.initializer}
    kept = [i for i in graph.input if i.name not in initializers]
    if len(kept) != len(graph.input):
        del graph.input[:]
        graph.input.extend(kept)
    model.ir_version = max(model.ir_version, 4)


class _Graph:
    """Constants and static shapes of a graph, plus helpers to emit nodes."""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.graph = model.graph
        self.opset = next(
            (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 1
        )
        self._initializers = {i.name: i for i in self.graph.initializer}
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.types: dict[str, int] = {}
        for value in (
            *self.graph.value_info,
            *self.graph.input,
            *self.graph.output,
        ):
            tensor = value.type.tensor_type
            self.types[value.name] = tensor.elem_type
            if tensor.HasField("shape") and all(
                d.HasField("dim_value") for d in tensor.shape.dim
            ):
                self.shapes[value.name] = tuple(d.dim_value for d in tensor.shape.dim)
        for init in self.graph.initializer:
            self.types[init.name] = init.data_type
            self.shapes[init.name] = tuple(init.dims)
        self._taken = set(self.types)
        for node in self.graph.node:
            self._taken.update(node.output)
        self._counter = 0
        self.products = {n.output[0] for n in self.graph.node if n.op_type == "MatMul"}

    def constant(self, name: str) -> np.ndarray | None:
        init = self._initializers.get(name)
        return None if init is None else numpy_helper.to_array(init)

    def unique(self, base: str) -> str:
        while True:
            self._counter += 1
            name = f"{base}_coreml_{self._counter}"
            if name not in self._taken:
                self._taken.add(name)
                return name

    def add_constant(self, value: np.ndarray, base: str) -> str:
        name = self.unique(base)
        self.set_constant(name, value)
        return name

    def set_constant(self, name: str, value: np.ndarray) -> None:
        tensor = numpy_helper.from_array(np.array(value, order="C"), name)
        self.graph.initializer.append(tensor)
        self._initializers[name] = self.graph.initializer[-1]
        self.types[name] = tensor.data_type
        self.shapes[name] = tuple(tensor.dims)

    def slice(
        self, x: str, output: str, axis: int, start: int, end: int, step: int = 1
    ) -> onnx.NodeProto:
        inputs = [
            self.add_constant(np.array([v], dtype=np.int64), output)
            for v in (start, end, axis, step)
        ]
        return helper.make_node("Slice", [x, *inputs], [output])


def _attributes(node: onnx.NodeProto) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _run_single_node(
    node: onnx.NodeProto, inputs: dict[str, np.ndarray], opset: int
) -> list[np.ndarray]:
    """Evaluate one node on the CPU provider, the runtime that would run it anyway."""
    value_infos = [
        helper.make_tensor_value_info(
            name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
        )
        for name, value in inputs.items()
    ]
    outputs = [onnx.ValueInfoProto(name=name) for name in node.output if name]
    model = helper.make_model(
        helper.make_graph([node], "fold", value_infos, outputs),
        opset_imports=[helper.make_opsetid("", opset)],
        ir_version=8,
    )
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 4
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run(None, inputs)


def _fold_constants(model: onnx.ModelProto) -> bool:
    """Evaluate nodes whose result is already known. True if anything changed.

    Exported graphs compute pad widths and reshape targets with chains such as
    Shape -> Gather -> Concat. ONNX Runtime folds those too, but only after this
    module needs their values.
    """
    g = _Graph(model)
    kept = []
    changed = False
    for node in g.graph.node:
        value = None
        if node.domain not in ("", "ai.onnx") or any(
            a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for a in node.attribute
        ):
            kept.append(node)
            continue
        names = [n for n in node.input if n]
        if node.op_type == "Constant":
            attribute = node.attribute[0]
            if attribute.name == "value":
                value = numpy_helper.to_array(attribute.t)
        elif node.op_type == "Shape" and node.input[0] in g.shapes:
            attrs = _attributes(node)
            shape = g.shapes[node.input[0]]
            shape = shape[attrs.get("start", 0) : attrs.get("end", len(shape))]
            value = np.array(shape, dtype=np.int64)
        elif (
            names
            and len(node.output) == 1
            and not node.op_type.startswith(("Random", "Quantize", "Dequantize"))
            and all(n in g._initializers for n in names)
            and (
                node.op_type in _EXACT_OPS
                or all(g.types[n] != TensorProto.FLOAT16 for n in names)
            )
            and np.prod(
                g.shapes.get(node.output[0], (_MAX_FOLDED_ELEMENTS + 1,)),
                dtype=np.int64,
            )
            <= _MAX_FOLDED_ELEMENTS
        ):
            try:
                value = _run_single_node(
                    node, {n: g.constant(n) for n in names}, g.opset
                )[0]
            except Exception:
                value = None
        if value is None:
            kept.append(node)
        else:
            g.set_constant(node.output[0], np.asarray(value))
            changed = True
    if changed:
        del g.graph.node[:]
        g.graph.node.extend(kept)
    return changed


def _resolve_shapes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Fold until every shape computation is a constant.

    Transformer blocks unlock one Reshape at a time, so this can take a hundred
    passes. Large weights are swapped for plain inputs meanwhile: their values
    play no part in it, and copying them on every pass would take minutes.
    """
    graph = model.graph
    weights = [i for i in graph.initializer if np.prod(i.dims) > _SMALL_TENSOR_ELEMENTS]
    names = {w.name for w in weights}
    small = [i for i in graph.initializer if i.name not in names]
    del graph.initializer[:]
    graph.initializer.extend(small)
    graph.input.extend(
        helper.make_tensor_value_info(w.name, w.data_type, w.dims) for w in weights
    )
    for _ in range(_MAX_FOLD_PASSES):
        model = shape_inference.infer_shapes(model, data_prop=True)
        if not _fold_constants(model):
            break
    graph = model.graph
    inputs = [i for i in graph.input if i.name not in names]
    del graph.input[:]
    graph.input.extend(inputs)
    graph.initializer.extend(weights)
    # Once more with the weights back, for casts and transposes of them.
    _fold_constants(model)
    return model


# --- Operator replacements ----------------------------------------------------
# Each returns the replacement nodes, or None to leave the original alone.


def _pad_widths(node: onnx.NodeProto, g: _Graph) -> list[tuple[int, int]] | None:
    """(before, after) per axis, or None if they are not known constants."""
    attrs = _attributes(node)
    if "pads" in attrs:
        pads = list(attrs["pads"])
    else:
        if len(node.input) < 2 or (len(node.input) > 3 and node.input[3]):
            return None
        value = g.constant(node.input[1])
        if value is None:
            return None
        pads = value.astype(int).tolist()
    rank = len(pads) // 2
    widths = list(zip(pads[:rank], pads[rank:]))
    return None if any(p < 0 for pair in widths for p in pair) else widths


def _replace_pad(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    attrs = _attributes(node)
    mode = attrs.get("mode", b"constant").decode()
    widths = _pad_widths(node, g)
    if widths is None or mode not in ("reflect", "constant"):
        return None
    x, output = node.input[0], node.output[0]
    axes = [axis for axis, pair in enumerate(widths) if any(pair)]
    if not axes:
        return [helper.make_node("Identity", [x], [output])]

    shape = list(g.shapes.get(x, ()))
    fill = None
    if mode == "constant":
        dtype = g.types.get(x, 0)
        if not shape or dtype not in (TensorProto.FLOAT, TensorProto.FLOAT16):
            return None
        fill = float(attrs.get("value", 0.0))
        if len(node.input) > 2 and node.input[2]:
            value = g.constant(node.input[2])
            if value is None:
                return None
            fill = float(value.reshape(-1)[0])

    nodes = []
    current = x
    for axis in axes:
        before, after = widths[axis]
        parts = [current]
        if mode == "reflect":
            # The padding is the neighbouring rows in reverse, without the edge
            # row itself: exactly what a slice with step -1 yields.
            if before:
                left = g.unique(output)
                nodes.append(g.slice(current, left, axis, before, 0, -1))
                parts.insert(0, left)
            if after:
                right = g.unique(output)
                nodes.append(g.slice(current, right, axis, -2, -2 - after, -1))
                parts.append(right)
        else:
            for width, position in ((before, 0), (after, None)):
                if not width:
                    continue
                block_shape = [*shape[:axis], width, *shape[axis + 1 :]]
                block = g.add_constant(
                    np.full(
                        block_shape, fill, dtype=helper.tensor_dtype_to_np_dtype(dtype)
                    ),
                    output,
                )
                parts.insert(len(parts) if position is None else position, block)
            shape[axis] += before + after
        target = output if axis == axes[-1] else g.unique(output)
        nodes.append(helper.make_node("Concat", parts, [target], axis=axis))
        current = target
    return nodes


def _replace_batch_norm(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    attrs = _attributes(node)
    if attrs.get("training_mode", 0) or len([o for o in node.output if o]) != 1:
        return None
    x, output = node.input[0], node.output[0]
    params = [g.constant(name) for name in node.input[1:5]]
    rank = len(g.shapes.get(x, ()))
    if rank < 2 or any(p is None for p in params):
        return None
    scale, bias, mean, variance = (p.astype(np.float64) for p in params)
    # With fixed statistics batch norm is one linear step per channel.
    factor = scale / np.sqrt(variance + attrs.get("epsilon", 1e-5))
    offset = bias - mean * factor
    shape = (1, -1, *([1] * (rank - 2)))
    dtype = params[0].dtype
    scaled = g.unique(output)
    return [
        helper.make_node(
            "Mul",
            [x, g.add_constant(factor.astype(dtype).reshape(shape), output)],
            [scaled],
        ),
        helper.make_node(
            "Add",
            [scaled, g.add_constant(offset.astype(dtype).reshape(shape), output)],
            [output],
        ),
    ]


def _replace_flatten(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    shape = g.shapes.get(node.input[0])
    if shape is None:
        return None
    axis = _attributes(node).get("axis", 1)
    axis = axis + len(shape) if axis < 0 else axis
    target = [int(np.prod(shape[:axis])), int(np.prod(shape[axis:]))]
    name = g.add_constant(np.array(target, dtype=np.int64), node.output[0])
    return [helper.make_node("Reshape", [node.input[0], name], [node.output[0]])]


def _replace_gather(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    """Gather of one constant index is a slice with that axis dropped."""
    x, output = node.input[0], node.output[0]
    index = g.constant(node.input[1])
    shape = g.shapes.get(x)
    if index is None or index.ndim != 0 or shape is None or g.constant(x) is not None:
        return None
    axis = _attributes(node).get("axis", 0)
    axis = axis + len(shape) if axis < 0 else axis
    position = int(index)
    position = position + shape[axis] if position < 0 else position
    kept = [d for i, d in enumerate(shape) if i != axis]
    if not kept:
        return None
    sliced = g.unique(output)
    target = g.add_constant(np.array(kept, dtype=np.int64), output)
    return [
        g.slice(x, sliced, axis, position, position + 1),
        helper.make_node("Reshape", [sliced, target], [output]),
    ]


def _replace_reduce_l2(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto]:
    x, output = node.input[0], node.output[0]
    squared, total = g.unique(output), g.unique(output)
    reduce = onnx.NodeProto()
    reduce.CopyFrom(node)
    axes = _attributes(node).get("axes")
    if g.opset >= 13 and axes is not None:
        # ReduceSum moved its axes to an input five opsets before ReduceL2 did.
        kept = [a for a in reduce.attribute if a.name != "axes"]
        del reduce.attribute[:]
        reduce.attribute.extend(kept)
        reduce.input.append(g.add_constant(np.array(axes, dtype=np.int64), output))
    reduce.op_type = "ReduceSum"
    reduce.input[0], reduce.output[0] = squared, total
    return [
        helper.make_node("Mul", [x, x], [squared]),
        reduce,
        helper.make_node("Sqrt", [total], [output]),
    ]


def _replace_split(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    """The provider has no kernel for Split before opset 13."""
    x = node.input[0]
    shape = g.shapes.get(x)
    if g.opset >= 13 or shape is None:
        return None
    attrs = _attributes(node)
    axis = attrs.get("axis", 0)
    axis = axis + len(shape) if axis < 0 else axis
    count = len(node.output)
    sizes = attrs.get("split") or [shape[axis] // count] * count
    nodes, start = [], 0
    for size, output in zip(sizes, node.output):
        if output:
            nodes.append(g.slice(x, output, axis, start, start + size))
        start += size
    return nodes


def _subtract_bias(g: _Graph, product: str, bias: str, output: str) -> onnx.NodeProto:
    """``product + bias``. ONNX Runtime would turn an Add back into a Gemm."""
    value = g.constant(bias)
    assert value is not None
    return helper.make_node("Sub", [product, g.add_constant(-value, output)], [output])


def _replace_gemm(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    """The provider writes the weights of a Gemm as text, those of a MatMul as a file.

    The text takes CoreML up to half a minute to read (TUFA, CodeFormer).
    """
    attrs = _attributes(node)
    weight = g.constant(node.input[1])
    bias = node.input[2] if len(node.input) > 2 else ""
    if (
        weight is None
        or attrs.get("transA", 0)
        or attrs.get("alpha", 1.0) != 1.0
        or attrs.get("beta", 1.0) != 1.0
        or (bias and g.constant(bias) is None)
    ):
        return None
    output = node.output[0]
    weight = weight.T if attrs.get("transB", 0) else weight
    product = g.unique(output) if bias else output
    matrix = g.add_constant(weight, output)
    nodes = [helper.make_node("MatMul", [node.input[0], matrix], [product])]
    if bias:
        nodes.append(_subtract_bias(g, product, bias, output))
    return nodes


def _replace_add(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto] | None:
    """Keeps ONNX Runtime from joining a MatMul and its bias as a Gemm."""
    for product, bias in (node.input, reversed(node.input)):
        value = g.constant(bias)
        if (
            product in g.products
            and value is not None
            and value.ndim == 1
            and value.dtype.kind == "f"
        ):
            return [_subtract_bias(g, product, bias, node.output[0])]
    return None


def _make_pads_explicit(node: onnx.NodeProto, g: _Graph) -> list[onnx.NodeProto]:
    """Spell out the default of no padding.

    Without the attribute the provider emits a CoreML operation that lacks its
    required ``pad`` parameter, and compiling the model fails (seen with XSeg).
    """
    attrs = _attributes(node)
    if "pads" in attrs or attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"VALID"):
        return [node]
    if "kernel_shape" in attrs:
        spatial_dims = len(attrs["kernel_shape"])
    elif node.input[1] in g.shapes:
        spatial_dims = len(g.shapes[node.input[1]]) - 2
    else:
        return [node]
    explicit = onnx.NodeProto()
    explicit.CopyFrom(node)
    kept = [a for a in explicit.attribute if a.name != "auto_pad"]
    del explicit.attribute[:]
    explicit.attribute.extend(kept)
    explicit.attribute.append(helper.make_attribute("pads", [0, 0] * spatial_dims))
    return [explicit]


_REPLACEMENTS: dict[
    str, Callable[[onnx.NodeProto, _Graph], list[onnx.NodeProto] | None]
] = {
    "Pad": _replace_pad,
    "BatchNormalization": _replace_batch_norm,
    "Flatten": _replace_flatten,
    "Gather": _replace_gather,
    "ReduceL2": _replace_reduce_l2,
    "Split": _replace_split,
    "Gemm": _replace_gemm,
    "Add": _replace_add,
    "Conv": _make_pads_explicit,
    # Uneven pads stay on the CPU. Cropping with Slice instead puts all of XSeg on
    # CoreML, but took 367 ms rather than 213 ms on the macOS runner.
    "ConvTranspose": _make_pads_explicit,
    "AveragePool": _make_pads_explicit,
    "MaxPool": _make_pads_explicit,
}

# ONNX Runtime merges these into a preceding Conv by itself, which is better
# than any replacement, as long as nothing else reads the Conv's output.
_FUSED_AFTER_CONV = {"BatchNormalization"}


def _replace_unsupported_ops(model: onnx.ModelProto) -> None:
    g = _Graph(model)
    producers = {o: n.op_type for n in g.graph.node for o in n.output}
    readers: dict[str, int] = {}
    for node in g.graph.node:
        for name in node.input:
            readers[name] = readers.get(name, 0) + 1
    rewritten = []
    for node in g.graph.node:
        replace = (
            _REPLACEMENTS.get(node.op_type) if node.domain in ("", "ai.onnx") else None
        )
        fused = (
            node.op_type in _FUSED_AFTER_CONV
            and producers.get(node.input[0]) == "Conv"
            and readers[node.input[0]] == 1
        )
        nodes = replace(node, g) if replace and not fused else None
        rewritten.extend([node] if nodes is None else nodes)
    del g.graph.node[:]
    g.graph.node.extend(rewritten)


def _drop_unused_initializers(model: onnx.ModelProto) -> None:
    graph = model.graph
    used = {name for node in graph.node for name in node.input}
    used.update(output.name for output in graph.output)
    # Subgraphs can read outer initializers without listing them as inputs.
    if any(a.HasField("g") or a.graphs for n in graph.node for a in n.attribute):
        return
    kept = [i for i in graph.initializer if i.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)


def widen_to_fp32(model: onnx.ModelProto) -> onnx.ModelProto:
    """Turn a half-precision model into single precision, in place."""

    def widen(tensor: onnx.TensorProto) -> None:
        if tensor.data_type == TensorProto.FLOAT16:
            value = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))

    graph = model.graph
    for initializer in graph.initializer:
        widen(initializer)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                widen(attribute.t)
            elif node.op_type == "Cast" and attribute.i == TensorProto.FLOAT16:
                attribute.i = TensorProto.FLOAT
    for value in (*graph.value_info, *graph.input, *graph.output):
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    return model


def narrow_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """The same model computed in half precision, with the same inputs and outputs."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    return convert_float_to_float16(
        model, keep_io_types=True, op_block_list=["Range", "CumSum"]
    )


def optimize_for_coreml(
    model: onnx.ModelProto, spatial_size: int | None = None
) -> onnx.ModelProto:
    """Return an equivalent model that CoreML can take in as few pieces as possible."""
    _make_initializers_constant(model)
    pin_input_shapes(model, spatial_size)
    # Slice only takes its bounds as inputs, and Pad its widths, from opset 11 on.
    opset = _Graph(model).opset
    if opset < 11:
        model = onnx.version_converter.convert_version(model, 11)
    model = _resolve_shapes(model)
    _replace_unsupported_ops(model)
    _drop_unused_initializers(model)
    different_names(model.graph)
    # Shapes of replaced tensors are gone; ONNX Runtime infers them on load.
    return shape_inference.infer_shapes(model)


# --- On-disk cache --------------------------------------------------------------


def _signature(model_name: str, source: Path) -> str:
    """Identify a model, source file, and rewrite version. Alphanumeric, as ORT requires."""
    stat = source.stat()
    key = (
        f"{model_name}|{source.name}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"{STATIC_SPATIAL_SIZE.get(model_name)}|{model_name in SINGLE_PRECISION}|"
        f"{model_name in HALF_PRECISION}|{REWRITE_VERSION}"
    )
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def _has_external_data(source: Path) -> bool:
    """Return True if ``source`` stores weights in an external sidecar file."""
    if source.with_name(source.name + ".data").is_file():
        return True
    try:
        proto = onnx.load(str(source), load_external_data=False)
        return any(
            tensor.data_location == TensorProto.EXTERNAL
            for tensor in proto.graph.initializer
        )
    except Exception:
        return False


def prepare_model(model_name: str, onnx_path: str, cache_dir: str) -> str:
    """Path of a CoreML-ready copy of ``onnx_path``, building it on first use.

    Falls back to the original path if the rewrite fails: the model then still
    runs, only slower.
    """
    source = Path(onnx_path)
    if _has_external_data(source):
        # External-data models (e.g. OSDFaceUNet > 2 GiB) cannot be serialized
        # into a single self-contained protobuf file.
        return onnx_path
    signature = _signature(model_name, source)
    target = Path(cache_dir) / "graphs" / f"{source.stem}.{signature}.onnx"
    if target.is_file():
        return str(target)
    partial = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        print(f"[INFO] Preparing {model_name} for CoreML (one-time step)...")
        target.parent.mkdir(parents=True, exist_ok=True)
        model = optimize_for_coreml(
            onnx.load(str(source)), STATIC_SPATIAL_SIZE.get(model_name)
        )
        if model_name in SINGLE_PRECISION:
            model = widen_to_fp32(model)
        elif model_name in HALF_PRECISION and platform_support.has_neural_engine():
            model = narrow_to_fp16(model)
        # Names the compiled model in ModelCacheDirectory. Without it ONNX Runtime
        # hashes the path, and would reuse a compiled model after a file changed.
        entry = model.metadata_props.add()
        entry.key, entry.value = "COREML_CACHE_KEY", signature
        # Write then rename, so an interrupted run leaves no truncated model.
        onnx.save(model, str(partial))
        # Only a validity check. Extended optimization rejects some valid fp16 graphs.
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )
        onnxruntime.InferenceSession(
            str(partial), options, providers=["CPUExecutionProvider"]
        )
        for stale in target.parent.glob(f"{source.stem}.*.onnx"):
            if stale.name[len(source.stem) + 1 :].count(".") == 1:
                stale.unlink(missing_ok=True)
        os.replace(partial, target)
        return str(target)
    except Exception as e:
        partial.unlink(missing_ok=True)
        print(
            f"[WARN] Could not prepare {model_name} for CoreML ({e}). "
            "Using the original model, which will run slower."
        )
        return onnx_path
