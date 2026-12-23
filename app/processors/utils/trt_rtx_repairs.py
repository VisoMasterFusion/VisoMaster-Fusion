"""Rewrites of ONNX files that TensorRT RTX crashes on, or runs wrongly in FP16.

Each function takes the path of the original file and returns a model that computes
the same thing. ``trt_rtx`` saves the result next to its engine cache, on first use.
"""

import math
import os
import tempfile
from collections import defaultdict
from typing import Any, Callable

_FLOAT, _FLOAT16 = 1, 10
_FP32_OPS = ["Resize", "GridSample", "Range"]


def _users(graph: Any) -> dict[str, list[Any]]:
    users = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            users[name].append(node)
    return users


def _producers(graph: Any) -> dict[str, Any]:
    return {name: node for node in graph.node for name in node.output}


def _drop_unused_nodes(graph: Any) -> None:
    while True:
        used = {name for node in graph.node for name in node.input}
        used |= {output.name for output in graph.output}
        unused = [n for n in graph.node if not used.intersection(n.output)]
        if not unused:
            return
        for node in unused:
            graph.node.remove(node)


def _fold_constants(model: Any, gpu_id: int) -> Any:
    """Lets onnxruntime compute once everything that does not depend on the picture."""
    import onnx
    import onnxruntime

    with tempfile.TemporaryDirectory() as folder:
        source, folded = (os.path.join(folder, n) for n in ("in.onnx", "out.onnx"))
        onnx.save(model, source)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )
        options.optimized_model_filepath = folded
        # CUDA, because the CPU provider would convert this FP16 model back to FP32.
        onnxruntime.InferenceSession(
            source,
            options,
            providers=[("CUDAExecutionProvider", {"device_id": gpu_id})],
        )
        return onnx.load(folded)


def _as_list_of_one(graph: Any, name: str) -> None:
    """Declare a number without dimension as a list of one, for the callers that send that."""
    import numpy as np
    from onnx import helper, numpy_helper

    shape = next(i for i in graph.input if i.name == name).type.tensor_type.shape
    if len(shape.dim):
        return
    shape.dim.add().dim_value = 1
    for node in graph.node:
        for position, used in enumerate(node.input):
            if used == name:
                node.input[position] = f"{name}_number"
    graph.initializer.append(
        numpy_helper.from_array(np.zeros(0, dtype=np.int64), f"{name}_no_shape")
    )
    graph.node.insert(
        0,
        helper.make_node("Reshape", [name, f"{name}_no_shape"], [f"{name}_number"]),
    )


def mostly_fp16(model: Any) -> bool:
    """True when the file itself stores its weights in FP16.

    Some files keep them in Constant nodes instead of the list of weights.
    """
    sizes = {_FLOAT: 0, _FLOAT16: 0}
    constants = [
        attribute.t
        for node in model.graph.node
        if node.op_type == "Constant"
        for attribute in node.attribute
        if attribute.name == "value"
    ]
    for weight in (*model.graph.initializer, *constants):
        if weight.data_type in sizes:
            sizes[weight.data_type] += math.prod(weight.dims)
    return sizes[_FLOAT16] > sizes[_FLOAT]


def to_fp32(model: Any) -> Any:
    """Makes a file stored in FP16 compute in FP32, as the classic provider does."""
    import numpy as np
    from onnx import numpy_helper

    def widen(tensor: Any) -> None:
        values = numpy_helper.to_array(tensor).astype(np.float32)
        tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))

    graph = model.graph
    if any(
        v.type.tensor_type.elem_type == _FLOAT16
        for v in (*graph.input, *graph.output)
    ):
        raise RuntimeError("This file has FP16 inputs or outputs.")
    for weight in graph.initializer:
        if weight.data_type == _FLOAT16:
            widen(weight)
    for node in graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to":
                if attribute.i == _FLOAT16:
                    attribute.i = _FLOAT
            elif attribute.HasField("t") and attribute.t.data_type == _FLOAT16:
                widen(attribute.t)
    del graph.value_info[:]
    return model


def codeformer(path: str, gpu_id: int = 0) -> Any:
    """TensorRT RTX crashes the process on the original file.

    The fidelity input ``w`` becomes a list of one float instead of a double without
    dimension (the app sends a list, TensorRT RTX refuses the mismatch), the picture has a
    batch of one so that every shape is known, and the code lookup (TopK, one-hot
    matrix, product with the codebook) becomes a plain ArgMax + Gather.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(path)
    graph = model.graph
    inputs = {i.name: i.type.tensor_type for i in graph.input}
    inputs["w"].elem_type = _FLOAT
    _as_list_of_one(graph, "w")
    inputs["x"].shape.dim[0].dim_value = 1
    for output in list(graph.output):
        if output.name != "y":
            graph.output.remove(output)
    model = _fold_constants(model, gpu_id)
    graph = model.graph

    users = _users(graph)
    constants = {i.name for i in graph.initializer}
    one_hot = next(n for n in graph.node if n.op_type == "ScatterElements").output[0]
    product = users[one_hot][0]
    while product.op_type != "MatMul":
        one_hot = product.output[0]
        product = users[one_hot][0]
    codebook = next(name for name in product.input if name != one_hot)
    if codebook not in constants:
        raise RuntimeError("Unexpected CodeFormer file: codebook not found.")

    top = next(n for n in graph.node if n.op_type == "TopK")
    position = list(graph.node).index(top)
    graph.initializer.append(
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "code_flat")
    )
    graph.node.remove(product)
    lookup = [
        helper.make_node("ArgMax", [top.input[0]], ["code_2d"], axis=2, keepdims=0),
        helper.make_node("Reshape", ["code_2d", "code_flat"], ["code"]),
        helper.make_node("Gather", [codebook, "code"], [product.output[0]], axis=0),
    ]
    for offset, node in enumerate(lookup):
        graph.node.insert(position + offset, node)
    _drop_unused_nodes(graph)
    return model


def _fp32_nodes(graph: Any) -> list[str]:
    """Names of the nodes whose values do not fit in FP16.

    They are the style network, and each weight normalisation (from the squares to
    the product that applies the norm). The noise layers fit, but TensorRT RTX gives
    them wrong values in FP16: a plain background changes colour in a square around
    the face. GPEN names them; GFPGAN adds a stored one-channel picture. The
    launcher's "Optimize Models" merges the layers of the style network into Gemm
    nodes without a name: these get one here.
    """
    for index, node in enumerate(graph.node):
        node.name = node.name or f"unnamed_{index}"
    producers, users = _producers(graph), _users(graph)
    noise = {
        i.name
        for i in graph.initializer
        if len(i.dims) == 4 and i.dims[1] == 1 and i.dims[2] > 1
    }
    names = {
        node.name
        for node in graph.node
        if node.op_type != "Constant"
        and (
            node.name.startswith(("/final_linear/", "/generator/style/"))
            or "/noise/" in node.name
            or (node.op_type == "Add" and not noise.isdisjoint(node.input))
        )
    }
    names |= {
        node.name
        for node in graph.node
        if node.op_type == "Gemm"
        and any(user.name in names for user in users[node.output[0]])
    }
    for square in (n for n in graph.node if n.op_type == "Pow"):
        names.add(square.name)
        source = producers.get(square.input[0])
        if source is not None and source.op_type == "Mul":
            names.add(source.name)
        pending = list(users[square.output[0]])
        while pending:
            node = pending.pop()
            names.add(node.name)
            if node.op_type != "Mul":
                pending += [u for name in node.output for u in users[name]]
    return sorted(names)


def _remove_fp16_round_trips(graph: Any) -> None:
    """The converter goes FP32 -> FP16 -> FP32 between two nodes kept in FP32, which
    is where the value overflows. Connects them directly."""
    producers = _producers(graph)

    def casts_to(node: Any, kind: int) -> bool:
        return (
            node is not None
            and node.op_type == "Cast"
            and any(a.name == "to" and a.i == kind for a in node.attribute)
        )

    direct = {}
    graph_inputs = {i.name for i in graph.input}
    for node in graph.node:
        if casts_to(node, _FLOAT):
            previous = producers.get(node.input[0])
            if casts_to(previous, _FLOAT16) and previous.input[0] not in graph_inputs:
                direct[node.output[0]] = previous.input[0]
    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = direct.get(name, name)
    _drop_unused_nodes(graph)


def style_fp16(path: str, _gpu_id: int = 0) -> Any:
    """FP16 copy of GPEN or GFPGAN (StyleGAN decoders) that keeps the part whose
    values overflow in FP32."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(path)
    constants = {i.name for i in model.graph.initializer}
    for graph_input in list(model.graph.input):  # the file lists its weights there
        if graph_input.name in constants:
            model.graph.input.remove(graph_input)
    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=_FP32_OPS,
        node_block_list=_fp32_nodes(model.graph),
    )
    _remove_fp16_round_trips(model.graph)
    return model


def vqfr(path: str, _gpu_id: int = 0) -> Any:
    """FP16 copy of VQFR that keeps in FP32 everything up to the choice of the codes.

    Each detail comes from a fixed catalogue: a rounding error before that choice can
    pick another entry, after it the error stays a rounding error."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(path)
    for index, node in enumerate(model.graph.node):
        node.name = node.name or f"unnamed_{index}"
    producers = _producers(model.graph)
    pending = [node for node in model.graph.node if node.op_type == "ArgMax"]
    if not pending:
        raise RuntimeError("Unexpected VQFR file: no choice of codes.")
    names: set[str] = set()
    while pending:
        node = pending.pop()
        if node.name not in names:
            names.add(node.name)
            pending += [producers[name] for name in node.input if name in producers]
    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=_FP32_OPS,
        node_block_list=sorted(names),
    )
    _remove_fp16_round_trips(model.graph)
    return model


def motion_extractor(path: str, _gpu_id: int = 0) -> Any:
    """TensorRT RTX gives wrong values when it groups a linear layer applied to the
    last axis with what follows. The same layer as a 1x1 convolution is right."""
    import onnx
    import onnx.version_converter
    from onnx import helper, numpy_helper

    model = onnx.version_converter.convert_version(onnx.load(path), 20)
    graph = model.graph
    constants = {i.name: i for i in graph.initializer}
    users = _users(graph)
    layers = [n for n in graph.node if n.op_type == "MatMul" and "pwconv" in n.name]
    if not layers:
        raise RuntimeError("Unexpected motion extractor file: no linear layer.")
    for index, product in enumerate(layers):
        add = users[product.output[0]][0]
        bias = next(name for name in add.input if name != product.output[0])
        weight = numpy_helper.to_array(constants[product.input[1]])
        prefix = f"linear_{index}_"
        graph.initializer.append(
            numpy_helper.from_array(
                weight.T[:, :, None, None].copy(), f"{prefix}weight"
            )
        )
        position = list(graph.node).index(product)
        graph.node.remove(product)
        graph.node.remove(add)
        convolution = [
            helper.make_node(
                "Transpose", [product.input[0]], [f"{prefix}in"], perm=[0, 3, 1, 2]
            ),
            helper.make_node(
                "Conv",
                [f"{prefix}in", f"{prefix}weight", bias],
                [f"{prefix}out"],
                kernel_shape=[1, 1],
            ),
            helper.make_node(
                "Transpose", [f"{prefix}out"], [add.output[0]], perm=[0, 2, 3, 1]
            ),
        ]
        for offset, node in enumerate(convolution):
            graph.node.insert(position + offset, node)
    # The weights of the layers are now stored a second time, for the convolutions.
    used = {name for node in graph.node for name in node.input}
    used |= {i.name for i in graph.input}
    unused = {product.input[1] for product in layers} - used
    for index in reversed(range(len(graph.initializer))):
        if graph.initializer[index].name in unused:
            del graph.initializer[index]
    return model


# (model, precision the copy computes in) -> function that makes the copy, from the path
# of the model and the CUDA GPU to use. After a change, see trt_rtx.COPY_VERSIONS.
REPAIRS: dict[tuple[str, str], Callable[[str, int], Any]] = {
    ("CodeFormer", "fp32"): lambda path, gpu_id: to_fp32(codeformer(path, gpu_id)),
    ("GFPGANv1.4", "fp16"): style_fp16,
    ("GFPGAN1024", "fp16"): style_fp16,
    ("GPENBFR256", "fp16"): style_fp16,
    ("GPENBFR512", "fp16"): style_fp16,
    ("GPENBFR1024", "fp16"): style_fp16,
    ("GPENBFR2048", "fp16"): style_fp16,
    ("LivePortraitMotionExtractor", "fp32"): motion_extractor,
    ("VQFRv2", "fp16"): vqfr,
}
